"""
Phase 4: Pose-to-LLM Temporal Q-Former Resampler + Pure-PyTorch LoRA for Qwen2.5-0.5B-Instruct.

Projects variable-length UnifiedSlowFastConformerCTC encoder trajectories `(B, T, d_enc)`
plus facial NMM markers (`question`, `negation`, `emphasis`) into K=8 continuous prefix
embeddings inside Qwen2.5-0.5B's embedding space (`hidden_size=896`) alongside CTC glosses,
using lightweight LoRA adapters on top self-attention projections (~2.2M trainable params).
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class _QFormerLayer(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qn = self.q_norm(queries)
        kvn = self.kv_norm(kv)
        attn_out, _ = self.cross_attn(qn, kvn, kvn, key_padding_mask=key_padding_mask, need_weights=False)
        x = queries + attn_out
        return x + self.ffn(self.ffn_norm(x))


class TemporalPoseResampler(nn.Module):
    """
    Compresses `(B, T, d_enc)` Conformer features + `(B, 3)` facial NMM markers
    into `K=8` soft prompt embeddings `(B, K, d_llm)` aligned to Qwen2.5-0.5B (`896-D`).
    """

    def __init__(
        self,
        d_enc: int = 224,
        d_qformer: int = 256,
        d_llm: int = 896,
        num_queries: int = 8,
        num_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.d_llm = d_llm

        self.in_proj = nn.Sequential(
            nn.Linear(d_enc, d_qformer),
            nn.LayerNorm(d_qformer),
            nn.GELU(),
        )
        self.nmm_proj = nn.Sequential(
            nn.Linear(3, d_qformer),
            nn.GELU(),
        )
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_qformer) * 0.02)
        self.layers = nn.ModuleList([_QFormerLayer(d_qformer, n_heads=n_heads, dropout=dropout) for _ in range(num_layers)])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_qformer),
            nn.Linear(d_qformer, d_llm),
        )
        # Learnable gate initialized small so soft-prefix smoothly aids pre-trained Qwen tokens
        self.prefix_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        enc_seq: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        nmm_flags: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            enc_seq: `(B, T, d_enc)` Conformer encoder trajectory
            lengths: optional `(B,)` valid frame counts
            nmm_flags: optional `(B, 3)` `[is_question, is_negation, emphasis]` in `[0, 1]`
        Returns:
            prefix_embeds: `(B, K, d_llm)` float32 soft visual-pose prompt embeddings
        """
        B, T, _ = enc_seq.shape
        kv = self.in_proj(enc_seq)

        # Sinusoidal temporal positional signal so Q-Former preserves sign order across queries
        pos = torch.arange(T, device=enc_seq.device, dtype=kv.dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, kv.shape[-1], 2, device=enc_seq.device, dtype=kv.dtype) * (-math.log(10000.0) / kv.shape[-1]))
        pe = torch.zeros_like(kv)
        pe[:, :, 0::2] = torch.sin(pos * div)
        pe[:, :, 1::2] = torch.cos(pos * div[: kv.shape[-1] // 2])
        kv = kv + 0.1 * pe

        queries = self.queries.expand(B, -1, -1)
        if nmm_flags is not None:
            queries = queries + 0.2 * self.nmm_proj(nmm_flags).unsqueeze(1)

        key_padding_mask = None
        if lengths is not None:
            idx = torch.arange(T, device=enc_seq.device).unsqueeze(0)
            key_padding_mask = idx >= lengths.unsqueeze(1)

        for layer in self.layers:
            queries = layer(queries, kv, key_padding_mask=key_padding_mask)

        return self.out_proj(queries) * self.prefix_scale


class LoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper over frozen `nn.Linear` projections."""

    def __init__(self, base_layer: nn.Linear, r: int = 16, lora_alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = float(lora_alpha) / float(max(1, r))
        self.drop = nn.Dropout(dropout)
        dev = base_layer.weight.device
        self.lora_a = nn.Linear(base_layer.in_features, r, bias=False, device=dev, dtype=torch.float32)
        self.lora_b = nn.Linear(r, base_layer.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = self.lora_b(self.lora_a(self.drop(x.float()))) * self.scaling
        return out + delta.to(out.dtype)


def inject_qwen_lora(
    model: nn.Module,
    layer_start: int = 12,
    r: int = 16,
    lora_alpha: float = 16.0,
    target_names: Tuple[str, ...] = ("q_proj", "v_proj"),
) -> List[nn.Parameter]:
    """
    Freezes all base LLM weights and attaches `LoRALinear` adapters to self-attention
    projections in layers `>= layer_start`. Returns trainable LoRA parameters.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        raise AttributeError("Expected CausalLM model with `.model.layers` list")

    trainable: List[nn.Parameter] = []
    for idx in range(max(0, layer_start), len(layers)):
        attn = getattr(layers[idx], "self_attn", None)
        if attn is None:
            continue
        for tname in target_names:
            proj = getattr(attn, tname, None)
            if isinstance(proj, nn.Linear):
                wrapped = LoRALinear(proj, r=r, lora_alpha=lora_alpha)
                setattr(attn, tname, wrapped)
                trainable.extend(wrapped.lora_a.parameters())
                trainable.extend(wrapped.lora_b.parameters())
            elif isinstance(proj, LoRALinear):
                for p in (*proj.lora_a.parameters(), *proj.lora_b.parameters()):
                    p.requires_grad_(True)
                    trainable.append(p)
    return trainable


def extract_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Exports only lightweight LoRA tensors for compact checkpoint persistence."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ".lora_a." in k or ".lora_b." in k
    }


def load_lora_state_dict(model: nn.Module, state: Dict[str, torch.Tensor]) -> int:
    """Loads exported LoRA tensors back into a LoRA-injected model."""
    cur = model.state_dict()
    loaded = 0
    for k, v in state.items():
        if k in cur and cur[k].shape == v.shape:
            cur[k].copy_(v.to(cur[k].device, dtype=cur[k].dtype))
            loaded += 1
    return loaded


def compute_chrf(predictions: Sequence[str], references: Sequence[str], char_order: int = 6, beta: float = 2.0) -> float:
    """Computes corpus character n-gram F-score (`chrF`, 0..100 scale, standard for multilingual/Indic MT)."""
    if not predictions or not references:
        return 0.0
    total_f = 0.0
    for pred, ref in zip(predictions, references):
        p_s = pred.strip()
        r_s = ref.strip()
        if not r_s:
            continue
        order_scores: List[float] = []
        for n in range(1, char_order + 1):
            p_ng = Counter(p_s[i : i + n] for i in range(max(0, len(p_s) - n + 1)))
            r_ng = Counter(r_s[i : i + n] for i in range(max(0, len(r_s) - n + 1)))
            if not p_ng or not r_ng:
                order_scores.append(0.0)
                continue
            overlap = sum(min(cnt, r_ng[k]) for k, cnt in p_ng.items())
            prec = overlap / max(1, sum(p_ng.values()))
            rec = overlap / max(1, sum(r_ng.values()))
            if prec + rec == 0.0:
                order_scores.append(0.0)
            else:
                b2 = beta * beta
                order_scores.append((1.0 + b2) * prec * rec / (b2 * prec + rec))
        total_f += sum(order_scores) / max(1, len(order_scores))
    return round(100.0 * total_f / max(1, len(references)), 2)


def compute_bleu4(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Computes smoothed corpus BLEU-4 (0..100 scale) in pure Python."""
    if not predictions or not references:
        return 0.0
    clipped_hits = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    pred_len = 0
    ref_len = 0
    for pred, ref in zip(predictions, references):
        p_toks = pred.lower().split()
        r_toks = ref.lower().split()
        pred_len += len(p_toks)
        ref_len += len(r_toks)
        for n in range(1, 5):
            p_ng = Counter(tuple(p_toks[i : i + n]) for i in range(max(0, len(p_toks) - n + 1)))
            r_ng = Counter(tuple(r_toks[i : i + n]) for i in range(max(0, len(r_toks) - n + 1)))
            clipped_hits[n - 1] += sum(min(cnt, r_ng[k]) for k, cnt in p_ng.items())
            totals[n - 1] += sum(p_ng.values())

    if pred_len == 0 or ref_len == 0:
        return 0.0
    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - float(ref_len) / float(pred_len))
    log_prec = 0.0
    for n in range(4):
        # Add-1 smoothing on higher-order n-grams so short phrases stay defined
        hit = clipped_hits[n] + (0.0 if n == 0 else 1.0)
        tot = totals[n] + (0.0 if n == 0 else 1.0)
        if hit <= 0 or tot <= 0:
            return 0.0
        log_prec += 0.25 * math.log(float(hit) / float(tot))
    return round(100.0 * bp * math.exp(log_prec), 2)
