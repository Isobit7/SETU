"""Unit tests for Phase 4 Pose-to-LLM TemporalPoseResampler, pure-PyTorch LoRA, and NLG metrics."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.pose_to_llm import (
    LoRALinear,
    TemporalPoseResampler,
    compute_bleu4,
    compute_chrf,
    extract_lora_state_dict,
    inject_qwen_lora,
    load_lora_state_dict,
)


class _DummyAttn(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.self_attn = _DummyAttn(hidden)


class _DummyCausalLM(nn.Module):
    def __init__(self, n_layers: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyLayer(hidden) for _ in range(n_layers)])


def test_temporal_pose_resampler_shape_padding_and_nmm_sensitivity() -> None:
    torch.manual_seed(0)
    resampler = TemporalPoseResampler(d_enc=224, d_qformer=128, d_llm=896, num_queries=8)
    resampler.eval()
    enc = torch.randn(2, 24, 224)
    # Padded tail frames must not corrupt sequence shorter than T
    enc[0, 12:, :] = 50.0
    lengths = torch.tensor([12, 24], dtype=torch.long)
    nmm_neutral = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.2]])
    out = resampler(enc, lengths=lengths, nmm_flags=nmm_neutral)
    assert out.shape == (2, 8, 896)
    assert torch.isfinite(out).all()

    enc_alt = enc.clone()
    enc_alt[0, 12:, :] = -99.0
    out_alt = resampler(enc_alt, lengths=lengths, nmm_flags=nmm_neutral)
    assert torch.allclose(out[0], out_alt[0], atol=1e-5)

    nmm_q = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.2]])
    out_q = resampler(enc, lengths=lengths, nmm_flags=nmm_q)
    assert not torch.allclose(out[0], out_q[0])


def test_lora_zero_init_gradient_flow_and_roundtrip() -> None:
    model = _DummyCausalLM(n_layers=16, hidden=32)
    x = torch.randn(2, 5, 32)
    before = model.model.layers[14].self_attn.q_proj(x).detach()

    trainable = inject_qwen_lora(model, layer_start=12, r=8, lora_alpha=8.0)
    # 4 layers (12..15) * 2 target projs (q_proj, v_proj) * 2 mats (A, B) = 16 params
    assert len(trainable) == 16
    assert isinstance(model.model.layers[14].self_attn.q_proj, LoRALinear)
    assert not isinstance(model.model.layers[8].self_attn.q_proj, LoRALinear)
    assert model.model.layers[14].self_attn.q_proj.base.weight.requires_grad is False

    # Zero-initialized lora_b means initial output matches frozen base projection identically
    after_init = model.model.layers[14].self_attn.q_proj(x).detach()
    assert torch.allclose(before, after_init, atol=1e-6)

    # One gradient step modifies LoRA weights cleanly while leaving base untouched
    out = model.model.layers[14].self_attn.v_proj(
        model.model.layers[14].self_attn.q_proj(x)
    )
    loss = (out ** 2).mean()
    loss.backward()
    assert model.model.layers[14].self_attn.q_proj.lora_b.weight.grad is not None

    state = extract_lora_state_dict(model)
    assert len(state) == 16

    model2 = _DummyCausalLM(n_layers=16, hidden=32)
    inject_qwen_lora(model2, layer_start=12, r=8, lora_alpha=8.0)
    loaded = load_lora_state_dict(model2, state)
    assert loaded == 16


def test_chrf_and_bleu4_metrics() -> None:
    refs = ["What is your name?", "Where is the hospital?"]
    exact = ["What is your name?", "Where is the hospital?"]
    poor = ["hello world", "good morning"]
    assert compute_chrf(exact, refs) == 100.0
    assert compute_bleu4(exact, refs) == 100.0
    assert compute_chrf(poor, refs) < 35.0
    assert compute_bleu4(poor, refs) < 15.0


def test_pose_to_llm_checkpoint_and_neural_translator_load() -> None:
    from pathlib import Path
    import numpy as np
    from backend.app.services.nlp.neural_translator import NeuralGlossTranslator

    ckpt_p = Path("models/weights/setu_pose_qwen_lora.pth")
    assert ckpt_p.exists()
    tr = NeuralGlossTranslator()
    tr.load(async_load=False)
    assert tr.is_loaded is True
    assert tr.has_pose_lora is True
    assert tr.pose_resampler is not None

    traj = np.zeros((16, 224), dtype=np.float32)
    out = tr.translate(["YOU", "LIVE", "WHERE"], facial_intent="question_surprise", pose_traj=traj, nmm_flags=(1.0, 0.0, 0.0))
    assert "?" in out and len(out) >= 5
