"""
Phase 3 Trainer & Evaluator: UnifiedSlowFastConformerCTC.

Trains on RTX 3050 (6 GB VRAM, PyTorch fp16 AMP) across real Amrita variable-length
videos (all 49 classes, zero exclusions), real ISL-Fingerspelling videos, real
unrotated static A-Z/0-9 holds, no-sign resting clips, and Minimum-Jerk continuous streams.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.ctc_beam_decoder import (
    ctc_prefix_beam_search,
    greedy_ctc_decode,
    sequence_error_rate,
)
from models.unified_conformer_ctc import UnifiedSlowFastConformerCTC
from models.adapters.dynamic_unified import STATIC_COLLIDING_DYNAMIC_EXCLUSIONS
from training.compose_continuous_streams import (
    ContinuousStreamDataset,
    SignClipPool,
    STATE_REST_TRANSITION,
    compose_mixed_stream,
    load_unified_clip_pool,
)
from training.features.graph_v3 import (
    GRAPH_V3_FLAT_DIM,
    fill_sequence_velocities,
    pack_graph_v3_flat,
    unpack_graph_v3_flat,
)

CKPT_OUT = Path("models/weights/setu_unified_conformer_ctc.pth")
REPORT_OUT = Path("reports/unified_conformer_ctc_evaluation.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collate_ctc_batch(
    batch: Sequence[Tuple[torch.Tensor, ...]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(batch)
    max_t = max(int(item[0].shape[0]) for item in batch)
    x_pad = torch.zeros((B, max_t, GRAPH_V3_FLAT_DIM), dtype=torch.float32)
    s_pad = torch.full((B, max_t), -100, dtype=torch.long)
    f_pad = torch.full((B, max_t), -100, dtype=torch.long)
    lengths = torch.zeros((B,), dtype=torch.long)
    tgt_list: List[torch.Tensor] = []
    tgt_lengths = torch.zeros((B,), dtype=torch.long)

    for i, item in enumerate(batch):
        seq, st, tgt = item[0], item[1], item[2]
        t_len = int(seq.shape[0])
        x_pad[i, :t_len] = seq
        s_pad[i, :t_len] = st
        if len(item) >= 4:
            f_pad[i, :t_len] = item[3]
        lengths[i] = t_len
        if int(tgt.shape[0]) > 0:
            tgt_list.append(tgt)
        tgt_lengths[i] = int(tgt.shape[0])

    targets_cat = torch.cat(tgt_list, dim=0) if tgt_list else torch.zeros((0,), dtype=torch.long)
    return x_pad, lengths, s_pad, targets_cat, tgt_lengths, f_pad


def _augment_seq_batch(x_pad: torch.Tensor) -> torch.Tensor:
    nodes, g = unpack_graph_v3_flat(x_pad)
    B = x_pad.shape[0]
    dev = x_pad.device
    rh_m = (g[..., 68:69] > 0.5).float()
    lh_m = (g[..., 69:70] > 0.5).float()
    po_m = (g[..., 70:71] > 0.5).float()

    # Random pose/secondary-hand dropout at clip level to prevent body/hand presence shortcuts
    drop_pose = (torch.rand((B,), device=dev) < 0.20) & (po_m[:, 0, 0] > 0.5)
    if torch.any(drop_pose):
        nodes[drop_pose, :, 42:48, :] = 0.0
        g[drop_pose, :, 70] = 0.0
        po_m = (g[..., 70:71] > 0.5).float()

    drop_lh = (torch.rand((B,), device=dev) < 0.02) & (rh_m[:, 0, 0] > 0.5) & (lh_m[:, 0, 0] > 0.5)
    if torch.any(drop_lh):
        nodes[drop_lh, :, 21:42, :] = 0.0
        g[drop_lh, :, 9:18] = 0.0
        g[drop_lh, :, 33:48] = 0.0
        g[drop_lh, :, 56:68] = 0.0
        g[drop_lh, :, 69] = 0.0
        lh_m = (g[..., 69:70] > 0.5).float()

    om = (g[..., 71:72] > 0.5).float()
    drop_ori = (torch.rand((B,), device=dev) < 0.15) & (om[:, 0, 0] > 0.5)
    if torch.any(drop_ori):
        g[drop_ori, :, 0:18] = 0.0
        g[drop_ori, :, 71] = 0.0

    scale = (0.90 + 0.20 * torch.rand((B, 1, 1, 1), device=dev)).float()
    nodes[..., 0:42, :6] = nodes[..., 0:42, :6] * scale
    nodes[..., 0:42, 9:12] = nodes[..., 0:42, 9:12] * scale

    noise = torch.randn_like(nodes[..., :9]) * 0.012
    nodes[..., 0:21, :9] = (nodes[..., 0:21, :9] + noise[..., 0:21, :9]) * rh_m.unsqueeze(-1)
    nodes[..., 21:42, :9] = (nodes[..., 21:42, :9] + noise[..., 21:42, :9]) * lh_m.unsqueeze(-1)
    return torch.cat([nodes.reshape(*x_pad.shape[:2], -1), g], dim=-1)


@torch.no_grad()
def _decode_one(
    model: UnifiedSlowFastConformerCTC,
    seq_np: np.ndarray,
    vocab: Sequence[str],
    use_beam: bool = True,
    beam_width: int = 8,
) -> List[str]:
    model.eval()
    t_x = torch.from_numpy(seq_np).unsqueeze(0).to(DEVICE)
    lengths = torch.tensor([len(seq_np)], device=DEVICE, dtype=torch.long)
    ctc_logits, _ = model(t_x, lengths=lengths)
    lp = ctc_logits[0].float().log_softmax(dim=-1).cpu().numpy()
    if use_beam:
        toks, _ = ctc_prefix_beam_search(lp, vocab, beam_width=beam_width, blank_id=0)
        return toks
    return greedy_ctc_decode(lp, vocab, blank_id=0)


def evaluate_phase3_benchmark(
    model: UnifiedSlowFastConformerCTC,
    pool: SignClipPool,
    split: str = "test",
    num_mixed_streams: int = 80,
) -> Dict[str, object]:
    vocab = pool.vocab

    # 1. Mixed Co-Articulation Streams (A-Z + 0-9 + Dynamic Words)
    rng = np.random.default_rng(777)
    preds_greedy, preds_beam, refs = [], [], []
    for _ in range(num_mixed_streams):
        seq, _, tgt_ids, _ = compose_mixed_stream(pool, split, rng, min_signs=2, max_signs=4)
        ref_toks = [vocab[i] for i in tgt_ids]
        refs.append(ref_toks)
        preds_greedy.append(_decode_one(model, seq, vocab, use_beam=False))
        preds_beam.append(_decode_one(model, seq, vocab, use_beam=True, beam_width=8))

    mixed_ser_greedy = sequence_error_rate(preds_greedy, refs)
    mixed_ser_beam = sequence_error_rate(preds_beam, refs)

    # 2. Isolated Dynamic Accuracy (ALL words + Restored Colliding Subset)
    dyn_total, dyn_hit, col_total, col_hit = 0, 0, 0, 0
    for tok, clips in sorted(pool.dynamic_by_split_tok.get(split, {}).items()):
        is_col = tok in STATIC_COLLIDING_DYNAMIC_EXCLUSIONS
        for clip, dt in clips:
            nodes, gvec = unpack_graph_v3_flat(clip)
            nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
            seq = pack_graph_v3_flat(nodes, gvec)
            dec = _decode_one(model, seq, vocab, use_beam=True, beam_width=6)
            hit = int(len(dec) > 0 and tok in dec)
            dyn_total += 1
            dyn_hit += hit
            if is_col:
                col_total += 1
                col_hit += hit

    # 3. Real Continuous ISL-Fingerspelling CER
    fs_items = pool.fs_by_split.get(split, [])
    fs_preds, fs_refs = [], []
    for clip, dt, tx in fs_items:
        ref = [ch for ch in tx if ch in pool.token_to_id]
        if not ref:
            continue
        nodes, gvec = unpack_graph_v3_flat(clip)
        nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
        seq = pack_graph_v3_flat(nodes, gvec)
        fs_preds.append(_decode_one(model, seq, vocab, use_beam=True, beam_width=8))
        fs_refs.append(ref)
    fs_cer = sequence_error_rate(fs_preds, fs_refs) if fs_refs else None

    # 4. No-Sign Rejection (Pure resting/no-sign should emit [])
    ns_items = pool.no_sign_by_split.get(split, [])
    ns_ok = 0
    for clip, dt in ns_items:
        nodes, gvec = unpack_graph_v3_flat(clip)
        nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
        seq = pack_graph_v3_flat(nodes, gvec)
        dec = _decode_one(model, seq, vocab, use_beam=True, beam_width=6)
        if len(dec) == 0:
            ns_ok += 1

    return {
        "split": split,
        "mixed_streams": {
            "count": num_mixed_streams,
            "token_error_rate_greedy": round(mixed_ser_greedy, 4),
            "token_error_rate_beam": round(mixed_ser_beam, 4),
        },
        "isolated_dynamic": {
            "count": dyn_total,
            "accuracy": round(dyn_hit / max(1, dyn_total), 4),
            "restored_colliding_count": col_total,
            "restored_colliding_accuracy": round(col_hit / max(1, col_total), 4),
        },
        "real_fingerspelling": {
            "count": len(fs_refs),
            "cer_beam": round(fs_cer, 4) if fs_cer is not None else None,
        },
        "no_sign_rejection": {
            "count": len(ns_items),
            "clean_silence_rate": round(ns_ok / max(1, len(ns_items)), 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 3 UnifiedSlowFastConformerCTC on RTX 3050")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epoch-streams", type=int, default=2048)
    parser.add_argument("--isolated-prob", type=float, default=0.38)
    parser.add_argument("--real-fs-prob", type=float, default=0.18)
    parser.add_argument("--lr", type=float, default=8.0e-4)
    parser.add_argument("--resume-ckpt", type=str, default="")
    args = parser.parse_args()

    pool = load_unified_clip_pool()
    print(f"Unified Vocabulary size: {len(pool.vocab)} (incl <blank>)")
    print(
        f"Train sources: static_classes={len(pool.static_by_split_tok['train'])}, "
        f"dyn_classes={len(pool.dynamic_by_split_tok['train'])}, "
        f"fs_clips={len(pool.fs_by_split['train'])}, no_sign={len(pool.no_sign_by_split['train'])}"
    )

    train_ds = ContinuousStreamDataset(
        pool,
        split="train",
        epoch_size=args.epoch_streams,
        seed=42,
        real_fs_prob=args.real_fs_prob,
        isolated_prob=args.isolated_prob,
        include_frame_tokens=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_ctc_batch, num_workers=0)

    model = UnifiedSlowFastConformerCTC(vocab_size=len(pool.vocab)).to(DEVICE)
    best_score = 1e9
    best_state = None
    best_val_rep: Dict[str, object] = {}
    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        ckpt_in = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        if list(ckpt_in.get("vocab", [])) == list(pool.vocab):
            model.load_state_dict(ckpt_in["model_state_dict"], strict=True)
            best_val_rep = evaluate_phase3_benchmark(model, pool, split="val", num_mixed_streams=45)
            mix_e0 = float(best_val_rep["mixed_streams"]["token_error_rate_beam"])
            dyn_a0 = float(best_val_rep["isolated_dynamic"]["accuracy"])
            fs_c0 = best_val_rep["real_fingerspelling"]["cer_beam"]
            best_score = mix_e0 + (1.0 - dyn_a0) + (0.5 * float(fs_c0) if fs_c0 is not None else 0.0)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"[RESUME] Loaded {args.resume_ckpt} (val mixed_SER={mix_e0:.4f}, dyn_acc={dyn_a0:.4f}, fs_CER={fs_c0})")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"UnifiedSlowFastConformerCTC initialized: {n_params:,} params on {DEVICE}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    warmup_epochs = 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: (
            float(ep + 1) / float(warmup_epochs)
            if ep < warmup_epochs
            else 0.03 + 0.97 * 0.5 * (1.0 + np.cos(np.pi * float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))))
        ),
    )
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    frame_weights = torch.ones((len(pool.vocab),), device=DEVICE, dtype=torch.float32)
    frame_weights[0] = 0.35

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_steps = 0.0, 0
        # Decay auxiliary frame supervision smoothly from 1.0 -> 0.45 so early epochs never suffer blank collapse
        aux_frame_w = max(0.45, 1.0 - 0.55 * (float(epoch - 1) / float(max(1, args.epochs // 2))))
        for x_pad, lengths, s_pad, targets_cat, tgt_lengths, f_pad in train_loader:
            x_pad = _augment_seq_batch(x_pad.to(DEVICE))
            lengths = lengths.to(DEVICE)
            s_pad = s_pad.to(DEVICE)
            targets_cat = targets_cat.to(DEVICE)
            tgt_lengths = tgt_lengths.to(DEVICE)
            f_pad = f_pad.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with ctx:
                ctc_logits, state_logits = model(x_pad, lengths=lengths)

            keep_ctc = tgt_lengths > 0
            loss_ctc = ctc_logits.new_zeros((), dtype=torch.float32)
            if torch.any(keep_ctc):
                log_probs = ctc_logits[keep_ctc].float().log_softmax(dim=-1).transpose(0, 1)
                loss_ctc = F.ctc_loss(
                    log_probs,
                    targets_cat,
                    lengths[keep_ctc],
                    tgt_lengths[keep_ctc],
                    blank=0,
                    zero_infinity=True,
                )
            loss_st = F.cross_entropy(state_logits.float().reshape(-1, 3), s_pad.reshape(-1), ignore_index=-100)
            valid_f = f_pad.reshape(-1) >= 0
            loss_frame = (
                F.cross_entropy(
                    ctc_logits.float().reshape(-1, ctc_logits.shape[-1]),
                    f_pad.reshape(-1),
                    weight=frame_weights,
                    ignore_index=-100,
                    label_smoothing=0.02,
                )
                if torch.any(valid_f)
                else ctc_logits.new_zeros((), dtype=torch.float32)
            )
            # Peak top-k emission supervision on isolated dynamic strokes prevents <blank> dominance on long words
            iso_losses: List[torch.Tensor] = []
            tgt_offset = 0
            for b_idx in range(x_pad.shape[0]):
                tl = int(tgt_lengths[b_idx].item())
                if tl == 1 and int(s_pad[b_idx, 0].item()) == 2:
                    t_b = int(lengths[b_idx].item())
                    k_top = max(2, t_b // 8)
                    topk_logits = ctc_logits[b_idx, :t_b, :].float().topk(k_top, dim=0).values.mean(dim=0)
                    iso_losses.append(F.cross_entropy(topk_logits.unsqueeze(0), targets_cat[tgt_offset : tgt_offset + 1]))
                tgt_offset += tl
            loss_iso = torch.stack(iso_losses).mean() if iso_losses else ctc_logits.new_zeros((), dtype=torch.float32)
            loss = loss_ctc + aux_frame_w * loss_frame + 0.35 * loss_st + 0.35 * loss_iso

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            tot_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        avg_loss = tot_loss / max(1, n_steps)

        if epoch % 3 == 0 or epoch == args.epochs:
            val_rep = evaluate_phase3_benchmark(model, pool, split="val", num_mixed_streams=45)
            mix_err = float(val_rep["mixed_streams"]["token_error_rate_beam"])
            dyn_acc = float(val_rep["isolated_dynamic"]["accuracy"])
            fs_c = val_rep["real_fingerspelling"]["cer_beam"]
            score = mix_err + (1.0 - dyn_acc) + (0.5 * float(fs_c) if fs_c is not None else 0.0)
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_rep = val_rep
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
                f"Val mixed_SER={mix_err:.4f} dyn_acc={dyn_acc:.4f} "
                f"(col_acc={val_rep['isolated_dynamic']['restored_colliding_accuracy']:.4f}) "
                f"fs_CER={fs_c}"
            )
        else:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f}")

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "vocab": list(pool.vocab),
            "arch": {"gcn_dim": 80, "d_slow": 160, "d_fast": 96, "d_model": 224, "num_layers": 4, "n_heads": 4},
            "val_report": best_val_rep,
        },
        CKPT_OUT,
    )

    test_rep = evaluate_phase3_benchmark(model, pool, split="test", num_mixed_streams=80)
    full_rep = {"val": best_val_rep, "test": test_rep, "param_count": n_params}
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(full_rep, f, indent=2)
    print(f"[SAVED] Checkpoint: {CKPT_OUT}")
    print(f"[SAVED] Report:     {REPORT_OUT}")
    print(json.dumps(full_rep, indent=2))


if __name__ == "__main__":
    main()
