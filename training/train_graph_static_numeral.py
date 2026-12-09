"""
Phase 2 Trainer & Evaluator: GraphStaticNumeralDiscriminator.

Trains the multi-partition Spatial GCN + camera-space SO(3) orientation network
on unrotated SETU-Graph v3 raw landmark datasets (A-Z + 0-9) alongside legacy
126-D datasets (masked orientation flag = 0.0) and dynamic/rest OOD negatives.
Reports cross-domain `letter_to_digit` and `digit_to_letter` error counts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.graph_static_numeral import (
    CLASSES_36,
    CLASS_TO_IDX_36,
    GraphStaticNumeralDiscriminator,
    build_twin_lookup_tensor,
    twin_hard_negative_margin_loss,
)
from training.features.graph_v3 import (
    GRAPH_V3_FLAT_DIM,
    legacy_126d_to_graph_v3,
    legacy_seq_to_graph_v3,
    pack_graph_v3_flat,
    unpack_graph_v3_flat,
)

GRAPH_V3_DIR = Path("data/processed/archive/graph_v3")
LEGACY_DIR = Path("data/processed")
CKPT_OUT = Path("models/weights/setu_graph_static_36class.pth")
REPORT_OUT = Path("reports/graph_static_numeral_evaluation.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _canon_split(s: str) -> str:
    st = str(s).strip().lower()
    if st.startswith("tr"):
        return "train"
    if st.startswith("va"):
        return "val"
    if st.startswith("te"):
        return "test"
    return "train"


def _load_source_flat(name: str, path: Path, is_legacy: bool = False, max_legacy_cap: int = 8000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.exists():
        return np.zeros((0, GRAPH_V3_FLAT_DIM), np.float32), np.zeros((0,), np.int64), np.zeros((0,), "<U8")
    d = np.load(path, allow_pickle=True)
    classes = [str(c).upper() for c in d["classes"].tolist()]
    y_raw = d["y"].tolist()
    y_mapped = np.asarray([CLASS_TO_IDX_36.get(classes[yi], -1) for yi in y_raw], dtype=np.int64)
    keep = y_mapped >= 0
    splits = np.asarray([_canon_split(s) for s in d["splits"].tolist()], dtype="<U8")[keep]
    y_mapped = y_mapped[keep]

    if is_legacy:
        X_raw = d["X"][keep]
        if len(X_raw) > max_legacy_cap:
            idx = np.linspace(0, len(X_raw) - 1, max_legacy_cap, dtype=np.int64)
            X_raw, y_mapped, splits = X_raw[idx], y_mapped[idx], splits[idx]
        n, g = legacy_126d_to_graph_v3(X_raw)
        flat = pack_graph_v3_flat(n, g)
    else:
        flat = pack_graph_v3_flat(d["nodes"][keep], d["gvec"][keep])
    print(f"Loaded {name:24s}: N={len(flat):6d} (train={np.sum(splits=='train'):5d}, val={np.sum(splits=='val'):4d}, test={np.sum(splits=='test'):4d})")
    return flat, y_mapped, splits


def _load_ood_pool(split: str) -> np.ndarray:
    chunks: List[np.ndarray] = []
    # 1. Dynamic sequences from amrita_raw or processed
    amr_raw = GRAPH_V3_DIR / "amrita_raw_49class_graph_v3.npz"
    if amr_raw.exists():
        d = np.load(amr_raw, allow_pickle=True)
        flats, offs, sps = d["flat"], d["offsets"], d["splits"]
        for i, sp in enumerate(sps):
            if _canon_split(sp) == split:
                seg = flats[offs[i] : offs[i + 1]]
                if len(seg) >= 3:
                    chunks.append(seg[len(seg) // 2 : len(seg) // 2 + 1])
    elif (LEGACY_DIR / "dynamic" / "amrita_50word_sequences.npz").exists():
        d = np.load(LEGACY_DIR / "dynamic" / "amrita_50word_sequences.npz", allow_pickle=True)
        for i, sp in enumerate(d["splits"]):
            if _canon_split(sp) == split:
                ns, gs = legacy_seq_to_graph_v3(d["X"][i])
                chunks.append(pack_graph_v3_flat(ns[10:11], gs[10:11]))

    # 2. No-sign resting / face-touch clips
    for p in sorted(LEGACY_DIR.glob("*no_sign*.npz")):
        d = np.load(p, allow_pickle=True)
        feat = d["features"] if "features" in d.files else d["X"]
        ns, gs = legacy_seq_to_graph_v3(feat)
        chunks.append(pack_graph_v3_flat(ns[::5], gs[::5]))

    return np.concatenate(chunks, axis=0).astype(np.float32) if chunks else np.zeros((0, GRAPH_V3_FLAT_DIM), np.float32)


def _augment_batch(batch_flat: torch.Tensor) -> torch.Tensor:
    """Anatomical coordinate jitter, small SO(3) camera perturbation, hand/pose dropout."""
    nodes, g = unpack_graph_v3_flat(batch_flat)
    B = batch_flat.shape[0]
    dev = batch_flat.device
    rh_m = (g[:, 68] > 0.5).float()
    lh_m = (g[:, 69] > 0.5).float()
    po_m = (g[:, 70] > 0.5).float()
    om = (g[:, 71:72] > 0.5).float()

    # 1. Random pose dropout (p=0.22) + orientation fallback dropout (p=0.15) so legacy 126-D (orient=0) works for A-Z and 0-9
    drop_pose = (torch.rand((B,), device=dev) < 0.22) & (po_m > 0.5)
    if torch.any(drop_pose):
        nodes[drop_pose, 42:48, :] = 0.0
        g[drop_pose, 70] = 0.0
        po_m = (g[:, 70] > 0.5).float()
        dual_d = drop_pose & (rh_m > 0.5) & (lh_m > 0.5)
        rh_only_d = drop_pose & (rh_m > 0.5) & (lh_m <= 0.5)
        if torch.any(dual_d):
            mid = 0.5 * (nodes[dual_d, 0:1, 0:3] + nodes[dual_d, 21:22, 0:3])
            nodes[dual_d, 0:42, 0:3] = nodes[dual_d, 0:42, 0:3] - mid
        if torch.any(rh_only_d):
            nodes[rh_only_d, 0:21, 0:3] = nodes[rh_only_d, 0:21, 0:3] - nodes[rh_only_d, 0:1, 0:3]
    drop_ori = (torch.rand((B,), device=dev) < 0.15) & (om.squeeze(-1) > 0.5)
    if torch.any(drop_ori):
        g[drop_ori, 0:18] = 0.0
        g[drop_ori, 71] = 0.0
        om = (g[:, 71:72] > 0.5).float()
    torso_shift = (torch.randn((B, 1, 3), device=dev) * 0.05) * po_m[:, None, None]
    nodes[:, 0:21, 0:3] = (nodes[:, 0:21, 0:3] + torso_shift) * rh_m[:, None, None]
    nodes[:, 21:42, 0:3] = (nodes[:, 21:42, 0:3] + torso_shift) * lh_m[:, None, None]

    # 2. Coherent 3D camera jitter (+-11 deg around XYZ) for real webcam tilt invariance
    ang = (torch.rand((B, 3), device=dev) * 2.0 - 1.0) * (14.0 * np.pi / 180.0)
    cx, sx = torch.cos(ang[:, 0]), torch.sin(ang[:, 0])
    cy, sy = torch.cos(ang[:, 1]), torch.sin(ang[:, 1])
    cz, sz = torch.cos(ang[:, 2]), torch.sin(ang[:, 2])
    R = torch.zeros((B, 3, 3), device=dev, dtype=batch_flat.dtype)
    R[:, 0, 0] = cy * cz
    R[:, 0, 1] = sx * sy * cz - cx * sz
    R[:, 0, 2] = cx * sy * cz + sx * sz
    R[:, 1, 0] = cy * sz
    R[:, 1, 1] = sx * sy * sz + cx * cz
    R[:, 1, 2] = cx * sy * sz - sx * cz
    R[:, 2, 0] = -sy
    R[:, 2, 1] = sx * cy
    R[:, 2, 2] = cx * cy

    # Rotate camera-space pos_torso(0:3), bone_dir(6:9) + camera SO(3) palm basis(0:18); keep canonical pos_local(3:6) unrotated
    nodes[:, :, 0:3] = torch.bmm(nodes[:, :, 0:3], R.transpose(1, 2))
    nodes[:, :, 6:9] = torch.bmm(nodes[:, :, 6:9], R.transpose(1, 2))
    so3 = torch.bmm(g[:, 0:18].view(B, 6, 3), R.transpose(1, 2))

    # 3. Mild landmark & scale jitter preserving normalized unit geometry
    scale = torch.empty((B, 1, 1), device=dev).uniform_(0.96, 1.04)
    noise = torch.randn_like(nodes[:, :, :9]) * 0.010
    nodes[:, 0:21, :9] = (nodes[:, 0:21, :9] * scale + noise[:, 0:21, :9]) * rh_m[:, None, None]
    nodes[:, 21:42, :9] = (nodes[:, 21:42, :9] * scale + noise[:, 21:42, :9]) * lh_m[:, None, None]
    nodes[:, 42:48, :9] = (nodes[:, 42:48, :9] * scale) * po_m[:, None, None]

    so3 = so3 + torch.randn_like(so3) * 0.015 * om[:, None, :]
    norms = so3.norm(dim=-1, keepdim=True)
    so3 = torch.where(norms > 1e-2, so3 / norms.clamp_min(1e-6), so3)
    g[:, 0:18] = so3.view(B, 18) * om
    g[:, 18:64] = (g[:, 18:64] + torch.randn_like(g[:, 18:64]) * 0.008).clamp_min(0.0)
    return torch.cat([nodes.reshape(B, -1), g], dim=-1)


@torch.no_grad()
def evaluate_split(model: GraphStaticNumeralDiscriminator, X_flat: np.ndarray, y: np.ndarray, batch_size: int = 512) -> Dict[str, object]:
    if len(X_flat) == 0:
        return {"count": 0, "accuracy": 0.0, "letter_acc": 0.0, "digit_acc": 0.0, "letter_to_digit": 0, "digit_to_letter": 0}
    model.eval()
    preds_all: List[np.ndarray] = []
    for i in range(0, len(X_flat), batch_size):
        bx = torch.from_numpy(X_flat[i : i + batch_size]).to(DEVICE)
        preds_all.append(model(bx).argmax(dim=-1).cpu().numpy())
    preds = np.concatenate(preds_all, axis=0)

    acc = float(np.mean(preds == y))
    is_let = y < 26
    is_dig = y >= 26
    let_acc = float(np.mean(preds[is_let] == y[is_let])) if np.any(is_let) else 0.0
    dig_acc = float(np.mean(preds[is_dig] == y[is_dig])) if np.any(is_dig) else 0.0
    l2d = int(np.sum((y < 26) & (preds >= 26)))
    d2l = int(np.sum((y >= 26) & (preds < 26)))
    return {
        "count": int(len(y)),
        "accuracy": round(acc, 4),
        "letter_acc": round(let_acc, 4),
        "digit_acc": round(dig_acc, 4),
        "letter_to_digit": l2d,
        "digit_to_letter": d2l,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase 2 GraphStaticNumeralDiscriminator")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--include-legacy", action="store_true", default=True)
    args = parser.parse_args()

    sources: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "static_unrotated": _load_source_flat("static_unrotated", GRAPH_V3_DIR / "static_unrotated_36class.npz"),
        "realsign_unrotated": _load_source_flat("realsign_unrotated", GRAPH_V3_DIR / "realsign_unrotated_26class.npz"),
        "setu_custom_v3": _load_source_flat("setu_custom_v3", GRAPH_V3_DIR / "setu_custom_graph_v3.npz"),
    }
    if args.include_legacy:
        sources["legacy_numerals"] = _load_source_flat("legacy_numerals", LEGACY_DIR / "static" / "isl_numerals_0_9_126d.npz", is_legacy=True, max_legacy_cap=3000)
        sources["legacy_hf_isl"] = _load_source_flat("legacy_hf_isl", LEGACY_DIR / "static" / "hf_isl_alphabet_126d.npz", is_legacy=True, max_legacy_cap=5000)

    X_tr_l, y_tr_l, X_va_l, y_va_l, unrot_mask_tr, custom_mask_tr = [], [], [], [], [], []
    X_va_cust_l, y_va_cust_l = [], []
    for name, (X, y, sp) in sources.items():
        if len(X) == 0:
            continue
        is_unrot = not name.startswith("legacy_")
        is_custom = name == "setu_custom_v3"
        tr = sp == "train"
        va = sp == "val"
        if name == "legacy_numerals":
            # Keep only clean 1-hand numerals from legacy_numerals (exclude the 10.4% noisy 2-hand frames)
            tr = tr & (X[:, GRAPH_V3_FLAT_DIM - 3] < 0.5)  # g[:, 69] == has_lh
        if np.any(tr):
            rep = 3 if is_custom else (2 if is_unrot else 1)
            for _ in range(rep):
                X_tr_l.append(X[tr]); y_tr_l.append(y[tr])
                unrot_mask_tr.append(np.full(int(np.sum(tr)), is_unrot, dtype=bool))
                custom_mask_tr.append(np.full(int(np.sum(tr)), is_custom, dtype=bool))
        if np.any(va) and is_unrot:
            X_va_l.append(X[va]); y_va_l.append(y[va])
            if is_custom:
                X_va_cust_l.append(X[va]); y_va_cust_l.append(y[va])

    X_tr = np.concatenate(X_tr_l, axis=0)
    y_tr = np.concatenate(y_tr_l, axis=0)
    X_va = np.concatenate(X_va_l, axis=0)
    y_va = np.concatenate(y_va_l, axis=0)
    X_va_cust = np.concatenate(X_va_cust_l, axis=0) if X_va_cust_l else np.zeros((0, GRAPH_V3_FLAT_DIM), np.float32)
    y_va_cust = np.concatenate(y_va_cust_l, axis=0) if y_va_cust_l else np.zeros((0,), np.int64)
    X_ood_tr = _load_ood_pool("train")

    # Class-balanced sampling weights so letters, numerals, and real webcam signers are well represented
    cnt = Counter(y_tr.tolist())
    w_np = np.asarray([1.0 / max(1, cnt[int(c)]) for c in y_tr], dtype=np.float32)
    unrot_arr = np.concatenate(unrot_mask_tr, axis=0)
    custom_arr = np.concatenate(custom_mask_tr, axis=0)
    w_np = np.where(unrot_arr, w_np * 1.35, w_np * 0.70)
    w_np = np.where(unrot_arr & (y_tr >= 26), w_np * 1.55, w_np)
    w_np = np.where(custom_arr, w_np * 3.5, w_np)
    p_sample = torch.from_numpy(w_np / w_np.sum()).to(DEVICE)

    X_tr_gpu = torch.from_numpy(X_tr).to(DEVICE)
    y_tr_gpu = torch.from_numpy(y_tr).to(DEVICE)
    X_ood_gpu = torch.from_numpy(X_ood_tr).to(DEVICE) if len(X_ood_tr) > 0 else None

    arch_cfg = {"gcn_dim": 112, "trunk_dim": 320, "dropout": 0.20}
    model = GraphStaticNumeralDiscriminator(**arch_cfg).to(DEVICE)
    twin_mask = build_twin_lookup_tensor(device=DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=2e-5)

    steps_per_epoch = max(60, len(X_tr) // args.batch_size)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    best_score = -1.0
    best_state = None
    best_va_metrics: Dict[str, object] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        for _ in range(steps_per_epoch):
            idx = torch.multinomial(p_sample, args.batch_size, replacement=True)
            bx = _augment_batch(X_tr_gpu[idx])
            by = y_tr_gpu[idx]
            dom_y = (by >= 26).long()

            optimizer.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with ctx:
                if X_ood_gpu is not None and len(X_ood_gpu) > 0:
                    io = torch.randint(0, len(X_ood_gpu), (max(32, args.batch_size // 4),), device=DEVICE)
                    bx_ood = _augment_batch(X_ood_gpu[io])
                    bx_all = torch.cat([bx, bx_ood], dim=0)
                    z36_all, dom_all, val_all, _ = model.forward_all(bx_all)
                    n_pos = len(bx)
                    z36, dom_z, val_pos = z36_all[:n_pos], dom_all[:n_pos], val_all[:n_pos]
                    val_neg = val_all[n_pos:]
                    z36_ood = z36_all[n_pos:]
                else:
                    z36, dom_z, val_pos, _ = model.forward_all(bx)
                    val_neg = None
                    z36_ood = None

                loss_cls = F.cross_entropy(z36.float(), by, label_smoothing=0.02)
                loss_dom = F.cross_entropy(dom_z.float(), dom_y, label_smoothing=0.01)
                loss_twin = twin_hard_negative_margin_loss(z36.float(), by, twin_mask, margin=2.3)
                loss_val = F.binary_cross_entropy_with_logits(val_pos.float(), torch.ones_like(val_pos, dtype=torch.float32))
                loss = loss_cls + 0.70 * loss_dom + 0.60 * loss_twin + 0.35 * loss_val

                if val_neg is not None and z36_ood is not None:
                    loss = loss + 0.40 * F.binary_cross_entropy_with_logits(val_neg.float(), torch.zeros_like(val_neg, dtype=torch.float32))
                    loss = loss - 0.15 * F.log_softmax(z36_ood.float(), dim=-1).mean()

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                optimizer.step()

        scheduler.step()
        va_m = evaluate_split(model, X_va, y_va)
        cust_acc = float(evaluate_split(model, X_va_cust, y_va_cust)["accuracy"]) if len(X_va_cust) > 0 else float(va_m["accuracy"])
        score = 0.75 * float(va_m["accuracy"]) + 0.25 * cust_acc - 0.002 * (int(va_m["letter_to_digit"]) + int(va_m["digit_to_letter"]))
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_va_metrics = va_m
        if epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | Val acc={va_m['accuracy']:.4f} "
                f"(L={va_m['letter_acc']:.4f}, D={va_m['digit_acc']:.4f}, cust={cust_acc:.4f}) | "
                f"L->D={va_m['letter_to_digit']}, D->L={va_m['digit_to_letter']}"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    CKPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "classes": list(CLASSES_36),
            "arch": arch_cfg,
            "val_metrics": best_va_metrics,
        },
        CKPT_OUT,
    )

    test_report: Dict[str, object] = {"val_unrotated": best_va_metrics, "test_splits": {}}
    all_unrot_X, all_unrot_y = [], []
    for name, (X, y, sp) in sources.items():
        te = sp == "test"
        if np.any(te):
            m = evaluate_split(model, X[te], y[te])
            test_report["test_splits"][name] = m
            if not name.startswith("legacy_"):
                all_unrot_X.append(X[te]); all_unrot_y.append(y[te])
    if all_unrot_X:
        test_report["combined_unrotated_test"] = evaluate_split(
            model, np.concatenate(all_unrot_X, axis=0), np.concatenate(all_unrot_y, axis=0)
        )

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(test_report, f, indent=2)
    from models.adapters.graph_v3_runtime import export_graph_v3_onnx
    onnx_out = export_graph_v3_onnx(weights_path=CKPT_OUT)
    print(f"[SAVED] Checkpoint: {CKPT_OUT}")
    print(f"[SAVED] ONNX:       {onnx_out}")
    print(f"[SAVED] Report:     {REPORT_OUT}")
    print(json.dumps(test_report, indent=2))


if __name__ == "__main__":
    main()
