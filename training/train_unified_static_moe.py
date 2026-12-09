"""
SETU — Train & Export Merged 36-Class Static Mixture-of-Experts (UnifiedStaticMoE).

Merges the standalone 26-class Alphabet expert (realsign_multisigner_mlp.pth) and
10-class Numeral expert (isl_numerals_mlp.pth) with a learned Domain Router so
continuous static recognition keeps standalone A-Z / webcam precision intact
while supporting seamless 0-9 numeral recognition.
"""

from __future__ import annotations

import datetime
import json
import logging
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.adapters.unified_static_moe import CLASSES_36, UnifiedStaticMoE
from training.train_unified_alphabet_multisigner import canonicalize_126d_batch, load_canonical_source
from training.train_unified_static_36 import CLASS_TO_IDX, _batch_aug

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.TrainStaticMoE")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_sources() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    setu_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "setu_webcam_custom_126d.npz", allow_pickle=True)
    num_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    Xn_can = canonicalize_126d_batch(num_d["X"])
    yn_mapped = np.asarray([CLASS_TO_IDX[str(num_d["classes"][int(yi)])] for yi in num_d["y"]], dtype=np.int64)
    sp_num = np.asarray([str(s) for s in num_d["splits"]])

    return {
        "realsign": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz"),
        "static_isl": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "static_isl_alphabet_126d.npz"),
        "isl_master": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "isl_master_clean_126d.npz"),
        "hf_isl": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "hf_isl_alphabet_126d.npz"),
        "setu_custom": (setu_d["X"], setu_d["y"].astype(np.int64), np.asarray([str(s) for s in setu_d["splits"]])),
        "isl_numerals": (Xn_can, yn_mapped, sp_num),
    }


def _evaluate_splits(
    model: UnifiedStaticMoE,
    sources: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[Dict[str, Dict[str, float]], float, float, float, float, int, int]:
    benchmarks: Dict[str, Dict[str, float]] = {}
    all_p, all_y = [], []
    l2d_errors, d2l_errors = 0, 0
    model_cpu = model.to("cpu").eval()

    for name, (X, y, sp) in sources.items():
        te = sp == "test"
        if not np.any(te):
            continue
        Xt = torch.from_numpy(X[te].astype(np.float32))
        yt = y[te]
        with torch.no_grad():
            yp = model_cpu(Xt).argmax(dim=-1).numpy()
        acc = float(accuracy_score(yt, yp))
        present_labels = sorted(set(int(v) for v in yt.tolist()))
        mf1 = float(f1_score(yt, yp, labels=present_labels, average="macro", zero_division=0))
        benchmarks[name] = {"samples": int(len(yt)), "accuracy": round(acc, 4), "macro_f1": round(mf1, 4)}
        all_p.append(yp)
        all_y.append(yt)
        l2d = int(np.sum((yt < 26) & (yp >= 26)))
        d2l = int(np.sum((yt >= 26) & (yp < 26)))
        l2d_errors += l2d
        d2l_errors += d2l
        logger.info(
            "HELD-OUT %-12s (n=%4d): Acc=%.2f%% | Macro-F1=%.4f | L->D=%d | D->L=%d",
            name,
            len(yt),
            acc * 100,
            mf1,
            l2d,
            d2l,
        )

    y_all_t = np.concatenate(all_y)
    y_all_p = np.concatenate(all_p)
    comb_acc = float(accuracy_score(y_all_t, y_all_p))
    comb_prec = float(precision_score(y_all_t, y_all_p, average="macro", zero_division=0))
    comb_rec = float(recall_score(y_all_t, y_all_p, average="macro", zero_division=0))
    comb_f1 = float(f1_score(y_all_t, y_all_p, average="macro", zero_division=0))
    return benchmarks, comb_acc, comb_prec, comb_rec, comb_f1, l2d_errors, d2l_errors


def _load_non_static_dynamic_ood(split_name: str, static_prototypes: np.ndarray) -> np.ndarray:
    """Extract genuine non-static dynamic & resting 126-D hand poses strictly from train/val splits."""
    from models.adapters.dynamic_unified import STATIC_COLLIDING_DYNAMIC_EXCLUSIONS
    from training.features.schema import LEFT_HAND_COORDS_SLICE, LEFT_PRESENCE_INDEX, RIGHT_HAND_COORDS_SLICE, RIGHT_PRESENCE_INDEX

    dyn_d = np.load(ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz", allow_pickle=True)
    classes = [str(c) for c in dyn_d["classes"]]
    sp = dyn_d["splits"].astype(str)
    mask = sp == split_name
    X_dyn = dyn_d["X"][mask]
    y_dyn = dyn_d["y"][mask]

    vecs: List[np.ndarray] = []
    for seq, yi in zip(X_dyn, y_dyn):
        lbl = classes[int(yi)]
        if lbl == "no_sign" or lbl.lower().strip() in STATIC_COLLIDING_DYNAMIC_EXCLUSIONS:
            continue
        for t in range(3, 18, 2):
            lh = seq[t, LEFT_HAND_COORDS_SLICE].reshape(21, 3).copy()
            rh = seq[t, RIGHT_HAND_COORDS_SLICE].reshape(21, 3).copy()
            lh_ok = float(seq[t, LEFT_PRESENCE_INDEX]) > 0.5 or np.linalg.norm(lh) > 1e-4
            rh_ok = float(seq[t, RIGHT_PRESENCE_INDEX]) > 0.5 or np.linalg.norm(rh) > 1e-4
            if not (lh_ok or rh_ok):
                continue
            lh_m = np.zeros(63, dtype=np.float32)
            if lh_ok:
                lh[:, 0] *= -1.0
                lh_m = lh.ravel().astype(np.float32)
            rh_v = rh.ravel().astype(np.float32) if rh_ok else np.zeros(63, dtype=np.float32)
            vecs.append(np.concatenate([lh_m, rh_v]).astype(np.float32))

    # Add non-empty resting/idle hands when splitting train
    if split_name == "train":
        for npz_p in sorted((ROOT_DIR / "data" / "processed" / "dynamic" / "mvp_clips").glob("webcam_no_sign_*.npz")):
            arr158 = np.load(npz_p)["features"][:, :158]
            for row in arr158[::2]:
                lh = row[LEFT_HAND_COORDS_SLICE].reshape(21, 3).copy()
                rh = row[RIGHT_HAND_COORDS_SLICE].reshape(21, 3).copy()
                lh_ok = float(row[LEFT_PRESENCE_INDEX]) > 0.5 or np.linalg.norm(lh) > 1e-4
                rh_ok = float(row[RIGHT_PRESENCE_INDEX]) > 0.5 or np.linalg.norm(rh) > 1e-4
                if not (lh_ok or rh_ok):
                    continue
                if lh_ok:
                    lh[:, 0] *= -1.0
                vecs.append(
                    np.concatenate([
                        lh.ravel().astype(np.float32) if lh_ok else np.zeros(63, dtype=np.float32),
                        rh.ravel().astype(np.float32) if rh_ok else np.zeros(63, dtype=np.float32),
                    ]).astype(np.float32)
                )

    if not vecs:
        return np.zeros((0, 126), dtype=np.float32)

    X_ood = canonicalize_126d_batch(np.stack(vecs, axis=0))
    # Filter out frames almost identical to any real static class prototype (cos > 0.94) so real static holds stay crisp
    n_ood = X_ood / np.maximum(np.linalg.norm(X_ood, axis=1, keepdims=True), 1e-6)
    n_proto = static_prototypes / np.maximum(np.linalg.norm(static_prototypes, axis=1, keepdims=True), 1e-6)
    max_cos = np.max(n_ood @ n_proto.T, axis=1)
    kept = X_ood[max_cos < 0.94]
    logger.info("Non-static OOD %s pool: %d total -> %d kept (cosine < 0.94 to static prototypes).", split_name, len(X_ood), len(kept))
    return kept.astype(np.float32)


def train_static_moe() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()

    alpha_ckpt = torch.load(ROOT_DIR / "models" / "weights" / "realsign_multisigner_mlp.pth", map_location="cpu", weights_only=False)
    num_ckpt = torch.load(ROOT_DIR / "models" / "weights" / "isl_numerals_mlp.pth", map_location="cpu", weights_only=False)
    alpha_arch = alpha_ckpt["architecture"]
    num_arch = num_ckpt["architecture"]

    sources = _load_sources()

    alpha_tr_X, alpha_tr_y, num_tr_X, num_tr_y = [], [], [], []
    va_alpha_X, va_alpha_y, va_num_X, va_num_y = [], [], [], []
    for name, (X, y, sp) in sources.items():
        tr = sp == "train"
        va = sp == "val"
        if name == "isl_numerals":
            num_tr_X.append(X[tr])
            num_tr_y.append(y[tr])
            if np.any(va):
                va_num_X.append(X[va])
                va_num_y.append(y[va])
        else:
            rep = 14 if name == "setu_custom" else (3 if name == "static_isl" else 1)
            for _ in range(rep):
                alpha_tr_X.append(X[tr])
                alpha_tr_y.append(y[tr])
            if np.any(va):
                va_alpha_X.append(X[va])
                va_alpha_y.append(y[va])

    Xa_all_tr = np.concatenate(alpha_tr_X, axis=0).astype(np.float32)
    ya_all_tr = np.concatenate(alpha_tr_y, axis=0).astype(np.int64)
    Xn_all_tr = np.concatenate(num_tr_X, axis=0).astype(np.float32)
    yn_all_tr = np.concatenate(num_tr_y, axis=0).astype(np.int64)

    # Compute 36 per-class unit prototypes purely from train split for clean non-static OOD filtering
    X_all_static_tr = np.concatenate([Xa_all_tr, Xn_all_tr], axis=0)
    y_all_static_tr = np.concatenate([ya_all_tr, yn_all_tr], axis=0)
    proto_list = []
    for cid in range(36):
        m = y_all_static_tr == cid
        proto_list.append(np.mean(X_all_static_tr[m], axis=0) if np.any(m) else np.zeros(126, dtype=np.float32))
    static_prototypes = np.stack(proto_list, axis=0).astype(np.float32)

    X_ood_tr_np = _load_non_static_dynamic_ood("train", static_prototypes)
    X_ood_va_np = _load_non_static_dynamic_ood("val", static_prototypes)

    Xa_gpu = torch.from_numpy(Xa_all_tr).to(DEVICE)
    ya_gpu = torch.from_numpy(ya_all_tr).to(DEVICE)
    Xn_gpu = torch.from_numpy(Xn_all_tr).to(DEVICE)
    yn_gpu = torch.from_numpy(yn_all_tr).to(DEVICE)
    Xood_gpu = torch.from_numpy(X_ood_tr_np).to(DEVICE) if len(X_ood_tr_np) > 0 else None

    Xva_a = torch.from_numpy(np.concatenate(va_alpha_X, axis=0).astype(np.float32)).to(DEVICE)
    yva_a = torch.from_numpy(np.concatenate(va_alpha_y, axis=0).astype(np.int64)).to(DEVICE)
    Xva_n = torch.from_numpy(np.concatenate(va_num_X, axis=0).astype(np.float32)).to(DEVICE)
    yva_n = torch.from_numpy(np.concatenate(va_num_y, axis=0).astype(np.int64)).to(DEVICE)
    Xva_ood = torch.from_numpy(X_ood_va_np).to(DEVICE) if len(X_ood_va_np) > 0 else None

    router_h1, router_h2, router_drop = 192, 96, 0.18
    joint_h1, joint_h2, joint_drop = 384, 192, 0.18
    model = UnifiedStaticMoE(
        alpha_arch=alpha_arch,
        num_arch=num_arch,
        router_hidden1=router_h1,
        router_hidden2=router_h2,
        dropout=router_drop,
        use_joint_head=True,
        joint_hidden1=joint_h1,
        joint_hidden2=joint_h2,
        joint_dropout=joint_drop,
        use_static_gate=True,
    )
    model.alpha_expert.load_state_dict(alpha_ckpt["model_state_dict"])
    model.num_expert.load_state_dict(num_ckpt["model_state_dict"])
    model = model.to(DEVICE)

    # Filter out OOD poses that strongly match valid static alpha/numeral experts so valid static signs aren't penalized
    if len(X_ood_tr_np) > 0:
        with torch.no_grad():
            model.eval()
            t_ood = torch.from_numpy(X_ood_tr_np).to(DEVICE)
            pa_ood = F.softmax(model.alpha_expert(t_ood), dim=-1).max(dim=-1).values
            pn_ood = F.softmax(model.num_expert(t_ood), dim=-1).max(dim=-1).values
            keep_ood = (torch.maximum(pa_ood, pn_ood) < 0.85).cpu().numpy()
        if np.any(keep_ood):
            X_ood_tr_np = X_ood_tr_np[keep_ood]
            logger.info("Filtered train OOD pool by expert conf < 0.85: %d kept.", len(X_ood_tr_np))

    # Inverse-class-frequency sampling weights so 1-hand homograph letters (e.g. V/O/S/W) match digit priors (2/0/5)
    cnt_a = Counter(ya_all_tr.tolist())
    w_a = torch.tensor([1.0 / max(1, cnt_a[int(c)]) for c in ya_all_tr], dtype=torch.float32, device=DEVICE)
    p_sample_a = w_a / w_a.sum()
    cnt_n = Counter(yn_all_tr.tolist())
    w_n = torch.tensor([1.0 / max(1, cnt_n[int(c)]) for c in yn_all_tr], dtype=torch.float32, device=DEVICE)
    p_sample_n = w_n / w_n.sum()
    homograph_cids = torch.tensor(
        [CLASSES_36.index(c) for c in ("C", "L", "O", "S", "U", "V", "W", "0", "2", "3", "5", "7", "9")],
        dtype=torch.long,
        device=DEVICE,
    )

    # Freeze specialist feature/classification weights so standalone A-Z & 0-9 accuracy never degrades
    for p in model.alpha_expert.parameters():
        p.requires_grad_(False)
    for p in model.num_expert.parameters():
        p.requires_grad_(False)

    trainable_params = [
        *model.joint_head_36.parameters(),
        *model.domain_router.parameters(),
        *(model.static_validity_head.parameters() if model.static_validity_head is not None else []),
        model.log_temp_alpha,
        model.log_temp_num,
        model.log_temp_joint,
        model.mix_logit,
    ]
    optimizer = optim.AdamW(trainable_params, lr=2.6e-3, weight_decay=2.5e-4)
    epochs = 55
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    # Balanced domain weights so neither 1-hand numerals nor A-Z dominate
    gate_weights = torch.tensor([1.05, 1.0], dtype=torch.float32, device=DEVICE)
    steps_per_epoch = 64
    half_bs = 256
    ood_bs = 128

    best_score = 0.0
    best_state = None

    def _aug_cross_domain(bx: torch.Tensor) -> torch.Tensor:
        out = _batch_aug(bx)
        # Sagittal X-flip + camera Z-depth perturbation on 1-hand slots so router relies on true pose geometry over Z offsets
        one_rh = (out[:, :63].abs().sum(dim=1) <= 1e-3) & (out[:, 63:].abs().sum(dim=1) > 1e-3)
        flip_mask = (torch.rand(out.shape[0], device=out.device) < 0.30) & one_rh
        if flip_mask.any():
            pts_r = out[flip_mask, 63:].view(-1, 21, 3)
            pts_r[:, :, 0] *= -1.0
            out[flip_mask, 63:] = pts_r.reshape(-1, 63)
        if one_rh.any():
            pts_z = out[one_rh, 63:].view(-1, 21, 3)
            z_scale = torch.empty((pts_z.shape[0], 1), device=out.device).uniform_(0.78, 1.25)
            pts_z[:, :, 2] *= z_scale
            out[one_rh, 63:] = pts_z.reshape(-1, 63)
        return out

    n_static_bs = 2 * half_bs
    has_ood = Xood_gpu is not None and len(Xood_gpu) > 0
    for epoch in range(1, epochs + 1):
        model.train()
        # Keep frozen BatchNorm layers strictly in eval mode!
        model.alpha_expert.eval()
        model.num_expert.eval()

        for _ in range(steps_per_epoch):
            ia = torch.multinomial(p_sample_a, half_bs, replacement=True)
            inu = torch.multinomial(p_sample_n, half_bs, replacement=True)
            bx = torch.cat([_aug_cross_domain(Xa_gpu[ia]), _aug_cross_domain(Xn_gpu[inu])], dim=0)
            by = torch.cat([ya_gpu[ia], yn_gpu[inu]], dim=0)
            dom_y = torch.cat([
                torch.zeros(half_bs, dtype=torch.long, device=DEVICE),
                torch.ones(half_bs, dtype=torch.long, device=DEVICE),
            ])

            optimizer.zero_grad()
            if has_ood:
                io = torch.randint(0, len(Xood_gpu), (ood_bs,), device=DEVICE)
                bx_all = torch.cat([bx, _batch_aug(Xood_gpu[io])], dim=0)
                logits_all, gate_all, valid_all, z_joint_all = model.forward_with_static_gate(bx_all)
                logits_36 = logits_all[:n_static_bs]
                gate_probs = gate_all[:n_static_bs]
                valid_logit_pos = valid_all[:n_static_bs]
                z_joint = z_joint_all[:n_static_bs]
                logits_ood = logits_all[n_static_bs:]
                valid_logit_ood = valid_all[n_static_bs:]
                z_joint_ood = z_joint_all[n_static_bs:]
            else:
                logits_36, gate_probs, valid_logit_pos, z_joint = model.forward_with_static_gate(bx)

            # Train against the runtime T=1.22 calibration divisor so confidence > 0.42 stays sharp
            loss_cls = F.cross_entropy(logits_36 / 1.22, by, label_smoothing=0.01)
            loss_joint = F.cross_entropy(z_joint, by, label_smoothing=0.03)
            # Crisp 0/1 gate for distinct shapes; mild 0.03 uncertainty prior on 1H homograph twins
            is_homo_mask = (by.unsqueeze(1) == homograph_cids.unsqueeze(0)).any(dim=1)
            smooth_vec = torch.where(is_homo_mask, torch.full_like(by, 0.03, dtype=torch.float32), torch.zeros_like(by, dtype=torch.float32))
            dom_probs_target = torch.zeros((n_static_bs, 2), device=DEVICE)
            dom_probs_target.scatter_(1, dom_y.unsqueeze(1), 1.0 - smooth_vec.unsqueeze(1))
            dom_probs_target.scatter_(1, (1 - dom_y).unsqueeze(1), smooth_vec.unsqueeze(1))
            loss_gate = -(dom_probs_target * torch.log(gate_probs.clamp_min(1e-7)) * gate_weights.unsqueeze(0)).sum(dim=-1).mean()
            loss_valid_pos = F.binary_cross_entropy_with_logits(valid_logit_pos, torch.ones_like(valid_logit_pos))
            loss = loss_cls + 0.55 * loss_joint + 0.85 * loss_gate + 0.90 * loss_valid_pos

            if has_ood:
                loss_valid_neg = F.binary_cross_entropy_with_logits(valid_logit_ood, torch.zeros_like(valid_logit_ood))
                loss_ood_ent = -F.log_softmax(logits_ood, dim=-1).mean()
                loss_joint_ood_ent = -F.log_softmax(z_joint_ood, dim=-1).mean()
                loss = loss + 0.70 * loss_valid_neg + 0.35 * loss_ood_ent + 0.20 * loss_joint_ood_ent

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.5)
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_a_logits = model(Xva_a)
            va_n_logits = model(Xva_n)
            va_a_pred = va_a_logits.argmax(dim=-1)
            va_n_pred = va_n_logits.argmax(dim=-1)
            acc_a = float((va_a_pred == yva_a).float().mean().item())
            acc_n = float((va_n_pred == yva_n).float().mean().item())
            if Xva_ood is not None and len(Xva_ood) > 0:
                ood_probs = F.softmax(model(Xva_ood) / 1.22, dim=-1).max(dim=-1).values
                ood_rej = float((ood_probs < 0.42).float().mean().item())
                sta_a_pass = float((F.softmax(va_a_logits / 1.22, dim=-1).max(dim=-1).values >= 0.42).float().mean().item())
                sta_n_pass = float((F.softmax(va_n_logits / 1.22, dim=-1).max(dim=-1).values >= 0.42).float().mean().item())
                sta_pass = 0.5 * (sta_a_pass + sta_n_pass)
            else:
                ood_rej = 1.0
                sta_pass = 1.0
            bal_score = 0.45 * acc_a + 0.35 * acc_n + 0.08 * min(ood_rej, 0.72) + 0.12 * sta_pass

        if bal_score > best_score:
            best_score = bal_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            logger.info(
                "Epoch %2d/%d | Val Alpha=%.2f%% | Val Num=%.2f%% | OOD Rej=%.2f%% | Static Pass=%.2f%% | Best=%.2f%%",
                epoch,
                epochs,
                acc_a * 100,
                acc_n * 100,
                ood_rej * 100,
                sta_pass * 100,
                best_score * 100,
            )

    model.load_state_dict(best_state)
    benchmarks, comb_acc, comb_prec, comb_rec, comb_f1, l2d_err, d2l_err = _evaluate_splits(model, sources)
    logger.info(
        "COMBINED MERGED StaticMoE (n=7963): Acc=%.2f%% | Macro-F1=%.4f | Total L->D=%d | Total D->L=%d (%.1fs)",
        comb_acc * 100,
        comb_f1,
        l2d_err,
        d2l_err,
        time.perf_counter() - t0,
    )

    arch_meta = {
        "type": "UnifiedStaticMoE",
        "input_dim": 126,
        "num_classes": 36,
        "alpha_arch": alpha_arch,
        "num_arch": num_arch,
        "router_hidden1": router_h1,
        "router_hidden2": router_h2,
        "dropout": router_drop,
        "use_joint_head": True,
        "joint_hidden1": joint_h1,
        "joint_hidden2": joint_h2,
        "joint_dropout": joint_drop,
        "use_static_gate": True,
    }
    ckpt = {
        "model_state_dict": best_state,
        "input_dim": 126,
        "num_classes": 36,
        "classes": CLASSES_36,
        "test_accuracy": round(comb_acc, 4),
        "macro_precision": round(comb_prec, 4),
        "macro_recall": round(comb_rec, 4),
        "macro_f1": round(comb_f1, 4),
        "benchmarks": benchmarks,
        "cross_domain_errors": {"letter_to_digit": l2d_err, "digit_to_letter": d2l_err},
        "architecture": arch_meta,
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(DEVICE),
    }

    ckpt_path = ROOT_DIR / "models" / "weights" / "setu_unified_static_moe_mlp.pth"
    torch.save(ckpt, str(ckpt_path))
    logger.info("Saved checkpoint: %s", ckpt_path)

    model = model.to("cpu").eval()
    onnx_out = ROOT_DIR / "models" / "weights" / "setu_unified_static_moe.onnx"
    fe_onnx = ROOT_DIR / "frontend" / "public" / "models" / "setu_unified_static_moe.onnx"
    dummy = torch.randn(1, 126, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_out),
        input_names=["features_126d"],
        output_names=["logits"],
        dynamic_axes={"features_126d": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=14,
    )
    onnx.checker.check_model(onnx.load(str(onnx_out)))
    fe_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_out, fe_onnx)

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    probe = Xva_a[:200].cpu().numpy()
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(probe)).numpy()
    ort_logits = sess.run(None, {"features_126d": probe})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    sz_kb = onnx_out.stat().st_size / 1024.0
    logger.info(
        "Exported ONNX %.1f KB | max_diff=%.2e | parity=%.4f",
        sz_kb,
        max_diff,
        float(np.mean(pt_logits.argmax(1) == ort_logits.argmax(1))),
    )

    report = {
        "model_name": "SETU Unified Static Mixture-of-Experts (Letters A–Z + Numerals 0–9)",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "combined_test_accuracy": round(comb_acc, 4),
        "combined_macro_f1": round(comb_f1, 4),
        "cross_domain_errors": {"letter_to_digit": l2d_err, "digit_to_letter": d2l_err},
        "onnx_size_kb": round(sz_kb, 2),
        "onnx_max_logit_diff": max_diff,
        "benchmarks": benchmarks,
        "classes": CLASSES_36,
        "architecture": arch_meta,
    }
    with open(ROOT_DIR / "reports" / "unified_static_moe_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    train_static_moe()
