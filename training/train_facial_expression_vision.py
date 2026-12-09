"""SETU — High-Accuracy Multimodal Joint Fusion Upgrade for 6-Class Facial Meaning-Shift

Trains `FacialJointFusionNet` (HSEmotion VGGFace2+AffectNet-pretrained `enet_b2_8` at
192x192 eye-aligned RGB + 84-D ARKit blendshape/FACS cross-modal gated fusion) on the
paired `elipaluma/RAF-DB_Kaggle` + `Mauregato/affectnet_short` dataset with clean-teacher
distillation (dropping the noisy 49% dima806 teacher) and modality dropout.

Saves:
  - models/weights/facial_expression_vision.pth
  - models/weights/facial_expression_vision.onnx
  - reports/facial_expression_vision_report.json
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import datasets
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.adapters.facial_nmm import FacialJointFusionNet
from training.features.facial_geometry import FACIAL_FEATURE_DIM, FACIAL_INTENT_CLASSES
from training.ingest_facial_datasets import AFFECTNET_NAME_TO_INTENT, INTENT_TO_ID, RAFDB_ID_TO_INTENT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.FacialVision")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 192
PAIRED_META_PATH = ROOT_DIR / "data" / "processed" / "facial" / "facial_paired_meta.npz"
TEACHER_CACHE_PATH = ROOT_DIR / "data" / "processed" / "facial" / "vit_teacher_probs.npy"
HSEMOTION_PT_PATH = Path(os.path.expanduser("~")) / ".emotiefflib" / "enet_b2_8.pt"


def _worker_init(_worker_id: int) -> None:
    try:
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
    except Exception:
        pass


class HFCachedPairedFaceDataset(Dataset):
    def __init__(
        self,
        split_by_src: Dict[int, object],
        records_arr: np.ndarray,  # shape (N, 3): [row_idx, label_id, source_id]
        vecs_84d: np.ndarray,
        rolls_deg: np.ndarray,
        augment: bool = False,
        teacher_probs: Optional[np.ndarray] = None,
        modality_drop_p: float = 0.15,
    ) -> None:
        self.split_by_src = split_by_src
        self.records = np.asarray(records_arr, dtype=np.int64)
        self.vecs_84d = vecs_84d.astype(np.float32)
        self.rolls_deg = rolls_deg.astype(np.float32)
        self.augment = augment
        self.teacher_probs = teacher_probs
        self.modality_drop_p = float(modality_drop_p)
        if augment:
            self.tf = transforms.Compose([
                transforms.Resize((IMG_SIZE + 14, IMG_SIZE + 14)),
                transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.94, 1.06)),
                transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.14),
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
            ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        row_idx, lbl, src_id = int(self.records[idx, 0]), int(self.records[idx, 1]), int(self.records[idx, 2])
        img = self.split_by_src[src_id][row_idx]["image"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        roll = float(self.rolls_deg[idx])
        if 1.5 < abs(roll) < 42.0:
            arr_rgb = np.asarray(img)
            h, w = arr_rgb.shape[:2]
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), roll, 1.0)
            arr_rgb = cv2.warpAffine(arr_rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            img = Image.fromarray(arr_rgb)
        x = self.tf(img)

        vec = self.vecs_84d[idx].copy()
        if self.augment and self.modality_drop_p > 0.0 and np.random.rand() < self.modality_drop_p:
            vec.fill(0.0)
        v_t = torch.from_numpy(vec)
        if self.teacher_probs is not None:
            return x, v_t, lbl, src_id, torch.from_numpy(self.teacher_probs[idx])
        return x, v_t, lbl, src_id


_TEACHER_MAP = {
    "neutral": 0,
    "surprise": 1,
    "happy": 2,
    "anger": 3,
    "angry": 3,
    "disgust": 3,
    "fear": 4,
    "sad": 5,
}


@torch.no_grad()
def extract_vit_teacher_probs(split_by_src: Dict[int, object], records_arr: np.ndarray) -> Optional[np.ndarray]:
    """Pre-computes soft 6-class teacher targets using only the verified 80%-acc ViT FER teacher."""
    if TEACHER_CACHE_PATH.exists():
        cached = np.load(TEACHER_CACHE_PATH)
        if cached.shape == (len(records_arr), 6):
            logger.info("Loaded cached clean ViT teacher probabilities from %s", TEACHER_CACHE_PATH)
            return cached.astype(np.float32)

    teacher_ids = ["mo-thecreator/vit-Facial-Expression-Recognition"]
    loaded = []
    for mid in teacher_ids:
        try:
            proc = AutoImageProcessor.from_pretrained(mid, local_files_only=True)
            mdl = AutoModelForImageClassification.from_pretrained(
                mid, local_files_only=True, torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32
            ).to(DEVICE).eval()
            id2t = {}
            for k, v in (mdl.config.id2label or {}).items():
                mapped = _TEACHER_MAP.get(str(v).strip().lower())
                if mapped is not None:
                    id2t[int(k)] = mapped
            loaded.append((mid, proc, mdl, id2t))
        except Exception as e:
            logger.warning("Skipping teacher %s: %s", mid, e)

    if not loaded:
        return None

    logger.info("Pre-extracting soft distillation logits from %d clean ViT teacher (%d faces)...", len(loaded), len(records_arr))
    probs_acc = np.zeros((len(records_arr), 6), dtype=np.float32)
    bs = 128
    for start in range(0, len(records_arr), bs):
        batch_recs = records_arr[start : start + bs]
        imgs = []
        for row_idx, _, src_id in batch_recs:
            im = split_by_src[int(src_id)][int(row_idx)]["image"]
            if not isinstance(im, Image.Image):
                im = Image.fromarray(np.asarray(im))
            imgs.append(im.convert("RGB"))
        batch_p = np.zeros((len(imgs), 6), dtype=np.float32)
        for _, proc, mdl, id2t in loaded:
            inputs = proc(images=imgs, return_tensors="pt")
            px = inputs["pixel_values"].to(device=DEVICE, dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32)
            p7 = torch.softmax(mdl(pixel_values=px).logits.float(), dim=-1).cpu().numpy()
            for raw_c, tgt_c in id2t.items():
                batch_p[:, tgt_c] += p7[:, raw_c]
        probs_acc[start : start + len(imgs)] = batch_p / float(len(loaded))

    for _, _, mdl, _ in loaded:
        del mdl
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    TEACHER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(TEACHER_CACHE_PATH, probs_acc)
    logger.info("Cached clean ViT teacher probabilities to %s", TEACHER_CACHE_PATH)
    return probs_acc


def build_records() -> Tuple[
    Dict[int, object], Dict[int, object],
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    ds_raf = datasets.load_dataset("elipaluma/RAF-DB_Kaggle")
    ds_aff = datasets.load_dataset("Mauregato/affectnet_short")
    aff_names = ds_aff["train"].features["label"].names

    def extract_raf(split_obj, src_id: int) -> List[Tuple[int, int, int]]:
        out = []
        for idx, y_raw in enumerate(split_obj["label"]):
            intent = RAFDB_ID_TO_INTENT.get(int(y_raw))
            if intent is not None:
                out.append((idx, INTENT_TO_ID[intent], src_id))
        return out

    def extract_aff(split_obj, src_id: int) -> List[Tuple[int, int, int]]:
        out = []
        for idx, y_raw in enumerate(split_obj["label"]):
            name = aff_names[int(y_raw)].lower()
            intent = AFFECTNET_NAME_TO_INTENT.get(name)
            if intent is not None:
                out.append((idx, INTENT_TO_ID[intent], src_id))
        return out

    tr_split_map = {0: ds_raf["train"], 1: ds_aff["train"]}
    te_split_map = {0: ds_raf["test"], 1: ds_aff["val"]}
    tr_pool = np.array(extract_raf(ds_raf["train"], 0) + extract_aff(ds_aff["train"], 1), dtype=np.int64)
    test_records = np.array(extract_raf(ds_raf["test"], 0) + extract_aff(ds_aff["val"], 1), dtype=np.int64)

    if PAIRED_META_PATH.exists():
        meta = np.load(PAIRED_META_PATH)
        tr_pool_vec = meta["tr_pool_vec84"].astype(np.float32)
        tr_pool_roll = meta["tr_pool_roll"].astype(np.float32)
        test_vec = meta["test_vec84"].astype(np.float32)
        test_roll = meta["test_roll"].astype(np.float32)
        assert len(tr_pool_vec) == len(tr_pool) and len(test_vec) == len(test_records)
    else:
        logger.warning("Paired metadata not found at %s; using zero 84-D placeholders.", PAIRED_META_PATH)
        tr_pool_vec = np.zeros((len(tr_pool), FACIAL_FEATURE_DIM), dtype=np.float32)
        tr_pool_roll = np.zeros((len(tr_pool),), dtype=np.float32)
        test_vec = np.zeros((len(test_records), FACIAL_FEATURE_DIM), dtype=np.float32)
        test_roll = np.zeros((len(test_records),), dtype=np.float32)

    strat_keys = [f"{int(r[2])}_{int(r[1])}" for r in tr_pool]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
    tr_idx, va_idx = next(sss.split(np.zeros(len(tr_pool)), strat_keys))
    return (
        tr_split_map, te_split_map,
        tr_pool[tr_idx], tr_pool[va_idx], test_records,
        tr_pool_vec[tr_idx], tr_pool_vec[va_idx], test_vec,
        tr_pool_roll[tr_idx], tr_pool_roll[va_idx], test_roll,
    )


def main() -> None:
    torch.set_num_threads(min(4, max(1, torch.get_num_threads() // 2)))
    torch.manual_seed(42)
    np.random.seed(42)

    (
        tr_split_map, te_split_map,
        train_rec, val_rec, test_rec,
        tr_vec, va_vec, te_vec,
        tr_roll, va_roll, te_roll,
    ) = build_records()
    logger.info("Dataset sizes -> Train=%d | Val=%d | Held-out Test=%d", len(train_rec), len(val_rec), len(test_rec))

    y_tr_arr = train_rec[:, 1].astype(np.int64)
    counts = np.bincount(y_tr_arr, minlength=6).astype(np.float32)
    cls_weights = np.clip((np.max(counts) / np.maximum(counts, 1.0)) ** 0.55, 0.60, 3.0)
    cls_weights /= float(np.mean(cls_weights))

    valid_mask = tr_vec[:, -1] >= 0.5
    if np.any(valid_mask):
        vec_mean = np.mean(tr_vec[valid_mask], axis=0)
        vec_std = np.std(tr_vec[valid_mask], axis=0)
    else:
        vec_mean = np.zeros(FACIAL_FEATURE_DIM, dtype=np.float32)
        vec_std = np.ones(FACIAL_FEATURE_DIM, dtype=np.float32)

    teacher_probs = extract_vit_teacher_probs(tr_split_map, train_rec)
    nw = 4
    train_loader = DataLoader(
        HFCachedPairedFaceDataset(tr_split_map, train_rec, tr_vec, tr_roll, augment=True, teacher_probs=teacher_probs, modality_drop_p=0.15),
        batch_size=64, shuffle=True, num_workers=nw, persistent_workers=(nw > 0), worker_init_fn=_worker_init, pin_memory=True,
    )
    val_loader = DataLoader(
        HFCachedPairedFaceDataset(tr_split_map, val_rec, va_vec, va_roll, augment=False),
        batch_size=96, shuffle=False, num_workers=nw, persistent_workers=(nw > 0), worker_init_fn=_worker_init, pin_memory=True,
    )
    test_loader = DataLoader(
        HFCachedPairedFaceDataset(te_split_map, test_rec, te_vec, te_roll, augment=False),
        batch_size=96, shuffle=False, num_workers=nw, persistent_workers=(nw > 0), worker_init_fn=_worker_init, pin_memory=True,
    )

    hs_path = HSEMOTION_PT_PATH if HSEMOTION_PT_PATH.exists() else None
    model = FacialJointFusionNet(num_classes=6, dropout=0.28, hsemotion_weights_path=hs_path).to(DEVICE)
    model.set_vec_normalization(vec_mean, vec_std)
    logger.info("Initialized FacialJointFusionNet (HSEmotion=%s, img=%d)", hs_path is not None, IMG_SIZE)

    cls_w_t = torch.from_numpy(cls_weights).to(DEVICE)
    head_params = list(model.vis_proj.parameters()) + list(model.geo_enc.parameters()) + list(model.cross_gate.parameters()) + list(model.fusion_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": 1.6e-4, "weight_decay": 1e-4},
            {"params": head_params, "lr": 6.0e-4, "weight_decay": 1e-4},
        ]
    )
    epochs = 14
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_f1 = 0.0
    best_acc = 0.0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            if len(batch) == 5:
                bx, bv, by, _, bt = batch
                bt = bt.to(DEVICE, non_blocking=True)
            else:
                bx, bv, by, _ = batch
                bt = None
            bx, bv, by = bx.to(DEVICE, non_blocking=True), bv.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(bx, bv)
                lg_f = logits.float()
                ce_raw = F.cross_entropy(lg_f, by, weight=cls_w_t, reduction="none", label_smoothing=0.03)
                pt = torch.softmax(lg_f, dim=-1).gather(1, by.unsqueeze(1)).squeeze(1).clamp(1e-5, 1.0)
                loss_focal = (((1.0 - pt) ** 2.0) * ce_raw).mean()
                if bt is not None:
                    temp = 2.0
                    loss_kd = F.kl_div(F.log_softmax(lg_f / temp, dim=-1), bt.clamp_min(1e-6), reduction="batchmean") * (temp * temp)
                    loss = 0.72 * loss_focal + 0.28 * loss_kd
                else:
                    loss = loss_focal
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * len(by)
        scheduler.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for bx, bv, by, _ in val_loader:
                bx, bv = bx.to(DEVICE, non_blocking=True), bv.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    out = model(bx, bv)
                vp.append(out.argmax(-1).cpu().numpy())
                vt.append(by.numpy())
        y_vp = np.concatenate(vp)
        y_vt = np.concatenate(vt)
        va_acc = float(accuracy_score(y_vt, y_vp))
        va_f1 = float(f1_score(y_vt, y_vp, average="macro"))
        score = 0.5 * va_acc + 0.5 * va_f1
        if score > (0.5 * best_acc + 0.5 * best_f1):
            best_acc = va_acc
            best_f1 = va_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        logger.info("Epoch %2d/%d | TrainLoss=%.4f | ValAcc=%.4f | ValMacroF1=%.4f", epoch, epochs, tr_loss / len(train_rec), va_acc, va_f1)

    model.load_state_dict(best_state)
    model.eval()

    tp, tp_vis, tt, ts = [], [], [], []
    with torch.no_grad():
        for bx, bv, by, src in test_loader:
            bx, bv = bx.to(DEVICE, non_blocking=True), bv.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                out = model(bx, bv)
                out_v = model(bx, torch.zeros_like(bv))
            tp.append(out.argmax(-1).cpu().numpy())
            tp_vis.append(out_v.argmax(-1).cpu().numpy())
            tt.append(by.numpy())
            ts.append(src.numpy())

    y_tp = np.concatenate(tp)
    y_tp_vis = np.concatenate(tp_vis)
    y_tt = np.concatenate(tt)
    src_t = np.concatenate(ts)

    test_acc = float(accuracy_score(y_tt, y_tp))
    test_f1 = float(f1_score(y_tt, y_tp, average="macro"))
    vis_only_acc = float(accuracy_score(y_tt, y_tp_vis))
    per_source = {}
    for sid, sname in [(0, "elipaluma/RAF-DB_Kaggle"), (1, "Mauregato/affectnet_short")]:
        m = src_t == sid
        if np.any(m):
            per_source[sname] = {
                "samples": int(np.sum(m)),
                "accuracy": round(float(accuracy_score(y_tt[m], y_tp[m])), 4),
                "macro_f1": round(float(f1_score(y_tt[m], y_tp[m], average="macro")), 4),
            }

    cls_rep = classification_report(y_tt, y_tp, target_names=FACIAL_INTENT_CLASSES, output_dict=True, zero_division=0)
    logger.info(
        "HELD-OUT JOINT FACIAL TEST: Acc=%.4f (%.2f%%) | VisionOnly=%.4f | MacroF1=%.4f | PerSource=%s | time=%.1fs",
        test_acc, test_acc * 100, vis_only_acc, test_f1, per_source, time.perf_counter() - t0,
    )

    pth_path = ROOT_DIR / "models" / "weights" / "facial_expression_vision.pth"
    pth_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state_dict": best_state,
        "architecture": {
            "type": "FacialJointFusionNet",
            "backbone": "hsemotion_enet_b2_8",
            "img_size": IMG_SIZE,
            "vec_dim": FACIAL_FEATURE_DIM,
            "num_classes": 6,
            "dropout": 0.28,
        },
        "classes": FACIAL_INTENT_CLASSES,
        "num_classes": 6,
        "metrics": {
            "val_accuracy": round(best_acc, 4),
            "val_macro_f1": round(best_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_vision_only_accuracy": round(vis_only_acc, 4),
            "test_macro_f1": round(test_f1, 4),
        },
        "per_source": per_source,
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    torch.save(ckpt, str(pth_path))

    # Export dual-input ONNX & verify CPU parity + latency
    cpu_model = FacialJointFusionNet(num_classes=6, dropout=0.0, vec_dim=FACIAL_FEATURE_DIM)
    cpu_model.load_state_dict(best_state)
    cpu_model.eval()
    onnx_path = ROOT_DIR / "models" / "weights" / "facial_expression_vision.onnx"
    dummy_rgb = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    dummy_vec = torch.zeros(1, FACIAL_FEATURE_DIM, dtype=torch.float32)
    torch.onnx.export(
        cpu_model,
        (dummy_rgb, dummy_vec),
        str(onnx_path),
        input_names=["rgb_face", "vec_84d"],
        output_names=["logits"],
        dynamic_axes={"rgb_face": {0: "batch_size"}, "vec_84d": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=14,
    )
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    probe_rgb = np.random.rand(4, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    probe_vec = np.random.rand(4, FACIAL_FEATURE_DIM).astype(np.float32)
    with torch.no_grad():
        pt_l = cpu_model(torch.from_numpy(probe_rgb), torch.from_numpy(probe_vec)).numpy()
    ort_l = sess.run(None, {"rgb_face": probe_rgb, "vec_84d": probe_vec})[0]
    diff = float(np.max(np.abs(pt_l - ort_l)))

    lat_rgb, lat_vec = probe_rgb[:1], probe_vec[:1]
    for _ in range(3):
        sess.run(None, {"rgb_face": lat_rgb, "vec_84d": lat_vec})
    ts_ms = []
    for _ in range(15):
        t_s = time.perf_counter()
        sess.run(None, {"rgb_face": lat_rgb, "vec_84d": lat_vec})
        ts_ms.append((time.perf_counter() - t_s) * 1000.0)
    med_ms = round(float(np.median(ts_ms)), 2)

    fe_onnx = ROOT_DIR / "frontend" / "public" / "models" / "facial_expression_vision.onnx"
    fe_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, fe_onnx)
    logger.info("Exported Joint Vision ONNX %.1f KB | max_diff=%.2e | CPU median=%.2fms", onnx_path.stat().st_size / 1024.0, diff, med_ms)

    rep_path = ROOT_DIR / "reports" / "facial_expression_vision_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": "facial_expression_vision",
                "architecture": ckpt["architecture"],
                "img_size": IMG_SIZE,
                "classes": FACIAL_INTENT_CLASSES,
                "dataset_splits": {"train": len(train_rec), "val": len(val_rec), "test": len(test_rec)},
                "validation": {"accuracy": round(best_acc, 4), "macro_f1": round(best_f1, 4)},
                "heldout_test": {
                    "accuracy": round(test_acc, 4),
                    "vision_only_accuracy": round(vis_only_acc, 4),
                    "macro_f1": round(test_f1, 4),
                    "per_source": per_source,
                    "per_class": {c: cls_rep[c] for c in FACIAL_INTENT_CLASSES},
                },
                "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
                "onnx_max_logit_diff": diff,
                "onnx_cpu_latency_ms": med_ms,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
