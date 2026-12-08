"""SETU — High-Accuracy Multimodal Vision Upgrade for 6-Class Facial Meaning-Shift

Trains an ImageNet-pretrained EfficientNet-B0 backbone (160x160 RGB face crop) on the
cached real-world facial expression datasets (`elipaluma/RAF-DB_Kaggle` +
`Mauregato/affectnet_short`), keeping `RAF-DB test` and `AffectNet val` strictly
held out for leak-free evaluation alongside the 84-D blendshape ResMLP.

Saves:
  - models/weights/facial_expression_vision.pth
  - models/weights/facial_expression_vision.onnx
  - reports/facial_expression_vision_report.json
"""

from __future__ import annotations

import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import datasets
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.features.facial_geometry import FACIAL_INTENT_CLASSES
from training.ingest_facial_datasets import AFFECTNET_NAME_TO_INTENT, INTENT_TO_ID, RAFDB_ID_TO_INTENT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.FacialVision")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 160


class FacialVisionNet(nn.Module):
    """EfficientNet-B0 with embedded ImageNet normalization for 6-class facial NMM recognition."""

    def __init__(self, num_classes: int = 6, pretrained: bool = True, dropout: float = 0.25) -> None:
        super().__init__()
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_inv_std", torch.tensor([1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225]).view(1, 3, 1, 1))
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.rgb_mean) * self.rgb_inv_std
        return self.backbone(x)


class HFCachedFaceDataset(Dataset):
    def __init__(
        self,
        records: List[Tuple[object, int, int, int]],  # (hf_split, row_idx, label_id, source_id)
        augment: bool = False,
    ) -> None:
        self.records = records
        self.augment = augment
        if augment:
            self.tf = transforms.Compose([
                transforms.Resize((IMG_SIZE + 12, IMG_SIZE + 12)),
                transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.93, 1.07)),
                transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.12),
                transforms.ToTensor(),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
            ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        split_obj, row_idx, lbl, src_id = self.records[idx]
        img = split_obj[int(row_idx)]["image"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        return self.tf(img), lbl, src_id


def build_records() -> Tuple[List[Tuple], List[Tuple], List[Tuple]]:
    ds_raf = datasets.load_dataset("elipaluma/RAF-DB_Kaggle")
    ds_aff = datasets.load_dataset("Mauregato/affectnet_short")
    aff_names = ds_aff["train"].features["label"].names

    def extract_raf(split_obj, src_id: int) -> List[Tuple]:
        out = []
        for idx, y_raw in enumerate(split_obj["label"]):
            intent = RAFDB_ID_TO_INTENT.get(int(y_raw))
            if intent is not None:
                out.append((split_obj, idx, INTENT_TO_ID[intent], src_id))
        return out

    def extract_aff(split_obj, src_id: int) -> List[Tuple]:
        out = []
        for idx, y_raw in enumerate(split_obj["label"]):
            name = aff_names[int(y_raw)].lower()
            intent = AFFECTNET_NAME_TO_INTENT.get(name)
            if intent is not None:
                out.append((split_obj, idx, INTENT_TO_ID[intent], src_id))
        return out

    tr_pool = extract_raf(ds_raf["train"], 0) + extract_aff(ds_aff["train"], 1)
    test_records = extract_raf(ds_raf["test"], 0) + extract_aff(ds_aff["val"], 1)

    strat_keys = [f"{r[3]}_{r[2]}" for r in tr_pool]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
    tr_idx, va_idx = next(sss.split(np.zeros(len(tr_pool)), strat_keys))
    train_records = [tr_pool[int(i)] for i in tr_idx]
    val_records = [tr_pool[int(i)] for i in va_idx]
    return train_records, val_records, test_records


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    train_rec, val_rec, test_rec = build_records()
    logger.info("Dataset sizes -> Train=%d | Val=%d | Held-out Test=%d", len(train_rec), len(val_rec), len(test_rec))

    y_tr_arr = np.array([r[2] for r in train_rec], dtype=np.int64)
    counts = np.bincount(y_tr_arr, minlength=6).astype(np.float32)
    cls_weights = (np.max(counts) / np.maximum(counts, 1.0)) ** 0.38
    cls_weights /= float(np.mean(cls_weights))

    train_loader = DataLoader(HFCachedFaceDataset(train_rec, augment=True), batch_size=96, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(HFCachedFaceDataset(val_rec, augment=False), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(HFCachedFaceDataset(test_rec, augment=False), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    model = FacialVisionNet(num_classes=6, pretrained=True, dropout=0.25).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(cls_weights).to(DEVICE), label_smoothing=0.04)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=1e-4)
    epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_f1 = 0.0
    best_acc = 0.0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for bx, by, _ in train_loader:
            bx, by = bx.to(DEVICE, non_blocking=True), by.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                logits = model(bx)
                loss = criterion(logits, by)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * len(by)
        scheduler.step()

        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for bx, by, _ in val_loader:
                bx = bx.to(DEVICE, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                    out = model(bx)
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

    tp, tt, ts = [], [], []
    with torch.no_grad():
        for bx, by, src in test_loader:
            bx = bx.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                out = model(bx)
            tp.append(out.argmax(-1).cpu().numpy())
            tt.append(by.numpy())
            ts.append(src.numpy())

    y_tp = np.concatenate(tp)
    y_tt = np.concatenate(tt)
    src_t = np.concatenate(ts)

    test_acc = float(accuracy_score(y_tt, y_tp))
    test_f1 = float(f1_score(y_tt, y_tp, average="macro"))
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
    logger.info("HELD-OUT FACIAL VISION TEST: Acc=%.4f (%.1f%%) | MacroF1=%.4f | PerSource=%s | time=%.1fs", test_acc, test_acc * 100, test_f1, per_source, time.perf_counter() - t0)

    pth_path = ROOT_DIR / "models" / "weights" / "facial_expression_vision.pth"
    pth_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state_dict": best_state,
        "architecture": {"type": "FacialVisionNet_EfficientNetB0", "img_size": IMG_SIZE, "num_classes": 6, "dropout": 0.25},
        "classes": FACIAL_INTENT_CLASSES,
        "num_classes": 6,
        "metrics": {"val_accuracy": round(best_acc, 4), "val_macro_f1": round(best_f1, 4), "test_accuracy": round(test_acc, 4), "test_macro_f1": round(test_f1, 4)},
        "per_source": per_source,
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    torch.save(ckpt, str(pth_path))

    # Export ONNX & verify CPU parity
    cpu_model = FacialVisionNet(num_classes=6, pretrained=False, dropout=0.0)
    cpu_model.load_state_dict(best_state)
    cpu_model.eval()
    onnx_path = ROOT_DIR / "models" / "weights" / "facial_expression_vision.onnx"
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    torch.onnx.export(
        cpu_model,
        dummy,
        str(onnx_path),
        input_names=["rgb_face_160"],
        output_names=["logits"],
        dynamic_axes={"rgb_face_160": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=14,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probe = np.random.rand(4, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    with torch.no_grad():
        pt_l = cpu_model(torch.from_numpy(probe)).numpy()
    ort_l = sess.run(None, {"rgb_face_160": probe})[0]
    diff = float(np.max(np.abs(pt_l - ort_l)))
    logger.info("Exported Vision ONNX %.1f KB | max_diff=%.2e", onnx_path.stat().st_size / 1024.0, diff)

    rep_path = ROOT_DIR / "reports" / "facial_expression_vision_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": "facial_expression_vision",
                "img_size": IMG_SIZE,
                "classes": FACIAL_INTENT_CLASSES,
                "dataset_splits": {"train": len(train_rec), "val": len(val_rec), "test": len(test_rec)},
                "validation": {"accuracy": round(best_acc, 4), "macro_f1": round(best_f1, 4)},
                "heldout_test": {
                    "accuracy": round(test_acc, 4),
                    "macro_f1": round(test_f1, 4),
                    "per_source": per_source,
                    "per_class": {c: cls_rep[c] for c in FACIAL_INTENT_CLASSES},
                },
                "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
                "onnx_max_logit_diff": diff,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
