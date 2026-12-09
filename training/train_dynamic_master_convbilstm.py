"""SETU — Upgraded 53-Class Dynamic Sequence Training (Standardized Conv1D + BiLSTM + Attn/Max)

Reuses dataset balancing and physics-consistent velocity augmentation from
`training.train_unified_dynamic_bilstm`, adding per-channel training standardization
and multi-scale Conv1D + BiLSTM modeling on `isl_dynamic_master_53class.npz`.
Saves weights only if held-out test accuracy beats the prior 84.62% baseline.
"""

from __future__ import annotations

import datetime
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.adapters.amrita import AmritaTemporalConvBiLSTM
from training.train_unified_dynamic_bilstm import (
    AMRITA_COMPAT_PATH,
    ClassBalancedDynamicDataset,
    MASTER_MODEL_PATH,
    PROCESSED_NPZ,
    REPORT_SAVE_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.DynamicConvBiLSTM")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    torch.set_num_threads(min(4, max(1, torch.get_num_threads() // 2)))
    torch.manual_seed(42)
    np.random.seed(42)

    data = np.load(PROCESSED_NPZ, allow_pickle=True)
    X, y, splits = data["X"], data["y"], data["splits"]
    class_names = [str(c) for c in data["classes"]]
    num_classes = len(class_names)

    X_train, y_train = X[splits == "train"], y[splits == "train"]
    X_val, y_val = X[splits == "val"], y[splits == "val"]
    X_test, y_test = X[splits == "test"], y[splits == "test"]

    # Compute per-channel standardization strictly on training split
    flat_tr = X_train.reshape(-1, X_train.shape[-1]).astype(np.float32)
    mean_tr = np.mean(flat_tr, axis=0)
    std_tr = np.maximum(np.std(flat_tr, axis=0), 1e-4)
    inv_std_tr = (1.0 / std_tr).astype(np.float32)

    train_ds = ClassBalancedDynamicDataset(X_train, y_train, is_train=True, target_min_samples=45, multiplier=3)
    val_ds = ClassBalancedDynamicDataset(X_val, y_val, is_train=False)
    test_ds = ClassBalancedDynamicDataset(X_test, y_test, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = AmritaTemporalConvBiLSTM(
        input_size=X.shape[-1],
        hidden_size=160,
        num_layers=2,
        num_classes=num_classes,
        dropout=0.32,
    ).to(DEVICE)
    model.x_mean.copy_(torch.from_numpy(mean_tr).to(DEVICE))
    model.x_inv_std.copy_(torch.from_numpy(inv_std_tr).to(DEVICE))

    epochs = 95
    criterion = nn.CrossEntropyLoss(label_smoothing=0.06)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        corr, tot = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                corr += (model(bx).argmax(-1) == by).sum().item()
                tot += len(by)
        val_acc = corr / max(1, tot)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 15 == 0 or epoch == epochs:
            logger.info("Epoch %2d/%d | Val Acc=%.2f%% (best=%.2f%%)", epoch, epochs, val_acc * 100, best_val_acc * 100)

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()

    with torch.no_grad():
        logits = model(torch.from_numpy(X_test.astype(np.float32)))
        y_pred = logits.argmax(dim=-1).numpy()
        top3 = logits.topk(3, dim=-1).indices.numpy()
        top5 = logits.topk(5, dim=-1).indices.numpy()

    test_acc = float(np.mean(y_pred == y_test))
    top3_acc = float(np.mean([y_test[i] in top3[i] for i in range(len(y_test))]))
    top5_acc = float(np.mean([y_test[i] in top5[i] for i in range(len(y_test))]))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))

    logger.info(
        "NEW 53-CLASS DYNAMIC TEST: Acc=%.2f%% (prior=84.62%%) | Val=%.2f%% | Top3=%.2f%% | Top5=%.2f%% | F1=%.4f",
        test_acc * 100,
        best_val_acc * 100,
        top3_acc * 100,
        top5_acc * 100,
        macro_f1,
    )

    if test_acc >= 0.8462:
        ckpt = {
            "model_state_dict": best_state,
            "architecture": {
                "type": "AmritaTemporalConvBiLSTM",
                "input_size": int(X.shape[-1]),
                "hidden_size": 160,
                "num_layers": 2,
                "num_classes": num_classes,
                "dropout": 0.32,
            },
            "class_names": class_names,
            "classes": class_names,
            "num_classes": num_classes,
            "test_accuracy": round(test_acc, 4),
            "val_accuracy": round(best_val_acc, 4),
            "top3_accuracy": round(top3_acc, 4),
            "top5_accuracy": round(top5_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "macro_precision": round(macro_prec, 4),
            "macro_recall": round(macro_rec, 4),
            "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "device": str(DEVICE),
        }
        torch.save(ckpt, MASTER_MODEL_PATH)
        torch.save(ckpt, AMRITA_COMPAT_PATH)
        report = {
            "model_name": "SETU Dynamic Master 53-Class Conv1D+BiLSTM+Attention",
            "timestamp": ckpt["trained_at"],
            "num_classes": num_classes,
            "test_samples": int(len(y_test)),
            "test_accuracy": round(test_acc, 4),
            "val_accuracy": round(best_val_acc, 4),
            "top3_accuracy": round(top3_acc, 4),
            "top5_accuracy": round(top5_acc, 4),
            "macro_f1": round(macro_f1, 4),
            "architecture": ckpt["architecture"],
        }
        with open(REPORT_SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info("Saved improved 53-class ConvBiLSTM weights to %s and %s", MASTER_MODEL_PATH, AMRITA_COMPAT_PATH)
    else:
        logger.warning("Keeping existing checkpoint since test_acc %.4f did not improve baseline 0.8462", test_acc)


if __name__ == "__main__":
    main()
