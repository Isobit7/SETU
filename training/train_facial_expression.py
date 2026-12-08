"""SETU — Facial Expression Meaning-Shift Trainer & ONNX Exporter.

Trains Standardized 2-Block Residual FacialExpressionMLP on real multi-dataset 84-D
features (data/processed/facial_expressions_84d.npz), evaluates held-out macro-F1 /
accuracy per source (RAF-DB test & AffectNet val) + temporal onset trajectories,
exports PyTorch (.pth) + ONNX (.onnx), and verifies strict PyTorch==ONNX parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn

from models.adapters.facial_nmm import FacialExpressionClassifier, FacialExpressionMLP
from training.features.facial_geometry import BLENDSHAPE_DIM, FACIAL_FEATURE_DIM, FACIAL_INTENT_CLASSES


def _eval_model(
    model: FacialExpressionMLP,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(device)
            logits = model(xb)
            probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    preds = np.argmax(probs, axis=-1)
    return preds, probs


def _eval_temporal_onset(
    classifier: FacialExpressionClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    neutral_mean: np.ndarray,
    num_samples: int = 600,
    seed: int = 7,
) -> Dict[str, Any]:
    """Tests 10-frame Neutral->Peak onset synthesis via temporal predict_window."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_test), size=min(num_samples, len(X_test)), replace=False)
    correct = 0
    for i in idx:
        peak = X_test[int(i)]
        seq = []
        for step in range(10):
            t = max(0.0, min(1.0, (step - 2) / 5.0))
            v = neutral_mean + t * (peak - neutral_mean)
            v = v.astype(np.float32)
            v[:BLENDSHAPE_DIM] = np.clip(v[:BLENDSHAPE_DIM], 0.0, 1.0)
            v[-1] = 1.0
            seq.append(v)
        pred = classifier.predict_window(seq)
        if pred.raw_class_idx == int(y_test[int(i)]):
            correct += 1
    return {
        "evaluated_sequences": int(len(idx)),
        "temporal_accuracy": float(correct / max(len(idx), 1)),
    }


def _export_and_verify_onnx(
    model: FacialExpressionMLP,
    X_sample: np.ndarray,
    onnx_targets: List[Path],
) -> Dict[str, Any]:
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(1, FACIAL_FEATURE_DIM, dtype=torch.float32)

    primary = onnx_targets[0]
    primary.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        cpu_model,
        dummy,
        str(primary),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    proto = onnx.load(str(primary))
    onnx.checker.check_model(proto)

    for extra in onnx_targets[1:]:
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_bytes(primary.read_bytes())

    sample = X_sample[: min(256, len(X_sample))].astype(np.float32)
    with torch.no_grad():
        torch_logits = cpu_model(torch.from_numpy(sample)).numpy()

    sess = ort.InferenceSession(str(primary), providers=["CPUExecutionProvider"])
    onnx_logits = sess.run(["logits"], {"input": sample})[0]
    max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    pred_match = float(np.mean(np.argmax(torch_logits, axis=-1) == np.argmax(onnx_logits, axis=-1)))

    one = sample[:1]
    t0 = time.perf_counter()
    for _ in range(500):
        sess.run(["logits"], {"input": one})
    onnx_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

    return {
        "onnx_paths": [str(p) for p in onnx_targets],
        "size_kb": float(primary.stat().st_size / 1024.0),
        "max_abs_logit_diff": max_diff,
        "argmax_parity": pred_match,
        "onnx_cpu_latency_ms": onnx_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export SETU 6-class Facial Expression MLP + ONNX.")
    parser.add_argument("--data", default="data/processed/facial_expressions_84d.npz")
    parser.add_argument("--pth-out", default="models/weights/facial_expression_mlp.pth")
    parser.add_argument("--onnx-weights-out", default="models/weights/facial_expression.onnx")
    parser.add_argument("--onnx-frontend-out", default="frontend/public/models/facial_expression.onnx")
    parser.add_argument("--report-out", default="reports/facial_expression_training_report.json")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = np.load(args.data, allow_pickle=False)
    X_train = data["X_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.int64)
    X_val = data["X_val"].astype(np.float32)
    y_val = data["y_val"].astype(np.int64)
    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int64)
    s_test = data["source_test"].astype(np.int64)
    source_names = [str(x) for x in data["source_names"]]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Standardized ResMLP on {device} | train={len(X_train)}, val={len(X_val)}, test={len(X_test)}", flush=True)

    feat_mean = np.mean(X_train, axis=0).astype(np.float32)
    feat_std = np.std(X_train, axis=0).astype(np.float32)
    pop_neutral_mean = np.mean(X_train[y_train == 0], axis=0).astype(np.float32)

    counts = np.bincount(y_train, minlength=len(FACIAL_INTENT_CLASSES)).astype(np.float32)
    raw_weights = (len(y_train) / (len(FACIAL_INTENT_CLASSES) * np.maximum(counts, 1.0))) ** 0.35
    class_weights = np.clip(raw_weights / np.mean(raw_weights), 0.78, 1.65).astype(np.float32)

    arch = {
        "input_dim": FACIAL_FEATURE_DIM,
        "hidden1": 320,
        "hidden2": 128,
        "num_classes": len(FACIAL_INTENT_CLASSES),
        "dropout": 0.28,
    }
    model = FacialExpressionMLP(**arch)
    model.set_normalization(feat_mean, feat_std)
    model = model.to(device)

    Xtr_t = torch.from_numpy(X_train).to(device)
    ytr_t = torch.from_numpy(y_train).to(device)
    Xva_t = torch.from_numpy(X_val).to(device)
    noise_scale = (0.07 / model.x_inv_std).to(device)
    noise_scale[-1] = 0.0

    criterion = nn.CrossEntropyLoss(
        weight=torch.from_numpy(class_weights).to(device),
        label_smoothing=0.04,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_score = -1.0
    best_val_f1 = 0.0
    best_val_acc = 0.0
    best_state: Dict[str, Any] = {}
    t_start = time.time()
    n_train = len(Xtr_t)

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        total_loss = 0.0
        for start in range(0, n_train, args.batch_size):
            idx = perm[start : start + args.batch_size]
            xb = Xtr_t[idx] + torch.randn((len(idx), FACIAL_FEATURE_DIM), device=device) * noise_scale
            yb = ytr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_preds = torch.argmax(model(Xva_t), dim=-1).cpu().numpy()
        val_acc = float(np.mean(val_preds == y_val))
        val_f1 = float(f1_score(y_val, val_preds, average="macro"))
        score = 0.5 * val_acc + 0.5 * val_f1
        if score > best_score:
            best_score = score
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss / n_train:.4f} "
                f"| val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}",
                flush=True,
            )

    train_secs = time.time() - t_start
    model.load_state_dict(best_state)
    model.eval()

    test_preds, _ = _eval_model(model, X_test, device)
    test_acc = float(np.mean(test_preds == y_test))
    test_f1 = float(f1_score(y_test, test_preds, average="macro"))

    per_source_metrics: Dict[str, Dict[str, float]] = {}
    for sid, sname in enumerate(source_names):
        mask = s_test == sid
        if np.any(mask):
            per_source_metrics[sname] = {
                "samples": int(np.sum(mask)),
                "accuracy": float(np.mean(test_preds[mask] == y_test[mask])),
                "macro_f1": float(f1_score(y_test[mask], test_preds[mask], average="macro")),
            }

    cls_report = classification_report(
        y_test,
        test_preds,
        target_names=list(FACIAL_INTENT_CLASSES),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, test_preds).tolist()

    pth_path = Path(args.pth_out)
    pth_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model_state_dict": best_state,
        "architecture": arch,
        "classes": list(FACIAL_INTENT_CLASSES),
        "population_neutral_mean": pop_neutral_mean.tolist(),
        "hyperparameters": {
            "learning_rate": args.lr,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
            "loss_function": "ClassWeightedCrossEntropyLoss(pow=0.35, label_smoothing=0.04)",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "weight_decay": 5e-4,
            "dropout": arch["dropout"],
            "train_seconds": round(train_secs, 2),
        },
        "metrics": {
            "val_accuracy": round(best_val_acc, 4),
            "val_macro_f1": round(best_val_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
        },
        "sources": source_names,
    }
    torch.save(ckpt, str(pth_path))

    runtime_clf = FacialExpressionClassifier(model_path=pth_path, device="cpu")
    temporal_eval = _eval_temporal_onset(runtime_clf, X_test, y_test, pop_neutral_mean)

    onnx_info = _export_and_verify_onnx(
        model,
        X_test,
        [Path(args.onnx_weights_out), Path(args.onnx_frontend_out)],
    )

    param_count = sum(p.numel() for p in model.parameters())
    report = {
        "model_id": "facial_expression_nmm",
        "architecture": arch,
        "parameter_count": int(param_count),
        "classes": list(FACIAL_INTENT_CLASSES),
        "dataset_splits": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "validation": {"accuracy": best_val_acc, "macro_f1": best_val_f1},
        "heldout_test": {
            "accuracy": test_acc,
            "macro_f1": test_f1,
            "per_source": per_source_metrics,
            "per_class": {
                k: {m: float(v[m]) for m in ("precision", "recall", "f1-score", "support")}
                for k, v in cls_report.items()
                if k in FACIAL_INTENT_CLASSES
            },
            "confusion_matrix": cm,
        },
        "temporal_onset_eval": temporal_eval,
        "onnx_export": onnx_info,
        "pth_path": str(pth_path),
    }

    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Facial Expression Training Summary ===", flush=True)
    print(f"Params: {param_count:,} | Train time: {train_secs:.1f}s", flush=True)
    print(f"Val  Acc: {best_val_acc:.4f} | Val  Macro-F1: {best_val_f1:.4f}", flush=True)
    print(f"Test Acc: {test_acc:.4f} | Test Macro-F1: {test_f1:.4f}", flush=True)
    print("Per-source Test:", json.dumps(per_source_metrics, indent=2), flush=True)
    print("Temporal Onset:", json.dumps(temporal_eval), flush=True)
    print("ONNX Verification:", json.dumps(onnx_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
