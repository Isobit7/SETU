# SETU — Archived Model Weights

**Last updated:** 2026-12-08  
**Archive zip:** `redundant_model_weights_archive.zip` (local only — too large for GitHub)

All 21 files here are superseded, redundant, or experimental. The active pipeline uses only the 6 files in `models/weights/`.

---

## Active models (what actually runs)

| File | MB | Purpose |
|:-----|---:|:--------|
| `setu_unified_master.pth` | 39 MB | **Primary model** — static A–Z + numerals 0–9 + 287 dynamic phrases, all in one checkpoint |
| `facial_expression_mlp.pth` | 1.87 MB | Head nod / shake NMM detection (MLP on 84-D face geometry) |
| `facial_expression_vision.pth` | 15.6 MB | Camera-based facial expression CNN |
| `facial_expression_vision.onnx` | 15.3 MB | ONNX version of the above (loaded at runtime) |
| `isl_mvp_model.npz` | 0.04 MB | Required at startup — pipeline crashes without it |
| `yolov8s-worldv2.pt` | 24.7 MB | YOLO-World object detector for Show-and-Sign |

---

## Why these 21 files are archived

### Generation 1 — superseded standalone models

| File | MB | Why archived |
|:-----|---:|:-------------|
| `realsign_26class_mlp.pth` | 0.27 | Older single-signer alphabet MLP — superseded by unified master |
| `isl_sequence_lstm.pth` | 3.69 | Old 1-layer unidirectional LSTM (25 signs) — superseded by Amrita BiLSTM |

### Generation 2 — standalone models now inside unified master

These were good models. Their weights are merged into `setu_unified_master.pth` — keeping them separately wastes disk space.

| File | MB | Why archived |
|:-----|---:|:-------------|
| `realsign_multisigner_mlp.pth` | 0.27 | Alphabet MLP — inside unified master static MoE |
| `realsign_multisigner.onnx` | 0.27 | ONNX export of the above — not loaded by pipeline |
| `realsign_static_36class_mlp.pth` | 0.28 | 36-class A–Z+0–9 MLP — inside unified master |
| `realsign_static_36class.onnx` | 0.27 | ONNX export of the above |
| `isl_numerals_mlp.pth` | 0.27 | Numerals MLP — inside unified master static MoE |
| `isl_numerals.onnx` | 0.26 | ONNX export of the above |
| `isl_hindi_vowels_mlp.pth` | 0.26 | Hindi vowels MLP — not dispatched by unified mode |
| `isl_hindi_vowels.onnx` | 0.26 | ONNX export of the above |
| `amrita_isl_phrase_bilstm.pth` | 8.67 | Amrita BiLSTM 100-class — inside unified master dynamic head |
| `isl_dynamic_master_bilstm.pth` | 8.67 | Same architecture, 53 classes — inside unified master |
| `setu_unified_static_moe_mlp.pth` | 2.68 | Static MoE checkpoint — inside unified master |
| `setu_unified_static_moe.onnx` | 2.71 | ONNX export of the above |
| `facial_expression.onnx` | 1.86 | ONNX of facial MLP — pipeline loads `.pth` not `.onnx` |

### Generation 3 — experimental architectures (not production ready)

Better architectures in theory, but lower accuracy on current dataset size.

| File | MB | Why archived | Accuracy vs active |
|:-----|---:|:-------------|:-------------------|
| `setu_graph_static_36class.pth` | 2.26 | Graph Conv static — 91.8% accuracy vs 95.4% for MLP in unified master | -3.6% |
| `setu_graph_static_36class.onnx` | 2.28 | ONNX export of the above | — |
| `setu_unified_conformer_ctc.pth` | 16.04 | Conformer-CTC — 35.8% token error on continuous streams, not production ready | — |
| `setu_unified_conformer_ctc.onnx` | 16.23 | ONNX export of the above | — |
| `setu_unified_conformer_ctc.vocab.json` | ~0 | Vocabulary file for CTC decoder | — |

### Legacy / auxiliary

| File | MB | Why archived |
|:-----|---:|:-------------|
| `rf_uv_11_model.h5` | 0.24 | Roboflow YOLOv11 adapter — demo scripts only, not live pipeline |

---

## To restore a file

Copy from `models/archive/weights/` or `models/archive/pretrained/` back to `models/weights/` or `models/pretrained/`.  
Or extract from `redundant_model_weights_archive.zip`.
