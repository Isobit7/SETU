# SETU — Archived Redundant Model Weights

**Archived on:** 2026-12-08  
**Reason:** These files are superseded by the unified master checkpoint or are ONNX exports not loaded by any live pipeline path. They are retained here for regression testing or rollback only.

---

## Why these are not in active use

The default `unified` mode uses `setu_unified_master.pth` as its single checkpoint, which already contains the static MoE (A–Z + 0–9), the Amrita dynamic BiLSTM (53 classes), and the INCLUDE LSTM (263 classes) all merged into one file. All standalone predecessors are therefore redundant.

---

## File inventory

| File | Size | Why archived |
|:-----|-----:|:-------------|
| `weights/realsign_multisigner_mlp.pth` | 0.27 MB | Standalone alphabet MLP — weights already inside `setu_unified_master.pth` |
| `weights/realsign_multisigner.onnx` | 0.27 MB | ONNX export of the above — not loaded by any pipeline path |
| `weights/realsign_26class_mlp.pth` | 0.27 MB | Older single-signer alphabet MLP — superseded by multisigner version |
| `weights/realsign_static_36class_mlp.pth` | 0.28 MB | Intermediate 36-class A–Z+0–9 — superseded by unified static MoE |
| `weights/realsign_static_36class.onnx` | 0.27 MB | ONNX export of the above — not loaded |
| `weights/setu_unified_static_moe_mlp.pth` | 2.68 MB | Standalone static MoE — weights already inside `setu_unified_master.pth` |
| `weights/setu_unified_static_moe.onnx` | 2.71 MB | ONNX export of the above — not loaded by any pipeline path |
| `weights/setu_unified_conformer_ctc.onnx` | 16.23 MB | ONNX export of Conformer-CTC — pipeline loads `.pth` directly, not this |
| `weights/isl_dynamic_master_bilstm.pth` | 8.67 MB | Standalone dynamic BiLSTM — superseded by `setu_unified_master.pth` |
| `weights/amrita_isl_phrase_bilstm.pth` | 8.67 MB | Same architecture and weights — superseded by unified master |
| `weights/isl_sequence_lstm.pth` | 3.69 MB | Old 1-layer unidirectional LSTM — superseded by Amrita BiLSTM 100-class |
| `weights/isl_numerals_mlp.pth` | 0.27 MB | Standalone numerals MLP — already inside unified master static MoE |
| `weights/isl_numerals.onnx` | 0.26 MB | ONNX export of the above — not loaded |
| `weights/isl_hindi_vowels_mlp.pth` | 0.26 MB | Hindi vowels standalone MLP — not dispatched by unified mode |
| `weights/isl_hindi_vowels.onnx` | 0.26 MB | ONNX export of the above — not loaded |
| `weights/facial_expression.onnx` | 1.86 MB | ONNX export of `facial_expression_mlp.pth` — pipeline loads `.pth` not this |
| `pretrained/rf_uv_11_model.h5` | 0.24 MB | Roboflow YOLOv11 adapter — demo scripts only, not live pipeline |

---

## To restore a file

Copy it back to its original location:
```
weights/* → models/weights/
pretrained/* → models/pretrained/
```
