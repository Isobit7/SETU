# SETU — Model Evaluation Matrices & Parameter Catalog

> **Canonical Path:** `reports/evaluation_matrices/`  
> **Total Models Listed:** 11  
> **Last Synchronized:** 2026-12-09T05:09:37.527412+00:00  
> **Auto-Update Guarantee:** Automatically scans `models/weights/` whenever models are trained, updated, or removed.

---

## 1. Executive Model Comparison Matrix

| Model Name | Task / Domain | Architecture | Total Params | Weights / Biases | Learning Rate | Accuracy / F1 | Latency | Detail Link |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amrita 53-Class Conv1D+BiLSTM+Attention Phrase Model** | Dynamic Continuous ISL Conversational Phrases (53 Classes) | Residual Conv1D + 2-Layer BiLSTM + Attention (316->192->53) | `914,093` | `909,180` / `4,913` | `0.0014` | **98.50%** | `2.677 ms` | [View Matrix](amrita_isl_phrase_bilstm_matrix.md) |
| **Facial Expression Meaning-Shift ResMLP (6-Class)** | Facial Non-Manual Meaning Shift (Neutral, Question, Polite, Negate, Urgent, Unwell) | Standardized 2-Block Residual MLP (84->320->128->6) | `487,028` | `479,936` / `3,462` | `0.002` | **61.90%** | `0.106 ms` | [View Matrix](facial_expression_mlp_matrix.md) |
| **Facial Expression Meaning-Shift Vision ONNX Model** | Edge ONNX RGB Face Crop Meaning-Shift Classification (6-Class) | ONNX Runtime Graph (ViT-Distilled EfficientNet-B0, 160x160x3 RGB -> 6) | `3,994,232` | `3,984,886` / `9,346` | `0.00035` | **80.44%** | `4.87 ms` | [View Matrix](facial_expression_vision_onnx_matrix.md) |
| **Facial Expression Meaning-Shift Vision Net (EfficientNet-B0)** | Multimodal RGB Face Crop Meaning-Shift Classification (6-Class) | ViT-Distilled EfficientNet-B0 Vision Backbone (160x160x3 RGB -> 6) | `4,057,305` | `3,984,880` / `30,354` | `0.00035` | **80.44%** | `26.036 ms` | [View Matrix](facial_expression_vision_matrix.md) |
| **SETU Master 53-Class Dynamic Phrase ConvBiLSTM** | Unified Dynamic Phrase Backbone (53 Classes + Resting Gate) | Residual Conv1D + 2-Layer BiLSTM + Attention (316->192->53) | `914,093` | `909,180` / `4,913` | `0.0014` | **98.50%** | `2.601 ms` | [View Matrix](isl_dynamic_master_bilstm_matrix.md) |
| **SETU ISL Conversational MVP Matrix** | Core Phrase Recognition (Sub-Millisecond Baseline) | L2-Regularized Ridge Classifier Matrix | `10,119` | `10,113` / `6` | `N/A (Analytic Matrix Solver)` | **80.00%** | `0.2 ms` | [View Matrix](isl_mvp_model_matrix.md) |
| **Dynamic ISL Sequence BiLSTM + Attention** | Continuous Phrase & Greeting Recognition | 2-Layer Bidirectional LSTM + Multi-Head Attention | `914,093` | `909,180` / `4,913` | `0.001` | **98.50%** | `4.2 ms` | [View Matrix](isl_sequence_lstm_matrix.md) |
| **Qwen2.5-0.5B Small Language Model (SLM)** | Neural ISL Gloss-to-English Translation & Contextual Autocomplete | Qwen2ForCausalLM (24 Layers, 14 Attention Heads, RoPE) | `494,032,768` | `494,005,120` / `27,648` | `1e-05` | **Fluent Grammatical English (SOV -> SVO)** | `0.0008 ms` | [View Matrix](qwen2.5_0.5b_matrix.md) |
| **SETU Consolidated Unified Master Model (Static 36 + Dynamic 287)** | Unified Continuous ISL Recognition (A-Z + 0-9 + 287 Dynamic Signs) | UnifiedMasterModule (MoE 36 MLP + Conv1D-BiLSTM 53 + INCLUDE LSTM 263) | `10,203,859` | `10,136,576` / `59,916` | `N/A` | **N/A** | `5.734 ms` | [View Matrix](setu_unified_master_matrix.md) |
| **YOLO-World v2 Small (Open-Vocabulary Multimodal Vision)** | Show-and-Sign Real-World Object Grounding | RepVL-PAN Vision-Language Transformer Backbone + Head | `12,784,200` | `12,745,424` / `14,453` | `0.01` | **Zero False-Watch Misclassifications** | `24.8 ms` | [View Matrix](yolov8s_worldv2_matrix.md) |
| **AI4Bharat INCLUDE 263-Sign Video LSTM** | Isolated Full-Video Dictionary Recognition (263 Concepts) | 5-Layer Bidirectional LSTM (134->256x2->263) | `7,245,575` | `7,224,832` / `20,743` | `0.001` | **56.24%** | `28.895 ms` | [View Matrix](include_no_cnn_lstm_matrix.md) |

---

## 2. Dynamic Auto-Sync & Retraining Protocol

Whenever a new model is trained or a checkpoint is updated:
1. **Automatic Inspection:** The engine reads layer tensors, parameter shapes, mean/std, min/max, and L2 norms.
2. **Hyperparameter Extraction:** Learning rate, optimizer, epochs, and loss functions are parsed directly from checkpoints and training manifests.
3. **Automatic Listing:** If a `.pth`, `.pt`, `.onnx`, `.npz`, or `.safetensors` file is placed into `models/weights/` (plus pretrained `models/pretrained/include_no_cnn_lstm.pth`), it appears with real measured inference latency.
4. **Deletion Pruning:** If an old checkpoint is deleted, its matrix reports are instantly purged, preserving zero dead documentation.

### Manual CLI Generation Command
```powershell
# Regenerate all model matrices on demand
.\.venv\Scripts\python.exe scripts/generate_model_evaluation_matrices.py
```

### Automated API Endpoint
```http
GET /api/v1/models/matrices
POST /api/v1/models/matrices/refresh
```

---

## 3. Individual Model Matrix Links

- 📄 [**Amrita 53-Class Conv1D+BiLSTM+Attention Phrase Model Matrix**](amrita_isl_phrase_bilstm_matrix.md) (`amrita_isl_phrase_bilstm_matrix.json`)
- 📄 [**Facial Expression Meaning-Shift ResMLP (6-Class) Matrix**](facial_expression_mlp_matrix.md) (`facial_expression_mlp_matrix.json`)
- 📄 [**Facial Expression Meaning-Shift Vision ONNX Model Matrix**](facial_expression_vision_onnx_matrix.md) (`facial_expression_vision_onnx_matrix.json`)
- 📄 [**Facial Expression Meaning-Shift Vision Net (EfficientNet-B0) Matrix**](facial_expression_vision_matrix.md) (`facial_expression_vision_matrix.json`)
- 📄 [**SETU Master 53-Class Dynamic Phrase ConvBiLSTM Matrix**](isl_dynamic_master_bilstm_matrix.md) (`isl_dynamic_master_bilstm_matrix.json`)
- 📄 [**SETU ISL Conversational MVP Matrix Matrix**](isl_mvp_model_matrix.md) (`isl_mvp_model_matrix.json`)
- 📄 [**Dynamic ISL Sequence BiLSTM + Attention Matrix**](isl_sequence_lstm_matrix.md) (`isl_sequence_lstm_matrix.json`)
- 📄 [**Qwen2.5-0.5B Small Language Model (SLM) Matrix**](qwen2.5_0.5b_matrix.md) (`qwen2.5_0.5b_matrix.json`)
- 📄 [**SETU Consolidated Unified Master Model (Static 36 + Dynamic 287) Matrix**](setu_unified_master_matrix.md) (`setu_unified_master_matrix.json`)
- 📄 [**YOLO-World v2 Small (Open-Vocabulary Multimodal Vision) Matrix**](yolov8s_worldv2_matrix.md) (`yolov8s_worldv2_matrix.json`)
- 📄 [**AI4Bharat INCLUDE 263-Sign Video LSTM Matrix**](include_no_cnn_lstm_matrix.md) (`include_no_cnn_lstm_matrix.json`)