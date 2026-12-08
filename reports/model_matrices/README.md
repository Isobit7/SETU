# SETU — Model Evaluation Matrices & Parameter Catalog

> **Canonical Path:** `reports/evaluation_matrices/`  
> **Total Models Listed:** 28  
> **Last Synchronized:** 2026-12-07T18:55:20.419441+00:00  
> **Auto-Update Guarantee:** Automatically scans `models/weights/` whenever models are trained, updated, or removed.

---

## 1. Executive Model Comparison Matrix

| Model Name | Task / Domain | Architecture | Total Params | Weights / Biases | Learning Rate | Accuracy / F1 | Latency | Detail Link |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Amrita 53-Class Conv1D+BiLSTM+Attention Phrase Model** | Dynamic Continuous ISL Conversational Phrases (53 Classes) | Residual Conv1D + 2-Layer BiLSTM + Attention (316->192->53) | `2,262,933` | `2,223,072` / `34,106` | `0.0014` | **93.20%** | `11.175 ms` | [View Matrix](amrita_isl_phrase_bilstm_matrix.md) |
| **Facial Expression Meaning-Shift ONNX Edge Model** | Browser/CPU Edge ONNX Facial Meaning Classifier (6-Class) | ONNX Runtime Graph (84->320->128->6) | `487,022` | `483,560` / `3,462` | `0.002` | **61.90%** | `0.106 ms` | [View Matrix](facial_expression_matrix.md) |
| **Facial Expression Meaning-Shift ResMLP (6-Class)** | Facial Non-Manual Meaning Shift (Neutral, Question, Polite, Negate, Urgent, Unwell) | Standardized 2-Block Residual MLP (84->320->128->6) | `487,028` | `479,936` / `3,462` | `0.002` | **61.90%** | `0.106 ms` | [View Matrix](facial_expression_mlp_matrix.md) |
| **Facial Expression Meaning-Shift Vision ONNX Model** | Edge ONNX RGB Face Crop Meaning-Shift Classification (6-Class) | ONNX Runtime Graph (EfficientNet-B0, 160x160x3 RGB -> 6) | `3,994,232` | `3,984,886` / `9,346` | `0.00035` | **79.85%** | `5.061 ms` | [View Matrix](facial_expression_vision_onnx_matrix.md) |
| **Facial Expression Meaning-Shift Vision Net (EfficientNet-B0)** | Multimodal RGB Face Crop Meaning-Shift Classification (6-Class) | EfficientNet-B0 Vision Backbone (160x160x3 RGB -> 6) | `4,057,305` | `3,984,880` / `30,354` | `0.00035` | **79.85%** | `24.602 ms` | [View Matrix](facial_expression_vision_matrix.md) |
| **HuggingFace ISL 26-Class Benchmark MLP** | Benchmark Alphabet Recognition (A–Z) | 3-Layer BatchNorm MLP | `26,972` | `26,176` / `410` | `0.001` | **94.39%** | `0.16 ms` | [View Matrix](hf_isl_26class_mlp_matrix.md) |
| **SETU Master 53-Class Dynamic Phrase ConvBiLSTM** | Unified Dynamic Phrase Backbone (53 Classes + Resting Gate) | Residual Conv1D + 2-Layer BiLSTM + Attention (316->192->53) | `2,262,933` | `2,223,072` / `34,106` | `0.0014` | **93.20%** | `13.064 ms` | [View Matrix](isl_dynamic_master_bilstm_matrix.md) |
| **ISL 8-Class Hindi Vowels ONNX Edge Model** | Edge-Optimized Indic Hindi Vowels (अ–ऐ) | ONNX Runtime Graph (126->256->128->8) | `67,976` | `67,200` / `776` | `0.001` | **96.15%** | `0.04 ms` | [View Matrix](isl_hindi_vowels_matrix.md) |
| **ISL 8-Class Hindi Vowels MLP** | Indic Devanagari Vowel Fingerspelling (अ–ऐ) | 3-Layer BatchNorm MLP (126->256->128->8) | `67,978` | `66,432` / `776` | `0.001` | **96.15%** | `0.088 ms` | [View Matrix](isl_hindi_vowels_mlp_matrix.md) |
| **SETU ISL Conversational MVP Matrix** | Core Phrase Recognition (Sub-Millisecond Baseline) | L2-Regularized Ridge Classifier Matrix | `10,119` | `10,113` / `6` | `N/A (Analytic Matrix Solver)` | **80.00%** | `0.2 ms` | [View Matrix](isl_mvp_model_matrix.md) |
| **ISL 10-Class Numerals ONNX Edge Model** | Edge-Optimized ISL Digit Recognition (0–9) | ONNX Runtime Graph (126->256->128->10) | `68,234` | `67,456` / `778` | `0.001` | **96.17%** | `0.035 ms` | [View Matrix](isl_numerals_matrix.md) |
| **ISL 10-Class Numerals MLP** | Two-Handed ISL Digit Recognition (0–9) | 3-Layer BatchNorm MLP (126->256->128->10) | `68,236` | `66,688` / `778` | `0.001` | **96.17%** | `0.122 ms` | [View Matrix](isl_numerals_mlp_matrix.md) |
| **Dynamic ISL Sequence BiLSTM + Attention** | Continuous Phrase & Greeting Recognition | 2-Layer Bidirectional LSTM + Multi-Head Attention | `964,631` | `959,560` / `5,071` | `0.001` | **91.67%** | `4.2 ms` | [View Matrix](isl_sequence_lstm_matrix.md) |
| **Qwen2.5-0.5B Small Language Model (SLM)** | Neural ISL Gloss-to-English Translation & Contextual Autocomplete | Qwen2ForCausalLM (24 Layers, 14 Attention Heads, RoPE) | `494,032,768` | `494,005,120` / `27,648` | `1e-05` | **Fluent Grammatical English (SOV -> SVO)** | `0.0008 ms` | [View Matrix](qwen2.5_0.5b_matrix.md) |
| **RealSign 26-Class Alphabet PyTorch MLP** | Two-Handed ISL Alphabet Recognition (A–Z, Multi-Signer Unified) | 3-Layer BatchNorm MLP (126->208->96->26) | `70,300` | `68,736` / `794` | `0.001` | **95.39%** | `0.2 ms` | [View Matrix](realsign_26class_mlp_matrix.md) |
| **RealSign Multi-Signer ONNX Edge Model** | Edge-Optimized Two-Handed ISL Alphabet (A–Z) | ONNX Runtime Graph (126->256->128->26, 276.2 KB) | `70,298` | `69,504` / `794` | `0.001` | **95.39%** | `0.046 ms` | [View Matrix](realsign_multisigner_matrix.md) |
| **RealSign Multi-Signer 26-Class Unified Alphabet MLP** | Two-Handed ISL Alphabet Recognition (A–Z, Multi-Signer Unified) | 3-Layer BatchNorm MLP (126->256->128->26) | `70,300` | `68,736` / `794` | `0.001` | **95.39%** | `0.159 ms` | [View Matrix](realsign_multisigner_mlp_matrix.md) |
| **Unified 36-Class Static ISL ONNX Edge Model** | Edge-Optimized Static ISL Letters & Digits (A–Z, 0–9) | ONNX Runtime Graph (126->256->128->36, 281.2 KB) | `71,588` | `70,784` / `804` | `0.0025` | **94.47%** | `0.036 ms` | [View Matrix](realsign_static_36class_matrix.md) |
| **Unified 36-Class Static ISL MLP (A–Z + 0–9)** | Two-Handed Static ISL Fingerspelling & Numerals (A–Z, 0–9) | 3-Layer BatchNorm MLP (126->256->128->36) | `71,590` | `70,016` / `804` | `0.0025` | **94.47%** | `0.216 ms` | [View Matrix](realsign_static_36class_mlp_matrix.md) |
| **SETU-Graph v3 Spatial GCN + SO(3) ONNX Edge Model** | Browser Edge ONNX Unrotated 3D Static & Numerals (A–Z, 0–9) | ONNX Runtime Graph (Spatial GCN + SO(3), opset 14) | `587,239` | `583,936` / `3,303` | `N/A` | **92.01%** | `0.651 ms` | [View Matrix](setu_graph_static_36class_onnx_matrix.md) |
| **SETU-Graph v3 Spatial GCN + SO(3) Static/Numeral Disambiguator** | Unrotated 3D Static Fingerspelling & Numerals (A–Z, 0–9) | Multi-Partition Spatial GCN + Camera SO(3) Palm Basis + Twin Margin | `587,239` | `577,024` / `3,303` | `0.002` | **92.01%** | `4.021 ms` | [View Matrix](setu_graph_static_36class_matrix.md) |
| **SETU Pose-to-LLM Temporal Q-Former + Qwen2.5-0.5B LoRA** | Pose-Trajectory & Facial NMM Grounded ISL-to-English Translation | 2-Layer Q-Former Resampler (224->256->896) + Rank-16 Qwen2.5 LoRA | `0` | `0` / `0` | `0.00015` | **N/A** | `5.023 ms` | [View Matrix](setu_pose_qwen_lora_matrix.md) |
| **SETU Causal SlowFast Conformer-CTC (A–Z, 0–9 + All Dynamic Words)** | Continuous Co-Articulated ISL Sequence & Word Recognition | SlowFast Spatial GCN + TCN + 4-Layer Causal Conformer-CTC | `4,188,814` | `4,159,344` / `22,558` | `0.0008` | **79.57%** | `15.6 ms` | [View Matrix](setu_unified_conformer_ctc_matrix.md) |
| **SETU Consolidated Unified Master Model (Static 36 + Dynamic 287)** | Unified Continuous ISL Recognition (A-Z + 0-9 + 287 Dynamic Signs) | UnifiedMasterModule (MoE 36 MLP + Conv1D-BiLSTM 53 + INCLUDE LSTM 263) | `10,203,859` | `10,136,576` / `59,916` | `N/A` | **N/A** | `5.734 ms` | [View Matrix](setu_unified_master_matrix.md) |
| **SETU Unified Static MoE ONNX Edge Model** | Edge-Optimized Merged Static ISL Letters & Digits (A–Z, 0–9) | ONNX Runtime Graph (UnifiedStaticMoE, opset 14) | `695,343` | `690,276` / `5,067` | `0.002` | **94.50%** | `0.376 ms` | [View Matrix](setu_unified_static_moe_matrix.md) |
| **SETU Unified Static MoE 36-Class MLP (A–Z + 0–9)** | Two-Handed Static ISL Fingerspelling & Numerals Mixture-of-Experts (A–Z, 0–9) | UnifiedStaticMoE (26-cls & 10-cls Experts + Joint 36-cls Head + Domain Router) | `695,351` | `688,672` / `5,067` | `0.002` | **94.50%** | `4.895 ms` | [View Matrix](setu_unified_static_moe_mlp_matrix.md) |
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
- 📄 [**Facial Expression Meaning-Shift ONNX Edge Model Matrix**](facial_expression_matrix.md) (`facial_expression_matrix.json`)
- 📄 [**Facial Expression Meaning-Shift ResMLP (6-Class) Matrix**](facial_expression_mlp_matrix.md) (`facial_expression_mlp_matrix.json`)
- 📄 [**Facial Expression Meaning-Shift Vision ONNX Model Matrix**](facial_expression_vision_onnx_matrix.md) (`facial_expression_vision_onnx_matrix.json`)
- 📄 [**Facial Expression Meaning-Shift Vision Net (EfficientNet-B0) Matrix**](facial_expression_vision_matrix.md) (`facial_expression_vision_matrix.json`)
- 📄 [**HuggingFace ISL 26-Class Benchmark MLP Matrix**](hf_isl_26class_mlp_matrix.md) (`hf_isl_26class_mlp_matrix.json`)
- 📄 [**SETU Master 53-Class Dynamic Phrase ConvBiLSTM Matrix**](isl_dynamic_master_bilstm_matrix.md) (`isl_dynamic_master_bilstm_matrix.json`)
- 📄 [**ISL 8-Class Hindi Vowels ONNX Edge Model Matrix**](isl_hindi_vowels_matrix.md) (`isl_hindi_vowels_matrix.json`)
- 📄 [**ISL 8-Class Hindi Vowels MLP Matrix**](isl_hindi_vowels_mlp_matrix.md) (`isl_hindi_vowels_mlp_matrix.json`)
- 📄 [**SETU ISL Conversational MVP Matrix Matrix**](isl_mvp_model_matrix.md) (`isl_mvp_model_matrix.json`)
- 📄 [**ISL 10-Class Numerals ONNX Edge Model Matrix**](isl_numerals_matrix.md) (`isl_numerals_matrix.json`)
- 📄 [**ISL 10-Class Numerals MLP Matrix**](isl_numerals_mlp_matrix.md) (`isl_numerals_mlp_matrix.json`)
- 📄 [**Dynamic ISL Sequence BiLSTM + Attention Matrix**](isl_sequence_lstm_matrix.md) (`isl_sequence_lstm_matrix.json`)
- 📄 [**Qwen2.5-0.5B Small Language Model (SLM) Matrix**](qwen2.5_0.5b_matrix.md) (`qwen2.5_0.5b_matrix.json`)
- 📄 [**RealSign 26-Class Alphabet PyTorch MLP Matrix**](realsign_26class_mlp_matrix.md) (`realsign_26class_mlp_matrix.json`)
- 📄 [**RealSign Multi-Signer ONNX Edge Model Matrix**](realsign_multisigner_matrix.md) (`realsign_multisigner_matrix.json`)
- 📄 [**RealSign Multi-Signer 26-Class Unified Alphabet MLP Matrix**](realsign_multisigner_mlp_matrix.md) (`realsign_multisigner_mlp_matrix.json`)
- 📄 [**Unified 36-Class Static ISL ONNX Edge Model Matrix**](realsign_static_36class_matrix.md) (`realsign_static_36class_matrix.json`)
- 📄 [**Unified 36-Class Static ISL MLP (A–Z + 0–9) Matrix**](realsign_static_36class_mlp_matrix.md) (`realsign_static_36class_mlp_matrix.json`)
- 📄 [**SETU-Graph v3 Spatial GCN + SO(3) ONNX Edge Model Matrix**](setu_graph_static_36class_onnx_matrix.md) (`setu_graph_static_36class_onnx_matrix.json`)
- 📄 [**SETU-Graph v3 Spatial GCN + SO(3) Static/Numeral Disambiguator Matrix**](setu_graph_static_36class_matrix.md) (`setu_graph_static_36class_matrix.json`)
- 📄 [**SETU Pose-to-LLM Temporal Q-Former + Qwen2.5-0.5B LoRA Matrix**](setu_pose_qwen_lora_matrix.md) (`setu_pose_qwen_lora_matrix.json`)
- 📄 [**SETU Causal SlowFast Conformer-CTC (A–Z, 0–9 + All Dynamic Words) Matrix**](setu_unified_conformer_ctc_matrix.md) (`setu_unified_conformer_ctc_matrix.json`)
- 📄 [**SETU Consolidated Unified Master Model (Static 36 + Dynamic 287) Matrix**](setu_unified_master_matrix.md) (`setu_unified_master_matrix.json`)
- 📄 [**SETU Unified Static MoE ONNX Edge Model Matrix**](setu_unified_static_moe_matrix.md) (`setu_unified_static_moe_matrix.json`)
- 📄 [**SETU Unified Static MoE 36-Class MLP (A–Z + 0–9) Matrix**](setu_unified_static_moe_mlp_matrix.md) (`setu_unified_static_moe_mlp_matrix.json`)
- 📄 [**YOLO-World v2 Small (Open-Vocabulary Multimodal Vision) Matrix**](yolov8s_worldv2_matrix.md) (`yolov8s_worldv2_matrix.json`)
- 📄 [**AI4Bharat INCLUDE 263-Sign Video LSTM Matrix**](include_no_cnn_lstm_matrix.md) (`include_no_cnn_lstm_matrix.json`)