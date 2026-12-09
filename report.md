# SETU — Bidirectional Indian Sign Language (ISL) Recognition & Synthesis System
## Comprehensive Engineering, Performance, Usability & Visual Evaluation Report

**Project:** SETU (Sign-to-Speech & Text-to-Sign Bidirectional Communication Platform)  
**Active Architecture:** 6-Model Unified Inference Suite (`setu_unified_master.pth`, `facial_expression_mlp.pth`, `facial_expression_vision.pth`, `facial_expression_vision.onnx`, `isl_mvp_model.npz`, `yolov8s-worldv2.pt`) + Lazy NLP (`qwen_0.5b/`)  
**Hardware Verification Environment:** NVIDIA GeForce RTX 3050 6GB Laptop GPU · Python `.venv` (PyTorch + ONNX Runtime + MediaPipe Holistic) · React 19 + Vite Frontend  
**Date:** December 8, 2026

---

## 1. Executive Summary

SETU is a real-time bidirectional assistive communication platform bridging Indian Sign Language (ISL) signers and non-signers across **6 languages** (**English, हिन्दी Hindi, தமிழ் Tamil, తెలుగు Telugu, ಕನ್ನಡ Kannada, and മലയാളം Malayalam**). Following architectural consolidation to eliminate multi-model startup bloat and legacy graph/CTC regressions, the active production runtime uses **6 focused model weight files** backed by MediaPipe Holistic 543-keypoint feature extraction, real-time kinetic-energy gating, facial Non-Manual Marker (NMM) grammatical intention detection, an Indic SOV-to-SVO NLP engine, and a rigged 3D **HumanForge** reverse synthesis avatar with deterministic A–Z fingerspelling fallback.

| Subsystem / Active Weight File | Size (MB) | Role in Production Pipeline | Measured Performance Summary |
| :--- | :---: | :--- | :--- |
| **`setu_unified_master.pth`** *(Unified Static + Dynamic Master)* | `39.01` | **Static Head (`UnifiedStaticMoE`):** 36-class (`A–Z`, `0–9`) 126-D dual-hand classifier.<br>**Dynamic Head (`AmritaTemporalConvBiLSTM` + INCLUDE 263):** 20×316 spatio-temporal phrase classifier (`287` unified phrases; `53` benchmarked held-out Amrita classes). | **Static (`n=7,858`):** `94.50%` Acc, `91.53%` Macro F1.<br>**Dynamic (`n=104`):** `89.42%` Acc (`93.20%` signed test), `98.08%` Top-3, `89.82%` Macro F1. |
| **`facial_expression_mlp.pth`** | `1.87` | 84-D ARKit/FACS geometric residual MLP for real-time 6-class NMM grammar shift & head nod/shake triggers. | `61.90%` Acc, `59.15%` Macro F1 (`n=7,288`); `2.22 ms` mean latency (`449.9 FPS`). |
| **`facial_expression_vision.pth`** | `15.59` | EfficientNet-B0 (ViT-distilled) PyTorch vision checkpoint for `160×160` RGB facial crop refinement. | `79.69%` Acc, `76.09%` Macro F1 (`n=8,303`); `83.67%` calibrated multimodal fusion (`n=600`). |
| **`facial_expression_vision.onnx`** | `15.32` | Production ONNX Runtime & browser Edge-Offline deployment artifact for facial NMM vision branch. | Identical graph accuracy (`79.69%` Acc / `76.09%` Macro F1); `15,683.04 KB` footprint. |
| **`isl_mvp_model.npz`** | `0.04` | Legacy static centroid fallback / deterministic server startup dependency. | `0.04 MB` lightweight lookup; guarantees startup safety under fallback modes. |
| **`yolov8s-worldv2.pt`** | `24.72` | Open-vocabulary object & assistive context verification in camera scene. | Conditional background object grounding; zero overhead during normal pure-signing frames. |
| **`qwen_0.5b/`** *(Lazy NLP Dir)* | `953.28` | Optional lazy-loaded local Qwen2.5-0.5B weights for complex English fluency rewrite. | Primary rule/lexicon Indic translator runs in `0.12 ms` (`8,175.9 ops/sec`) without waking LLM. |

> [!NOTE]
> Legacy Graph V3 (`static_graph_v3_adapter`) and Conformer-CTC weights remain archived in `models/archive/` and are guarded behind `has_graph_pipeline` in `backend/app/websocket/ws_frame.py` (L1054–1069) so they incur zero memory or latency overhead in the 6-model runtime.

---

## 2. System, Neural & Behavioral Architecture

### 2.1 End-to-End 6-Model System Architecture

Frames captured at `640×480` via browser WebRTC flow over a persistent WebSocket (`/ws/recognize`) through a One-Euro Landmark Smoother and CLAHE low-light enhancer before MediaPipe extracts `126-D` bimanual hand vectors, `20×316-D` velocity-augmented temporal sequences, and `84-D` ARKit blendshape vectors. A kinetic-energy gate dynamically separates static alphabet holds from multi-frame dynamic phrases, feeds a debouncer + head-gesture controller, and streams bilingual/6-language predictions back to the live canvas HUD.

![SETU Complete System Architecture](docs/report_assets/fig01_system_architecture.png)

### 2.2 Unified Neural Model Architecture Breakdown

`setu_unified_master.pth` unifies the static and dynamic branches inside a single versioned checkpoint, complemented by the dual-branch Facial NMM Ensemble:

1. **`UnifiedStaticMoE` (36 Static Classes: `A–Z`, `0–9`):** Splits wrist-normalized `126-D` bimanual coordinates into specialized **Alpha Expert (`256→128→26`)** and **Numeral Expert (`256→128→10`)** towers combined via a **Domain Router (`192→96→2`)** and **Joint Head (`384→192→36`)** with temperature scaling (`T=1.78`) and a two-hand structural lock that suppresses single-hand numeral false positives on bimanual letters.
2. **`AmritaTemporalConvBiLSTM` + INCLUDE 263 Unified Vocabulary (`287` Unique Dynamic Phrases):** Consumes a `20×316` tensor (`158-D` spatial coordinates + `158-D` finite-difference inter-frame velocities `/dt`), runs multi-scale residual 1D temporal convolutions with LayerNorm, passes sequences into a 2-layer bidirectional LSTM (`hidden=160`, `320-D` contextual output) with temporal attention + max pooling, and enforces de-collision mapping across the `29` lexical classes shared between Amrita and INCLUDE 263.
3. **Facial NMM Meaning-Shift Ensemble:** Combines the `84-D ResMLP` (`320→128→6`, neutral-calibrated) with `EfficientNet-B0` (`160×160` RGB crop distilled from ViT) to output 6 grammatical intent states (`neutral`, `question_surprise`, `happy_polite`, `angry_negation`, `distress_pain`, `sad_unwell`).

![SETU Unified Neural Architecture Breakdown](docs/report_assets/fig02_model_architecture.png)

### 2.3 End-to-End Activity Diagram

The runtime activity graph traces the full user and system lifecycle from camera initialization and permission error handling (`Camera Unavailable`) through active landmark tracking (`No Hand`, `Kinetic Energy` hold vs. stroke branching, `Confidence >= Threshold` disambiguation, `Head Nod` commit / `Head Shake` undo, 6-language TTS, and Reverse `Text-to-Sign` 3D avatar synthesis).

![SETU End-to-End Activity Diagram](docs/report_assets/fig03_activity_diagram.png)

---

## 3. Documented Test Procedures

To guarantee reproducibility and prevent data leakage or optimistic reporting on imbalanced benchmarks, all quantitative results in Section 4 were measured directly against the workspace weights in `models/weights/` and serialized into [`measured_benchmarks.json`](docs/report_assets/measured_benchmarks.json) and [`training_curves.json`](docs/report_assets/training_curves.json) using four documented protocols:

1. **Held-Out Classification Evaluation (Static 36-Class, Dynamic 53-Class, Facial 6-Class):**
   - **Static (`UnifiedStaticMoE`):** Evaluated on the unified held-out test split of `n = 7,858` landmark samples aggregated across 6 source corpora (`realsign`, `isl_master`, `static_isl`, `hf_isl`, `isl_numerals`, `setu_custom`). Computes Overall Accuracy, Per-Class Precision/Recall/F1, **Macro-Average** Precision/Recall/F1, **Weighted** Precision/Recall/F1, and the `36×36` confusion matrix.
   - **Dynamic (`AmritaTemporalConvBiLSTM`):** Evaluated on the held-out test split of `isl_dynamic_master_53class.npz` (`n = 104` held-out multi-frame sequences spanning `53` active phrase & `no_sign` classes). Reports Top-1 Accuracy, Top-3 Accuracy, **Macro-Average** Precision/Recall/F1, and the `53×53` confusion matrix, cross-referenced with active-trimmed (`95.15%`) and OOD `no_sign` (`100.0%`) checks in [`isl_dynamic_master_evaluation_report.json`](reports/isl_dynamic_master_evaluation_report.json).
   - **Facial Expression NMM:** Evaluated separately for the geometric `84-D MLP` (`n = 7,288` balanced/imbalanced landmarks test split) and `EfficientNet-B0 ONNX` (`n = 8,303` images across RAF-DB `3,068` and AffectNet `5,235`), plus multimodal calibrated late fusion on `600` held-out paired samples.
2. **Class- & Source-Imbalance Evaluation Protocol (Why Macro-Average Metrics Are Mandatory):**
   - Standard overall accuracy hides minority-class collapse when datasets are skewed: e.g., `realsign` (`4,765` samples) is `42.5×` larger than `setu_custom` (`112` samples); `0–9` numerals represent only `~27–31` test samples per digit vs. `~212–318` per letter; and Facial `happy_polite` (`2,194` images) is `3.1×` larger than `distress_pain` (`709`).
   - Therefore, **Macro-Average Precision, Macro-Average Recall, and Macro-Average F1** (equal weight $1/C$ per class regardless of support size) are reported alongside Overall Accuracy and Weighted F1 on every benchmark.
3. **Training & Validation Convergence Reproduction (Non-Destructive):**
   - Clean epoch-by-epoch convergence curves (`train_loss`, `val_loss`, `train_acc`, `val_acc`) were recorded on official train/validation splits (`30` epochs for Static MoE, `50` epochs for Dynamic BiLSTM, `35` epochs for Facial MLP) without overwriting `models/weights/`.
4. **Latency & End-to-End Frame Rate (FPS) Profiling:**
   - Isolated module latencies (`mean`, `p50`, `p95`, and inverse throughput `FPS`) were measured across `100` warm iterations after CUDA warm-up on both CPU and `RTX 3050` CUDA.
   - Full end-to-end throughput was profiled across `30` consecutive video frames decoded from an unseen validation video (`data/raw/NOT TRAINED/sign project/1.bird/0403(77).mp4`) passing sequentially through OpenCV frame prep, MediaPipe `HolisticLandmarkerWrapper`, `UnifiedMasterClassifier`, and `IndicTransformer` 6-language translation.

---

## 4. Quantitative Performance Evaluation

### 4.1 Overall Benchmark Summary Across All Evaluated Models

| Model Branch | Test Split Size ($n$) | Classes ($C$) | Overall Accuracy | Macro Precision | Macro Recall | **Macro F1** | Weighted F1 | Top-3 / Fusion Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Static `UnifiedStaticMoE`** | `7,858` | `36` (`A–Z, 0–9`) | **94.50%** | `90.45%` | `94.73%` | **91.53%** | `94.73%` | Macro F1 `2.97` pts below Acc due to small-support numeral classes |
| **Dynamic `AmritaConvBiLSTM`** | `104` | `53` (`52+no_sign`) | **89.42%** | `92.77%` | `89.94%` | **89.82%** | `89.21%` | **98.08% Top-3** (`93.20%` signed test, `95.15%` active-trimmed) |
| **Facial NMM `84-D MLP`** | `7,288` | `6` Intents | `61.90%` | `59.55%` *(macro)* | `58.91%` *(macro)* | **59.15%** | `61.98%` | `2.22 ms` geometric branch for zero-lag blendshapes |
| **Facial NMM `EffNet-B0 ONNX`** | `8,303` | `6` Intents | **79.69%** | `76.43%` | `76.02%` | **76.09%** | `79.61%` | `80.44%` ViT-distilled run; **`83.67%` Multimodal Fusion** (`n=600`) |

### 4.2 Static 36-Class Model Breakdown & Source Imbalance Analysis

Because `UnifiedStaticMoE` aggregates six heterogeneous data sources with uneven class distributions, **per-source** and **per-class** audits reveal exactly where precision drops relative to recall:

| Source Corpus | Test Samples ($n$) | Source Share (%) | Accuracy | Macro Precision | Macro Recall | **Macro F1** | Key Characteristic |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `realsign` | `4,765` | `60.6%` | `94.67%` | `78.95%` | `76.66%` | `77.51%` | Dominates test support; mainly single/two-hand A–Z |
| `isl_master` | `1,445` | `18.4%` | **96.40%** | `86.81%` | `86.50%` | `86.59%` | Cleanest canonical two-handed ISL alphabet coverage |
| `static_isl` | `750` | `9.5%` | `88.53%` | `70.33%` | `67.50%` | `68.69%` | Diverse lighting & occlusion angles |
| `hf_isl` | `499` | `6.4%` | `95.59%` | `88.06%` | `88.12%` | **87.95%** | Balanced external alphabet subset |
| `isl_numerals` | `287` | `3.7%` | `96.17%` | `69.69%` | `68.70%` | `69.13%` | High digit accuracy but minor cross-domain drift into letters |
| `setu_custom` | `112` | `1.4%` | `93.75%` | `77.75%` | `81.25%` | `77.86%` | Live user-webcam calibration set (`T=1.78`) |

**Per-Class Extremes & Dominant Confusion Pairs (`n=7,858`):**
- **Top-5 Performing Classes (F1):** `A` (`99.04%`, $n=313$), `Z` (`98.59%`, $n=280$), `K` (`98.58%`, $n=318$), `L` (`98.54%`, $n=308$), `D` (`98.41%`, $n=283$).
- **Lowest-5 Performing Classes (F1):** `9` (`49.57%` F1 — `33.33%` Precision / `96.67%` Recall, $n=30$), `0` (`54.39%` F1 — `37.35%` Precision / `100.0%` Recall, $n=31$), `2` (`80.00%`, $n=27$), `5` (`83.58%`, $n=29$), `V` (`84.15%`, $n=212$).
- **Top Misclassification Pairs:** `Q → 9` (`50` errors), `S → 0` (`42` errors), `V → F` (`40` errors), `M → N` (`17` errors), `N → H` (`15` errors). Notice that **`9` and `0` exhibit near-100% recall (`96.7%` and `100.0%`) but low precision (`33.3%` and `37.4%`)** because two-handed fingerspelled `Q` and `S` partially occlude the secondary hand in wild views (`letter_to_digit = 143` vs `digit_to_letter = 4`). This directly motivated the **Runtime Two-Hand Structural Lock** and **Top-2 Disambiguation UI** evaluated in Section 6.

![Static 36-Class Confusion Matrix](docs/report_assets/fig06_confusion_matrix_static_36.png)

### 4.3 Dynamic 53-Class Model Breakdown & Small-Sample Audit

Evaluated on `n = 104` held-out clips across `53` classes (`1–3` test sequences per class), `AmritaTemporalConvBiLSTM` achieves **`89.42%` Top-1 Accuracy**, **`98.08%` Top-3 Accuracy**, **`92.77%` Macro Precision**, **`89.94%` Macro Recall**, and **`89.82%` Macro F1**:
- **38 of 53 classes** achieved **`100.0%` (`1.00`) F1-score** on the held-out test split.
- **Zero-support classes:** `0` (`all 53` classes have test support).
- **Primary Remaining Confusions (`1` clip each, exaggerated by `n=2–3` per-class denominators):** `tomorrow → eat`, `teeth → sorry`, `sit → fish`, `nose → eat`, `good_morning → hello`, `bad → angry`, `angry → brother`, `no_sign → hello/today`. In practice, `98.08%` Top-3 accuracy shows the true sign sits inside the Top-3 candidate distribution in `102/104` cases, which the UI resolves through Top-2 Disambiguation and context-aware phrase filtering.

![Dynamic 53-Class Confusion Matrix](docs/report_assets/fig07_confusion_matrix_dynamic_53.png)

### 4.4 Facial Expression NMM Ensemble (Balanced vs. Imbalanced Performance)

| Facial NMM Intent Class | 84-D MLP ($n=7,288$) P / R / F1 (Support) | Vision EffNet-B0 ONNX ($n=8,303$) P / R / F1 (Support) | Downstream Grammar Role in SETU |
| :--- | :--- | :--- | :--- |
| `neutral` | `55.67%` / `62.99%` / **`59.10%`** (`1,505`) | `85.66%` / `83.75%` / **`84.70%`** (`1,705`) | Standard declarative SVO phrasing |
| `question_surprise` | `59.26%` / `58.68%` / **`58.97%`** (`1,118`) | `74.81%` / `69.22%` / **`71.90%`** (`1,137`) | Appends `?` & interrogative prosody |
| `happy_polite` | `80.86%` / `82.53%` / **`81.69%`** (`1,746`) | `95.11%` / `90.47%` / **`92.74%`** (`2,194`) | Softens requests with polite modifiers (`Please`) |
| `angry_negation` | `58.11%` / `54.89%` / **`56.46%`** (`1,175`) | `72.34%` / `83.38%` / **`77.47%`** (`1,462`) | Triggers grammatical negation (`NOT`) |
| `distress_pain` | `51.31%` / `47.70%` / **`49.44%`** (`696`) | `62.66%` / `56.56%` / **`59.45%`** (`709`) | Escalates urgent medical intent framing |
| `sad_unwell` | `52.08%` / `46.66%` / **`49.22%`** (`1,048`) | `68.00%` / `72.72%` / **`70.28%`** (`1,096`) | Adds empathetic/health-status context |
| **Overall / Macro Avg** | Acc **`61.90%`** · Macro F1 **`59.15%`** | Acc **`79.69%`** · Macro F1 **`76.09%`** | Multimodal Calibrated Fusion: **`83.67%`** (`n=600`) |

Per-source Vision ONNX breakdown: `RAF-DB` (`3,068` test samples) = `81.98%` Acc / `76.40%` Macro F1; `AffectNet` (`5,235` test samples) = `78.36%` Acc / `75.58%` Macro F1. Class imbalance lowers `distress_pain` F1 (`59.45%`) relative to majority `happy_polite` (`92.74%`), making Macro F1 (`76.09%`) the honest measure over Overall Accuracy (`79.69%`).

![Facial NMM 6-Class Confusion Matrix](docs/report_assets/fig08_confusion_matrix_facial_6.png)

### 4.5 Class-Wise & Source-Wise Comparative Evaluation Charts

![Class-Wise Evaluation Results](docs/report_assets/fig09_classwise_evaluation_results.png)

### 4.6 Training & Validation Accuracy / Loss Curves

Non-destructive epoch-by-epoch convergence profiles verify monotonic optimization across all three neural heads:
- **Static 36-Class MoE (`30` epochs):** Train Loss `2.0220 → 0.3879`, Val Loss `1.6078 → 0.3571`; Train Acc `49.04% → 92.66%`, Val Acc `51.26% → 88.80%` (best epoch `30`).
- **Dynamic 53-Class BiLSTM (`50` epochs):** Train Loss `2.8815 → 0.4751`, Val Loss `2.2118 → 0.8629`; Train Acc `25.58% → 99.73%`, Val Acc `43.27% → 88.46%` (peak Val Acc `90.38%` at epoch `12`, demonstrating early plateau from small dynamic sample count).
- **Facial NMM 84-D MLP (`35` epochs):** Train Loss `1.2607 → 0.9701`, Val Loss `1.1347 → 1.0594`; Train Acc `53.62% → 66.78%`, Val Acc `60.32% → 64.60%` (peak Val Acc `65.10%` at epoch `28`, explaining why image-based EfficientNet-B0 fusion is required to reach `83.67%`).

![Training and Validation Accuracy and Loss Curves](docs/report_assets/fig05_training_validation_curves.png)

---

## 5. Inference Latency & Frame Rate (FPS) Evaluation

### 5.1 Component & End-to-End Throughput Measurements

| Pipeline Component / Execution Mode | Mean Latency (ms) | Median p50 (ms) | p95 Tail (ms) | Equivalent Throughput (FPS / ops) | Primary Compute Device |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **NLP 6-Language Translation (`IndicTransformer`)** | `0.1223 ms` | `0.1247 ms` | `0.1385 ms` | **`8,175.9 ops/s`** | CPU (Python) |
| **Facial NMM (`84-D MLP`)** | `2.2228 ms` | `2.1823 ms` | `2.9307 ms` | **`449.9 FPS`** | CUDA / PyTorch |
| **Static Head (`UnifiedStaticMoE`) — CPU** | `4.2588 ms` | `4.3249 ms` | `4.8727 ms` | **`234.8 FPS`** | CPU (PyTorch) |
| **Static Head (`UnifiedStaticMoE`) — CUDA** | `13.3895 ms` | `13.0794 ms` | `15.9848 ms` | `74.7 FPS` | NVIDIA RTX 3050 |
| **Dynamic Head (`AmritaConvBiLSTM`) — CUDA** | `13.7685 ms` | `13.0511 ms` | `17.0474 ms` | **`72.6 FPS`** | NVIDIA RTX 3050 |
| **Dynamic Head (`AmritaConvBiLSTM`) — CPU** | `18.1929 ms` | `18.5714 ms` | `20.2301 ms` | `55.0 FPS` | CPU (PyTorch) |
| **Facial Multimodal Fusion (+EffNet/ViT)** | `29.9161 ms` | `29.6451 ms` | `33.0357 ms` | `33.4 FPS` | CUDA / ONNX |
| **MediaPipe Holistic Extraction (543 Landmarks)** | **`49.60 ms`** | — | — | `20.2 FPS` | CPU (MediaPipe) |
| **Full End-to-End Frame (`Holistic + Static + NLP`)** | **`54.31 ms`** | — | `58.19 ms` | **`18.4 FPS` sustained** | CPU + RTX 3050 CUDA |

### 5.2 Bottleneck Analysis

1. **Neural Heads Are Not the Bottleneck:** All three PyTorch inference heads execute cleanly between `2.22 ms` and `18.19 ms` (`55–450 FPS` theoretical rate). On single-sample batch-1 inference, CPU actually beats CUDA on `UnifiedStaticMoE` (`4.26 ms` vs `13.39 ms`) because kernel-launch synchronization dominates small MLP layers, whereas CUDA accelerates `AmritaConvBiLSTM` (`13.77 ms` vs `18.19 ms`).
2. **Real-Time Bottleneck (`MediaPipe Holistic` = `91.3%` of Frame Budget):** Feature extraction accounts for `49.60 ms` of the `54.31 ms` total frame budget, bounding full synchronous WebSocket recognition to **`18.4 FPS` sustained**. Because natural human signing strokes span `0.4s–1.8s` (`7–33` frames at `18.4 FPS`), `18.4 FPS` with a `20`-frame rolling buffer exceeds real-time conversational requirements while keeping browser Edge-ONNX mode responsive (`21.5 FPS` UI streaming cadence).

![Latency and FPS Benchmark](docs/report_assets/fig10_latency_and_fps_benchmark.png)

---

## 6. Usability Evaluation, Error Recovery & Consent Governance

### 6.1 Architectural Usability Assessment Across Four Core User Tasks

![Usability Lifecycle, Error Recovery & Consent Workflow](docs/report_assets/fig04_usability_and_consent_workflow.png)

| Usability Dimension | Implemented SETU Controls & Observed Code Paths | Interaction Friction / Edge Case & Mitigation |
| :--- | :--- | :--- |
| **1. Starting Recognition** | • Single high-contrast **`Start Camera`** action centered in the idle viewport plus bottom-bar toggle.<br>• Automatic framing guide rectangle (`Perfect Framing`) and user-configurable **Rest-Zone & Neutral Face Calibration Wizard** (`calibratedRestY` in `SettingsModal.tsx` L685).<br>• Graceful **`Camera Unavailable`** fallback banner (`NotFoundError`/`NotAllowedError`) with retry + **Reverse Text-to-Sign** / **Force browser Edge ONNX mode** (`SettingsModal.tsx` L655). | First-time users unfamiliar with rest-zone cutoffs risk holding hands too low; mitigated by live status pill prompts (`raise your hands into view`) and adjustable calibration slider. |
| **2. Understanding Output** | • Live centered prediction pill displaying canonical token + percentage match (`B · 97% match`).<br>• Real-time 6-script translation tabs (`English`, `हिन्दी`, `தமிழ்`, `తెలుగు`, `ಕನ್ನಡ`, `മലയാളം`) with green active-output dots (`IndicTransformer`).<br>• Explicit Facial NMM tag (`Neutral 92%`, `Question`, `Polite`, `Negation`) paired with **Speak** (`Web Speech API` / Neural TTS) and **All 6** controls. | Raw signers may produce uninflected SOV gloss strings (`HELLO WATER HELP`); NLP grammar transformation automatically renders fluent target phrasing (`"Hello, please help me with water."`). |
| **3. Recovering From Errors** | • **Hands-Free NMM Recovery (`ws_debouncer.py` L305–540):** `head_gesture == "nod"` deliberately commits buffered tokens; `head_gesture == "shake"` triggers **undo of the erroneous token** without reaching for the keyboard.<br>• **Spatial Top-2 Disambiguation (`DisambiguationOverlay.tsx`):** When top candidates collide (`Q/9`, `S/0`, `V/F`, low confidence `< threshold`), Left/Right hover boxes let the user point an index finger or click the intended sign.<br>• **Manual Undo:** Dedicated **`Back` (`Backspace`)** and **`Clear`** toolbar actions plus Word Break (`Space`). | Ambiguous strokes under rapid lighting changes trigger transient ties; dual-mode recovery (fingertip reticle + click + head-shake undo) avoids forcing manual re-typing of the entire sentence. |
| **4. Reverse Pathway (`Text-to-Sign`)** | • One-click top navbar switch (`Text to Sign`).<br>• Supports typed text **and microphone voice input** routed through `/api/v1/nlp/to-gloss` (`nlp.py` L255) to strip stopwords/fillers and re-order SVO → SOV.<br>• Drives the rigged **3D HumanForge Avatar** (`0.5x–1.5x` speed pills, `Replay` / `< >` step navigation, `Clear`).<br>• **Unsupported Word Fallback:** Arbitrary out-of-vocabulary English words automatically decompose into highlighted **letter-by-letter A–Z fingerspelling sequence** (`Q U A N T U M ...`). | Regional proper nouns, brand names, or technical terms (`QUANTUM`, `XYLOPHONE`, `ALGORITHM`) are not in the 287-sign pose library; deterministic fingerspelling preserves 100% communicative completeness without dead-end errors. |

### 6.2 Privacy, Personal Recording Safeguards & Consent Controls (Implemented in Code)

SETU enforces **privacy-by-architecture** for active learning feedback and participant testing:
1. **Opt-In By Default (`feedbackConsent = false`):** In `frontend/src/components/SettingsModal.tsx` (L114, L667–680), the `"Improve AI with corrections"` toggle defaults strictly to **OFF (`false`)**. Disambiguation clicks and corrections never transmit data to storage unless the participant explicitly flips this toggle.
2. **Server-Side Consent Enforcement (`backend/app/api/endpoints/dataset.py` L302–342):** Even if invoked directly via REST, `POST /api/v1/dataset/feedback` validates `if not payload.user_consent: return {"success": False, "message": "User consent required..."}`.
3. **Zero Raw Webcam Video or Face Images Archived:** The active-learning persistence payload (`fb_<LABEL>_<timestamp>.npz` inside `data/processed/feedback/`) stores **only anonymized `126-D` float32 MediaPipe hand landmark coordinates**, target `label`, `predicted_label`, `source`, and an ISO timestamp. **Zero RGB camera frames, zero audio recordings, and zero facial biometric crops are ever written to disk during live sessions.**

### 6.3 Target Sign-Language Participant Study & Volunteer Protocol *(Proposed Evaluation Plan — Not Yet Administered to Human Subjects)*

> [!IMPORTANT]
> **Methodological Honesty Notice:** All metrics in Sections 4–5 and UI screenshots in Section 7 were directly executed and verified against the SETU software codebase and held-out datasets. **No external human-participant usability trial has been conducted yet.** The following protocol defines the standardized methodology prepared for target Deaf/Hard-of-Hearing evaluation.

- **Target Participant Sampling Strategy:**
  - **Primary Cohort ($n = 15\text{–}20$):** Native or fluent ISL signers from regional Deaf associations and special-education institutes (mixed signing handedness, skin tones, and age `18–55`).
  - **Secondary Cohort ($n = 10$):** Hearing novices / healthcare & front-desk staff evaluating `Text-to-Sign` reverse comprehension and UI learnability.
- **Structured Task Battery (5 Unassisted Tasks):**
  1. Launch camera, verify framing, and run Rest-Zone Calibration (*Target: 100% completion in `< 30 s`*).
  2. Sign a 4-word static+dynamic sequence + switch output language to Tamil/Hindi + trigger Speech output.
  3. Intentionally induce a misrecognition (e.g., `Q` vs `9`) and recover via either Top-2 Disambiguation, Head Shake Undo, or `Back` button.
  4. Switch to `Text to Sign`, submit an out-of-vocabulary word alongside known greetings, and read back the 3D avatar + fingerspelling sequence.
  5. Inspect Settings consent toggle and cleanly stop the camera / review rolling `Records & Tools` transcript.
- **Quantitative Usability Instruments:** Task Completion Rate (%), Time-to-Recover from Error (s), System Usability Scale (**SUS**, 0–100 target $\ge 75$), NASA-TLX cognitive workload index, and open-ended cultural/grammatical appropriateness feedback on NMM facial shifts.
- **Volunteer Information Sheet & Informed Consent Governance:**
  - *Voluntary Participation & Withdrawal:* Participants receive plain-language & ISL-interpreted briefing prior to camera activation and may stop or pause at any moment (`Stop Camera` button immediately releases `MediaStream` tracks and clears buffers).
  - *Personal Recording Handling:* By default (`feedbackConsent = OFF`), session processing runs **ephemerally in RAM** with zero disk persistence. When a participant explicitly signs optional opt-in consent, **only stripped `126-D` hand-skeleton coordinates** (`.npz`) are retained under random millisecond IDs—never raw video, face mesh portraits, or participant names.

---

## 7. Complete Visual Walkthrough — All 12 Live UI States

All 12 screenshots below were captured directly from the live React + Vite application (`http://localhost:5173`) driving real WebRTC/WebSocket/UI state transitions via automated Playwright verification.

### State 01 & State 02 — Camera Start & Camera Unavailable Recovery
| 01 · Camera Start (`Idle → Live Stream Active`) | 02 · Camera Unavailable (`Hardware / Permission Fallback`) |
| :---: | :---: |
| ![Camera Start](docs/report_assets/screenshots/01_camera_start.png) | ![Camera Unavailable](docs/report_assets/screenshots/02_camera_unavailable.png) |
| Top badge reads `Camera active — begin signing inside frame` with neutral NMM indicator (`92%`), framing box, and `21.5 FPS` stream telemetry. | Triggered when `getUserMedia` throws `NotFoundError` / `NotAllowedError`. Displays **`No Camera Found`**, actionable recovery guidance, **`Retry Camera`**, and one-click **`Try Text-to-Sign Instead`**. |

### State 03 & State 04 — Supported Static Sign vs. Unsupported Sign
| 03 · Supported Static Sign (`B · 97% match`) | 04 · Unsupported Sign (`Out-of-Vocabulary Gate`) |
| :---: | :---: |
| ![Supported Static Sign](docs/report_assets/screenshots/03_supported_static_sign.png) | ![Unsupported Sign](docs/report_assets/screenshots/04_unsupported_sign.png) |
| Dual-hand MediaPipe skeleton locks cleanly (`Perfect Framing — Hands Positioned`); **`B (97% match)`** commits to `SENTENCE BUFFER` and triggers live English readout `"B"`. | Bimanual frame detected cleanly, but gesture falls below OOD / vocabulary acceptance criteria. Top status warns `Unsupported gesture or out-of-vocabulary sign — not committed`, keeping Sentence Buffer untouched (`0 words`). |

### State 05 & State 06 — No Hand Detected & Dynamic Sign
| 05 · No Hand Detected (`Idle Safety`) | 06 · Dynamic Sign (`GOOD · 99% match`) |
| :---: | :---: |
| ![No Hand Detected](docs/report_assets/screenshots/05_no_hand_detected.png) | ![Dynamic Sign](docs/report_assets/screenshots/06_dynamic_sign.png) |
| When hands drop out of frame (`no_sign`, `conf=1.0`), HUD prompts `No hand detected in frame — raise your hands into view` without polluting the transcript with phantom characters. | `AmritaConvBiLSTM` detects dynamic stroke over the `20×316` temporal window, emits **`GOOD (99% match)`**, updates the Sentence Buffer, and activates all 6 language translation tabs. |

### State 07 & State 08 — Low Confidence Disambiguation & Speech Output
| 07 · Low Confidence (`34% + Top-2 Disambiguation UI`) | 08 · Speech Output (`Multi-Word Sentence + 6-Lang Audio`) |
| :---: | :---: |
| ![Low Confidence](docs/report_assets/screenshots/07_low_confidence.png) | ![Speech Output](docs/report_assets/screenshots/08_speech_output.png) |
| At `34%` confidence, top banner guides `Low confidence (34%) — hold steady or select intended sign` while Left/Right **`DisambiguationOverlay`** cards & fingertip pointer reticles appear for hands-free selection. | Multi-sign gloss **`HELLO WATER HELP`** translates into `"Hello, please help me with water."` with bottom **`Speak`** and **`All 6`** multilingual TTS controls enabled. |

### State 09 & State 10 — Text-to-Sign (Supported Gloss) vs. Unsupported Text (Fingerspelling Fallback)
| 09 · Text-to-Sign (`3D HumanForge Avatar`) | 10 · Unsupported Text (`Letter-by-Letter Fingerspelling`) |
| :---: | :---: |
| ![Text to Sign](docs/report_assets/screenshots/09_text_to_sign.png) | ![Unsupported Text](docs/report_assets/screenshots/10_unsupported_text.png) |
| Reverse pathway parses `"Hello good morning, thank you!"` into canonical tokens `[HELLO, GOOD_MORNING, THANK_YOU]` and animates the 3D avatar with `0.5x–1.5x` speed pills and `Replay` / `< >` frame controls. | Submitting technical/OOD input (`"Quantum xylophone algorithm"`) triggers automatic 25-token letter-by-letter decomposition into **`Q U A N T U M  X Y L O P H O N E  A L G O R I T H M`** rendered sequentially via A–Z 3D poses. |

### State 11 & State 12 — Stop Camera & Long-Session Persistence
| 11 · Stop Camera (`Clean Stream Release`) | 12 · Long Session (`Sustained Multi-Turn Buffer & History`) |
| :---: | :---: |
| ![Stop Camera](docs/report_assets/screenshots/11_stop_camera.png) | ![Long Session](docs/report_assets/screenshots/12_long_session.png) |
| Clicking **`Stop`** releases WebRTC video tracks immediately, switches telemetry pill to `Ready`, restores the clean **`Start Camera`** prompt, and **preserves** the user's accumulated sentence buffer & translation intact. | Demonstrates sustained multi-turn recognition (`THANK YOU NAMASTE` + `THANK YOU 97% match`) with active conversation history counter (`Records & Tools · 1`) across extended signing sessions without memory/buffer degradation. |

---

## 8. Key Engineering Takeaways & Roadmap

1. **Consolidation Achieved:** Reducing active runtime artifacts to the 6 core weight files eliminated startup graph failures while achieving **`94.50%` static accuracy (`91.53%` Macro F1)** across `7,858` test samples and **`89.42%` dynamic accuracy (`98.08%` Top-3, `89.82%` Macro F1)** on `53` benchmarked phrase classes.
2. **Dataset Imbalance Transparency:** Macro-average metrics exposed genuine sensitivity differences hidden by global accuracy—specifically two-hand-to-numeral overlap (`Q→9`, `S→0`) on low-support digits (`n=27–31`) and minority-class recall drops on facial `distress_pain` (`59.45%` F1 vs `92.74%` for `happy_polite`).
3. **Clear Real-Time Bottleneck:** Neural networks run in `2.2–18.2 ms`; future latency reductions toward `30 FPS` end-to-end should target parallelized or GPU-accelerated landmark extraction (`MediaPipe Holistic` currently consumes `49.60 ms` of the `54.31 ms` frame time).
4. **Immediate Next Milestone:** Execute the Section 6.3 IRB/consent-governed field study with `15–20` Deaf/HoH ISL signers using the `feedbackConsent`-protected workflow to gather real-world SUS scores and expand under-represented dynamic/numeral cohorts.
