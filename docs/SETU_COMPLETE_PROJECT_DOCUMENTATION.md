# Project SETU: Overall Technical Report, Journal & Research Documentation

> [!NOTE]
> **Document Standard (Strict Empirical Traceability):** Every architecture, equation, hyperparameter, dataset count, benchmark metric, confusion entry, API endpoint, test result, and system limitation documented in this file matches the verified state of the `c:\MINI PROJ-SETU` repository. Nothing is overestimated, extrapolated, or fabricated.
>
> **Companion LaTeX Manuscripts (Overleaf / `pdfLaTeX`-ready):**
> - Full Project Report: [`docs/latex/setu_project_report.tex`](latex/setu_project_report.tex)
> - IEEE Conference Paper: [`docs/latex/setu_research_paper_ieee.tex`](latex/setu_research_paper_ieee.tex)
> - Extended Journal Manuscript: [`docs/latex/setu_journal_manuscript.tex`](latex/setu_journal_manuscript.tex)

---

## Table of Contents

1. [Title Block & Formal Abstract](#title-block--formal-abstract)
2. [Chapter 1: Introduction & Research Motivation](#chapter-1-introduction--research-motivation)
3. [Chapter 2: Related Work & Benchmark Positioning](#chapter-2-related-work--benchmark-positioning)
4. [Chapter 3: Software Requirements Specification (SRS)](#chapter-3-software-requirements-specification-srs)
5. [Chapter 4: System Analysis, Actors & Use-Case Modeling](#chapter-4-system-analysis-actors--use-case-modeling)
6. [Chapter 5: Complete Architectural, Behavioral & Structural UML Diagrams](#chapter-5-complete-architectural-behavioral--structural-uml-diagrams)
7. [Chapter 6: Dataset Curation & Exact Feature Engineering Specifications](#chapter-6-dataset-curation--exact-feature-engineering-specifications)
8. [Chapter 7: Neural Model Formulations, Training Regimes & Calibration](#chapter-7-neural-model-formulations-training-regimes--calibration)
9. [Chapter 8: Formal Algorithms & Core Runtime Pseudocode](#chapter-8-formal-algorithms--core-runtime-pseudocode)
10. [Chapter 9: Full-Stack Backend, NLP, 3D Avatar, API Reference & Edge Implementation](#chapter-9-full-stack-backend-nlp-3d-avatar-api-reference--edge-implementation)
11. [Chapter 10: Complete Quantitative Evaluation, Ablations & Confusion Analysis](#chapter-10-complete-quantitative-evaluation-ablations--confusion-analysis)
12. [Chapter 11: Honest Limitations, Threats to Validity & Future Directions](#chapter-11-honest-limitations-threats-to-validity--future-directions)
13. [Chapter 12: Complete Model, Router & FastAPI Source Code Implementations (0-to-100 Reference)](#chapter-12-complete-model-router--fastapi-source-code-implementations-0-to-100-reference)
14. [Appendix A: Master Codebase & Model Artifact Inventory](#appendix-a-master-codebase--model-artifact-inventory)
15. [Appendix B: Guide for Using This Document Across Report, Journal & Research Paper Formats](#appendix-b-guide-for-using-this-document-across-report-journal--research-paper-formats)

---

## Title Block & Formal Abstract

**Proposed Manuscript Title:**
*SETU: A Unified Continuous Multi-Stream Architecture for Bidirectional Indian Sign Language Recognition, Meaning-Preserving Non-Manual Prosody Modulation, and Multilingual Avatar Translation*

### Formal Abstract

Real-time sign language assistive technologies frequently struggle outside controlled studio environments because static fingerspelling (`A–Z`), numerical digits (`0–9`), continuous dynamic signs, and non-manual facial expressions are handled by disconnected classifiers requiring manual user mode switching. **Project SETU** bridges this gap with a unified, bidirectional Indian Sign Language (ISL) translation platform built across a PyTorch/FastAPI backend and a React/Three.js/WebAssembly frontend.

On the **recognition side**, SETU introduces a single consolidated `UnifiedMasterModule` (`10,201,619` parameters, `39.01 MB`, verified `0.00e+00` maximum logit divergence against standalone sub-models) pairing:
1. **`UnifiedStaticMoE`** (`693,743` parameters), which preserves pretrained 26-class Alphabet (`69,530` params) and 10-class Numeral (`67,466` params) experts alongside a `198-D` geometric Residual Head, an in-graph Domain Router, a Static Validity Gate, deterministic two-hand physical digit lockout, and hands-free Left/Right homograph disambiguation—achieving **`94.50%`** combined accuracy across `6` test benchmarks (`1.34e-05` ONNX parity); and
2. **`AmritaHybridDynamicNet`** (`2,262,301` parameters), a dual-stream masked-kinematic Multi-Scale Dilated ResTCN + BiGRU and Positional Temporal Transformer ensemble with L2-normalized Cosine Hybrid classification covering `53` core dynamic ISL signs plus `no_sign`, fused with AI4Bharat `INCLUDELstmModel` (`263` classes, `7,245,575` params) into **`287`** deduplicated dynamic classes. Trained with GPU-vectorized augmentation, intra-active Mixup, and EMA teacher selection, `AmritaHybridDynamicNet` achieves **`93.20%`** ensemble accuracy (**`95.15%`** active-trimmed, **`94.17%`** end-to-end `predict()`, **`98.06%`** Top-3, `0.9252` Macro-F1) on held-out dynamic test clips while maintaining **`100.00%`** `no_sign` rejection across stationary holds, entry lift-to-hold transitions, and frozen dynamic clips.

Static, numerical, and dynamic branches are arbitrated continuously without manual toggles using monocular-Z-immune 2D wrist trajectory and intrinsic finger-articulation gating.

On the **linguistic and bidirectional output side**, SETU detects `6` non-manual facial intent classes (`neutral`, `question_surprise`, `happy_polite`, `angry_negation`, `distress_pain`, `sad_unwell`) via an `84-D` landmark Residual MLP (`61.90%` test accuracy on `n = 7,288`) and a `160x160` cropped `EfficientNet-B0` (`79.85%` test accuracy on `n = 8,303` held-out faces) to modulate sentence tone, interrogative inversion, and `edge-tts` neural vocal prosody without distorting core signed nouns or verbs. Subject-Object-Verb (SOV) ISL gloss streams are corrected via ISL phonological Levenshtein matching (`179` words), transformed to English via deterministic syntax rules or local `Qwen/Qwen2.5-0.5B-Instruct`, directly aligned into `5` Indian languages (**Hindi, Tamil, Telugu, Kannada, Malayalam**), optionally grounded with physical props via asynchronous `YOLOv8s-Worldv2`, and rendered in reverse (`English -> ISL`) by a photorealistic `52`-bone **HumanForge** Three.js signing avatar. We additionally document honest empirical boundaries—including per-class dynamic sample scarcity, INCLUDE's `56.24%` upstream studio domain gap, single-frame 1-hand homograph collisions, and facial affect overlap—supported by `325` passing backend `pytest` checks (`2` skipped) and `29` passing frontend `vitest` checks.

**Keywords:** *Indian Sign Language (ISL), Continuous Sign Language Recognition, Mixture-of-Experts, Temporal Convolutional Networks, Non-Manual Markers, Multilingual Indic Translation, Real-Time WebSocket Assistive Systems, 3D Signing Avatar.*

---

## Chapter 1: Introduction & Research Motivation

### 1.1 Accessibility Context & Communication Gap

Sign language users rely on synchronized manual articulation (handshape, palm orientation, spatial location, motion trajectory) paired with Non-Manual Markers (NMMs: eyebrow elevation, mouth shapes, head nods/shakes, facial affect) operating under grammar structures fundamentally distinct from spoken English. In India, Indian Sign Language (ISL) predominantly uses **Subject-Object-Verb (SOV)** syntax, clause-final Wh-interrogatives (`DOCTOR WHERE`), modal verb trailing (`WATER WANT`), **two-handed fingerspelling** for most English letters (`A, B, D, E, F, G, H, J, K, M, N, P, Q, R, S, T, W, X, Y, Z`), and predominantly **one-handed numerical digits (`0–9`)**.

### 1.2 Core Engineering & Scientific Problems Solved

Prior prototypes and single-task models in assistive sign translation exhibit five recurring failures in real-world interactive deployment:

1. **Static-vs-Dynamic Interference:** Running a dynamic temporal LSTM continuously over held static signs produces spurious word hits during entry lifts (`lap -> chest`) or natural webcam hand micro-jitter; conversely, evaluating static MLPs mid-stroke emits broken letter fragments during dynamic words.
2. **Cross-Domain Alpha-vs-Numeral Homograph Collisions (`PROB-18`):** Because 1-hand letters (`V`, `O`, `S`, `W`, `U`, `C`, `L`, `Q`) physically overlap with digits (`2`, `0`, `5`, `9`, `7`, `3`), naive unified `36`-class softmax classifiers silently absorb letters into digits or oscillate unpredictably between frames.
3. **Meaning Inversion under Facial Emotion:** Early naive affective modifiers inverted signed nouns or positive requests (e.g., turning `"CAT"` or `"I WANT WATER"` into negated clauses when the user frowned), violating semantic fidelity.
4. **Inactive Hand Slot Mean-Shift & Speed Sensitivity in Sequence Models:** Standardizing zero-padded inactive left-hand channels via global `(x - mu) / sigma` injects dense phantom bias during 1-handed signs, while raw temporal velocities scale inversely with gesture duration (`5` vs `20` frames), collapsing slow signers into `no_sign`.
5. **Monolingual Output & One-Way Pipelines:** Deaf users in India require direct regional Indic output aligned with ISL SOV structure alongside reverse text-to-sign 3D avatar synthesis rather than English-only captions.

### 1.3 Research Objectives & Scope Boundaries

- Build a **single continuous WebSocket pipeline** differentiating **Static (`A–Z`)**, **Numerical (`0–9`)**, and **Dynamic** signs from live landmarks without manual mode selection.
- Preserve **100% standalone expert parity** while fusing domains into a consolidated checkpoint (`setu_unified_master.pth`) and browser-deployable `.onnx` edge artifacts.
- Separate **lexical meaning from emotional tone/prosody** across English, 5 Indic languages, and neural TTS.
- Evaluate all modules rigorously and report **both strong gains and failure/ceiling modes** transparently for reproducible academic review.

---

## Chapter 2: Related Work & Benchmark Positioning

SETU builds directly upon and extends verified open research corpora, filter algorithms, and neural backbones present in the repository:

| Component / Corpus | Reference Origin in Repository | Scope & Strengths | Known Constraints Addressed by SETU |
|---|---|---|---|
| **AI4Bharat INCLUDE-263** | `models/pretrained/include_no_cnn_lstm.pth` ([`include.py`](../models/adapters/include.py)) | Large `263`-class ISL word vocabulary with `5`-layer `256`-D BiLSTM (`7,245,575` params) over `134-D` keypoints. | Upstream checkpoint score is `56.24%`; expects uncropped `1920x1080` studio framing (`200`-frame window), degraded under closer laptop webcams. |
| **Amrita SLR Corpus** | `data/processed/amrita_slr_sequences.npz` | `978` dynamic ISL clips spanning `49` conversational classes across train/val/test (`782 / 98 / 98`). | Initial baseline reached `80.61%` (`0.7893` F1); lacked `no_sign` rejection (`static/lift/frozen`), `namaste`, `i`, `you`, and had `afternoon/eat -> nose` confusions. |
| **RealSign Multi-Signer Static** | `realsign_landmarks_26class.npz` (`83,561`), `realsign_dualhand_126d.npz` (`21,429`) | Dense multi-signer `A–Z` landmarks including 1-hand and 2-hand ISL alphabet coverage. | Zero numeral coverage (`0–9`) and left/right asymmetries before sagittal mirroring and multi-source curation. |
| **RAF-DB + AffectNet** | `facial_expressions_84d.npz` (`36,100` vectors) & image crops (`41,510`) | Large in-the-wild facial expression benchmarks mapped into `6` functional NMM intents. | AffectNet exhibits higher cross-source noise (`57.41%` landmark MLP vs `77.10%` cropped CNN), making pain vs sadness separation challenging. |
| **1-Euro Adaptive Filter** | Casiez, Roussel, Vogel (CHI '12) ([`one_euro_filter.py`](../backend/app/services/vision/one_euro_filter.py)) | Eliminates stationary landmark jitter (`min_cutoff=1.0 Hz`) while avoiding lag on rapid swings (`beta=0.007`). | Applied cleanly with a `> 0.28` snap reset so hand swaps never smear trajectory smoothing. |

---

## Chapter 3: Software Requirements Specification (SRS)

### 3.1 Hardware & Software Operating Environment

| Category | Verified Specification |
|---|---|
| **Host OS & Runtime** | Windows (PowerShell 5.1 validated), Python `3.12.10`, Node.js + Vite `8.3.0` |
| **GPU Acceleration** | CUDA `12.1` (`PyTorch 2.5.1+cu121`), verified on `NVIDIA GeForce RTX 3050 6GB Laptop GPU`; CPU fallback supported |
| **Backend Stack** | `fastapi 0.143.3`, `uvicorn`, `pydantic`, `mediapipe 0.10.14` (`holistic_landmarker.task`, `hand_landmarker.task`), `opencv-python 5.0.0`, `numpy 2.5.4`, `scikit-learn 1.9.1`, `onnx <= 1.16.2`, `onnxruntime >= 1.17.0`, `transformers`, `edge-tts` |
| **Frontend Stack** | `react 19.2.8`, `typescript 6.0.2`, `vite 8.3.0`, `three 0.187.0`, `@mediapipe/tasks-vision 1.2.3`, `onnxruntime-web 1.31.1` |
| **Aux / Network Optionality** | Local WebSocket + PyTorch/ONNX + Indic + Rule-Syntax + HumanForge + local `Qwen/Qwen2.5-0.5B-Instruct` (`942 MiB` safetensors) + `YOLOv8s-Worldv2` (`24.72 MB`) run locally; `edge-tts` neural voices require internet access |

### 3.2 Functional Requirements (`FR`)

- **FR-1 Continuous Multi-Modal Perception:** Extract synchronized dual-hand (`21x3` each), upper-body pose (`33` landmarks), and facial mesh (`52` ARKit blendshapes + landmarks) features per incoming video frame.
- **FR-2 Mode-Free Static / Numerical / Dynamic Routing:** In `unified` mode, automatically classify stationary `A–Z`, `0–9`, or dynamic ISL phrases without manual user mode switches.
- **FR-3 False Positive Suppression:** Emit `no_sign` / `Awaiting Sign Input` when hands are resting in the lower apron, transitioning upward from the lap (`entry lift`), or frozen motionless during dynamic evaluation.
- **FR-4 Hands-Free Homograph Disambiguation:** On competing 1-hand letter/digit pairs (`V/2`, `S/0`, `O/0`, `W/5`, `U/2/5`, `C/0/9`, `L/7`, `Q/9`), present a non-blocking Left/Right overlay selectable by raising or pointing the opposite hand.
- **FR-5 Non-Manual Grammar & Meaning-Preserving Emotion:** Eyebrow raise, head nod/shake, and 6-class facial expression intents modulate punctuation, politeness, urgency, or interrogation **without inverting core lexical tokens**.
- **FR-6 Multilingual Translation & Neural TTS:** Translate committed gloss into fluent English and `5` Indic languages (`hi`, `ta`, `te`, `kn`, `ml`) and synthesize emotional MP3 audio.
- **FR-7 Multimodal Show-and-Sign:** When enabled, `YOLOv8s-Worldv2` asynchronously detects physical objects (`15` props) every 12th frame and fuses object labels with gesture tokens.
- **FR-8 Bidirectional Text-to-Sign 3D Avatar:** Convert typed English into SOV ISL gloss and play continuous interpolated `52`-bone Mixamo Three.js **HumanForge** animations with ARKit facial cues.
- **FR-9 Browser Edge Mode:** Support client-side WASM ONNX inference (`onnxruntime-web`) for static and facial models with zero frame uploads.
- **FR-10 Interactive Active Learning & Evaluation:** Inspect confusion matrices (`/api/v1/models/matrices`) and record labeled sign clips/feedback for retraining via protected dataset endpoints.

### 3.3 Non-Functional Requirements (`NFR`)

- **NFR-1 Real-Time Vision Throughput:** Low-light CLAHE enhancement uses `3x3` Gaussian blur (`< 0.3 ms` CPU overhead vs heavy bilateral filtering); client ONNX facial MLP executes at `0.106 ms` CPU latency.
- **NFR-2 Lossless Model Parity:** `UnifiedMasterModule` reproduces standalone checkpoint logits within `0.00e+00` max absolute difference; `.onnx` exports maintain `<= 1.5e-5` parity (`1.34e-05` for `UnifiedStaticMoE`).
- **NFR-3 Privacy & Transient Memory:** Video frames decoded in memory are never persisted unless explicitly submitted via `/api/v1/dataset/*`.
- **NFR-4 API Security & Rate Limiting:** Write routes (`/api/v1/dataset/record_sample`, `capture_session`, `feedback`, `retrain`, `/api/v1/models/matrices/refresh`, `/api/v1/recognize/video`) enforce constant-time `hmac.compare_digest` API key verification (`SETU_API_KEY` when configured) and sliding-window rate limiting (`_MAX_BUCKETS = 4096`).

---

## Chapter 4: System Analysis, Actors & Use-Case Modeling

### 4.1 System Actors

| Actor ID | Actor Name | Description & Responsibilities |
|---|---|---|
| **A1** | **Deaf / Hard-of-Hearing Signer** | Performs continuous static letters, numbers, dynamic signs, non-manual expressions, head nods, and physical Show-and-Sign cues in front of the webcam. |
| **A2** | **Hearing Conversational Partner** | Reads live English/Indic translations, listens to emotion-modulated Edge-TTS speech, and types English messages rendered by the 3D HumanForge avatar. |
| **A3** | **ISL Learner / Educator** | Uses Practice Studio and Edge WASM mode for private guided feedback and interactive vocabulary reference. |
| **A4** | **ML Engineer / Maintainer** | Inspects Evaluation Dashboard confusion matrices, records custom sign sequences, calibrates temperature scales, and rebuilds `UnifiedMasterModule`. |

### 4.2 Use-Case Diagram

```mermaid
flowchart LR
    A1["Actor: Deaf / HoH Signer"]
    A2["Actor: Hearing Partner"]
    A3["Actor: ISL Learner"]
    A4["Actor: ML Maintainer"]

    subgraph SETU["Project SETU System Boundary"]
        UC1["UC-1: Live Unified Sign-to-Text Streaming"]
        UC2["UC-2: Hands-Free Left/Right Disambiguation"]
        UC3["UC-3: Facial Emotion Tone & NMM Grammar"]
        UC4["UC-4: Show-and-Sign Object Grounding"]
        UC5["UC-5: Multilingual Indic + Neural TTS"]
        UC6["UC-6: Text-to-Sign 3D Avatar Playback"]
        UC7["UC-7: Guided Sign Practice & Edge ONNX"]
        UC8["UC-8: Custom Sign Recording & Evaluation"]
    end

    A1 --> UC1
    A1 --> UC2
    A1 --> UC3
    A1 --> UC4
    A2 --> UC5
    A2 --> UC6
    A3 --> UC7
    A3 --> UC6
    A4 --> UC8
    UC1 -. "includes" .-> UC3
    UC1 -. "extends on tie" .-> UC2
    UC1 -. "extends if enabled" .-> UC4
```

### 4.3 Detailed Use-Case Specifications

| UC ID | Name | Actors | Preconditions | Main Flow Summary | Exception / Alt Flows | Postconditions |
|---|---|---|---|---|---|---|
| **UC-1** | **Live Unified Sign-to-Text** | A1 | Camera granted; WS `/api/v1/ws/recognize` open in `unified` mode | Stream JPEGs -> Low-light CLAHE -> MediaPipe landmarks -> `step_unified_routing` splits Static vs Dynamic -> Debouncer + Nod/Auto commit -> `SentenceAccumulator` updates sentence buffer | Poor lighting triggers CLAHE auto-boost; resting/entry lift yields `Awaiting Sign Input` cleanly | Committed token appended & translated |
| **UC-2** | **Homograph Disambiguation** | A1 | 1-hand pose triggers `is_ambiguous` (`V/2`, `Q/9`, `S/0`, etc.) | Debouncer opens `Left / Right` card -> Signer raises non-signing hand or points Left/Right -> Streak commits `disambiguation_override_label` for cooldown window | Clear switch to distinct 2-hand/non-homograph sign cancels overlay automatically | Disambiguated letter/digit locked cleanly |
| **UC-3** | **Emotion Tone Modulation** | A1 | Face landmarks visible & hands not blocking subtitle zone | `FacialExpressionClassifier` predicts 6 intents -> `FacialMeaningTracker` locks peak meaningful intent -> `_apply_facial_intent` shifts punctuation/tone | Manual override / `literal` mode freezes neutral framing; isolated noun never mutates into negation | Sentence displays tone-accurate phrasing + emotion pill |
| **UC-4** | **Show-and-Sign Grounding** | A1 | `enable_object_detection = True` | Every 12th frame spawns async `YOLOv8s-Worldv2` -> Held prop (`bottle`, `phone`) fused with active gloss (`water`, `help`) via `MultimodalFuser` | No matching prop falls back to standard gloss translation | Contextual phrase (`I need drinking water.`) emitted |
| **UC-5** | **Multilingual Indic + TTS** | A2 | Valid sentence buffer or manual translate request | `POST /api/v1/nlp/translate` -> `SpellCorrector` -> `ISLSyntaxTransformer`/`Qwen2.5` + `IndicTransformer` (`hi, ta, te, kn, ml`) -> `POST /api/v1/nlp/tts` streams `edge-tts` MP3 | Network unavailable returns HTTP `503` for Edge-TTS; browser `speechSynthesis` fallback available | Audio spoken with intent-matched rate/pitch |
| **UC-6** | **Text-to-Sign 3D Avatar** | A2, A3 | EN->ISL tab selected; HumanForge assets loaded | English text -> `POST /api/v1/nlp/to-gloss` -> SOV gloss tokens queued -> `ThreeHumanSignAvatar` runs quaternion `slerp` + ARKit blendshapes | Missing lexicon word falls back cleanly to frame-by-frame fingerspelling | Interactive 3D signing loop plays |
| **UC-7** | **Practice & Browser Edge Mode** | A3 | Browser supports WASM (`onnxruntime-web`) | `@mediapipe/tasks-vision` runs locally in JS -> `edgeOnnxInference.ts` classifies `.onnx` static/facial vectors without server round-trip | User compares live pose similarity against target sign card | Zero-upload local feedback |
| **UC-8** | **Record & Evaluate Models** | A4 | API key valid (if `SETU_API_KEY` set) | Inspect confusion matrices (`GET /api/v1/models/matrices`); record 30-frame `.npz` clips (`POST /api/v1/dataset/record_sample`); trigger offline train + calibrate + lossless merge | Rate limiter (`429`) blocks floods; `<3` active frames filtered during dynamic ingest | Rebuilt `.pth`/`.onnx`/JSON metrics |

---

## Chapter 5: Complete Architectural, Behavioral & Structural UML Diagrams

### 5.1 System Data Flow Diagrams (DFD Level 0, Level 1 & Level 2)

#### DFD Level 0 (Context Diagram)

```mermaid
flowchart LR
    EXT1["Deaf Signer (Webcam + Face)"] -- "Live Video Frames + Control Config" --> SYS["0.0 SETU Platform"]
    EXT2["Hearing Partner (Keyboard + Speaker)"] -- "English Text + Language Choice" --> SYS
    SYS -- "English & 5 Indic Captions + Prosodic Audio + 3D Avatar" --> EXT2
    SYS -- "3D Signing Avatar + Feedback HUD + Disambiguation" --> EXT1
```

#### DFD Level 1 (Core Subsystem Data Flows)

```mermaid
flowchart TD
    IN["Video Stream"] --> P1["1.0 Preprocessing & Vision Extraction (CLAHE + MediaPipe + NMM)"]
    P1 -- "126-D / 176-D / 84-D Vectors" --> P2["2.0 Continuous Unified Classifier (Static MoE + Hybrid Dynamic + Facial CNN/MLP)"]
    IN --> P3["3.0 Async Object Detector (YOLOv8s-Worldv2)"]
    P2 -- "Debounced Gloss + Intent + NMM" --> P4["4.0 NLP, Indic SOV & Multimodal Fuser"]
    P3 -- "Detected Objects" --> P4
    P4 -- "Translated English & Indic Strings" --> P5["5.0 Prosodic Edge-TTS & UI Renderer"]
    TEXT["Partner English Text"] --> P6["6.0 Reverse SOV Gloss & HumanForge 3D Avatar"]
```

#### DFD Level 2 (Continuous Unified Routing & Feature Arbitration)

```mermaid
flowchart TD
    LM["Hand + Pose + Face Landmarks"] --> REST{"Wrist >= client_rest_y?"}
    REST -- "Yes" --> IDLE["Set Resting Pose (Reset Streaks)"]
    REST -- "No" --> APRON{"Entry Lift Apron & Empty Buffer?"}
    APRON -- "Yes" --> HOLDWAIT["Wait Without Opening Dynamic Buffer"]
    APRON -- "No" --> SEG["2D KineticEnergySegmenter + Wrist Arc + 2D Finger Articulation"]
    SEG -- "Static Hold / Early Cooldown Break" --> ST["UnifiedStaticMoE (A-Z + 0-9 + Two-Hand Lock)"]
    SEG -- "Settled or Active Sweep" --> PAR["Async Gather: UnifiedDynamicAdapter + UnifiedStaticMoE"]
    PAR --> ARB{"resolve_unified_dynamic_decision"}
    ARB -- "Confident Active Dynamic" --> DYN_OUT["Emit Dynamic Word + Cooldown"]
    ARB -- "Rejected Rigid Lift / Weak" --> ST
    ARB -- "Fast Uncertain Sweep" --> LOCK_IDLE["Hold Idle (Prevent End-Pose Leak)"]
```

### 5.2 Activity Diagrams

#### Live Unified Sign Recognition & Emotion-Preserving Translation Activity

```mermaid
flowchart TD
    START(["Start Streaming Frame"]) --> DEC["Decode JPEG & Apply CLAHE if mean_L < Threshold"]
    DEC --> EXTRACT["Run MediaPipe Holistic/Hand/Face & Extract 126-D / 176-D / 84-D"]
    EXTRACT --> DIS_CHK{"Disambiguation Active & Low 2D Motion?"}
    DIS_CHK -- "Yes" --> POLL_SEL["Poll Non-Signing Hand Lift / Left-Right Pointer"]
    DIS_CHK -- "No" --> STEP["Step Unified Router (2D Kinetic + Travel + Finger Articulation)"]
    STEP --> BRANCH{"Eval Branch?"}
    BRANCH -- "Dynamic Settled / Window" --> GATHER["Run AmritaHybridDynamicNet (+ INCLUDE) in parallel with Static MoE"]
    BRANCH -- "Static Hold" --> STATIC["Run UnifiedStaticMoE (A-Z / 0-9 + Mirror + Two-Hand Digit Lock)"]
    BRANCH -- "Motion Active (Wait)" --> BUFFER["Append 176-D Feature to Gesture Buffer"]

    GATHER --> DECIDE{"Dynamic Passes Conf, NoSign & Margin Gates?"}
    DECIDE -- "Yes" --> PHR_DEB["Phrase Streak / Nod Debouncer"]
    DECIDE -- "No" --> ALP_OR_IDLE["Fall Back to Static Hold or Suppress Fast-Sweep Tail"]
    STATIC --> ALP_DEB["Alphabet Debouncer + Cross-Domain Tie Check"]

    ALP_DEB --> COMMIT{"Word / Sentence Committed?"}
    PHR_DEB --> COMMIT
    FACE_TASK["Facial Expression Classifier + Tracker"] --> COMMIT
    COMMIT -- "Yes" --> TRANS["SpellCorrector -> Syntax/Qwen2.5 + Facial Tone -> Indic + TTS"]
    COMMIT -- "No" --> PAYLOAD["Send Live WebSocket JSON Status Payload"]
    TRANS --> PAYLOAD
    PAYLOAD --> END(["Frame Complete"])
```

#### Bidirectional English-to-ISL 3D Avatar Activity

```mermaid
flowchart TD
    S(["User Enters English Text"]) --> CLEAN["Tokenize & Strip Tense / Auxiliary / Articles"]
    CLEAN --> REORDER["Convert SVO Clauses to ISL SOV Gloss Order"]
    REORDER --> LOOP["Iterate Over Gloss Tokens"]
    LOOP --> IN_DB{"Word Exists in ISL Lexicon?"}
    IN_DB -- "Yes" --> QUEUE_WORD["Enqueue Word Keyframe Sequence + NMM Markers"]
    IN_DB -- "No" --> SPELL["Decompose Into Static Letter / Numeral Poses"]
    QUEUE_WORD --> SLERP["Interpolate 52 Mixamo Bones & 30 Hand Bones via Quaternion Slerp"]
    SPELL --> SLERP
    SLERP --> BLEND["Apply ARKit Facial Blendshapes (Blink, Brow Raise, Negation)"]
    BLEND --> RENDER["Render Three.js WebGL Frame"]
    RENDER --> E(["Playback Complete"])
```

### 5.3 State Machine Diagrams

#### `KineticEnergySegmenter` & Continuous Arbitrator State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> GESTURE_START : "smoothed_ke_2d >= 0.025 (above entry apron)"
    IDLE --> IDLE : "Static MoE Hold Inference"
    GESTURE_START --> GESTURE_ACTIVE : "smoothed_ke_2d >= 0.025 (frames incrementing)"
    GESTURE_START --> IDLE : "Settled with active_frames < 6 (transient twitch)"
    GESTURE_ACTIVE --> GESTURE_SETTLED : "smoothed_ke_2d < 0.025 for 3 frames OR frames >= 60"
    GESTURE_SETTLED --> DynamicEval : "len >= 5 AND (wrist_travel >= 0.055 OR finger_artic >= 0.42)"
    GESTURE_SETTLED --> StaticFallback : "Low spatial & finger motion"
    DynamicEval --> DynamicCooldown : "Passes dynamic gates -> Emit Word"
    DynamicEval --> StaticLockoutIdle : "Fast sweep rejected -> Prevent ending static leak"
    DynamicCooldown --> IDLE : "Expired OR steady static hold for 4 frames"
    StaticFallback --> IDLE
    StaticLockoutIdle --> IDLE : "Motion remains completely still"
```

#### `SentenceAccumulator` & NMM Confirmation State Machine

```mermaid
stateDiagram-v2
    [*] --> EmptyBuffer
    EmptyBuffer --> BuildingWord : "Letter / Digit Accepted (manual nod or auto streak)"
    BuildingWord --> BuildingWord : "Subsequent Letters (< 1.2s pause)"
    BuildingWord --> SentenceTokens : "Pause >= 1.2s OR Phrase Word Committed OR Head-Nod"
    SentenceTokens --> SentenceTokens : "Append Additional Words (< 2.5s pause)"
    SentenceTokens --> TranslatedOutput : "Pause >= 2.5s OR Explicit Translate / Finalize"
    TranslatedOutput --> EmptyBuffer : "Clear Sentence"
```

### 5.4 End-to-End Real-Time Sequence Diagram

```mermaid
sequenceDiagram
    participant U as Signer Browser
    participant WS as FastAPI WebSocket ws_frame
    participant MP as MediaPipe Vision
    participant R as UnifiedRouter & Debouncer
    participant M as UnifiedMasterModule CUDA
    participant N as NLP Indic & EdgeTTS

    U->>WS: Binary JPEG Frame
    WS->>WS: OpenCV Decode + Adaptive CLAHE
    WS->>MP: Extract Holistic / Hand / Face Landmarks + NMM
    MP-->>WS: 126-D Static, 176-D Dynamic, 84-D Facial, 2D Centers
    WS->>R: step_unified_routing(2D_pts, finger_artic, rest_y)
    alt Static Hold
        R->>M: UnifiedStaticMoE.predict(126-D, two_hands_webcam)
        M-->>R: Softmax 36-D + Homograph Ambiguity Flag
    else Dynamic Stroke Settled
        par Parallel Evaluation
            R->>M: AmritaHybridDynamicNet (+ INCLUDE if needed)
            R->>M: UnifiedStaticMoE Candidate Check
        end
        M-->>R: Fused 287-D + Static Candidate
        R->>R: resolve_unified_dynamic_decision + _clear_dynamic_stroke
    end
    par Async Face Emotion
        WS->>M: FacialExpressionClassifier(84-D + 160x160 Face Crop)
    end
    R->>N: Commit Token -> SpellCorrect -> Syntax/Qwen + Facial Tone -> Indic
    N-->>WS: Translated English + 5 Indic Strings + Suggestions
    WS-->>U: JSON Prediction Payload (Label, Disambiguation, Emotion, Buffer)
```

### 5.5 Structural Object-Oriented Class Diagram

```mermaid
classDiagram
    class UnifiedMasterModule {
        +UnifiedStaticMoE static_moe
        +AmritaHybridDynamicNet dynamic_amrita
        +INCLUDELstmModel dynamic_include
        +forward_static(x_126)
        +forward_dynamic_amrita(x_316)
        +forward_dynamic_include(x_134)
    }

    class UnifiedStaticMoE {
        +RealSignMLP alpha_expert
        +RealSignMLP num_expert
        +Sequential joint_head_36
        +Sequential domain_router
        +Sequential static_validity_head
        +forward_with_full_details(x)
        +_should_lock_numerals()
    }

    class AmritaHybridDynamicNet {
        +Sequential spatial_stem
        +Sequential motion_stem
        +_MultiScaleResTCNBlock tcn1
        +_MultiScaleResTCNBlock tcn2
        +GRU gru
        +TransformerEncoder transformer
        +_CosineHybridHead gru_head
        +_CosineHybridHead tf_head
        +forward_with_branches(x)
    }

    class UnifiedDynamicAdapter {
        +AmritaPhraseClassifier amrita_service
        +INCLUDEInferenceService include_service
        +predict(features_316, features_134) UnifiedDynamicResult
    }

    class FacialExpressionClassifier {
        +FacialExpressionMLP model
        +FacialVisionNet vision_model
        +ViT vit_model
        +predict_multimodal(vec_84d, face_bgr)
    }

    class SentenceAccumulator {
        +ISLGlossParser parser
        +NeuralGlossTranslator neural_translator
        +add_continuous_token(token, conf)
        +update_facial_intent(intent, conf)
        +translate_sentence()
    }

    UnifiedMasterModule *-- UnifiedStaticMoE
    UnifiedMasterModule *-- AmritaHybridDynamicNet
    UnifiedMasterModule *-- INCLUDELstmModel
    UnifiedDynamicAdapter o-- AmritaPhraseClassifier
    UnifiedDynamicAdapter o-- INCLUDEInferenceService
    AmritaPhraseClassifier *-- AmritaHybridDynamicNet
```

### 5.6 Entity-Relationship (Data, Weights & Artifact Lineage Diagram)

```mermaid
erDiagram
    RAW_DATASETS ||--o{ FEATURE_NPZ : "extract_and_normalize"
    FEATURE_NPZ ||--|{ TRAINED_CHECKPOINT : "trains_and_validates"
    TRAINED_CHECKPOINT ||--|| CALIBRATION_PROFILE : "val_temperature_ECE"
    TRAINED_CHECKPOINT }o--|| UNIFIED_MASTER_PTH : "lossless_merge_state_dict"
    TRAINED_CHECKPOINT ||--o{ ONNX_RUNTIME_ARTIFACT : "opset_14_export"
    LIVE_SESSION_STATE ||--o{ TRANSLATED_OUTPUT : "buffers_and_commits"
    UNIFIED_MASTER_PTH ||--o{ LIVE_SESSION_STATE : "serves_static_and_dynamic"
```

### 5.7 Physical Deployment & Runtime Topology Diagram

```mermaid
flowchart LR
    subgraph CLIENT["Browser Client (React 19 + Vite 8.3)"]
        UI["5 UI Workspaces (Translator, TextToSign, Practice, Conversation, Eval)"]
        WASMM{"Edge WASM Mode?"}
        MPJS["@mediapipe/tasks-vision + onnxruntime-web"]
        HF3D["Three.js HumanForge 52-Bone Avatar"]
    end

    subgraph SERVER["Local Compute Server (FastAPI + PyTorch 2.5 CUDA)"]
        API["Uvicorn ASGI (:8000 REST + WebSocket)"]
        GPU["RTX 3050 6GB: UnifiedMasterModule (39.01 MB) + Facial EfficientNet-B0 + YOLOv8s-Worldv2 + Qwen2.5-0.5B"]
        LEX["Indic Lexicon (94 Idioms / 110 Entries) + Phonological SpellCorrector"]
    end

    EXT["Microsoft Edge Neural Voices (HTTPS edge-tts)"]

    UI --> WASMM
    WASMM -- "Yes (Offline Static/Facial)" --> MPJS
    WASMM -- "No (Full Unified Continuous)" --> API
    API <--> GPU
    API <--> LEX
    API -- "Audio Stream" --> EXT
    API -- "Reverse Gloss" --> HF3D
```

---

## Chapter 6: Dataset Curation & Exact Feature Engineering Specifications

### 6.1 Verified Processed Datasets (`data/processed/`)

| Archive | Shape & Type | Classes | Train / Val / Test | Remarks |
|---|---|---:|---|---|
| `realsign_landmarks_26class.npz` | `(83561, 89)` `float32` | `26` (`A–Z`) | `66,848 / 8,356 / 8,357` | Multi-signer base landmarks |
| `realsign_dualhand_126d.npz` | `(21429, 126)` `float32` | `26` (`A–Z`) | `16,664 / - / 4,765` | Dual-hand `126-D` benchmark (`n=4,765` held-out) |
| `static_isl_alphabet_126d.npz` | `(7545, 126)` `float32` | `26` (`A–Z`) | `6,038 / 757 / 750` | Dual-hand ISL static corpus |
| `hf_isl_dualhand_26class.npz` | `(4984, 126)` `float32` | `26` (`A–Z`) | `3,987 / 498 / 499` | HuggingFace dual-hand alphabet |
| `isl_master_clean_126d.npz` | `(14300, 126)` `float32` | `26` (`A–Z`) | `11,433 / 1,422 / 1,445` | Deduplicated multi-source master |
| `isl_multisigner_augmented_26class.npz` | `(42867, 126)` `float32` | `26` (`A–Z`) | `40,000 / 1,422 / 1,445` | Augmented training master |
| `static_isl_numerals_126d.npz` | `(2841, 126)` `float32` | `10` (`0–9`) | `2,272 / 282 / 287` | Dual-hand encoded numerals (`7.3%` test clips contain resting second-hand coords) |
| `static_isl_hindi_vowels_126d.npz` | `(2082, 126)` `float32` | `8` (Hindi) | `1,666 / 208 / 208` | Hindi vowels dataset |
| `amrita_slr_sequences.npz` | `(978, 20, 316)` `float32` | `49` words | `782 / 98 / 98` | Base Amrita continuous sequences |
| `isl_dynamic_master_53class.npz` | `(1026, 20, 316)` `float32` | `53` (`49 + 4`) | `818 / 104 / 104` | Master dynamic dataset (`namaste`, `i`, `you`, `no_sign` added; `active_counts >= 3` excludes zero-hand `custom_hello_*`, yielding `103` valid test clips) |
| `facial_expressions_84d.npz` | `84-D` `float32` | `6` intents | `25,354 / 3,458 / 7,288` | RAF-DB (`2,540` test) + AffectNet (`4,748` test); RGB crops use `29,886 / 3,321 / 8,303` |

### 6.2 Exact Feature Tensor Layouts

#### A. Dual-Hand Static Vector (`126-D`)
- `[0:63]`: Normalized left hand (`21 × 3`). Each landmark $L_i$ is centered at wrist $L_0$ and scaled by palm span $\|L_9 - L_0\|_2$. Zero-padded when absent.
- `[63:126]`: Normalized right hand (`21 × 3`).
- Sagittal mirroring (`_mirror_126d`): if left-only, mirrors $x \mapsto -x$ and copies to `[63:126]`; if two-hand, flips $x$ on both and swaps left/right slots so dominant-right or dominant-left signers run seamlessly.

#### B. Spatio-Temporal Holistic Tensor (`158-D` / `164-D` / `176-D` / `316-D`, [`schema.py`](../training/features/schema.py))

| Index Slice | Width | Description |
|---|---:|---|
| `0:63` | `63` | Right hand wrist-centered normalized `21 × 3` coordinates |
| `63:68` | `5` | Right hand finger tip/segment pairwise distances |
| `68:73` | `5` | Right hand 5 finger flexion angles |
| `73:136` | `63` | Left hand wrist-centered normalized `21 × 3` coordinates |
| `136:141` | `5` | Left hand 5 finger distances |
| `141:146` | `5` | Left hand 5 finger angles |
| `146` / `147` | `2` | Binary active presence flags: `right_present`, `left_present` $\in \{0.0, 1.0\}$ |
| `148:151` | `3` | Camera-space inter-wrist vector (`wrist_r - wrist_l`) |
| `151` | `1` | Inter-wrist Euclidean distance |
| `152:155` | `3` | Inter-index vector (`index_r - index_l`) |
| `155` | `1` | Inter-index tip distance |
| `156` | `1` | Inter-thumb tip distance |
| `157` | `1` | Smooth Gaussian palm contact score $\exp(-d_{\min}^2 / (2\sigma^2))$, $\sigma = 0.05$ |
| `158:164` | `6` | *(Optional `164-D`)* Facial NMM geometric ratios |
| `164:176` | `12` | *(Optional `176-D`)* Body-anchored shoulder/torso vectors to active hands |
| `[158:316]` | `158` | *(Dynamic `316-D`)* Temporal derivatives $v_t = (p_t - p_{t-1}) / (1/30)$ with `vel[:, 146:148] = 0` |

#### C. Facial Meaning-Shift Vector (`84-D`, [`facialGeometry.ts`](../frontend/src/utils/facialGeometry.ts))
- `[0:52]`: Symmetrized MediaPipe ARKit blendshapes (bilateral left/right pairs store $\mu = \frac{1}{2}(L+R)$ in the left slot and $\Delta = |L - R|$ in the right slot).
- `[52:84]`: `32` roll-stabilized, inter-ocular-scaled FACS geometric ratios plus validity bit `[83]`.

#### D. AI4Bharat INCLUDE Vector (`134-D`)
- `25` upper-body pose $(x, y)$ (`50`) + `21` left hand $(x, y)$ (`42`) + `21` right hand $(x, y)$ (`42`), scaled to `1920 × 1080` pixel coordinates, linearly interpolated over NaNs, padded/truncated to `T = 200`.

---

## Chapter 7: Neural Model Formulations, Training Regimes & Calibration

### 7.1 `UnifiedStaticMoE` (`693,743` parameters)

Given static hand input $x \in \mathbb{R}^{B \times 126}$:
1. Frozen specialists evaluate domain probabilities:
   $$p_\alpha = \text{softmax}\!\left(\frac{z_\alpha}{T_\alpha}\right), \quad p_{\text{num}} = \text{softmax}\!\left(\frac{z_{\text{num}}}{T_{\text{num}}}\right), \quad T_\alpha, T_{\text{num}} \in [0.45, 2.5]$$
2. In-graph geometry extraction produces `198-D` concatenated pose + anatomy vector $r$ (hand flags, energy ratio, wrist/tip distances, 15 joint flexion cosines, 3D palm normal `(v1 x v2)/norm`, finger curl offsets).
3. `joint_head_36` maps $r \to z_{\text{joint}} \in \mathbb{R}^{B \times 36}$ through two `384-D` LayerNorm-GELU residual blocks (`455,652` params).
4. `domain_router` (`192 -> 96 -> 2`, `73,634` params) ingests $r$, clamped domain logits, `p_joint` domain sums, and `10` margin/entropy/LSE stats to produce softmax routing gate $[g_\alpha, g_{\text{num}}]$.
5. Gated fusion + static validity head (`static_validity_head`, `27,457` params):
   $$P_{36} = (1 - m)\cdot [g_\alpha p_\alpha \;\Vert\; g_{\text{num}} p_{\text{num}}] + m \cdot p_{\text{joint}}, \quad m = 0.25 + 0.30\,\sigma(\text{mix\_logit})$$
   $$z_{36} = \log(\max(P_{36}, 10^{-7})) \cdot \left(0.06 + 0.94\,\sigma(v_{\text{valid}})\right)$$
- **Training & Export:** Trained for `55` epochs (`AdamW lr=2.6e-3`, CosineAnnealingLR) with dynamic OOD poses (`cos < 0.94` to static prototypes) and exported to ONNX opset 14 (`2,779.56 KB`, max PT-ORT diff `1.34e-05`).

### 7.2 `AmritaHybridDynamicNet` (`2,262,301` parameters)

Given temporal input $x \in \mathbb{R}^{B \times T \times 316}$:
1. **Masked Kinematic Decomposition:** Binary presence mask $M_{158}$ (from indices `146:148`) strictly zeros absent hand coordinates & inter-hand channels so feature standardization injects zero bias on missing hands. Extracts:
   - Speed-invariant active mean-pose displacement: $\Delta p = 3.0 \cdot (p - \bar{p}_{\text{active}}) \odot M_{158}$
   - RMS-normalized velocity direction: $\hat{v} = \text{clamp}(v_{:146} / \sqrt{\text{mean}(v_{:146}^2) + 10^{-3}}, -4, 4)$
   - Acceleration $\Delta \hat{v}_t = \hat{v}_t - \hat{v}_{t-1}$ and `8-D` log-speed + hand duty summary vector.
2. **Dual Stems:** `spatial_stem` (`316 -> 80`) and `motion_stem` (`458 -> 80`) concatenate into `160-D` hidden temporal features.
3. **Branch A (`Res-TCN + BiGRU`):** Two `_MultiScaleResTCNBlock` blocks (`Conv1d(k=3)`, `Conv1d(k=5)`, dilated `Conv1d(k=3, d=2)`, LayerNorm, Squeeze-and-Excitation `_SEBlock1D`) -> `2`-layer Bidirectional GRU (`hidden=160` -> `320-D`) -> `[attn_2head, mean, max]` pooled `1280-D` -> `_CosineHybridHead`.
4. **Branch B (`Positional Temporal Transformer`):** `pos_emb(1, 32, 160)` -> `2`-layer Pre-Norm `TransformerEncoder` (`d=160`, `nhead=4`, `GELU`) -> `[attn_2head, mean, max]` pooled `640-D` -> `_CosineHybridHead`.
5. **Cosine Hybrid Classifier Head & Ensemble:** `224-D` LayerNorm-SiLU projection combining normalized cosine prototypes with linear residual logits, blended via $z_{\text{fused}} = w\,z_{\text{gru}} + (1 - w)\,z_{\text{tf}}$, $w = 0.45 + 0.30\,\sigma(\text{blend\_logit})$.
- **Training Protocol ([`retrain_decollided_dynamic.py`](../training/retrain_decollided_dynamic.py)):** Multi-view balanced pool (`raw + 3 active trims`, `56/class`) + `584` train / `240` val / `274` test hard negatives (static holds, entry lift-to-hold, frozen poses), GPU-vectorized augmentation (scale, XY rotation, speed warp, frame drop), intra-active Mixup (`p=0.45, Beta(0.35, 0.35)`), auxiliary branch CE losses (`0.65 fused + 0.20 gru + 0.15 tf`), EMA (`0.985`) selection over `100` epochs (`AdamW lr=1.6e-3`, `348.9s` on RTX 3050). Inference runs batched 2-view `[raw, active_trimmed]` evaluation when `3 <= active_frames <= 16`.

### 7.3 Temperature Calibration ([`calibrate_unified_models.py`](../training/calibrate_unified_models.py))

Validation-only temperature scaling from [`reports/unified_calibration_report.json`](../reports/unified_calibration_report.json):

| Model Key | Calibrated `T` (Before -> After) | Val Samples | ECE Before -> After | NLL After | Val Accuracy |
|---|---|---:|---:|---:|---:|
| `alpha_26` | `0.75 -> 0.80` | `888` | `0.0275 -> 0.0343` | `0.3694` | `91.55%` |
| `num_10` | `0.75 -> 0.70` | `282` | `0.0190 -> 0.0166` | `0.1046` | `97.87%` |
| `static_moe_36` | `1.00 -> 1.24` | `1,170` | `0.0367 -> 0.0272` | `0.4087` | `90.09%` |
| `dynamic_53` | `1.00 -> 0.98` | `104` | `0.0549 -> 0.0528` | `0.3571` | `94.23%` |

### 7.4 Signal Conditioning, 1-Euro Filtering & Non-Manual Kinematics

1. **Adaptive Low-Light Normalization:** Converts incoming BGR frames to `LAB` and applies CLAHE plus `3 × 3` Gaussian blur (`< 0.3 ms` CPU overhead) under low luminance.
2. **1-Euro Temporal Landmark Smoothing ([`one_euro_filter.py`](../backend/app/services/vision/one_euro_filter.py)):** Smooths stationary jitter (`min_cutoff = 1.0 Hz`) while preserving rapid motion responsiveness (`beta = 0.007`):
   $$\alpha(f_c, \Delta t) = \frac{1}{1 + \frac{1}{2\pi f_c \Delta t}}, \qquad f_c = f_{\min} + \beta \cdot |\hat{\dot{x}}|$$
   Includes an immediate snap reset if mean frame jump exceeds `0.28`.
3. **Scale-Invariant Head & Eyebrow Non-Manual Markers:** Anchors nose displacement to ear-line midpoints (`landmarks 234, 454`) normalized by face height $h_f$ and ear width. Interrogative brow raise fires at `> 0.18 * face_h`; deliberate head nods require pitch oscillation `>= 9.2% * face_h`, while bilateral negation head shakes require yaw span `>= 31.5%` ear width.

### 7.5 All Model Weights & Parameter Inventory (`models/weights/` & `models/pretrained/`)

| Artifact | Size | Architecture / Role | Parameters |
|---|---:|---|---:|
| `setu_unified_master.pth` | `39.01 MB` | Merged `UnifiedMasterModule` (Static MoE + Amrita Hybrid + INCLUDE-263) | `10,201,619` |
| `isl_dynamic_master_bilstm.pth` | `8.67 MB` | `AmritaHybridDynamicNet` (`53`-class dynamic master) | `2,262,301` |
| `include_no_cnn_lstm.pth` (`pretrained/`) | `82.95 MB` | AI4Bharat `INCLUDELstmModel` (`5`-layer BiLSTM, `263` classes) | `7,245,575` |
| `setu_unified_static_moe_mlp.pth` / `.onnx` | `2.68 MB` / `2,779.56 KB` | `UnifiedStaticMoE` (`36` classes `A–Z + 0–9`) | `693,743` |
| `realsign_multisigner_mlp.pth` | `0.27 MB` | Standalone 26-class Alphabet `RealSignMLP` | `69,530` |
| `isl_numerals_mlp.pth` | `0.27 MB` | Standalone 10-class Numeral `RealSignMLP` | `67,466` |
| `isl_hindi_vowels_mlp.pth` | `0.26 MB` | Standalone 8-class Hindi Vowel `RealSignMLP` | `67,208` |
| `isl_sequence_lstm.pth` | `3.69 MB` | Legacy 7-class Sequence LSTM | `964,631` |
| `facial_expression_mlp.pth` | `1.87 MB` | `84-D` Facial Residual MLP (`6` intents) | `483,398` |
| `facial_expression_vision.pth` | `15.59 MB` | `EfficientNet-B0` (`160x160` face crop classifier) | `4,015,234` |
| Optional Pretrained ViT (cached HF) | ~`340 MB` | `mo-thecreator/vit-Facial-Expression-Recognition` (`224x224`) | `85,804,039` |
| `yolov8s-worldv2.pt` | `24.72 MB` | Ultralytics YOLO-Worldv2 open-vocab object detector (`15` props) | ~`13M` |
| `qwen_0.5b/model.safetensors` | `942 MiB` (`988 MB`) | Local `Qwen/Qwen2.5-0.5B-Instruct` gloss-to-English SLM | ~`0.5B` |

---

## Chapter 8: Formal Algorithms & Core Runtime Pseudocode

### Algorithm 1: Continuous Unified Static vs. Numeral vs. Dynamic Arbitration

```text
Input: Frame_landmarks (L_hand, R_hand), feat_126, feat_176, state, now
1. If no hands detected OR both wrists >= client_rest_y:
     If is_actively_signing AND len(buffer) >= 7 AND NOT is_monotonic_entry_lift AND has_motion_evidence:
         Evaluate settled Dynamic Buffer -> return ("dynamic", True, settled=True)
     _clear_dynamic_stroke(state); reset streaks -> return ("idle", ...)
2. Zero Z axis on 2D pts -> advance KineticEnergySegmenter (energy_thresh=0.025, settle=3)
3. Check Entry-Lift Isolation:
     If len(buffer) == 0 AND all active wrists in lower entry apron:
         Return ("", infer=False)  // suppress spurious buffer open while lifting hands from lap
4. Compute dual dynamic evidence over active buffer:
     wrist_travel = max(diag_span(centers), 0.55 * path_length(centers))  [>= 0.055]
     finger_artic = sum_t max_hand mean(||xy_local[t] - xy_local[t-1]||_2) [>= 0.42]
     has_motion = (wrist_travel >= 0.055) OR (finger_artic >= 0.42)
5. On GESTURE_SETTLED (with len >= 5 AND has_motion) OR active periodic window (len >= 14):
     Run UnifiedDynamicAdapter AND UnifiedStaticMoE asynchronously in parallel
     If resolve_unified_dynamic_decision passes (conf >= 0.42, p_nosign < 0.35, margin >= 0.10):
         Commit Dynamic Branch; set dynamic cooldown window
     Else If static_candidate exists AND NOT fast uncertain dynamic sweep:
         Switch smoothly to Static Branch
     Else:
         Hold unified_branch = "idle" (prevent ending-pose leakage after fast rejected sweep)
6. In Steady Hold (kinetic_energy < 0.035 for 4 consecutive frames):
     Break remaining dynamic cooldown early -> Run UnifiedStaticMoE immediately
```

### Algorithm 2: Two-Hand Numeral Lockout & Hands-Free Disambiguation

```text
Input: 126-D feat_vec, allow_numerals, two_hands_webcam, domain_context
1. Evaluate alpha_expert, num_expert, joint_head_36, domain_router -> p_alpha, p_num, probs_36
2. Check Physical Domain Law (_should_lock_numerals):
     If allow_numerals is False OR (two_hands_webcam AND max(p_alpha) >= 0.30):
         Zero out probs_36[26:] (digits 0..9) and renormalize alpha [:26]
3. Else (1-hand sign):
     Check CROSS_DOMAIN_AMBIGUITY_PAIRS = {V:(2), U:(2,5), O:(0), S:(0), C:(0,9), L:(7), W:(3,5), Q:(9)}
     If pair competes in top logits OR flips across consecutive frames:
         Open Left/Right Disambiguation Overlay -> Commit choice when non-signing hand rises or points to side box
```

### Algorithm 3: Meaning-Preserving Facial Intent Modulation (`_apply_facial_intent`)

```text
Input: base_english_clause, cleaned_gloss_tokens, facial_intent
1. If facial_intent == "neutral" OR empty: return base_english_clause
2. If isolated non-clause token (e.g., "CAT", "WATER"):
     Shift ONLY punctuation tone ("?" for question_surprise, "!" for polite/angry/distress, "..." for sad_unwell)
     Never invent extra clauses or insert "not"
3. Else (full multi-word clause):
     - question_surprise -> invert copula/do-support or transform "I would like X" -> "Could I have X?"
     - happy_polite      -> prefix courteous request ("Please, ...", "Could I please have ...")
     - angry_negation    -> strip softeners + assert firm imperative WITHOUT flipping lexical polarity
     - distress_pain     -> medical urgency prefix/suffix ("I urgently need ... right now!")
     - sad_unwell        -> empathetic framing ("Sorry... ...")
```

---

## Chapter 9: Full-Stack Backend, NLP, 3D Avatar, API Reference & Edge Implementation

### 9.1 Multilingual Indic, Syntax & Edge-TTS Pipeline

| Subsystem | Implementation Class / Module | Key Verified Assets / Parameters |
|---|---|---|
| **Phonological Spell Corrector** | `SpellCorrector` ([`spell_corrector.py`](../backend/app/services/nlp/spell_corrector.py)) | `179` canonical words; low weighted Levenshtein cost for `M<->N, U<->V, O<->C, E<->S/A, K<->P`; preserves unknown proper nouns |
| **Syntax Transformer** | `ISLSyntaxTransformer` ([`syntax_transformer.py`](../backend/app/services/nlp/syntax_transformer.py)) | ISL SOV -> English SVO, inline fingerspelling collapse, isolated-noun preservation, `_apply_facial_intent` tone modulation |
| **Neural SLM Translator** | `NeuralGlossTranslator` ([`neural_translator.py`](../backend/app/services/nlp/neural_translator.py)) | Local `Qwen/Qwen2.5-0.5B-Instruct` (`942 MiB` safetensors), greedy (`do_sample=False`, `max_new_tokens=36`, `repetition_penalty=1.1`), explicit negation-preservation guard |
| **Direct Indic Translator** | `IndicTransformer` ([`indic_transformer.py`](../backend/app/services/nlp/indic_transformer.py)) | `5` languages (`hi`, `ta`, `te`, `kn`, `ml`), `94` canonical idioms, `110` lexicon entries, `8` modal negation endings, native dative experiencer & SOV ordering |
| **Show-and-Sign Fuser** | `MultimodalFuser` ([`multimodal_fuser.py`](../backend/app/services/nlp/multimodal_fuser.py)) | `YOLOv8s-Worldv2` (`yolov8s-worldv2.pt`, `24.72 MB`, `15` prop classes) every 12th frame + object-gesture fusion templates (`bottle + water -> "I need drinking water."`) |
| **Neural Edge-TTS** | `POST /api/v1/nlp/tts` ([`nlp.py`](../backend/app/api/endpoints/nlp.py)) | Voices: `Neerja, Swara, Pallavi, Shruti, Sapna, Sobhana`; 64-entry LRU cache; rate/pitch prosody (`distress_pain`: `+14% / +12Hz`, `sad_unwell`: `-12% / -8Hz`) |

### 9.2 Frontend Workspaces, HumanForge 3D Avatar & Edge ONNX

- **5 Integrated UI Workspaces:** Bilingual `Translator` (`CameraWorkspace`, `TextToSignWorkspace`), `PracticeStudio`, `ConversationStudio`, and `EvaluationDashboard`.
- **HumanForge 3D Engine ([`runtime.ts`](../frontend/src/humanforge/runtime.ts), [`ThreeHumanSignAvatar.tsx`](../frontend/src/components/ThreeHumanSignAvatar.tsx)):** Loads packaged MakeHuman/MPFB2 PBR meshes via `loadHumanPackage`, driving a **`52`-bone Mixamo skeletal armature** with **`15` articulated finger bones per hand**, quaternion `slerp` co-articulation, **ARKit-compatible facial blendshapes** (blinking, brow raises, speech mouthing), and `5` camera views alongside legacy [`Avatar3DViewer.tsx`](../frontend/src/components/Avatar3DViewer.tsx) and [`HumanSignAvatar.tsx`](../frontend/src/components/HumanSignAvatar.tsx).
- **Browser Edge Inference ([`edgeOnnxInference.ts`](../frontend/src/services/edgeOnnxInference.ts)):** Executes `.onnx` models locally in WASM (`onnxruntime-web 1.31.1`) via `@mediapipe/tasks-vision 1.2.3`.

### 9.3 Verified FastAPI WebSocket & REST API Contract Surface

Verified directly against [`backend/app/main.py`](../backend/app/main.py) and endpoints in [`backend/app/api/endpoints/`](../backend/app/api/endpoints):

| Method | Exact Route | Purpose & Security Policy |
|---|---|---|
| `WS` | `/api/v1/ws/recognize` *(alias `/ws/recognize`)* | Bi-directional continuous static/numeral/dynamic/facial frame stream (`17` client control actions in `ws_control.py`) |
| `GET` | `/`, `/health`, `/api/health` | Service readiness and runtime subsystem health status (`HealthResponse`) |
| `POST` | `/api/predict` | Single-frame `A–Z` static prediction (`63-D / 89-D / 126-D`) with Top-3 candidates (`PredictionResponse`) |
| `POST` | `/api/v1/recognize/video` | Isolated uploaded video recognition (`50 MB` limit; API-key + `30/min` rate limit) |
| `GET` | `/api/v1/models` | Runtime model catalog and active checkpoint inventory |
| `GET` | `/api/v1/models/{sequence_lstm,realsign,include}/status\|classes` | Per-engine runtime status and class vocabularies |
| `GET` | `/api/v1/models/matrices`, `/api/v1/models/matrices/{model_id}` | Evaluation matrices, layer metrics, and benchmark summaries |
| `POST` | `/api/v1/models/matrices/refresh` | Rescan `models/weights/` evaluation matrices (API-key + `20/min` rate limit) |
| `GET` | `/api/v1/vocabulary` | Active multilingual gloss vocabulary and domain pack items |
| `GET` | `/api/v1/nlp/languages`, `/api/v1/nlp/status` | Supported Indic languages (`hi, ta, te, kn, ml`) and NLP readiness |
| `POST` | `/api/v1/nlp/correct`, `/translate`, `/to-gloss`, `/tts` | Spell correction, direct SOV Indic/English translation, reverse SOV gloss mapping, and `edge-tts` audio synthesis |
| `POST` | `/api/v1/dataset/{record_sample,capture_session,feedback,retrain}` | Active user data collection, feedback, and retraining (`require_api_key_if_configured` + rate limit) |
| `GET` | `/api/v1/dataset/{custom_samples,captured_sessions,feedback}` | Inspect recorded custom user datasets and feedback logs |

### 9.4 Reproducible Runtime, Training & Verification Commands

- **Backend Server (`CUDA` enabled):** `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`
- **Frontend Dev Server:** `cd frontend; npm run dev -- --host 127.0.0.1 --port 5173`
- **Train Static MoE + ONNX Export:** `python training/train_unified_static_moe.py`
- **Train Hybrid Dynamic 53-Class:** `python training/retrain_decollided_dynamic.py`
- **Calibrate Temperatures & Lossless Merge:** `python training/calibrate_unified_models.py` then `python training/merge_unified_master.py`

---

## Chapter 10: Complete Quantitative Evaluation, Ablations & Confusion Analysis

### 10.1 Cross-Model Accuracy Comparison Chart

```mermaid
xychart-beta
    title "Verified Held-Out Test Accuracy Across Core SETU Models (%)"
    x-axis ["Amrita Base (49)", "Multi-DS BiLSTM (53)", "Dynamic Base", "Dynamic Hybrid Raw", "Dynamic Hybrid Ens", "Dynamic Hybrid Trim", "Static MoE (36)", "Static Numerals (10)", "Static Hindi (8)", "Facial MLP (84D)", "Facial Vision CNN"]
    y-axis "Accuracy (%)" 40 --> 100
    bar [80.61, 81.73, 86.54, 90.29, 93.20, 95.15, 94.50, 96.17, 96.15, 61.90, 79.85]
```

### 10.2 Complete Static & Expert Benchmark Breakdown

| Model | Params | Benchmark Corpus | Test `n` | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|---:|
| `RealSignMLP` (`realsign_multisigner_mlp.pth`) | `69,530` | Multi-benchmark (`5` sets) | Combined | **`95.39%`** | `0.9523` |
| `UnifiedStaticMoE` (`setu_unified_static_moe_mlp.pth`) | `693,743` | `realsign` | `4,765` | **`94.67%`** | `0.9540` |
| `UnifiedStaticMoE` | `693,743` | `static_isl` | `750` | `88.53%` | `0.8982` |
| `UnifiedStaticMoE` | `693,743` | `isl_master` | `1,445` | **`96.40%`** | `0.9658` |
| `UnifiedStaticMoE` | `693,743` | `hf_isl` | `499` | **`95.59%`** | `0.9560` |
| `UnifiedStaticMoE` | `693,743` | `setu_custom` | `112` | **`93.75%`** | `0.8494` |
| `UnifiedStaticMoE` | `693,743` | `isl_numerals` | `287` | **`96.17%`** | `0.9679` |
| **Combined `UnifiedStaticMoE` Total** | **`693,743`** | **All `6` static benchmarks** | **`7,858`** | **`94.50%`** | **`0.9153`** |
| Standalone Numerals (`isl_numerals_mlp.pth`) | `67,466` | `numerals_test` | `287` | **`96.17%`** | `0.9619` |
| Standalone Hindi Vowels (`isl_hindi_vowels_mlp.pth`) | `67,208` | `hindi_vowels_test` | `208` | **`96.15%`** | `0.9613` |

**Ablation on Two-Hand Lockout (`realsign_dualhand_126d.npz`, `n = 4,765`):**
- Without `two_hands_webcam`: `96` alpha-to-digit errors (`47` two-handed `Q -> 9`, `35` `S -> 0`).
- With `_should_lock_numerals` (`two_hands_webcam=True` + `max(p_alpha) >= 0.30`) and `Q <-> 9` pair mapping: cross-domain digit leaks reduced **`96 -> 49`**, eliminating two-handed `Q -> 9` errors (**`47 -> 0`**).

### 10.3 Dynamic Architecture Ablation & Rejection Gates

| Architecture / Stage | Classes | Test `n` | Raw Acc | Active Trim Acc | Ens / Predict Acc | Top-3 | Macro-F1 | Static / Lift / Frozen `no_sign` Rejection |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Amrita LSTM | 49 | 98 | `80.61%` | — | `80.61%` | `90.82%` | `0.7893` | N/A |
| Legacy 80/10/10 BiLSTM | 53 | 104 | `81.73%` | — | `81.73%` | — | `0.8069` | Minimal |
| `AmritaTemporalConvBiLSTM` | 53 | 104 | `86.54%` | `88.46%` | — | — | — | Hard-negative trained |
| **`AmritaHybridDynamicNet`** *(eval report)* | **53** | **103** *(of 104)* | **`90.29%`** | **`95.15%`** | **`93.20%`** | **`98.06%`** | **`0.9252`** | **`100.00% / 100.00% / 100.00%`** (`n=108/108/58`) |
| **`AmritaPhraseClassifier.predict()`** (`T=0.98`, `0.40`) | **53** | **103** | — | — | **`94.17%`** *(val `94.23%`)* | `98.08%` *(val)* | `0.9396` *(val)* | **`100.00% / 100.00% / 100.00%`** (`n=108/108/60`) |
| `UnifiedDynamicAdapter` (`287`-class) | 287 | 103 | — | — | **`94.17%`** (`excl=False`) | — | — | **`100.00% / 100.00% / 100.00%`** (`n=108/108/60`) |

### 10.4 Facial Expression Held-Out `6x6` Confusion Matrix (`FacialExpressionMLP`, `n = 7,288`)

Observed counts from [`reports/facial_expression_training_report.json`](../reports/facial_expression_training_report.json):

| True \ Predicted | `neutral` | `question` | `happy` | `angry` | `distress` | `sad` | Support | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`neutral`** | **948** | 123 | 78 | 157 | 32 | 167 | 1,505 | `62.99%` |
| **`question_surprise`** | 147 | **656** | 60 | 53 | 158 | 44 | 1,118 | `58.68%` |
| **`happy_polite`** | 121 | 55 | **1,441** | 64 | 11 | 54 | 1,746 | `82.53%` |
| **`angry_negation`** | 191 | 74 | 85 | **645** | 59 | 121 | 1,175 | `54.89%` |
| **`distress_pain`** | 65 | 145 | 36 | 54 | **332** | 64 | 696 | `47.70%` |
| **`sad_unwell`** | 231 | 54 | 82 | 137 | 55 | **489** | 1,048 | `46.66%` |

- Upgrading visual inference to `FacialVisionNet` (`EfficientNet-B0`, `4,015,234` params, `n = 8,303` face crops) boosts overall accuracy from **`61.90%` -> `79.85%`** and Macro-F1 from **`0.5915` -> `0.7613`** (`RAF-DB 84.55%`, `AffectNet 77.10%`).

### 10.5 Observed Dynamic Misclassifications & Error Analysis

- **Amrita 49-Class Baseline Top Confusions ([`amrita_slr_evaluation_report.json`](../reports/amrita_slr_evaluation_report.json)):** `afternoon -> nose` (`2`), `eat -> nose` (`2`), `monsoon -> stand` (`1`), `angry -> bad` (`1`), `bad -> nose` (`1`), `friend -> drinking` (`1`), `music -> you_are_perfect` (`1`), `sit -> help` (`1`).
- **Upgraded `AmritaHybridDynamicNet` Ensemble (`7 / 103` raw+trim errors before thresholding):** `angry -> brother`, `bad -> angry`, `nose -> eat`, `teeth -> sorry`, `good_morning -> hello`, `no_sign -> today`, `no_sign -> hello`. Notably, `afternoon -> nose` confusions were completely resolved while hand-near-face co-articulated pairs (`nose <-> eat`, `teeth <-> sorry`) account for remaining subtle errors.

### 10.6 End-to-End Automated Test & Verification Suite

Verified after all final code edits:
- **`compileall`:** Exited `0` across backend, models, and training modules.
- **Backend / ML `pytest tests/ -q` (`38` `test_*.py` files in [`tests/`](../tests)):** **`325 passed, 2 skipped`** in `145.93s` (hardware camera tests skipped in headless mode).
- **Frontend `vitest run`:** **`7 files passed, 29 tests passed`** in `7.47s` (`apiService.test.ts`, `components.test.tsx`, `edgeOnnxInference.test.ts`, `facialGeometry.test.ts`, `islGloss.test.ts`, `modeSelector.test.tsx`, `tts.test.ts`).
- **Merged & Exported Equivalence:** `UnifiedMasterModule` lossless diff = **`0.00e+00`** across all 6 sub-components; ONNX max logit diffs `1.34e-05` (`static_moe`), `1.91e-06` (`facial_mlp`), `5.25e-06` (`facial_vision`).

---

## Chapter 11: Honest Limitations, Threats to Validity & Future Directions

1. **Dynamic Dataset Size & Signer Generalization:** `isl_dynamic_master_53class.npz` holds `1,026` total sequences (~`15–20` raw clips per class, `2` test clips for most Amrita classes; zero-hand `custom_hello_*` files excluded via `active_counts >= 3`, yielding `103` valid test clips out of `104`). High test accuracy (`93.20%–95.15%`) depends heavily on GPU geometric/temporal augmentation; large-cohort unseen-signer multi-room trials remain future work.
2. **INCLUDE-263 Studio vs. Webcam Gap:** Pretrained `INCLUDELstmModel` carries an upstream `56.24%` checkpoint accuracy across `263` classes on `1920x1080` studio captures. In live `unified` mode, SETU restricts default dynamic predictions to verified Amrita classes (`restrict_to_verified_master=True`).
3. **Irreducible 1-Hand Static Homographs:** Although two-hand digit collisions (`Q->9`) dropped to `0` (`47 -> 0`) under webcam lockout, identical single-handed postures (`S/0`, `V/2`, `O/0`, `W/5`) cannot be separated in single-frame geometry without Left/Right user disambiguation or opting into temporal context biasing (`enable_context_prior=False` by default).
4. **Heuristic vs. Learned Temporal Spotters:** Arbitration (`ws_unified_router.py`) relies on calibrated thresholds (`0.025 / 0.055 / 0.42`) and `3`-frame settling windows; boundary jitter between fast consecutive static letters and slow dynamic gestures can briefly pause output in `idle`.
5. **Facial Occlusion & Affect Overlap:** Landmark-only facial recognition struggles on `distress_pain` (`0.494` F1) and `sad_unwell` (`0.492` F1) and weakens when hands touch the face (`nose`, `teeth`, `eat`), though `EfficientNet-B0` (`79.85%`) and sticky sign-window peak tracking mitigate frame noise.
6. **Runtime Dependencies & Mocked CI Scope:** `edge-tts` audio requires live network access; loading `YOLOv8s-Worldv2`, `Qwen2.5-0.5B`, and `UnifiedMasterModule` concurrently increases VRAM/RAM demand; WebSocket CI suites execute over FastAPI `TestClient` rather than physical multi-camera trials.
7. **Legacy Documentation Drift Note:** [`models/WEIGHTS_REGISTRY.md`](../models/WEIGHTS_REGISTRY.md) retains earlier milestone descriptions; this master document and the JSON files in [`reports/`](../reports) reflect the current verified system state.

---

## Chapter 12: Complete Model, Router & FastAPI Source Code Implementations (0-to-100 Reference)

This chapter provides the exact, verified PyTorch neural module code, continuous arbitration logic, and FastAPI endpoint handlers taken directly from the active repository modules.

### 12.1 Base Static & Numeral Specialist (`RealSignMLP`)
*Source: [`models/adapters/realsign.py`](../models/adapters/realsign.py) (`L89–L125`). Serves both 26-class Alphabet (`69,530` params) and 10-class Numeral (`67,466` params) experts.*

```python
class RealSignMLP(nn.Module):
    """PyTorch MLP Classifier for 26-class ISL Hand Alphabet Recognition."""

    def __init__(
        self,
        input_dim: int = 89,
        hidden1: int = 128,
        hidden2: int = 64,
        num_classes: int = 26,
        dropout: float = 0.2,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.use_batchnorm = use_batchnorm
        if use_batchnorm:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden1),
                nn.BatchNorm1d(hidden1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden1, hidden2),
                nn.BatchNorm1d(hidden2),
                nn.ReLU(),
                nn.Linear(hidden2, num_classes),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden1, hidden2),
                nn.ReLU(),
                nn.Linear(hidden2, num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
```

### 12.2 Unified Static + Numerical Mixture-of-Experts (`UnifiedStaticMoE` & Physical Lockout)
*Source: [`models/adapters/unified_static_moe.py`](../models/adapters/unified_static_moe.py) (`L64–L325` and `L415–L468`). Combines frozen Alphabet + Numeral MLPs, an in-graph 198-D anatomical Residual Head, Domain Router, Static Validity Gate, and deterministic 2-hand digit suppression.*

```python
class JointResidualBlock36(nn.Module):
    """LayerNorm-GELU residual block for joint 198-D coordinate + anatomical feature head."""

    def __init__(self, dim: int, dropout: float = 0.18) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class UnifiedStaticMoE(nn.Module):
    """Unified 36-class MoE combining Alphabet (26) + Numeral (10) MLPs with a joint 198-D geometric discriminator."""

    def __init__(
        self,
        alpha_arch: Optional[Dict[str, Any]] = None,
        num_arch: Optional[Dict[str, Any]] = None,
        router_hidden1: int = 128,
        router_hidden2: int = 64,
        dropout: float = 0.18,
        use_joint_head: bool = False,
        joint_hidden1: int = 384,
        joint_hidden2: int = 192,
        joint_dropout: float = 0.18,
        use_static_gate: bool = False,
    ) -> None:
        super().__init__()
        alpha_cfg = alpha_arch or {"input_dim": 126, "hidden1": 208, "hidden2": 96, "num_classes": 26, "dropout": 0.16, "use_batchnorm": True}
        num_cfg = num_arch or {"input_dim": 126, "hidden1": 256, "hidden2": 128, "num_classes": 10, "dropout": 0.22, "use_batchnorm": True}
        self.use_joint_head = bool(use_joint_head)
        self.use_static_gate = bool(use_static_gate)

        self.alpha_expert = RealSignMLP(
            input_dim=int(alpha_cfg.get("input_dim", 126)),
            hidden1=int(alpha_cfg.get("hidden1", 208)),
            hidden2=int(alpha_cfg.get("hidden2", 96)),
            num_classes=int(alpha_cfg.get("num_classes", 26)),
            dropout=float(alpha_cfg.get("dropout", 0.16)),
            use_batchnorm=bool(alpha_cfg.get("use_batchnorm", True)),
        )
        self.num_expert = RealSignMLP(
            input_dim=int(num_cfg.get("input_dim", 126)),
            hidden1=int(num_cfg.get("hidden1", 256)),
            hidden2=int(num_cfg.get("hidden2", 128)),
            num_classes=int(num_cfg.get("num_classes", 10)),
            dropout=float(num_cfg.get("dropout", 0.22)),
            use_batchnorm=bool(num_cfg.get("use_batchnorm", True)),
        )

        self.log_temp_alpha = nn.Parameter(torch.zeros(1))
        self.log_temp_num = nn.Parameter(torch.zeros(1))

        triplets = torch.tensor(FINGER_JOINT_TRIPLETS_15, dtype=torch.long)
        self.register_buffer("triplet_a", triplets[:, 0])
        self.register_buffer("triplet_b", triplets[:, 1])
        self.register_buffer("triplet_c", triplets[:, 2])
        self.register_buffer("tip_idx", torch.tensor([4, 8, 12, 16, 20], dtype=torch.long))
        self.register_buffer("adj_a_idx", torch.tensor([4, 8, 12, 16], dtype=torch.long))
        self.register_buffer("adj_b_idx", torch.tensor([8, 12, 16, 20], dtype=torch.long))
        self.register_buffer("thumb_target_idx", torch.tensor([8, 12, 16, 20], dtype=torch.long))
        self.register_buffer("curl_tip_idx", torch.tensor([8, 12, 16], dtype=torch.long))
        self.register_buffer("curl_mcp_idx", torch.tensor([5, 9, 13], dtype=torch.long))

        if self.use_joint_head:
            self.rich_dim = 126 + 72
            self.joint_head_36 = nn.Sequential(
                nn.Linear(self.rich_dim, joint_hidden1),
                nn.LayerNorm(joint_hidden1),
                nn.GELU(),
                nn.Dropout(joint_dropout),
                JointResidualBlock36(joint_hidden1, dropout=joint_dropout),
                nn.Linear(joint_hidden1, joint_hidden2),
                nn.LayerNorm(joint_hidden2),
                nn.GELU(),
                nn.Dropout(joint_dropout * 0.5),
                nn.Linear(joint_hidden2, 36),
            )
            self.log_temp_joint = nn.Parameter(torch.zeros(1))
            self.mix_logit = nn.Parameter(torch.tensor([0.35], dtype=torch.float32))
            self.router_input_dim = 282
        else:
            self.rich_dim = 126 + 30
            self.router_input_dim = 202

        self.domain_router = nn.Sequential(
            nn.Linear(self.router_input_dim, router_hidden1),
            nn.LayerNorm(router_hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(router_hidden1, router_hidden2),
            nn.LayerNorm(router_hidden2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(router_hidden2, 2),
        )
        if self.use_static_gate:
            self.static_validity_head = nn.Sequential(
                nn.Linear(self.router_input_dim, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(96, 1),
            )
        else:
            self.static_validity_head = None

    @staticmethod
    def _should_lock_numerals(allow_numerals, two_hands_webcam: bool, p_alpha) -> bool:
        """All ISL numerals 0-9 are 1-handed; lock digits out when both webcam hands actively sign a letter."""
        return bool(allow_numerals is False or (two_hands_webcam and float(np.max(p_alpha)) >= 0.30))
```

### 12.3 Dual-Stream Dynamic Network (`AmritaHybridDynamicNet`)
*Source: [`models/adapters/amrita.py`](../models/adapters/amrita.py) (`L167–L366`). Applies strict missing-hand masking, speed-invariant displacement/RMS velocity stems, Multi-Scale ResTCN + BiGRU, Positional Transformer, and Cosine Hybrid classification.*

```python
class _SEBlock1D(nn.Module):
    """Channel Squeeze-and-Excitation gating across temporal hidden channels."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean(dim=1)).unsqueeze(1)


class _MultiScaleResTCNBlock(nn.Module):
    """Multi-scale dilated temporal convolution residual block with LayerNorm & SE."""

    def __init__(self, channels: int, dropout: float = 0.22) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.c3 = nn.Conv1d(channels, channels // 2, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(channels, channels // 2, kernel_size=5, padding=2)
        self.d2 = nn.Conv1d(channels, channels, kernel_size=3, padding=2, dilation=2)
        self.proj = nn.Linear(channels * 2, channels)
        self.norm2 = nn.LayerNorm(channels)
        self.se = _SEBlock1D(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ht = F.silu(self.norm1(x)).transpose(1, 2)
        m = torch.cat([self.c3(ht), self.c5(ht), self.d2(ht)], dim=1).transpose(1, 2)
        m = self.se(F.silu(self.norm2(self.proj(m))))
        return x + self.drop(m)


class _CosineHybridHead(nn.Module):
    """L2-normalized cosine prototype + residual linear classifier for small-shot classes."""

    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.pre = nn.Sequential(
            nn.Linear(in_dim, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.weight_cos = nn.Parameter(torch.randn(num_classes, 224) * 0.05)
        self.scale_cos = nn.Parameter(torch.tensor(16.0))
        self.linear_bias = nn.Linear(224, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pre(x)
        s = torch.clamp(self.scale_cos, 4.0, 30.0)
        return s * F.linear(F.normalize(feat, dim=-1), F.normalize(self.weight_cos, dim=-1)) + 0.35 * self.linear_bias(feat)


class AmritaHybridDynamicNet(nn.Module):
    """Dual-stream masked spatial/kinematic ResTCN + BiGRU & Temporal Transformer ensemble."""

    def __init__(
        self,
        input_size: int = 316,
        hidden_size: int = 160,
        num_layers: int = 2,
        num_classes: int = 53,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(input_size))
        self.register_buffer("x_inv_std", torch.ones(input_size))

        stem_d = hidden_size // 2
        self.spatial_stem = nn.Sequential(nn.Linear(158 + 158, stem_d), nn.LayerNorm(stem_d), nn.SiLU(), nn.Dropout(dropout * 0.4))
        self.motion_stem = nn.Sequential(nn.Linear(158 + 146 + 146 + 8, stem_d), nn.LayerNorm(stem_d), nn.SiLU(), nn.Dropout(dropout * 0.4))
        fused_d = stem_d * 2

        self.tcn1 = _MultiScaleResTCNBlock(fused_d, dropout=dropout * 0.6)
        self.tcn2 = _MultiScaleResTCNBlock(fused_d, dropout=dropout * 0.6)
        self.gru = nn.GRU(fused_d, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        d_bi = hidden_size * 2
        self.gru_attn = nn.Sequential(nn.Linear(d_bi, 96), nn.Tanh(), nn.Linear(96, 2, bias=False))
        self.gru_head = _CosineHybridHead(d_bi * 4, num_classes, dropout=dropout)

        self.pos_emb = nn.Parameter(torch.randn(1, 32, fused_d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=fused_d, nhead=4, dim_feedforward=fused_d * 2,
            dropout=min(0.30, dropout), activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.tf_norm = nn.LayerNorm(fused_d)
        self.tf_attn = nn.Sequential(nn.Linear(fused_d, 64), nn.Tanh(), nn.Linear(64, 2, bias=False))
        self.tf_head = _CosineHybridHead(fused_d * 4, num_classes, dropout=dropout)
        self.blend_logit = nn.Parameter(torch.tensor(0.35))

    def forward_with_branches(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(0)
        sp_in, mo_in = self._extract_kinematics(x)
        h = torch.cat([self.spatial_stem(sp_in), self.motion_stem(mo_in)], dim=-1)

        h_gru = self.tcn2(self.tcn1(h))
        gru_out, _ = self.gru(h_gru)
        z_gru = self.gru_head(self._pool_sequence(gru_out, self.gru_attn))

        T = h.shape[1]
        pos_slice = self.pos_emb[:, :min(T, self.pos_emb.shape[1]), :]
        if T > pos_slice.shape[1]:
            pos_slice = F.interpolate(pos_slice.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)
        tf_out = self.tf_norm(self.transformer(h + pos_slice))
        z_tf = self.tf_head(self._pool_sequence(tf_out, self.tf_attn))

        w_gru = 0.45 + 0.30 * torch.sigmoid(self.blend_logit)
        z_fused = w_gru * z_gru + (1.0 - w_gru) * z_tf
        return z_fused, z_gru, z_tf
```

### 12.4 AI4Bharat INCLUDE-263 Backbone & Facial NMM Backbones
*Sources: [`models/adapters/include.py`](../models/adapters/include.py) (`L37–L58`) and [`models/adapters/facial_nmm.py`](../models/adapters/facial_nmm.py) (`L115–L231`).*

```python
class INCLUDELstmModel(nn.Module):
    """Official AI4Bharat INCLUDE LSTM classifier (5-layer BiLSTM over 134-D keypoints)."""

    def __init__(self, config: INCLUDELstmConfig = INCLUDELstmConfig(), n_classes: int = 263) -> None:
        super().__init__()
        self.config = config
        self.n_classes = n_classes
        self.lstm = nn.LSTM(**asdict(config))
        in_features = config.hidden_size * 2 if config.bidirectional else config.hidden_size
        self.l1 = nn.Linear(in_features=in_features, out_features=n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = torch.max(out, dim=1).values
        if self.training:
            out = F.dropout(out, p=0.3)
        return self.l1(out)


class FacialVisionNet(nn.Module):
    """EfficientNet-B0 with embedded ImageNet normalization for 6-class facial NMM recognition."""

    def __init__(self, num_classes: int = 6, pretrained: bool = False, dropout: float = 0.25) -> None:
        super().__init__()
        import torchvision.models as tv_models

        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_inv_std", torch.tensor([1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225]).view(1, 3, 1, 1))
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = tv_models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(nn.Dropout(p=dropout, inplace=True), nn.Linear(in_features, num_classes))
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((x - self.rgb_mean) * self.rgb_inv_std)


class ResidualMLPBlock(nn.Module):
    """Residual BatchNorm-SiLU feed-forward block for 84-D facial vectors."""

    def __init__(self, dim: int, dropout: float = 0.28) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class FacialExpressionMLP(nn.Module):
    """Standardized 2-block residual MLP mapping raw 84-D facial vectors -> 6 intents."""

    def __init__(self, input_dim: int = 84, hidden1: int = 320, hidden2: int = 128, num_classes: int = 6, dropout: float = 0.28) -> None:
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("x_inv_std", torch.ones(input_dim, dtype=torch.float32))
        self.stem = nn.Sequential(nn.Linear(input_dim, hidden1), nn.BatchNorm1d(hidden1), nn.SiLU(), nn.Dropout(dropout))
        self.res1 = ResidualMLPBlock(hidden1, dropout=dropout)
        self.res2 = ResidualMLPBlock(hidden1, dropout=dropout)
        self.head = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden1, hidden2), nn.BatchNorm1d(hidden2), nn.SiLU(),
            nn.Dropout(min(dropout * 0.6, 0.20)), nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.x_mean) * self.x_inv_std
        return self.head(self.res2(self.res1(self.stem(z))))
```

### 12.5 Consolidated Master Container (`UnifiedMasterModule`)
*Source: [`models/adapters/unified_master.py`](../models/adapters/unified_master.py) (`L33–L92`). Merges Static MoE, Amrita Hybrid, and INCLUDE-263 into `setu_unified_master.pth` (`10,201,619` params).*

```python
class UnifiedMasterModule(nn.Module):
    """Single nn.Module holding merged static (A-Z, 0-9) and dynamic (Amrita 53 + INCLUDE 263) weights."""

    def __init__(self, static_arch, amrita_arch, amrita_classes, amrita_probe_sd=None, include_cfg=None, n_include_classes: int = 263) -> None:
        super().__init__()
        self.static_moe = UnifiedStaticMoE(
            alpha_arch=static_arch.get("alpha_arch"),
            num_arch=static_arch.get("num_arch"),
            router_hidden1=int(static_arch.get("router_hidden1", 128)),
            router_hidden2=int(static_arch.get("router_hidden2", 64)),
            dropout=float(static_arch.get("dropout", 0.18)),
            use_joint_head=bool(static_arch.get("use_joint_head", False)),
            joint_hidden1=int(static_arch.get("joint_hidden1", 384)),
            joint_hidden2=int(static_arch.get("joint_hidden2", 192)),
            joint_dropout=float(static_arch.get("joint_dropout", 0.18)),
            use_static_gate=bool(static_arch.get("use_static_gate", False)),
        )
        self.dynamic_amrita = build_amrita_module(amrita_arch, amrita_probe_sd or {}, num_classes=len(amrita_classes))
        inc_cfg = include_cfg or {}
        self.dynamic_include = INCLUDELstmModel(
            INCLUDELstmConfig(
                input_size=int(inc_cfg.get("input_size", 134)),
                hidden_size=int(inc_cfg.get("hidden_size", 256)),
                num_layers=int(inc_cfg.get("num_layers", 5)),
                batch_first=True,
                bidirectional=bool(inc_cfg.get("bidirectional", True)),
                dropout=float(inc_cfg.get("dropout", 0.2)),
            ),
            n_classes=int(n_include_classes),
        )

    def forward(self, x_static_126d=None, x_amrita_316d=None, x_include_134d=None):
        outputs = {}
        if x_static_126d is not None:
            logits_36, gate_probs, _, _, _ = self.static_moe.forward_with_details(x_static_126d)
            outputs["logits_static_36"] = logits_36
            outputs["gate_probs_static"] = gate_probs
        if x_amrita_316d is not None:
            outputs["logits_dynamic_amrita"] = self.dynamic_amrita(x_amrita_316d)
        if x_include_134d is not None:
            outputs["logits_dynamic_include"] = self.dynamic_include(x_include_134d)
        return outputs
```

### 12.6 Continuous Arbitration Decision Gate (`ws_unified_router.py`)
*Source: [`backend/app/websocket/ws_unified_router.py`](../backend/app/websocket/ws_unified_router.py) (`L231–L285` and `L424–L473`). Controls 2D kinetic projection (`Z = 0`), settled dynamic gating, two-hand rejection, and cooldown arbitration.*

```python
# In step_unified_routing(...): project 21 hand points onto 2D screen plane (Z=0)
pts_2d = np.asarray(hand_pts_21x3, dtype=np.float32).copy()
pts_2d[:, 2] = 0.0
r_state, r_ke, r_trig = state.kinetic_segmenter.process_frame(pts_2d, dt=1.0 / 30.0)

def resolve_unified_dynamic_decision(
    seq_pred: Any,
    static_candidate: Any,
    seq_travel: float,
    is_entry_lift: bool,
    seq_thresh: float,
    motion_settled_now: bool = False,
    finger_artic: float = -1.0,
) -> bool:
    """Decide whether a dynamic prediction beats static hold + no_sign + margin gates."""
    if not (
        seq_pred
        and getattr(seq_pred, "is_known_sign", False)
        and getattr(seq_pred, "label", "") not in ("", "no_sign", "unknown", "Awaiting Sign Input")
    ):
        return False

    min_conf_gate = UNIFIED_DYNAMIC_SETTLED_MIN_CONF if motion_settled_now else UNIFIED_DYNAMIC_MIN_CONF
    max_nosign_gate = UNIFIED_DYNAMIC_SETTLED_MAX_NOSIGN_PROB if motion_settled_now else UNIFIED_DYNAMIC_MAX_NOSIGN_PROB
    min_margin_gate = UNIFIED_DYNAMIC_SETTLED_MIN_MARGIN if motion_settled_now else UNIFIED_DYNAMIC_MIN_MARGIN

    dyn_conf = float(getattr(seq_pred, "confidence", 0.0))
    if dyn_conf < max(float(seq_thresh), min_conf_gate):
        return False

    probs = getattr(seq_pred, "probabilities", None) or {}
    p_no_sign = float(probs.get("no_sign", 0.0))
    if p_no_sign >= max_nosign_gate:
        return False

    active_probs = sorted((float(v) for k, v in probs.items() if k != "no_sign"), reverse=True)
    top1_prob = max(dyn_conf, active_probs[0]) if active_probs else dyn_conf
    top2_prob = active_probs[1] if len(active_probs) >= 2 else 0.0
    if (top1_prob - top2_prob) < min_margin_gate:
        return False

    if seq_travel < UNIFIED_DYNAMIC_MIN_TRAVEL and finger_artic < UNIFIED_DYNAMIC_MIN_FINGER_ARTIC:
        return False

    if (
        static_candidate is not None
        and getattr(static_candidate, "is_known_sign", False)
        and float(getattr(static_candidate, "confidence", 0.0)) >= 0.72
    ):
        if is_entry_lift and dyn_conf < 0.85:
            return False
        if not motion_settled_now and dyn_conf < 0.55 and p_no_sign >= 0.10:
            return False

    return True
```

### 12.7 FastAPI Endpoint Handlers (`main.py`, `predict.py`, `nlp.py`)
*Sources: [`backend/app/main.py`](../backend/app/main.py), [`backend/app/api/endpoints/predict.py`](../backend/app/api/endpoints/predict.py), [`backend/app/api/endpoints/nlp.py`](../backend/app/api/endpoints/nlp.py).*

```python
# --- backend/app/main.py: Router mounting + duplex WebSocket stream ---
app.include_router(predict_router, prefix="/api")
app.include_router(models_router, prefix="/api")
app.include_router(video_router, prefix="/api")
app.include_router(dataset_router, prefix="/api")
app.include_router(vocabulary_router, prefix="/api")
app.include_router(nlp_router, prefix="/api")

@app.websocket("/api/v1/ws/recognize")
@app.websocket("/ws/recognize")
async def recognize_ws(websocket: WebSocket, model: Optional[str] = None, threshold: Optional[float] = None):
    await websocket_recognize(websocket, model=model, threshold=threshold)

# --- backend/app/api/endpoints/predict.py: Single-frame static prediction ---
@router.post("/predict", response_model=PredictionResponse)
def predict_letter(payload: LandmarkRequest) -> PredictionResponse:
    return classifier_service.predict_request(payload)

# --- backend/app/api/endpoints/nlp.py: Indic/English translation + Edge-TTS ---
@router.post("/translate", response_model=TranslateResponse)
async def translate_gloss(request: TranslateRequest) -> TranslateResponse:
    # 1. Collapse repeated static letters + 179-word phonological SpellCorrector
    # 2. Match canonical idioms OR ISLSyntaxTransformer / Qwen2.5 + _apply_facial_intent
    # 3. Direct SOV Indic mapping across hi, ta, te, kn, ml
    ...

@router.post("/to-gloss", response_model=ReverseGlossResponse)
async def english_to_isl_gloss(request: ReverseGlossRequest) -> ReverseGlossResponse:
    # Reorders English SVO -> ISL SOV gloss tokens for 3D HumanForge playback
    ...

@router.post("/tts")
async def synthesize_speech(request: TTSRequest) -> Response:
    # Streams Microsoft Edge-TTS MP3 with 64-entry LRU cache + facial intent rate/pitch prosody
    ...
```

---

## Appendix A: Master Codebase & Model Artifact Inventory

| Path | Role | Key Verified Artifact / Details |
|---|---|---|
| [`models/adapters/unified_master.py`](../models/adapters/unified_master.py) | Single unified `10.20M`-param model container | Wraps `static_moe` + `dynamic_amrita` + `dynamic_include` (`39.01 MB`) |
| [`models/adapters/unified_static_moe.py`](../models/adapters/unified_static_moe.py) | 36-class static Mixture of Experts | `_should_lock_numerals`, `CROSS_DOMAIN_AMBIGUITY_PAIRS`, `JointResidualBlock36` |
| [`models/adapters/amrita.py`](../models/adapters/amrita.py) | Upgraded 53-class dynamic architecture | `AmritaHybridDynamicNet` (`2.26M`), 2-view `[raw, trim]` `predict()` |
| [`models/adapters/dynamic_unified.py`](../models/adapters/dynamic_unified.py) | 287-class deduplicated dynamic adapter | Deduplicates `29` overlapping tokens between Amrita (`53`) & INCLUDE (`263`) |
| [`models/adapters/facial_nmm.py`](../models/adapters/facial_nmm.py) | Multimodal facial NMM intent engine | 84-D ResMLP + `EfficientNet-B0` + ViT fusion + `FacialMeaningTracker` |
| [`backend/app/websocket/ws_unified_router.py`](../backend/app/websocket/ws_unified_router.py) | Continuous static/numeric/dynamic state machine | 2D wrist travel + `sequence_finger_articulation` + entry-lift & cooldown break |
| [`backend/app/websocket/ws_frame.py`](../backend/app/websocket/ws_frame.py) | Streaming WebSocket frame orchestrator | Parallel decode, MediaPipe, CLAHE, async gather, NMM, NLP dispatch |
| [`backend/app/websocket/ws_debouncer.py`](../backend/app/websocket/ws_debouncer.py) | Streak, head-nod commit & Left/Right disambiguation | Non-blocking visual Left/Right selector |
| [`backend/app/services/nlp/syntax_transformer.py`](../backend/app/services/nlp/syntax_transformer.py) | Rule-based SOV -> SVO & emotion modulation | `_apply_facial_intent` preserves lexical meaning across 6 intents |
| [`backend/app/services/nlp/indic_transformer.py`](../backend/app/services/nlp/indic_transformer.py) | Multilingual Indic translation engine | `94` canonical idioms, `110` lexicon entries across `hi, ta, te, kn, ml` |
| [`frontend/src/humanforge/runtime.ts`](../frontend/src/humanforge/runtime.ts) | Photorealistic 3D signing avatar engine | MakeHuman/MPFB2 PBR mesh + `52`-bone Mixamo rig + ARKit blendshapes |
| [`training/retrain_decollided_dynamic.py`](../training/retrain_decollided_dynamic.py) | GPU dynamic training pipeline | GPU-vectorized augmentation, intra-active Mixup, EMA validation selection |
| [`training/train_unified_static_moe.py`](../training/train_unified_static_moe.py) | Static MoE training & ONNX exporter | Joint residual + OOD static-validity + opset 14 `.onnx` parity check |

---

## Appendix B: Guide for Using This Document Across Report, Journal & Research Paper Formats

| Publication Type | Chapters to Use Directly | Focus & Framing Guidance |
|---|---|---|
| **1. Academic / Engineering Project Report (Full Book / Thesis)** | **All Chapters (`Title–Ch. 11` + `Appendices A–B`)** | Complete SRS (`Ch. 3`), Use Cases (`Ch. 4`), all Mermaid UML diagrams (`Ch. 5`), exact feature schemas (`Ch. 6`), system APIs (`Ch. 9`), verified test results (`Ch. 10`), and honest limits (`Ch. 11`). |
| **2. Extended Journal Paper (Full-System Assistive Computing)** | **Abstract + `Ch. 1, 2, 5.1/5.3, 6, 7, 8, 9, 10, 11`** | Emphasize end-to-end multimodal synergy: continuous mode-free routing + emotion-preserving NMM syntax & Edge-TTS + multilingual Indic alignment + transparent error/limitation disclosures. |
| **3. Conference Research Paper (Compact 6–8 Pages)** | **Abstract + `Ch. 1, 2, 6.2, 7.1–7.3, 8 (Algs 1–3), 10.1–10.5, 11`** | Highlight three verifiable algorithmic contributions: **(1) `AmritaHybridDynamicNet`** (`80.61% -> 94.17%` `predict()` accuracy with `100%` static/lift/frozen rejection); **(2) `UnifiedStaticMoE`** (`94.50%` over 36 classes + `0` two-hand `Q->9` leaks); **(3) Continuous 2D Wrist + Intrinsic Finger-Articulation Routing**. |
