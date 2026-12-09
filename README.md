<div align="center">
  <img src="docs/logo-transparent.png" alt="SETU — Indian Sign Language AI Platform" width="420" />

  <br />

  **सेतु (SETU) — Bridging Silence and Speech Through On-Device AI**

  Real-time Indian Sign Language recognition, facial meaning understanding, and bidirectional 3D avatar translation, running locally on a standard laptop webcam.

  <br />

  [`Documentation`](docs/SETU_COMPLETE_PROJECT_DOCUMENTATION.md) · [`Architecture`](docs/architecture/ARCHITECTURE.md) · [`Engineering Report`](report.md) · [`Share Package`](send/) · [`API`](http://localhost:8000/docs) · [`BibTeX`](#citation)

  <br />

  ![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-3776AB?style=flat-square&logo=python&logoColor=white)
  ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
  ![Pytest](https://img.shields.io/badge/Tests-354%20Pytest%20Cases-brightgreen?style=flat-square&logo=pytest)

</div>

---

## Overview

SETU recognizes authentic dual-hand Indian Sign Language (ISL) gestures and non-manual facial expressions from a standard webcam and translates them into **6 languages — English (`EN`), Hindi (`HI`), Tamil (`TA`), Telugu (`TE`), Kannada (`KN`), and Malayalam (`ML`)**.

Its unified runtime (`setu_unified_master.pth`, `39.01 MB`) consolidates **36 static signs (`A–Z` and `0–9`)** and **287 deduplicated dynamic signs** (combining the 53-class Conv1D+BiLSTM+Attention phrase backbone and AI4Bharat INCLUDE 263-class LSTM), paired with an upgraded multimodal **Facial Meaning Engine (`FacialJointFusionNet`, `82.62%` test accuracy across 8,303 faces, `20.12 ms` CPU ONNX)** that classifies 6 semantic facial intents and enables hands-free sentence control via head nods and shakes. Open-vocabulary `YOLOv8s-Worldv2` fuses held-object context (**Show-and-Sign**), and hearing users can type or speak English to drive a **3D rigged humanoid avatar** that signs back in ISL.

---

## Key Features

| Vision & Detection | Neural Models | Communication & Control |
|:-------------------|:--------------|:------------------------|
| MediaPipe 543-point Holistic + FaceMesh extraction | `setu_unified_master.pth`: 36 static + 287 dynamic | 6 languages: EN / हिंदी / தமிழ் / తెలుగు / ಕನ್ನಡ / മലയാളം |
| Adaptive CLAHE low-light enhancement (`luma < 35%`) | Static 36-class MoE: `94.50%` unified test (`95.85%` merged check) | Bidirectional: sign → speech AND speech/text → 3D avatar |
| Eye-aligned `192×192` facial crop + `84-D` ARKit/FACS | Dynamic 53-class Master ConvBiLSTM: `90.17%` test (`100%` top-5) | `FacialJointFusionNet`: `82.62%` test (`0.7951` Macro-F1) |
| `YOLOv8s-Worldv2` Show-and-Sign object context fusion | Hot-swappable WebSocket model tiers + ONNX CPU inference | Head nod commits sign (`≥ 14°`) · head shake undoes (`≥ 18°`) |
| Wrist-centric `126-D` & spatio-temporal `316-D` vectors | Temperature calibration + zero-leakage `80/10/10` splits | Custom user sign recording (`custom/`) & consent-gated active learning (`feedback/`) |

---

## Live UI & Workspaces

### Translator Workspace — Sign to Text & Speech

The primary workspace captures webcam frames over a local WebSocket (`/api/v1/ws/recognize`), extracts 543 holistic landmarks, runs unified static/dynamic classification and multimodal facial intent estimation, reconstructs SOV glosses into natural SVO sentences across all 6 languages simultaneously, and speaks the active translation via browser TTS.

<div align="center">
  <img src="docs/report_assets/screenshots/01_camera_start.png" alt="SETU Translator workspace — camera initialization and readiness controls" width="390" />
  <img src="docs/report_assets/screenshots/03_supported_static_sign.png" alt="SETU Translator workspace — static fingerspelling recognition and 6-language output" width="390" />
</div>

<div align="center">
  <img src="docs/report_assets/screenshots/06_dynamic_sign.png" alt="SETU Dynamic continuous phrase recognition in action" width="390" />
  <img src="docs/report_assets/screenshots/08_speech_output.png" alt="SETU Multilingual speech output and sentence translation" width="390" />
</div>

### Text to Sign Workspace — 3D Humanoid Avatar

Type or speak English text and the 3D humanoid avatar converts English into ISL SOV gloss order and animates the corresponding signs back, with **Full Body**, **Hands Zoom**, and **Joint Glow** render modes.

<div align="center">
  <img src="docs/report_assets/screenshots/09_text_to_sign.png" alt="SETU Text-to-Sign 3D humanoid avatar signing ISL glosses" width="780" />
</div>

---

## Architecture

<div align="center">
  <img src="docs/report_assets/fig01_system_architecture.png" alt="SETU End-to-End System Architecture" width="780" />
</div>

```mermaid
flowchart LR
    Cam["Webcam Frame (JPEG)"] --> WS["/api/v1/ws/recognize"]
    WS --> MP["MediaPipe Holistic + FaceMesh (543 pts)"]
    MP --> Norm["126-D / 316-D / 84-D Invariant Features"]
    MP --> Crop["192x192 Eye-Aligned Face Crop"]
    Norm --> Unified["setu_unified_master (Static 36 MoE + Dynamic 287)"]
    Norm --> Facial["FacialJointFusionNet (ONNX) + ViT Ensemble"]
    Crop --> Facial
    Unified --> Debounce["Temporal Debouncer + Head-Nod Lock"]
    Facial --> Debounce
    Debounce --> NLP["SOV-to-SVO Grammar + 6 Indic Languages + TTS"]
```

<div align="center">
  <img src="docs/report_assets/fig02_model_architecture.png" alt="SETU Multimodal Neural Architectures" width="390" />
  <img src="docs/report_assets/fig03_activity_diagram.png" alt="SETU Real-Time Inference & Feedback Activity Diagram" width="390" />
</div>

### End-to-End Measured Pipeline Performance

Measured on the reference workstation (`NVIDIA GeForce RTX 3050 6GB Laptop GPU` + CPU ONNX Runtime, 2 threads; full telemetry in [measured_benchmarks.json](docs/report_assets/measured_benchmarks.json)):

| Stage | Component | Measured Latency |
|:------|:----------|-----------------:|
| Vision extraction | MediaPipe Holistic + FaceMesh (543 points) | `49.6 ms` mean |
| Static + Dynamic unified inference | `setu_unified_master` (CPU) | `5.73 ms` |
| Dynamic phrase ConvBiLSTM | `isl_dynamic_master_bilstm` (CPU) | `2.60 ms` |
| Facial blendshape MLP | `facial_expression_mlp` (84-D ARKit/FACS) | `2.18 ms` (p50) |
| Multimodal facial vision + geo ONNX | `FacialJointFusionNet` (`192×192` + `84-D`, CPU 2-thread) | `20.12 ms` |
| 6-language NLP grammar engine | ISL SOV → EN/HI/TA/TE/KN/ML translation | `0.12 ms` mean |
| **End-to-end WebSocket frame loop** | Holistic frame (`54.31 ms` mean, `58.19 ms` p95) | **`18.4 FPS` sustained** |
| **Live WS + Facial Joint round-trip** | Live server round-trip verification | `84.85 ms` |

### Facial Meaning Engine & Hands-Free Controls

SETU uses eye-aligned `192×192` RGB face crops paired with `84-D` ARKit blendshape/FACS geometric vectors (`FacialJointFusionNet`, `HSEmotion enet_b2_8` backbone + clean ViT teacher distillation) plus head-pose tracking for both grammar modulation and hands-free UI control:

- **6 Semantic Non-Manual Intents:** `neutral`, `question_surprise`, `happy_polite`, `angry_negation`, `distress_pain`, `sad_unwell` — altering sentence tone/punctuation (e.g., interrogative vs urgent/negated output for identical hand glosses) while reporting passive live emotion confidence.
- **Hands-Free Buffer Controls:** Downward head nod (`≥ 14°` pitch) commits a recognized sign into the sentence buffer; lateral head shake (`≥ 18°` yaw) deletes the previous token.

### Spatial Invariance — Distance-Agnostic Recognition

Raw MediaPipe coordinates break as the signer moves toward or away from the camera. SETU normalizes every frame around the wrist:
1. Translate all 21 hand landmarks so the wrist (`L0`) lies at origin `(0, 0, 0)`.
2. Scale coordinates by the Euclidean span between wrist (`L0`) and middle MCP (`L9`), creating a distance-invariant `63-D` per-hand (`126-D` dual-hand) representation; dynamic sequences append `33` pose/trajectory and inter-hand features to form `316-D` tensors across 20-frame windows.

### NLP Grammar Engine (SOV → SVO + Multilingual Indic)

ISL follows Subject–Object–Verb (SOV) syntax. SETU applies deterministic WH-inversion, NMM negation/interrogative inflection, phonological spell-correction, and optional neural translation (`Qwen2.5-0.5B` / Indic transformers):

```text
Signed tokens:   ME  →  WATER  →  DRINK  →  [facial intent: question_surprise]
ISL SOV gloss:   ME WATER DRINK
SVO English:     "Do I want to drink water?"
Hindi  (SOV):    "क्या मुझे पानी पीना है?"
Tamil  (SOV):    "நான் தண்ணீர் குடிக்க வேண்டுமா?"
Telugu (SOV):    "నాకు నీళ్ళు తాగాలనుందా?"
```

---

## Models & Benchmarks

<div align="center">
  <img src="docs/report_assets/fig05_training_validation_curves.png" alt="SETU Training and Validation Convergence Curves" width="780" />
</div>

| Model / Engine | Weight File (`models/weights/`) | Scope | Verified Benchmark | Latency | Report |
|:---------------|:--------------------------------|:------|:-------------------|--------:|:-------|
| **SETU Unified Master** *(default)* | `setu_unified_master.pth` (39.01 MB) | 36 static (`A–Z, 0–9`) + 287 dynamic | `95.85%` static merged (`0.9335` F1), `94.50%` unified MoE (`7,858` test samples) | `5.73 ms` (CPU) | [Matrix](reports/evaluation_matrices/setu_unified_master_matrix.md) |
| **Dynamic Master ConvBiLSTM** | `isl_dynamic_master_bilstm.pth` (1.28 MB) | 53 conversational phrases (`316-D`) | `90.17%` held-out test (`99.57%` top-3, `100%` top-5, `0.9035` Macro-F1) | `2.60 ms` (CPU) | [Report](reports/isl_dynamic_master_evaluation_report.json) |
| **Facial Joint Fusion Net** | `facial_expression_vision.onnx` (31.48 MB) / `.pth` | 6 semantic intents (`192×192` + `84-D`) | **`82.62%`** held-out test (`8,303` faces, `0.7951` Macro-F1; `RAF-DB 85.30%`, `AffectNet 81.05%`) | `20.12 ms` (ONNX CPU) | [Report](reports/facial_expression_vision_report.json) |
| **Facial Blendshape MLP** | `facial_expression_mlp.pth` (1.87 MB) | `84-D` ARKit/FACS geometry + NMM | Fast geometry branch + nod/shake detection | `2.18 ms` (p50) | [Matrix](reports/evaluation_matrices/facial_expression_mlp_matrix.md) |
| **Amrita Phrase / Seq LSTM** | `amrita_isl_phrase_bilstm.pth` / `isl_sequence_lstm.pth` (1.28 MB) | Dynamic phrase sub-tiers | `98.50%` test on Amrita ConvBiLSTM check (`0.9093` F1) | `2.68 ms` | [Matrix](reports/evaluation_matrices/amrita_isl_phrase_bilstm_matrix.md) |
| **AI4Bharat INCLUDE LSTM** | `models/pretrained/include_no_cnn_lstm.pth` *(local/gitignored 83 MB)* | 263 ISL vocabulary signs | Merged into Unified Dynamic Adapter (`287` deduplicated) | `10–15 ms` | [Matrix](reports/evaluation_matrices/include_no_cnn_lstm_matrix.md) |
| **Disambiguation + YOLO-World** | Rule geometry + `yolov8s-worldv2.pt` *(optional)* | `M/N/T`, `U/V`, `O/C`, `Hello/Namaste`, held objects | Deterministic angle/spread checks + Show-and-Sign context | `< 1 ms` / on-demand | [Matrix](reports/evaluation_matrices/yolov8s_worldv2_matrix.md) |

Full evaluation reports, layer breakdowns, confusion matrices, and the compiled report live in [reports/](reports/), [report.md](report.md), [report.pdf](report.pdf), and [send/](send/).

---

## Installation

**Requirements:** Python 3.10–3.12, Node.js 18+, webcam, 8 GB RAM (16 GB + CUDA GPU recommended).

### Windows (One-Click)

```powershell
git clone https://github.com/Isobit7/SETU.git
cd SETU
.\setup.bat        # creates .venv, installs Python & Node deps, builds frontend, runs smoke test
.\SETU.bat         # interactive launcher (Option 1 starts backend on :8000 + frontend on :5173)
```

Open **http://localhost:5173** and allow camera access.

### Manual Setup (Linux / macOS / Windows)

```bash
# 1. Backend
git clone https://github.com/Isobit7/SETU.git && cd SETU
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```bash
# 2. Frontend (in a second terminal)
cd frontend
npm install
npm run dev
```

**Verify backend:** `curl http://localhost:8000/health` returns `{"status":"healthy","pipeline_ready":true,...}`.

<details>
<summary>GPU / CUDA Setup (optional — automatic ONNX/CPU fallback when absent)</summary>

1. Install [CUDA Toolkit 12.1+](https://developer.nvidia.com/cuda-downloads) compatible with PyTorch `2.5.x`.
2. Install CUDA-enabled PyTorch:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```
3. Verify: `python -c "import torch; print(torch.cuda.is_available())"` prints `True`.

</details>

### Environment Configuration

Configured in [config/settings.py](config/settings.py) (override via `.env` or shell environment):

| Variable | Default | Description |
|:---------|:--------|:------------|
| `SETU_HOST` | `127.0.0.1` | Server bind address |
| `SETU_PORT` | `8000` | FastAPI & WebSocket port |
| `SETU_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `CONFIDENCE_THRESHOLD_ALPHABET` | `0.30` | Minimum probability to emit static signs |
| `CONFIDENCE_THRESHOLD_SEQUENCE` | `0.35` | Minimum probability to emit dynamic signs |
| `STREAK_ALPHABET` / `STREAK_SEQUENCE` | `2` | Consecutive consistent frames before emission |
| `COOLDOWN_MS` | `350` | Refractory window between emitted signs (ms) |
| `SETU_EAGER_LOAD_QWEN` | `0` | Defer optional `Qwen2.5-0.5B` weights until requested |

---

## API & WebSocket Quickstart

Interactive OpenAPI docs: **http://localhost:8000/docs**

### WebSocket Streaming (`/api/v1/ws/recognize`)

```python
import asyncio, json, websockets

async def stream(jpeg_bytes: bytes):
    async with websockets.connect("ws://localhost:8000/api/v1/ws/recognize") as ws:
        await ws.send(jpeg_bytes)                  # binary JPEG webcam frame
        result = json.loads(await ws.recv())
        print(result.get("sign"), result.get("confidence"), result.get("facial_intent"))

        # Switch active model tier mid-session
        await ws.send(json.dumps({"action": "set_model", "model": "unified"}))

        # Override facial grammatical intent manually
        await ws.send(json.dumps({"action": "override_facial_intent", "intent": "question_surprise"}))
```

Accepted `set_model` values ([ws_common.py](backend/app/websocket/ws_common.py)): `unified` *(default)*, `realsign`, `isl_numerals`, `dynamic_unified`, `amrita_isl_phrase_bilstm`, `isl_mvp`, `isl_sequence_lstm`, `include_stream`.

### Core REST Endpoints

```bash
# Health & active model status
curl http://localhost:8000/health

# Active models, supported classes & vocabulary
curl http://localhost:8000/api/v1/models
curl http://localhost:8000/api/v1/vocabulary

# ISL gloss tokens -> English + 5 Indic languages (with facial intent)
curl -X POST http://localhost:8000/api/v1/nlp/translate \
  -H "Content-Type: application/json" \
  -d '{"tokens": ["ME", "WATER", "WANT"], "facial_intent": "question_surprise"}'

# English text -> ISL SOV gloss tokens (for 3D Avatar signing)
curl -X POST http://localhost:8000/api/v1/nlp/to-gloss \
  -H "Content-Type: application/json" \
  -d '{"text": "Where is the hospital?"}'

# List model evaluation matrices
curl http://localhost:8000/api/v1/models/matrices
```

---

## Workspaces

| Workspace | Purpose | Key Capabilities |
|:----------|:--------|:-----------------|
| **Translator** *(default)* | Real-time sign → text & speech | Unified static + dynamic recognition, 6-language output, Indic TTS, Head-Nod Lock, passive emotion badge |
| **Text to Sign** | Speech/text → 3D ISL avatar | SOV gloss conversion + Body / Hands Zoom / Joint Glow rendering modes |
| **Practice Studio** | Guided interactive sign learning | 3D reference rig with live accuracy gauge and streak progression |
| **Conversation Suite** | Bidirectional split-screen mode | Deaf user signs to voice while hearing user speaks to drive the 3D avatar |
| **Evaluation Dashboard** | Live telemetry & benchmark hub | Hardware metrics, model comparison matrices, confusion analysis |
| **Custom Sign & Video Modals** | Personalization & batch inference | Record custom prototypes (`POST /api/v1/dataset/record_sample`), retrain (`POST /api/v1/dataset/retrain`), upload videos (`POST /api/v1/recognize/video`) |

---

## Project Structure

```text
SETU/
├── backend/                # FastAPI app, WebSocket router, MediaPipe/YOLO vision, Indic NLP & TTS
├── frontend/               # React 19 + TypeScript + Three.js 3D avatar + ONNX edge inference
├── config/                 # Centralized immutable settings & DataPaths (config/settings.py)
├── models/                 # Model adapters, registry, label maps, active weights (models/weights/)
├── training/               # Zero-leakage 80/10/10 feature extraction, training, calibration & ONNX export
├── tests/                  # 354 Pytest test cases covering vision, facial NMM, API, NLP & WebSockets
├── scripts/                # Windows launchers (scripts/launchers/), audits, demos & dataset tools
├── docs/                   # Architecture guides, ADRs, showcase HTML, LaTeX & report_assets/
├── reports/                # Measured benchmark JSONs & per-model evaluation matrices
├── data/
│   ├── manifests/          # Controlled signer splits & clean dataset manifests
│   ├── raw/                # Local gitignored raw video/image corpora (static/, dynamic/, negative/)
│   └── processed/          # Local gitignored feature tensors (static/, dynamic/, facial/, custom/, feedback/, archive/)
├── send/                   # Self-contained shareable evaluation package (PDF, MD, 10 diagrams, 12 screenshots, JSONs)
├── report.md / report.pdf  # Complete engineering & usability evaluation report
├── SETU.bat / setup.bat    # One-click Windows environment bootstrap & workstation menu
```

---

## Testing

```bash
# Discover all collected backend tests (354 cases)
.venv/Scripts/python.exe -m pytest tests/ --collect-only -q

# Run core API (active endpoints), facial meaning-shift, and MVP safety suites
.venv/Scripts/python.exe -m pytest tests/test_facial_meaning_pipeline.py tests/test_isl_mvp_model.py -v
.venv/Scripts/python.exe -m pytest tests/test_api.py -k "not predict and not standalone_app" -v

# Run full Pytest suite
.venv/Scripts/python.exe -m pytest tests/ -v

# Frontend unit & component tests (Vitest)
cd frontend && npm test

# Windows end-to-end launcher verification
.\scripts\launchers\Verify_SETU.bat
```

---

## Contributing

Fork the repository, create a feature branch, verify `pytest` and `frontend` checks pass cleanly, and open a pull request against `main`. Review [`docs/internals/`](docs/internals/) and [`docs/architecture/ARCHITECTURE.md`](docs/architecture/ARCHITECTURE.md) before modifying shared model interfaces or WebSocket schemas.

---

## License

[MIT License](LICENSE) — free for academic, research, and assistive technology use.

---

## Citation

```bibtex
@software{setu2026,
  title  = {SETU: Real-Time Indian Sign Language Translation via On-Device Multimodal AI},
  author = {SETU Project Team},
  year   = {2026},
  url    = {https://github.com/Isobit7/SETU}
}
```

---

## Acknowledgments

- **Google MediaPipe Team** — real-time Holistic, Hand, and FaceMesh blendshape landmarkers.
- **AI4Bharat / IIT Madras** — INCLUDE Indian Sign Language video corpus.
- **Amrita Centre for Research in Analytics, Technologies and Education** — Amrita ISL phrase dataset.
- Deaf educators and ISL signers across India whose feedback shaped SETU's dual-hand, facial meaning, and multilingual design.
