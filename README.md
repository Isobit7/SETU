<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-transparent.png" />
    <img src="docs/logo.png" alt="SETU — Indian Sign Language AI Platform" width="220" />
  </picture>

  <br /><br />

  **सेतु (SETU) — Bridging Silence and Speech Through On-Device AI**

  Real-time bidirectional Indian Sign Language translation on a standard laptop webcam — zero cloud video streaming.

  <br />

  [`Architecture`](#architecture) · [`Models & Benchmarks`](#models--benchmarks) · [`Quickstart`](#quickstart) · [`API`](#api--websocket) · [`Workspaces`](#workspaces) · [`Full Report`](report.md) · [`Share Package`](send/)

  <br />

  ![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-3776AB?style=flat-square&logo=python&logoColor=white)
  ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
  ![Pytest](https://img.shields.io/badge/Tests-354%20Pytest%20Cases-brightgreen?style=flat-square&logo=pytest)

</div>

---

## Overview

SETU converts dual-hand Indian Sign Language (ISL) and facial non-manual markers from any webcam into fluent sentences across **6 languages (`EN`, `HI`, `TA`, `TE`, `KN`, `ML`)** with speech synthesis, while letting hearing users speak or type text to drive a **3D signing humanoid avatar**.

- **Unified Multimodal Recognition:** `setu_unified_master.pth` (`39.01 MB`) merges `36` static signs (`A–Z`, `0–9`) and `287` deduplicated dynamic signs into one runtime checkpoint.
- **Facial Meaning & Hands-Free Control:** Eye-aligned `FacialJointFusionNet` (`HSEmotion enet_b2_8` + `84-D` ARKit/FACS, `82.62%` test, `20.12 ms` CPU ONNX) classifies 6 grammatical intents; head nods commit signs (`≥ 14°`) and head shakes undo (`≥ 18°`).
- **Context-Aware & Bilingual:** Open-vocabulary `YOLOv8s-Worldv2` adds held-object context (**Show-and-Sign**), SOV→SVO grammar reconstruction handles 6 Indic scripts, and **Text-to-Sign** animates responses in 3D.
- **Privacy-First & Adaptive:** Video frames stay in RAM on-device; only opt-in landmark tensors (`.npz`) are saved for custom sign calibration and active learning.

---

## Interface

| Sign → Multilingual Text & Speech | Text / Speech → 3D Humanoid Avatar |
| :---: | :---: |
| <img src="docs/report_assets/screenshots/08_speech_output.png" alt="SETU Translator workspace with live signing, 6-language tabs, and speech output" width="100%" /> | <img src="docs/report_assets/screenshots/09_text_to_sign.png" alt="SETU Text-to-Sign 3D humanoid avatar signing ISL glosses" width="100%" /> |
| *Live framing HUD, passive facial intent badge, 6-language output (`EN/HI/TA/TE/KN/ML`), and hands-free sentence buffer.* | *Automatic English → ISL SOV gloss reordering with 3D playback (`0.5×–1.5×`, Body / Hands Zoom / Joint Glow modes).* |

<details>
<summary>More UI states (Static Fingerspelling & Dynamic Phrase Capture)</summary>

| Static Fingerspelling (`97%` Match) | Dynamic Continuous Phrase (`99%` Match) |
| :---: | :---: |
| <img src="docs/report_assets/screenshots/03_supported_static_sign.png" alt="Static fingerspelling recognition UI state" width="100%" /> | <img src="docs/report_assets/screenshots/06_dynamic_sign.png" alt="Dynamic continuous phrase recognition UI state" width="100%" /> |

</details>

---

## Architecture

```mermaid
flowchart LR
    Cam["Webcam (640x480 JPEG)"] --> WS["WebSocket /api/v1/ws/recognize"]
    WS --> MP["MediaPipe Holistic + FaceMesh (543 pts)"]
    MP --> Vec["Wrist-Normalized 126-D / 316-D Vectors"]
    MP --> Face["Eye-Aligned 192x192 Crop + 84-D FACS"]
    Vec --> Master["setu_unified_master.pth (36 Static + 287 Dynamic)"]
    Face --> Joint["FacialJointFusionNet ONNX + ViT"]
    Master --> Gate["Temporal Debouncer + Head-Nod Lock"]
    Joint --> Gate
    Gate --> NLP["SOV-to-SVO Grammar -> 6 Languages + TTS / 3D Avatar"]
```

### Measured Pipeline Latency

Measured on reference hardware (`NVIDIA GeForce RTX 3050 6GB Laptop GPU` + CPU ONNX Runtime, 2 threads; full telemetry in [measured_benchmarks.json](docs/report_assets/measured_benchmarks.json)):

| Stage | Component | Measured Latency |
| :--- | :--- | ---: |
| Vision Extraction | MediaPipe Holistic + FaceMesh (`543` keypoints) | `49.60 ms` mean |
| Unified Static + Dynamic | `setu_unified_master` (CPU) | `5.73 ms` |
| Dynamic Phrase Backbone | `isl_dynamic_master_bilstm` (`316-D`, CPU) | `2.60 ms` |
| Facial Geometry Branch | `facial_expression_mlp` (`84-D` ARKit/FACS) | `2.18 ms` (p50) |
| Facial Multimodal ONNX | `FacialJointFusionNet` (`192×192` + `84-D`, 2-thread CPU) | `20.12 ms` |
| 6-Language NLP Grammar | ISL SOV → `EN / HI / TA / TE / KN / ML` | `0.12 ms` mean |
| **End-to-End Frame Loop** | Holistic pipeline (`54.31 ms` mean, `58.19 ms` p95) | **`18.4 FPS` sustained** |
| **Live WebSocket + Facial** | Verified `/api/v1/ws/recognize` round-trip | `84.85 ms` |

### Geometric Invariance, Non-Manual Markers & SOV Grammar

- **Wrist-Normalized Features (`126-D` / `316-D`):** Hand joints translate to wrist origin `L0` and scale by palm span `||L9 - L0||`, keeping recognition invariant to camera distance; dynamic sequences add pose, inter-hand distance, and frame-to-frame velocity (`20 × 316-D`).
- **6 Facial Meaning Intents:** `neutral`, `question_surprise`, `happy_polite`, `angry_negation`, `distress_pain`, and `sad_unwell` modulate sentence punctuation and tone while reporting passive live facial emotion confidence.
- **SOV → SVO Grammar Transform:** Converts ISL Subject–Object–Verb glosses (with WH-word repositioning and NMM negation) into natural sentences across all 6 languages:

```text
Signed tokens:   ME  ->  WATER  ->  DRINK   +  [facial intent: question_surprise]
ISL SOV gloss:   ME WATER DRINK
SVO English:     "Do I want to drink water?"
Hindi  (SOV):    "क्या मुझे पानी पीना है?"
Tamil  (SOV):    "நான் தண்ணீர் குடிக்க வேண்டுமா?"
Telugu (SOV):    "నాకు నీళ్ళు తాగాలనుందా?"
```

---

## Models & Benchmarks

| Model / Engine | File (`models/weights/`) | Scope | Verified Benchmark | Latency | Report |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **SETU Unified Master** *(default)* | `setu_unified_master.pth` (`39.01 MB`) | `36` static (`A–Z, 0–9`) + `287` dynamic | `95.85%` static merged (`0.9335` F1); `94.50%` MoE (`7,858` test) | `5.73 ms` (CPU) | [Matrix](reports/evaluation_matrices/setu_unified_master_matrix.md) |
| **Dynamic Master ConvBiLSTM** | `isl_dynamic_master_bilstm.pth` (`1.28 MB`) | `53` conversational phrases (`316-D`) | `90.17%` held-out test (`99.57%` top-3, `100%` top-5, `0.9035` F1) | `2.60 ms` (CPU) | [Report](reports/isl_dynamic_master_evaluation_report.json) |
| **Facial Joint Fusion Net** | `facial_expression_vision.onnx` (`31.48 MB`) | `6` semantic facial intents (`192×192` + `84-D`) | **`82.62%`** held-out test (`8,303` faces, `0.7951` Macro-F1; `RAF-DB 85.30%`, `AffectNet 81.05%`) | `20.12 ms` (ONNX) | [Report](reports/facial_expression_vision_report.json) |
| **Facial Blendshape MLP** | `facial_expression_mlp.pth` (`1.87 MB`) | `84-D` ARKit/FACS NMM geometry | Baseline geometry classifier + nod/shake controls | `2.18 ms` (p50) | [Matrix](reports/evaluation_matrices/facial_expression_mlp_matrix.md) |
| **Amrita Phrase / Seq LSTM** | `amrita_isl_phrase_bilstm.pth` (`1.28 MB`) | Phrase sub-tier checkpoint | `98.50%` Amrita ConvBiLSTM check (`0.9093` F1) | `2.68 ms` | [Matrix](reports/evaluation_matrices/amrita_isl_phrase_bilstm_matrix.md) |
| **AI4Bharat INCLUDE LSTM** | `models/pretrained/include_no_cnn_lstm.pth` *(gitignored `83 MB`)* | `263` ISL vocabulary signs | Merged & deduplicated into Unified Dynamic Adapter (`287` total) | `10–15 ms` | [Matrix](reports/evaluation_matrices/include_no_cnn_lstm_matrix.md) |
| **Disambiguation + YOLO-World** | Rule geometry + `yolov8s-worldv2.pt` *(optional)* | `M/N/T`, `U/V`, `O/C`, `Hello/Namaste`, held objects | Deterministic finger/palm geometry + Show-and-Sign context | `< 1 ms` / on-demand | [Matrix](reports/evaluation_matrices/yolov8s_worldv2_matrix.md) |

<details>
<summary>View Static 36-Class Confusion Matrix & Evaluation Reports</summary>

<br />

<div align="center">
  <img src="docs/report_assets/fig06_confusion_matrix_static_36.png" alt="Static 36-Class Confusion Matrix (UnifiedStaticMoE, n=7858, 94.50% Acc, 91.53% Macro-F1)" width="760" />
</div>

- Complete report: [report.md](report.md) · [report.pdf](report.pdf)
- Self-contained evaluation bundle: [send/](send/)
- Detailed per-model layer & metric audits: [reports/evaluation_matrices/](reports/evaluation_matrices/)

</details>

---

## Quickstart

**Requirements:** Python `3.10–3.12`, Node.js `18+`, webcam, `8 GB` RAM (`16 GB` + NVIDIA GPU recommended).

### Windows (One-Click)

```powershell
git clone https://github.com/Isobit7/SETU.git
cd SETU
.\setup.bat        # creates .venv, installs Python & Node deps, builds frontend, runs smoke test
.\SETU.bat         # interactive launcher (Option 1 starts backend on :8000 and frontend on :5173)
```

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
# 2. Frontend (second terminal)
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** (backend health check: `curl http://localhost:8000/health`).

<details>
<summary>Optional GPU / CUDA Setup & Environment Variables</summary>

1. Install [CUDA Toolkit 12.1+](https://developer.nvidia.com/cuda-downloads) compatible with PyTorch `2.5.x`, then install CUDA PyTorch:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   When CUDA is unavailable, SETU automatically falls back to ONNX Runtime CPU execution.

2. Key variables in [config/settings.py](config/settings.py) (override via `.env` or shell):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SETU_HOST` / `SETU_PORT` | `127.0.0.1` / `8000` | API & WebSocket bind address/port |
| `SETU_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `CONFIDENCE_THRESHOLD_ALPHABET` | `0.30` | Static sign acceptance threshold |
| `CONFIDENCE_THRESHOLD_SEQUENCE` | `0.35` | Dynamic sign acceptance threshold |
| `STREAK_ALPHABET` / `STREAK_SEQUENCE` | `2` / `2` | Consecutive frames required to emit |
| `COOLDOWN_MS` | `350` | Minimum interval between emitted tokens (`ms`) |
| `SETU_EAGER_LOAD_QWEN` | `0` | Defer optional `Qwen2.5-0.5B` neural weights until used |

</details>

---

## API & WebSocket

Interactive Swagger reference: **http://localhost:8000/docs**

### Real-Time WebSocket (`/api/v1/ws/recognize`)

```python
import asyncio, json, websockets

async def stream(jpeg_bytes: bytes):
    async with websockets.connect("ws://localhost:8000/api/v1/ws/recognize") as ws:
        await ws.send(jpeg_bytes)                  # send binary JPEG webcam frame
        result = json.loads(await ws.recv())
        print(result.get("sign"), result.get("confidence"), result.get("facial_intent"))

        # Switch active model tier mid-session
        await ws.send(json.dumps({"action": "set_model", "model": "unified"}))

        # Override facial grammatical intent
        await ws.send(json.dumps({"action": "override_facial_intent", "intent": "question_surprise"}))
```

Accepted `set_model` values ([ws_common.py](backend/app/websocket/ws_common.py)): `unified` *(default)*, `realsign`, `isl_numerals`, `dynamic_unified`, `amrita_isl_phrase_bilstm`, `isl_mvp`, `isl_sequence_lstm`, `include_stream`.

### Core REST Endpoints

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/models
curl http://localhost:8000/api/v1/vocabulary

# ISL gloss tokens -> English + 5 Indic languages
curl -X POST http://localhost:8000/api/v1/nlp/translate \
  -H "Content-Type: application/json" \
  -d '{"tokens": ["ME", "WATER", "WANT"], "facial_intent": "question_surprise"}'

# English text -> ISL SOV gloss tokens (for 3D Avatar signing)
curl -X POST http://localhost:8000/api/v1/nlp/to-gloss \
  -H "Content-Type: application/json" \
  -d '{"text": "Where is the hospital?"}'
```

---

## Workspaces

| Workspace | Purpose | Key Capabilities |
| :--- | :--- | :--- |
| **Translator** *(default)* | Real-time sign → text & speech | Unified static + dynamic recognition, 6-language output, Indic TTS, Head-Nod Lock, passive emotion badge |
| **Text to Sign** | Speech/text → 3D ISL avatar | SOV gloss conversion + Full Body / Hands Zoom / Joint Glow rendering modes |
| **Practice Studio** | Guided interactive learning | 3D anatomical hand reference with real-time accuracy gauge |
| **Conversation Suite** | Bidirectional split-screen | Deaf user signs to voice while hearing user speaks to drive the 3D avatar |
| **Evaluation Dashboard** | Live telemetry & benchmarks | Hardware metrics, model comparison matrices, confusion analysis |
| **Custom Sign & Video** | Personalization & batch video | Custom capture (`POST /api/v1/dataset/record_sample`), retrain (`POST /api/v1/dataset/retrain`), video upload (`POST /api/v1/recognize/video`) |

---

## Project Structure

```text
SETU/
├── backend/                # FastAPI app, WebSocket router, MediaPipe/YOLO vision, Indic NLP & TTS
├── frontend/               # React 19 + TypeScript + Three.js 3D avatar + ONNX edge inference
├── config/                 # Immutable configuration & DataPaths (config/settings.py)
├── models/                 # Adapters, model registry, label maps & active weights (models/weights/)
├── training/               # Zero-leakage 80/10/10 extraction, training, calibration & ONNX export
├── tests/                  # 354 Pytest cases (API, vision, facial NMM, NLP, WebSocket, safety)
├── scripts/                # Windows launchers (scripts/launchers/), audits, demos & dataset tools
├── docs/                   # Architecture guides, ADRs, showcase portal, LaTeX & report_assets/
├── reports/                # Measured benchmark JSONs & per-model evaluation matrices
├── data/
│   ├── manifests/          # Controlled signer splits & clean dataset manifests
│   ├── raw/                # Local raw video/image corpora (static/, dynamic/, negative/)
│   └── processed/          # Local feature tensors (static/, dynamic/, facial/, custom/, feedback/, archive/)
├── send/                   # Portable deliverable bundle (report.pdf, diagrams, screenshots, benchmarks)
└── report.md / report.pdf  # Full engineering & usability evaluation report
```

---

## Testing

```bash
# Discover all collected backend tests (354 cases)
.venv/Scripts/python.exe -m pytest tests/ --collect-only -q

# Run core facial, MVP safety, and active API suites
.venv/Scripts/python.exe -m pytest tests/test_facial_meaning_pipeline.py tests/test_isl_mvp_model.py -v
.venv/Scripts/python.exe -m pytest tests/test_api.py -k "not predict and not standalone_app" -v

# Frontend unit & component tests (Vitest)
cd frontend && npm test

# Windows end-to-end verification launcher
.\scripts\launchers\Verify_SETU.bat
```

---

## Contributing & License

Fork the repository, create a feature branch, confirm tests pass, and open a pull request against `main` (see [docs/architecture/ARCHITECTURE.md](docs/architecture/ARCHITECTURE.md) and [docs/internals/](docs/internals/)). Licensed under the [MIT License](LICENSE).

<details>
<summary>Citation (BibTeX) & Acknowledgments</summary>

```bibtex
@software{setu2026,
  title  = {SETU: Real-Time Indian Sign Language Translation via On-Device Multimodal AI},
  author = {SETU Project Team},
  year   = {2026},
  url    = {https://github.com/Isobit7/SETU}
}
```

- **Google MediaPipe Team** — real-time Holistic, Hand, and FaceMesh blendshape landmarkers.
- **AI4Bharat / IIT Madras** — INCLUDE Indian Sign Language video corpus.
- **Amrita Centre for Research in Analytics, Technologies and Education** — Amrita ISL phrase dataset.
- Deaf educators and ISL signers across India whose feedback shaped SETU's dual-hand, facial meaning, and multilingual design.

</details>
