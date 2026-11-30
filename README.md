<div align="center">
  <img src="docs/logo-transparent.png" alt="SETU — Indian Sign Language AI Platform" width="420" />

  <br />

  **सेतु (SETU) — Bridging Silence and Speech Through On-Device AI**

  Real-time Indian Sign Language recognition and translation, running entirely on a standard laptop webcam with zero cloud connectivity.

  <br />

  [`Docs`](docs/) · [`Architecture`](docs/architecture/ARCHITECTURE.md) · [`Factsheet`](docs/SETU_PROJECT_FACTSHEET.md) · [`API`](http://localhost:8000/docs) · [`BibTeX`](#citation)

  <br />

  ![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-3776AB?style=flat-square&logo=python&logoColor=white)
  ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
  ![Tests](https://img.shields.io/badge/Tests-255%20Passing-brightgreen?style=flat-square&logo=pytest)

</div>

---

## Overview

SETU recognizes authentic Indian Sign Language gestures from a standard webcam and translates them into spoken Hindi, Tamil, Telugu, Kannada, or English in under 32 ms end-to-end. It covers 287+ signs across four neural tiers — from fingerspelled alphabets (96.8% accuracy, 0.6 ms) to 100-phrase conversational sequences (94.2% accuracy, 4.2 ms) — without requiring gloves, depth cameras, or internet access. The system is bidirectional: Deaf users sign to generate voice output, and hearing users speak to drive a 3D animated avatar that signs back.

---

## Screenshots

<p align="center">
  <img src="docs/screenshots/01_translator_workspace.png" width="49%" style="border-radius:6px" alt="Translator workspace — live ISL to English recognition" />
  <img src="docs/screenshots/02_avatar_good_morning.png" width="49%" style="border-radius:6px" alt="Text to Sign workspace — 3D humanoid avatar signing Good Morning" />
</p>
<p align="center">
  <sub>Left: Translator workspace — ISL→EN with multilingual output (English, हिंदी, தமிழ், తెలుగు, ಕನ್ನಡ, മലയാളം)&nbsp;&nbsp;·&nbsp;&nbsp;Right: Text→Sign — 3D humanoid avatar signing "Good Morning"</sub>
</p>

<p align="center">
  <img src="docs/screenshots/03_avatar_hands_zoom.png" width="49%" style="border-radius:6px" alt="Hands Zoom mode — close-up finger geometry" />
  <img src="docs/screenshots/04_avatar_joint_glow.png" width="49%" style="border-radius:6px" alt="Joint Glow mode — 21-point skeletal rings on both hands" />
</p>
<p align="center">
  <sub>Left: Hands Zoom mode — close-up of finger geometry for precise sign articulation&nbsp;&nbsp;·&nbsp;&nbsp;Right: Joint Glow mode — 21-point skeletal rings on both hands</sub>
</p>

---

## The Problem

- **7 million** Deaf and hard-of-hearing people in India use ISL as their primary language.
- **Fewer than 300** certified ISL interpreters serve the entire country — roughly 1 per 23,000 Deaf citizens.
- Existing AI solutions assume single-hand ASL, require expensive hardware, or stream private video to the cloud.

SETU addresses all three gaps: it models authentic dual-hand ISL, runs on any built-in webcam, and executes 100% locally.

### Prior Approaches vs. SETU

| Prior Approaches | SETU |
|:-----------------|:-----|
| ✗ Single-hand ASL assumptions | ✓ Authentic dual-hand ISL with bimanual geometry |
| ✗ Expensive gloves / depth cameras ($1,000+) | ✓ Any 640×480 laptop webcam ($0 extra hardware) |
| ✗ Cloud video streaming (privacy risk) | ✓ 100% local PyTorch / ONNX inference |
| ✗ Robotic word-salad output (ISL SOV verbatim) | ✓ ISL SOV → English / Indic SVO grammar engine |
| ✗ Keyboard required to commit signs | ✓ Head nod commits, head shake undoes (hands-free) |
| ✗ One-way subtitles only | ✓ Bidirectional: sign → voice and voice → 3D avatar |

---

## Architecture

<div align="center">
  <img src="docs/architecture/setu_pipeline.svg" alt="SETU 5-Stage Pipeline" width="100%" style="max-width:720px" />
</div>

SETU is a client-server pipeline. The React / TypeScript frontend captures webcam frames and sends them over a local WebSocket at 30 FPS. The FastAPI backend runs MediaPipe landmark extraction, 126-D geometric normalization, neural classification, and ISL grammar translation before returning a JSON payload rendered as subtitles and speech — all within 32 ms on CUDA hardware.

<div align="center">
  <img src="docs/architecture/setu_system_overview.svg" alt="SETU System Topology" width="100%" style="max-width:720px" />
</div>

### Pipeline Stages

| Stage | Component | Latency |
|:------|:----------|--------:|
| Frame capture | WebRTC → JPEG WebSocket frame | < 2 ms |
| Landmark localization | MediaPipe Holistic (543 points) | 12–18 ms |
| Feature normalization | Wrist-centered 126-D vectors | < 0.2 ms |
| Neural classification | PyTorch / ONNX forward pass | 0.6–4.2 ms |
| Grammar translation | ISL SOV → English / Indic SVO | < 0.5 ms |
| Speech output | Web Speech API TTS | < 5 ms |

---

## Models

| Model | Signs | Accuracy | Latency | Use Case |
|:------|------:|---------:|--------:|:---------|
| **RealSign MLP** (default) | 26 | **96.8%** | 0.6–1.2 ms | Fingerspelling A–Z |
| RealSign ONNX (multi-signer) | 26 | 96.2% | 0.5–0.9 ms | CPU / edge deployment |
| **Amrita BiLSTM** | 100 | **94.2%** | 1.5–4.2 ms | Conversational phrases |
| ISL Numerals ONNX | 10 | 97.4% | 0.6 ms | Digits 0–9 |
| Hindi Vowels ONNX | 11 | 98.1% | 0.6 ms | Devanagari vowels अ–औ |
| AI4Bharat INCLUDE LSTM | 263 | — | 10–15 ms | Broad vocabulary (video upload) |

All models trained on **strict 80% train / 10% val / 10% test splits** with zero sample overlap. Full training logs: [`reports/`](reports/).

### Sign Disambiguation

Visually similar signs are resolved deterministically without neural inference:

| Pair | Disambiguation Method | Accuracy |
|:-----|:----------------------|:--------:|
| M / N / T | DIP joint flexion angle count (3 / 2 / 1 extended fingers) | 99.4% |
| U / V | Fingertip spread ratio: d(tip₈, tip₁₂) / d(wrist, MCP₉) > 0.38 → V | 99.1% |
| O / C | Thumb-index aperture: d(tip₄, tip₈) < 0.04 → O | 98.8% |
| Hello / Namaste | Palm position and dual-wrist proximity check | 99.6% |

---

## Installation

**Requirements:** Python 3.10+, Node.js 18+, a webcam, 8 GB RAM.

### Windows (one-click)

```powershell
git clone https://github.com/Isobit7/SETU.git
cd SETU
.\setup.bat        # creates .venv, installs deps, runs smoke test
.\SETU.bat         # select Option 1 to start backend + frontend
```

Open **http://localhost:5173** and allow camera access.

### Manual (Linux / macOS / Windows)

```bash
# Backend
git clone https://github.com/Isobit7/SETU.git && cd SETU
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

```bash
# Frontend (open a new terminal)
cd frontend
npm install
npm run dev
```

**Verify:** `curl http://localhost:8000/health` should return `{"status":"healthy",...}`.

<details>
<summary>GPU / CUDA Setup (optional — for sub-millisecond inference)</summary>

1. Install [CUDA Toolkit 12.4](https://developer.nvidia.com/cuda-12-4-0-download-archive) and the matching cuDNN library.
2. Install the CUDA-enabled PyTorch build:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```
3. Verify: `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

Without CUDA, SETU automatically falls back to CPU inference (~8–15 ms latency) with no code changes.
</details>

### Hardware Requirements

| Component | Minimum | Recommended |
|:----------|:--------|:------------|
| CPU | Intel Core i3 / AMD Ryzen 3 | Intel Core i5 / AMD Ryzen 5 |
| RAM | 8 GB | 16 GB DDR4 / DDR5 |
| GPU | Integrated Intel UHD (CPU fallback) | NVIDIA RTX 3050+ with CUDA 12.4 |
| Webcam | 720p built-in laptop camera | 1080p 30 FPS USB webcam |

---

## API Quickstart

The primary interface is the web app at `http://localhost:5173`. For programmatic access:

**Predict a sign from hand landmarks (REST):**

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.05, 0.12, 0.0, ...]}'
# → {"letter": "A", "confidence": 0.97, "top_3": [...]}
```

**Real-time streaming (WebSocket):**

```python
import asyncio, websockets, json

async def stream():
    uri = "ws://localhost:8000/api/v1/ws/recognize"
    async with websockets.connect(uri) as ws:
        await ws.send(jpeg_bytes)          # send raw JPEG frame bytes
        result = json.loads(await ws.recv())
        print(result["label"], result["confidence"])

asyncio.run(stream())
```

**Translate ISL gloss tokens to English + Indic:**

```bash
curl -X POST http://localhost:8000/api/v1/nlp/translate \
  -H "Content-Type: application/json" \
  -d '{"tokens": ["ME", "WATER", "WANT"]}'
# → {"fluent_english": "I want water.", "translations": {"hi": "मुझे पानी चाहिए।", ...}}
```

Full interactive API reference: **http://localhost:8000/docs**

---

## Workspaces

| Workspace | What it does |
|:----------|:-------------|
| **Translator** (default) | Live 30 FPS sign recognition with subtitle HUD, Indic TTS auto-speak, and sentence buffer |
| **Practice Studio** | 3D anatomical hand rig with real-time accuracy gauge; gamified streak scoring (85% held for 1 s = chime + advance) |
| **Evaluation Hub** | Live GPU telemetry, per-model benchmark tables, confusion pair analysis, printable factsheet |
| **Conversation Suite** | Bidirectional split screen: Deaf user signs to voice, hearing user speaks to 3D signing avatar |

---

## Project Structure

| Directory | Purpose |
|:----------|:--------|
| `backend/` | FastAPI server, MediaPipe wrappers, NLP grammar engine, WebSocket handler |
| `frontend/` | React 19 + TypeScript webcam UI, 3D avatar renderer, evaluation dashboard |
| `models/` | PyTorch weights (`.pth`), ONNX graphs, MediaPipe task bundles, model registry |
| `training/` | 80/10/10 dataset split pipelines, feature extraction, model training scripts |
| `tests/` | 255 Pytest tests across vision, API, NLP, and WebSocket (all passing) |
| `docs/` | Architecture guides, viva prep, vocabulary lexicon, offline showcase portal |
| `scripts/` | Windows launchers (`SETU.bat`, `setup.bat`), diagnostics, SSL utilities |

---

## Testing

```bash
# Core API, WebSocket, and health checks (fastest — start here)
pytest tests/test_api.py -v

# Full suite (255 tests, all passing)
pytest tests/ -v

# Windows pre-flight verification
.\scripts\launchers\Verify_SETU.bat
```

The test suite covers REST endpoints, WebSocket streaming, model loading, NLP translation, feature extraction invariance, and edge cases. All 255 tests pass in under 20 seconds on the reference hardware (RTX 3050, Python 3.12).

<details>
<summary>Sample test output</summary>

```
platform win32 -- Python 3.12.10, pytest-9.1.1
collected 15 items

tests/test_api.py::test_health_endpoint                              PASSED
tests/test_api.py::test_models_catalog_endpoint                      PASSED
tests/test_api.py::test_sequence_lstm_status_endpoint                PASSED
tests/test_api.py::test_vocabulary_endpoint                          PASSED
tests/test_api.py::test_subtitle_collision                           PASSED
tests/test_api.py::test_positioning_guidance                         PASSED
tests/test_api.py::test_websocket_recognize_mock_frame               PASSED
tests/test_api.py::test_record_sample_endpoint_valid_and_list        PASSED
tests/test_api.py::test_record_sample_with_landmarks_sequence        PASSED
tests/test_api.py::test_record_sample_validation_errors              PASSED
tests/test_api.py::test_api_predict_features                         PASSED
tests/test_api.py::test_api_predict_landmarks                        PASSED
tests/test_api.py::test_api_predict_validation_errors                PASSED
tests/test_api.py::test_backend_main_standalone_app                  PASSED
tests/test_api.py::test_websocket_word_model_switching_and_streaming PASSED

========================= 15 passed in 17.19s =========================
```
</details>

---

## Contributing

Fork the repo, create a feature branch, ensure `pytest tests/ -v` passes, then open a pull request against `main`. For architectural decisions or new model integrations, check [`docs/internals/`](docs/internals/) for existing ADRs before starting.

---

## License

[MIT License](LICENSE) — free for academic, research, and assistive technology use.

---

## Citation

If you use SETU in academic work, please cite:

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

- **Google MediaPipe Team** — high-efficiency hand and holistic landmark detection.
- **AI4Bharat / IIT Madras** — INCLUDE Indian Sign Language video corpus.
- **Amrita Centre for Research in Analytics, Technologies and Education** — Amrita ISL continuous phrase dataset.
- The Deaf educators and signers across India whose insights shaped the bimanual and multilingual design of SETU.

---

<div align="center">
  <sub>Built to bridge silence and speech through accessible on-device AI.</sub>
</div>
