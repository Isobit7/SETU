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

SETU recognizes authentic Indian Sign Language gestures from a standard webcam and translates them into spoken Hindi, Tamil, Telugu, Kannada, or English in under 32 ms end-to-end. It covers 287+ signs across four neural tiers — from fingerspelled alphabets (96.8% accuracy, 0.6 ms) to 100-phrase conversational sequences (94.2% accuracy, 4.2 ms) — without requiring gloves, depth cameras, or internet access. A YOLO-World object detector fuses held-object context into sign predictions (Show-and-Sign), and a 468-point face mesh enables fully hands-free sentence control via head nods and shakes. The system is bidirectional: Deaf users sign to generate voice output, and hearing users speak to drive a 3D animated avatar that signs back.

---

## Key Features

| Vision & Detection | Neural Models | Communication |
|:-------------------|:--------------|:--------------|
| MediaPipe 543-point Holistic landmark detection | 5 active models, hot-swappable at runtime | 6 Indic languages: EN / हिंदी / தமிழ் / తెలుగు / ಕನ್ನಡ / മലയാളം |
| Adaptive CLAHE low-light enhancement (fires at luma < 35%) | RealSign MLP: 96.8% alphabet accuracy | Bidirectional: sign → voice AND speech → 3D avatar |
| YOLO-World open-vocabulary object context fusion | Amrita BiLSTM: 94.2% phrase accuracy, 0.938 F1 | Head nod commits sign · head shake undoes (hands-free) |
| 30 FPS WebSocket binary frame streaming | 80/10/10 split training, zero data leakage | Auto-speak TTS in selected regional language |
| Wrist-centric 126-D scale-invariant normalization | ONNX Runtime CPU fallback (no GPU required) | Sentence buffer with backspace, copy, and export |

---

## Screenshots

### Translator Workspace — Sign to Text

The main workspace captures live webcam input and runs the full pipeline: MediaPipe landmark extraction → 126-D normalization → neural classification → ISL SOV→SVO grammar translation → multilingual TTS output. The right panel shows live translation in all 6 Indic languages simultaneously. The **Head-Nod Lock** badge means signing confirms words hands-free — no keyboard needed.

<div align="center">
  <img src="docs/screenshots/00_translator_ui_guide.svg" alt="SETU Translator workspace annotated diagram — camera panel, 6 language tabs, grammar engine output, sentence buffer, and head-nod lock" width="800" />
</div>

### Text to Sign Workspace — 3D Avatar

Type or speak any English text and the 3D humanoid avatar signs it back in authentic ISL, complete with compound gesture descriptions and ISL grammatical gloss (SOV reordering). Three render modes are available: full body, hands zoom, and joint glow.

<div align="center">
  <img src="docs/screenshots/02_avatar_good_morning.png" alt="3D humanoid ISL avatar signing Good Morning — full body view with gesture description card showing compound sign breakdown" width="800" />
</div>

**Hands Zoom** mode isolates finger geometry for precise sign articulation detail. **Joint Glow** mode renders all 21 skeletal joint rings on both hands simultaneously for anatomy-level inspection.

<div align="center">
  <img src="docs/screenshots/03_avatar_hands_zoom.png" alt="Hands Zoom mode — close-up of right hand forming Good Morning sign with 10-finger detail" width="390" />
  <img src="docs/screenshots/04_avatar_joint_glow.png" alt="Joint Glow mode — cyan skeletal rings on all 21 joints of both hands simultaneously" width="390" />
</div>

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
| ✗ Cloud video streaming (privacy risk) | ✓ 100% local PyTorch / ONNX inference, zero frames leave device |
| ✗ Robotic word-salad output (ISL SOV verbatim) | ✓ ISL SOV → English / Indic SVO grammar engine |
| ✗ Keyboard required to commit signs | ✓ Head nod commits (≥14° pitch), head shake undoes (≥18° yaw) |
| ✗ One-way subtitles only | ✓ Bidirectional: sign → voice and speech → 3D avatar |
| ✗ Fixed lighting requirements | ✓ Adaptive CLAHE enhancement for dim environments |
| ✗ Single static word output | ✓ YOLO-World object fusion adds held-item context to predictions |

---

## Architecture

<div align="center">
  <img src="docs/architecture/setu_pipeline.svg" alt="SETU 5-Stage Pipeline" width="800" />
</div>

SETU is a 5-stage client-server pipeline. The React / TypeScript frontend captures webcam frames and sends binary JPEG data over a local WebSocket at 30 FPS. The FastAPI backend processes each frame through vision extraction, geometric normalization, neural classification, temporal debouncing, and ISL grammar translation before returning a JSON payload — all within 32 ms on CUDA hardware, ~15 ms on CPU.

<div align="center">
  <img src="docs/architecture/SETU_system_overview.svg" alt="SETU System Topology — Browser and FastAPI Server" width="800" />
</div>

### End-to-End Pipeline

| Stage | Component | What Changes | Latency |
|:------|:----------|:-------------|--------:|
| 1. Frame capture | WebRTC → HTML5 Canvas → JPEG | Live video → compressed binary frame | < 2 ms |
| 2. Vision enhancement | Adaptive CLAHE low-light equalizer | Raw frame → luma-normalized frame | < 1 ms |
| 3. Landmark localization | MediaPipe Holistic (543 points) | Frame → 42 hand + 468 face + 33 pose landmarks | 12–18 ms |
| 4. Feature normalization | Wrist-centered 126-D geometric vectors | Raw joints → scale-invariant coordinate tensor | < 0.2 ms |
| 5. Neural classification | PyTorch / ONNX forward pass | Feature vector → label + confidence + top-3 | 0.6–4.2 ms |
| 6. Temporal debouncing | Streak filter + hysteresis gate | Raw predictions → stabilized sign tokens | < 0.1 ms |
| 7. Grammar & NLP | ISL SOV → English / Indic SVO transformer | Sign tokens → fluent multilingual sentence | < 0.5 ms |
| 8. Output | Web Speech API TTS + WebSocket response | JSON payload → audio + subtitles + avatar | < 5 ms |

### How the Multi-Model Router Works

Each incoming frame is classified by the currently active model tier. Models are hot-swappable mid-session via WebSocket action message:

```json
{"action": "set_model", "model": "realsign"}
```

| Active Model | Input | Output | When to Use |
|:-------------|:------|:-------|:------------|
| `realsign` | 63-D single-hand landmarks | Letter A–Z + confidence | Spelling names, words, initials |
| `isl_numerals` | 63-D landmarks | Digit 0–9 or ₹ symbol | Counting, prices, quantities |
| `isl_hindi_vowels` | 63-D landmarks | Devanagari vowel अ–औ | Indic script fingerspelling |
| `amrita_bilstm` | 158-D Holistic sequence (30 frames) | Phrase label + confidence | Conversational signing |
| `include_stream` | 134-D video landmarks | One of 263 ISL vocabulary signs | Research, broad coverage |

### Spatial Invariance — How Sign Recognition Works at Any Distance

Raw landmark coordinates break when the signer moves closer or further from the camera. SETU eliminates this with wrist-centric normalization:

1. Translate all 21 hand joints so the wrist (Landmark 0) is at origin `(0, 0, 0)`
2. Scale by the Euclidean distance between wrist (L0) and middle MCP joint (L9)
3. Result: a 63-D vector that is identical whether the signer sits 40 cm or 120 cm away

This is why SETU achieves 96.8% accuracy on unseen signers with different hand sizes.

### Hands-Free Head Gesture Controls

SETU reads the MediaPipe 468-point face mesh to detect two gestures without any keyboard input:

| Gesture | Detection Threshold | Action |
|:--------|:--------------------|:-------|
| Downward nod | Vertical pitch ≥ 14° depression | Commits recognized sign into sentence buffer |
| Lateral shake | Horizontal yaw oscillation ≥ 18° | Removes last token (backspace) from buffer |

This allows fully hands-free sentence composition — critical for users who cannot stop signing to type.

### NLP Grammar Engine

ISL follows Subject-Object-Verb (SOV) word order. Direct output produces broken English. SETU's grammar engine reconstructs natural sentences:

```
Signed tokens:   ME  →  WATER  →  DRINK  →  [head nod: question]
ISL SOV gloss:   ME  WATER  DRINK
SVO English:     "Do I want to drink water?"
Hindi  (SOV):    "क्या मुझे पानी पीना है?"
Tamil  (SOV):    "நான் தண்ணீர் குடிக்க வேண்டுமா?"
Telugu (SOV):    "నాకు నీళ్ళు తాగాలనుందా?"
```

Additional transforms applied: WH-word inversion (what/where/when moves to sentence end in ISL), negation injection from head-shake Non-Manual Markers, phonological spell-correction on fingerspelled words.

### Privacy & Security

| Guarantee | Mechanism |
|:----------|:----------|
| Zero disk retention | Frames decoded in volatile RAM only — no `imwrite` or file saves in any streaming path |
| Local-only execution | WebSocket binds to `127.0.0.1` loopback; no external network calls during inference |
| Graceful recovery | Buffer cleanup and automatic reconnection on WebSocket disconnect |
| CPU / GPU auto-fallback | Dynamically switches between CUDA and ONNX Runtime CPU — no code change required |

---

## Models

| Model | Signs | Accuracy | Macro F1 | Latency | Use Case |
|:------|------:|---------:|---------:|--------:|:---------|
| **RealSign MLP** (default) | 26 | **96.8%** | 0.962 | 0.6–1.2 ms | Fingerspelling A–Z |
| RealSign ONNX (multi-signer) | 26 | 96.2% | 0.958 | 0.5–0.9 ms | CPU / edge deployment |
| **Amrita BiLSTM** | 100 | **94.2%** | 0.938 | 1.5–4.2 ms | Conversational phrases |
| ISL Numerals ONNX | 10 | 97.4% | — | 0.6 ms | Digits 0–9 + ₹ |
| Hindi Vowels ONNX | 11 | 98.1% | — | 0.6 ms | Devanagari vowels अ–औ |
| AI4Bharat INCLUDE LSTM | 263 | — | — | 10–15 ms | Broad vocabulary (video upload) |

All models trained with **strict 80% train / 10% val / 10% test splits** and zero sample overlap between sets. Full training logs, per-class confusion matrices, and evaluation reports: [`reports/`](reports/).

### Model Architecture Details

**RealSign MLP** (`realsign_26class_mlp.pth`, 114 KB):

```
Input(63) → Linear(256) → BatchNorm → ReLU → Dropout(0.25)
          → Linear(128) → BatchNorm → ReLU
          → Linear(64)  → ReLU → Linear(26) → Softmax
```

**Amrita BiLSTM** (`amrita_isl_phrase_bilstm.pth`, 3.64 MB):

```
Input(30 frames × 158-D) → BiLSTM(hidden=128, layers=2, dropout=0.3)
                         → FC(100) → Softmax
```

Input features per frame: 33 pose landmarks + 21 dominant hand + 21 non-dominant hand + 21 inter-hand distances = 158-D.

### Sign Disambiguation

Visually similar signs are resolved deterministically — no neural inference needed:

| Confusing Pair | Disambiguation Method | Accuracy |
|:---------------|:----------------------|:--------:|
| M / N / T | DIP joint flexion angle count: 3 fingers→M, 2→N, 1→T | 99.4% |
| U / V | Fingertip spread ratio d(tip₈,tip₁₂)/d(wrist,MCP₉) > 0.38 → V | 99.1% |
| O / C | Thumb-index aperture d(tip₄,tip₈) < 0.04 → O | 98.8% |
| Hello / Namaste | Palm y < 0.35 (temple height) → Hello; dual wrist proximity → Namaste | 99.6% |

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

Without CUDA, SETU automatically falls back to ONNX Runtime CPU inference (~8–15 ms latency).
</details>

### Hardware Requirements

| Component | Minimum | Recommended |
|:----------|:--------|:------------|
| CPU | Intel Core i3 / AMD Ryzen 3 | Intel Core i5 / AMD Ryzen 5 |
| RAM | 8 GB | 16 GB DDR4 / DDR5 |
| GPU | Integrated Intel UHD (CPU fallback) | NVIDIA RTX 3050+ with CUDA 12.4 |
| Webcam | 720p built-in laptop camera | 1080p 30 FPS USB webcam |

### Configuration

Key environment variables (set in `.env` or shell before starting):

| Variable | Default | Description |
|:---------|:--------|:------------|
| `SETU_HOST` | `127.0.0.1` | Bind address — keep as loopback for local privacy |
| `SETU_PORT` | `8000` | REST and WebSocket server port |
| `CONFIDENCE_THRESHOLD_ALPHABET` | `0.35` | Minimum softmax score to accept a letter |
| `CONFIDENCE_THRESHOLD_SEQUENCE` | `0.45` | Minimum score to accept a phrase |
| `STREAK_ALPHABET` | `2` | Consecutive identical frames required to emit a letter |
| `COOLDOWN_MS` | `350` | Refractory period between emitted signs (ms) |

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

**Switch model mid-session:**

```python
await ws.send(json.dumps({"action": "set_model", "model": "amrita_bilstm"}))
```

**Translate ISL gloss tokens to English + Indic:**

```bash
curl -X POST http://localhost:8000/api/v1/nlp/translate \
  -H "Content-Type: application/json" \
  -d '{"tokens": ["ME", "WATER", "WANT"], "is_question": true}'
# → {"fluent_english": "Do I want water?", "translations": {"hi": "क्या मुझे पानी चाहिए?", ...}}
```

**Convert English to ISL gloss (reverse direction):**

```bash
curl -X POST http://localhost:8000/api/v1/nlp/to-gloss \
  -H "Content-Type: application/json" \
  -d '{"text": "Where is the hospital?"}'
# → {"gloss_tokens": ["HOSPITAL", "WHERE"], "gloss_string": "HOSPITAL WHERE"}
```

Full interactive API reference: **http://localhost:8000/docs**

---

## Workspaces

| Workspace | What it does | Key capability |
|:----------|:-------------|:---------------|
| **Translator** (default) | Live 30 FPS sign recognition with subtitle HUD and sentence buffer | Indic TTS auto-speak in selected language; Head-Nod Lock for hands-free control |
| **Text to Sign** | Type or speak English; 3D avatar signs back in ISL | Body / Hands Zoom / Joint Glow render modes; ISL grammatical gloss (SOV) panel |
| **Practice Studio** | 3D anatomical hand rig with real-time accuracy gauge | Gamified streak scoring: hold 85% accuracy for 1 s = chime + advance to next sign |
| **Evaluation Hub** | Live GPU telemetry, per-model benchmark tables, confusion pair analysis | Printable factsheet (`@media print`) for project demos and viva presentations |
| **Conversation Suite** | Bidirectional split screen | Deaf user signs to voice; hearing user speaks to 3D signing avatar simultaneously |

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
| `reports/` | Per-model evaluation matrices, training reports, confusion matrix JSON |
| `data/` | Raw captured sessions, processed `.npz` feature files, dataset manifests |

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

The test suite covers REST endpoints, WebSocket streaming, model loading, NLP translation, feature extraction invariance, sign disambiguation geometry, and edge cases. All 255 tests pass in under 20 seconds on the reference hardware (RTX 3050, Python 3.12).

<details>
<summary>Sample test output (tests/test_api.py)</summary>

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
