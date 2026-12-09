<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-transparent.png" />
    <img src="docs/logo.png" alt="SETU — Indian Sign Language AI Platform" width="220" />
  </picture>

  <br /><br />

  **सेतु (SETU) — Bridging Silence and Speech Through On-Device AI**

  Real-time, two-way Indian Sign Language translator running locally on a standard laptop webcam.

  <br />

  [`Why SETU?`](#why-setu-exists) · [`How to Use`](#how-to-use-setu) · [`Features`](#what-is-included) · [`Models & Benchmarks`](#models--benchmarks) · [`Setup`](#getting-started) · [`Datasets & Credits`](#acknowledgments--datasets)

  <br />

  ![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-3776AB?style=flat-square&logo=python&logoColor=white)
  ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
  ![Pytest](https://img.shields.io/badge/Tests-354%20Pytest%20Cases-brightgreen?style=flat-square&logo=pytest)

</div>

---

## Why SETU Exists

Across India, over **7 million Deaf and hard-of-hearing people** rely on **Indian Sign Language (ISL)** as their primary way to communicate, yet the country has **fewer than 300 certified interpreters**. Everyday tasks—visiting a hospital, going to a bank, or attending a classroom—often hit a communication wall.

Most existing sign-language tools fall short in daily life:

| Common Challenges in Existing Tools | How SETU Solves Them |
| :--- | :--- |
| Built for single-hand American Sign Language (ASL) | Trained specifically for **two-handed Indian Sign Language** |
| Require expensive sensor gloves or depth cameras | Works with **any built-in laptop or USB webcam** |
| Send private camera video to cloud servers | Runs **100% locally on your computer**—no webcam video leaves your device |
| Output choppy word-by-word glosses (e.g., *"ME WATER WANT"*) | Reconstructs **natural sentences** in **6 languages** (`English, Hindi, Tamil, Telugu, Kannada, Malayalam`) |
| Ignore facial expressions that change meaning | Reads **facial cues** (questions, politeness, anger/negation, pain, sadness) and **head nods/shakes** |
| Work in only one direction | **Two-way communication**: sign to get voice & text, or speak/type to drive a **3D signing avatar** |

---

## Interface at a Glance

| Sign → Natural Sentences & Voice (Live Webcam) | Speech / Text → 3D Signing Avatar |
| :---: | :---: |
| <img src="send/Screenshot%202026-12-09%20221041.png" alt="Live webcam recognition of Number 3 (97% match) with Sentence Buffer assembling THANK YOU 2 and live translation" width="100%" /> | <img src="docs/report_assets/screenshots/09_text_to_sign.png" alt="SETU Text-to-Sign 3D humanoid avatar performing Indian Sign Language gestures" width="100%" /> |
| *Live webcam recognition (`NUMBER 3 · 97% match`), facial check (`Neutral 52%`), Sentence Buffer (`"Thank you, 2!"`), and 6 language tabs.* | *Type or speak English sentences and watch the 3D avatar sign back in ISL, with speed controls and hand close-ups.* |

<details>
<summary>View more live webcam captures (Dual-Hand & Single-Hand ISL)</summary>

| Dual-Hand Letter A (`99%` Match) | Single-Hand Letter C (`87%` Match) | Dual-Hand Letter D (`99%` Match) |
| :---: | :---: | :---: |
| <img src="send/Screenshot%202026-12-09%20221001.png" alt="Live dual-hand Indian Sign Language Letter A at 99% confidence" width="100%" /> | <img src="send/Screenshot%202026-12-09%20221007.png" alt="Live single-hand Indian Sign Language Letter C at 87% confidence" width="100%" /> | <img src="send/Screenshot%202026-12-09%20221022.png" alt="Live dual-hand Indian Sign Language Letter D at 99% confidence" width="100%" /> |

</details>

---

## What Is Included

SETU brings everything needed for two-way communication, learning, and accessibility into one web app:

1. **Live Translator (`Sign → Text & Speech`)**
   - Recognizes both **static fingerspelling (`A–Z`, `0–9`)** and **continuous dynamic phrases (`287` signs)** seamlessly without switching screens.
   - Automatically turns ISL word order into natural sentences across **English, Hindi, Tamil, Telugu, Kannada, and Malayalam**, then speaks them aloud.
   - **Hands-Free Sentence Control:** Nod your head down gently to add/commit a word, or shake your head side-to-side to undo the last word—no keyboard required.
   - **Facial Expression Meaning:** Understands whether your expression shows a *question*, *politeness/happiness*, *negation/frustration*, *pain/urgency*, or *sadness*, adjusting the translated sentence accordingly.
2. **Text-to-Sign (`Voice / Text → 3D Avatar`)**
   - Hearing users can type or speak any sentence in English. SETU converts it into ISL sign order and animates a **3D humanoid avatar** performing the signs, with playback speeds (`0.5×` to `1.5×`) and close-up **Hands Zoom / Joint Glow** views.
3. **Practice Studio**
   - Helps learners practice Indian Sign Language at their own pace with a live 3D reference hand and real-time accuracy feedback.
4. **Conversation Mode**
   - A split-screen two-way view built for face-to-face chats where one person signs into speech and the other speaks into 3D sign animations.
5. **Custom Sign Trainer & Show-and-Sign**
   - Record a few examples of your own personal or regional signs directly from the webcam to customize SETU, or enable object detection so holding everyday items (like a bottle or phone) helps disambiguate signs.
6. **Healthcare & Banking Domain Packs**
   - Includes focused vocabularies for everyday public counters—clinical triage (`Pain`, `Chest Pain`, `Fever`, `Medicine`, `Doctor`, `Hospital`, `Blood Pressure`, `Allergy`) and banking (`Account`, `ATM`, `Cheque`, `Deposit`, `Withdraw`, `Signature`)—plus smart grouping of signed digits and Indian currency (`₹`).
7. **Video Upload, Learning Tools & Themes**
   - Don't have a live webcam ready? Upload `.mp4` or `.mov` video clips inside **Records & Tools** to test sign recognition, explore the interactive **Alphabet Chart**, **Vocabulary Search**, **History**, **Saved Phrases**, **Evaluation Dashboard**, and switch between **Dark** and **Warm Cream Light** UI themes.

---

## How to Use SETU

Once the app is running at **http://localhost:5173**:

1. **Allow Camera Access:** Click **Start Camera** in the Translator workspace and position your upper body and hands inside the on-screen framing guide.
2. **Start Signing:** Hold hand shapes briefly for alphabets/digits (`A–Z`, `0–9`), or perform full hand-and-arm motions for words like `hello`, `thank_you`, `water`, `help`, `good_morning`, and `namaste`.
3. **Confirm & Translate:** Words collect in the Sentence Buffer (automatically, by pressing `Space`, or via a gentle downward **head nod**). Pick any of the **6 language tabs** on the right and click **Speak** (or enable auto-speak).
4. **Reply in Sign Language:** Switch to the **Text to Sign** tab at the top, type or speak into your microphone, and click **Translate** to watch the 3D avatar sign your message back.

### Controls & Keyboard Shortcuts

| Action | Keyboard Shortcut | Hands-Free / Mouse Control |
| :--- | :--- | :--- |
| Add word / finish spelling | `Space` | Turn on **Head Lock** and give a gentle downward **head nod** |
| Undo / delete last word | `Backspace` | Give a sideways **head shake** (or click **Back**) |
| Speak translated sentence | `S` | Click **Speak** or enable auto-speak in Settings |
| Pause detection automatically | — | Lower your hands below chest height (**Resting State**) |
| Close open popup window | `Esc` | Click **Close** or outside the modal |

---

## How It Works Under the Hood

```mermaid
flowchart LR
    Cam["Webcam Video"] --> Track["Track Hands, Body & Face (543 points)"]
    Track --> Static["Static Signs (A-Z, 0-9)"]
    Track --> Dynamic["Dynamic Phrases (287 Signs)"]
    Track --> Face["Facial Expressions & Head Nod/Shake"]
    Static --> Combine["Confidence Filter & Sentence Builder"]
    Dynamic --> Combine
    Face --> Combine
    Combine --> Output["Natural Sentences in 6 Languages + Voice / 3D Avatar"]
```

1. **Distance-Safe Hand Tracking:** Coordinates are centered around the wrist and scaled by hand size so signs stay accurate whether you sit close to or far from the webcam.
2. **Smart Motion Detection:** Still hand poses go to the static classifier, while active hand/arm movements stream into the sequence recognizer—all inside a single unified model.
3. **On-Device Processing:** Frames stay inside local memory during live recognition and never leave your machine, running at **`~18.4 FPS`** end-to-end (`54.31 ms` average per frame on the reference laptop).

### Privacy & Reliability Guarantees

| Guarantee | How It Works |
| :--- | :--- |
| **Zero Cloud Video Streaming** | Webcam frames are decoded strictly in temporary RAM—no video or audio leaves your machine during live signing. |
| **Opt-In Custom Training Data** | Custom signs and feedback only save lightweight hand/face landmark coordinates when you explicitly record them. |
| **Dim-Room Lighting Correction** | Adaptive low-light contrast enhancement triggers automatically when room brightness drops below safe tracking levels. |
| **Idle & Resting Protection** | Lowering your hands below chest height automatically pauses recognition so everyday posture shifts don't emit false letters. |

---

## Models & Benchmarks

SETU combines specialized models for static signs, continuous motion phrases, facial expressions, and grammar translation. All accuracy scores below are measured on held-out test splits with zero overlap against training data:

| Capability | What It Does | Held-Out Test Accuracy | Speed | Detailed Report |
| :--- | :--- | :--- | ---: | :--- |
| **Unified Static + Dynamic Engine** | Main model recognizing `36` static signs (`A–Z, 0–9`) and `287` dynamic signs together | `95.85%` static merged (`94.50%` 36-class MoE, `n=7,858`) | `5.73 ms` | [Unified Evaluation](reports/evaluation_matrices/setu_unified_master_matrix.md) |
| **Dynamic Phrase Recognizer** | Tracks motion across 20 frames for `53` core conversational phrases | **`90.17%`** top-1 · `99.57%` top-3 · **`100%`** top-5 | `2.60 ms` | [Dynamic Report](reports/isl_dynamic_master_evaluation_report.json) |
| **Facial Meaning Classifier** | Reads aligned face crops + 84 facial muscle features across `6` meaning intents | **`82.62%`** (`n=8,303`: RAF-DB `85.30%`, AffectNet `81.05%`) | `20.12 ms` | [Facial Report](reports/facial_expression_vision_report.json) |
| **Fast Facial Geometry & Head Control** | Lightweight blendshape detector powering head-nod commit and head-shake undo | `61.90%` standalone · paired into multimodal fusion | `2.18 ms` | [MLP Matrix](reports/evaluation_matrices/facial_expression_mlp_matrix.md) |
| **Extended Vocabulary Adapter** | Expands dynamic sign coverage across `263` Indian Sign Language vocabulary signs | `56.24%` standalone checkpoint merged into unified model | `10–15 ms` | [INCLUDE Matrix](reports/evaluation_matrices/include_no_cnn_lstm_matrix.md) |
| **Geometric Tie-Breaker & Object Context** | Resolves visually close letters (`M/N/T`, `U/V`, `O/C`) and held objects | Deterministic rules + open-vocabulary object detection | `< 1 ms` | [Object Context Matrix](reports/evaluation_matrices/yolov8s_worldv2_matrix.md) |

<details>
<summary>View Static 36-Class Confusion Matrix & Full Benchmark Archive</summary>

<br />

<div align="center">
  <img src="docs/report_assets/fig06_confusion_matrix_static_36.png" alt="Static 36-Class Confusion Matrix (n=7,858, 94.50% Accuracy, 91.53% Macro-F1)" width="760" />
</div>

- Complete Technical & Usability Report: [report.md](report.md) · [report.pdf](report.pdf)
- Portable Benchmark Package (diagrams, screenshots, JSONs): [send/](send/)
- Individual Per-Model Audit Sheets: [reports/evaluation_matrices/](reports/evaluation_matrices/)

</details>

---

## Getting Started

**Requirements:** Python `3.10–3.12`, Node.js `18+`, a webcam, and `8 GB` RAM (`16 GB` + NVIDIA GPU recommended; automatically uses CPU ONNX Runtime if no GPU is found).

### Windows (One-Click)

```powershell
git clone https://github.com/Isobit7/SETU.git
cd SETU
.\setup.bat        # sets up Python & Node dependencies and runs a quick check
.\SETU.bat         # opens the launcher menu (choose Option 1 to start SETU)
```

### Manual Setup (Windows / Linux / macOS)

```bash
# Terminal 1 — Start the AI Backend
git clone https://github.com/Isobit7/SETU.git && cd SETU
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```bash
# Terminal 2 — Start the Web Interface
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser.

### Docker (Containers)

```bash
git clone https://github.com/Isobit7/SETU.git && cd SETU
docker compose up --build
# Frontend: http://localhost  |  Backend API Docs: http://localhost:8000/docs
```

<details>
<summary>Optional GPU Acceleration & Threshold Settings</summary>

1. To enable NVIDIA GPU acceleration (CUDA `12.1+`):
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   python -c "import torch; print(torch.cuda.is_available())"
   ```
2. Default recognition and server settings live in [config/settings.py](config/settings.py) and can be customized via `.env`:
   - `SETU_HOST` (`127.0.0.1`), `SETU_PORT` (`8000`)
   - `CONFIDENCE_THRESHOLD_ALPHABET` (`0.30`), `CONFIDENCE_THRESHOLD_SEQUENCE` (`0.35`)
   - `STREAK_ALPHABET` (`2`), `STREAK_SEQUENCE` (`2`), `COOLDOWN_MS` (`350`)
   - `SETU_EAGER_LOAD_QWEN` (`0` — loads optional language model only when needed)

</details>

---

## FAQ & Troubleshooting

- **Do I need a dedicated NVIDIA GPU?**
  No. If CUDA is unavailable, SETU automatically switches to CPU ONNX Runtime inference (`20.12 ms` facial / `5.73 ms` unified sign inference). An NVIDIA GPU simply lowers latency further.
- **Does SETU record or upload my webcam video anywhere?**
  No. Everything runs locally on your machine and live camera frames never touch disk or external servers.
- **Can I try SETU without a live webcam?**
  Yes. Open **Records & Tools → Video Recognition** in the web interface to upload `.mp4` or `.mov` clips for phrase detection.
- **Why does recognition pause when I drop my hands?**
  SETU includes a resting-hand guard below chest height so resting or adjusting your posture won't accidentally insert random letters into the sentence buffer.
- **Does it only recognize A–Z letters, or full words and sentences too?**
  Both. Its unified engine combines `36` static signs (`A–Z`, `0–9`), `287` dynamic signs and phrases, and `6` facial meaning intents into natural translated sentences.

---

## For Developers: API, Project Layout & Testing

- **Interactive API Docs:** **http://localhost:8000/docs** (when the backend is running)
- **Live Recognition Stream:** `ws://localhost:8000/api/v1/ws/recognize` (accepts binary JPEG frames plus JSON control commands such as `set_model` and `override_facial_intent`)
- **Key REST Endpoints:** `GET /health`, `GET /api/v1/models`, `GET /api/v1/vocabulary`, `POST /api/v1/nlp/translate`, `POST /api/v1/nlp/to-gloss`, `POST /api/v1/dataset/record_sample`, `POST /api/v1/recognize/video`

<details>
<summary>Project Folder Structure & Test Commands</summary>

```text
SETU/
├── backend/                # FastAPI server, WebSocket engine, vision tracking, NLP & TTS
├── frontend/               # React + TypeScript UI, 3D avatar renderer & browser ONNX fallback
├── config/                 # Centralized configuration & dataset paths
├── models/                 # Model adapters, registry, label maps & pretrained checkpoints
├── training/               # Dataset preparation, training, calibration & ONNX export scripts
├── tests/                  # 354 Pytest test cases covering vision, facial NMM, API & NLP
├── scripts/                # Launchers, accuracy audits & helper tools
├── docs/                   # Architecture guides, problem notes & visual assets
├── reports/                # Measured benchmark JSONs & evaluation matrices
├── send/                   # Shareable report bundle (PDF, Markdown, diagrams, screenshots)
└── report.md / report.pdf  # Complete engineering & usability report
```

```bash
# Discover all collected backend tests (354 cases)
.venv/Scripts/python.exe -m pytest tests/ --collect-only -q

# Run core facial, MVP safety, and active API suites
.venv/Scripts/python.exe -m pytest tests/test_facial_meaning_pipeline.py tests/test_isl_mvp_model.py -v
.venv/Scripts/python.exe -m pytest tests/test_api.py -k "not predict and not standalone_app" -v

# Frontend tests
cd frontend && npm test
```

</details>

---

## Acknowledgments & Datasets

SETU is built on open research from the sign language, affective computing, and open-source AI communities:

### Sign Language & Facial Expression Datasets
- **INCLUDE Corpus (AI4Bharat / IIT Madras)** — Indian Sign Language video dataset covering `263` sign categories and the baseline sequence model.
- **Amrita ISL Dataset (Amrita Vishwa Vidyapeetham)** — continuous dynamic Indian Sign Language word and phrase recordings.
- **RealSign & Multi-Source ISL Static Corpora** — dual-hand Indian Sign Language fingerspelling (`A–Z`) and numeral (`0–9`) datasets across multiple signers and lighting conditions.
- **RAF-DB (Real-world Affective Faces Database)** — real-world facial expression benchmark used to train and evaluate facial grammatical intent detection.
- **AffectNet** — large-scale in-the-wild facial expression dataset supporting robust 6-class non-manual marker recognition.

### Pretrained Backbones & Open-Source Frameworks
- **Google MediaPipe** — real-time Holistic, Hand, and FaceMesh (`52` ARKit blendshape) landmark tracking.
- **HSEmotion (`enet_b2_8`) & Hugging Face ViT (`mo-thecreator/vit-Facial-Expression-Recognition`)** — pretrained affective face representations and teacher distillation backbone.
- **Ultralytics YOLOv8s-Worldv2** — open-vocabulary object detection powering Show-and-Sign context fusion.
- **PyTorch, ONNX Runtime, FastAPI, React, Three.js, and Qwen2.5** — core deep learning, web streaming, and 3D avatar rendering stack.
- **Deaf Educators & Signers** across India whose insights guided SETU's dual-hand, facial expression, and multilingual design.

---

## License & Citation

Released under the [MIT License](LICENSE) — free for academic, research, and assistive accessibility use.

```bibtex
@software{setu2026,
  title  = {SETU: Real-Time Indian Sign Language Translation via On-Device Multimodal AI},
  author = {SETU Project Team},
  year   = {2026},
  url    = {https://github.com/Isobit7/SETU}
}
```
