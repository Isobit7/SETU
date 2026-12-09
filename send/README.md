# SETU — Shareable Evaluation Package (`send/`)

This self-contained package contains the complete SETU engineering report, verified benchmarks, architectural/training diagrams, and all 12 live UI state captures.

## Package Structure

| Path | Description |
| :--- | :--- |
| **`report.pdf`** | Complete 20-page A4 formatted report with embedded diagrams, tables, and UI screenshots. |
| **`report.md`** | Source Markdown report with portable relative links resolving inside this folder. |
| **`diagrams/`** *(10 PNGs)* | Architecture, model breakdown, activity diagram, usability/consent flow, training/validation curves, confusion matrices (`36×36`, `53×53`, `6×6`), class-wise F1 charts, and latency/FPS benchmarks (`fig01`–`fig10`). |
| **`screenshots/`** *(12 PNGs)* | All 12 captured UI states (`01_camera_start.png` through `12_long_session.png`). |
| **`benchmarks/`** *(6 JSONs)* | Raw measured benchmark telemetry (`measured_benchmarks.json`), epoch convergence logs (`training_curves.json`), and component evaluation reports. |
