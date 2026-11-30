"""Generate architecture PNGs for SETU README (replaces SVGs which GitHub blocks in <img> tags)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

OUT = Path("docs/architecture")
OUT.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
#  1. setu_pipeline.png  — 5-stage vertical pipeline
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 8.5))
fig.patch.set_facecolor('#ffffff')
ax.set_facecolor('#ffffff')
ax.set_xlim(0, 11)
ax.set_ylim(0, 8.5)
ax.axis('off')

stages = [
    ("Stage 1 — Video Ingestion (30 FPS)",
     "Webcam 640×480  →  HTML5 Canvas Frame Grabber  →  JPEG WebSocket Frame",
     '#dbeafe', '#1d4ed8', '#1e3a8a', 'S1'),
    ("Stage 2 — Vision & Landmark Extraction",
     "CLAHE Low-Light Enhancer  →  MediaPipe Holistic (543 pts)  →  126-D Wrist-Normalized Features",
     '#dcfce7', '#15803d', '#14532d', 'S2'),
    ("Stage 3 — Neural Classification",
     "Domain Router  →  RealSign MLP (96.8%)  |  Amrita BiLSTM (94.2%)  |  INCLUDE LSTM  |  Numerals/Vowels",
     '#fef3c7', '#b45309', '#78350f', 'S3'),
    ("Stage 4 — Temporal Decoding & NLP",
     "Hysteresis Gate  →  Sentence Buffer (Head Nod/Shake)  →  ISL SOV  →  English/Indic SVO",
     '#fae8ff', '#7e22ce', '#581c87', 'S4'),
    ("Stage 5 — Multimodal Output",
     "Subtitle HUD  ·  Indic TTS (Hindi/Tamil/Telugu/Kannada/English)  ·  3D Avatar  ·  Evaluation Dashboard",
     '#fee2e2', '#b91c1c', '#7f1d1d', 'S5'),
]

box_h = 0.95
gap   = 0.42
start_y = 7.5

for i, (title, subtitle, facecolor, edgecolor, titlecolor, pill) in enumerate(stages):
    y = start_y - i * (box_h + gap)

    box = FancyBboxPatch((0.4, y - box_h), 10.2, box_h,
                         boxstyle="round,pad=0.08",
                         facecolor=facecolor, edgecolor=edgecolor, linewidth=1.5)
    ax.add_patch(box)

    ax.text(0.68, y - 0.28, title,
            fontsize=11, fontweight='bold', color=titlecolor, va='center')
    ax.text(0.68, y - 0.68, subtitle,
            fontsize=8.5, color='#475569', va='center')

    pill_box = FancyBboxPatch((10.25, y - 0.72), 0.5, 0.26,
                              boxstyle="round,pad=0.04",
                              facecolor=edgecolor, edgecolor='none')
    ax.add_patch(pill_box)
    ax.text(10.50, y - 0.59, pill,
            fontsize=8, color='white', va='center', ha='center', fontweight='bold')

    if i < len(stages) - 1:
        arrow_y_top = y - box_h - 0.04
        arrow_y_bot = arrow_y_top - gap + 0.08
        ax.annotate('', xy=(5.5, arrow_y_bot), xytext=(5.5, arrow_y_top),
                    arrowprops=dict(arrowstyle='->', color='#94a3b8',
                                   lw=2, mutation_scale=16))

ax.text(5.5, 0.12,
        'SETU — 5-Stage Real-Time Pipeline  ·  End-to-end latency < 32 ms on CUDA',
        fontsize=8.5, color='#94a3b8', ha='center', va='center')

plt.tight_layout(pad=0.2)
fig.savefig(OUT / 'setu_pipeline.png', dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close(fig)
print("OK  setu_pipeline.png")

# ─────────────────────────────────────────────────────────────
#  2. setu_system_overview.png  — client/server topology
# ─────────────────────────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(12, 6))
fig2.patch.set_facecolor('#ffffff')
ax2.set_facecolor('#ffffff')
ax2.set_xlim(0, 12)
ax2.set_ylim(0, 6)
ax2.axis('off')

# Top transport label
ax2.text(6, 5.75,
         'WebSocket  ·  ws://localhost:8000   |   REST  ·  http://localhost:8000/api',
         fontsize=9, color='#64748b', ha='center', va='center')

# ── LEFT BOX — Browser ──
left_box = FancyBboxPatch((0.2, 0.4), 5.0, 4.9,
                          boxstyle="round,pad=0.15",
                          facecolor='#dbeafe', edgecolor='#3b82f6', linewidth=2)
ax2.add_patch(left_box)
ax2.text(2.7, 5.1, 'Browser (React 19 + TypeScript)',
         fontsize=11, fontweight='bold', color='#1e3a8a', ha='center')

left_items = [
    '[CAM]  Webcam Input (640x480 @ 30 FPS)',
    '[CVS]  HTML5 Canvas Frame Grabber',
    '[WS]   WebSocket Client + Frame Sender',
    '────────────────────────────────',
    '[HUD]  Subtitle HUD + Indic TTS',
    '[3D]   Three.js 3D Avatar (Speech -> Sign)',
]
for j, item in enumerate(left_items):
    y_item = 4.5 - j * 0.68
    if '────' in item:
        ax2.plot([0.5, 4.9], [y_item + 0.1, y_item + 0.1],
                 color='#bfdbfe', lw=1, ls='--')
        continue
    item_box = FancyBboxPatch((0.4, y_item - 0.22), 4.6, 0.44,
                              boxstyle="round,pad=0.05",
                              facecolor='white', edgecolor='#93c5fd', linewidth=1)
    ax2.add_patch(item_box)
    ax2.text(0.65, y_item, item,
             fontsize=9, color='#1e40af', va='center')

# ── RIGHT BOX — FastAPI Server ──
right_box = FancyBboxPatch((6.8, 0.4), 5.0, 4.9,
                           boxstyle="round,pad=0.15",
                           facecolor='#dcfce7', edgecolor='#16a34a', linewidth=2)
ax2.add_patch(right_box)
ax2.text(9.3, 5.1, 'FastAPI Server (Python 3.10+)',
         fontsize=11, fontweight='bold', color='#14532d', ha='center')

right_items = [
    '[MP]   MediaPipe Holistic (543 landmarks)',
    '[NRM]  Feature Normalizer — 126-D Vectors',
    '[ML]   Model Router + PyTorch/ONNX',
    '────────────────────────────────',
    '[NLP]  Grammar Engine (SOV -> SVO)',
    '[ACC]  Sentence Accumulator + Indic Translate',
]
for j, item in enumerate(right_items):
    y_item = 4.5 - j * 0.68
    if '────' in item:
        ax2.plot([7.1, 11.5], [y_item + 0.1, y_item + 0.1],
                 color='#bbf7d0', lw=1, ls='--')
        continue
    item_box = FancyBboxPatch((7.0, y_item - 0.22), 4.6, 0.44,
                              boxstyle="round,pad=0.05",
                              facecolor='white', edgecolor='#86efac', linewidth=1)
    ax2.add_patch(item_box)
    ax2.text(7.25, y_item, item,
             fontsize=9, color='#14532d', va='center')

# ── ARROWS between boxes ──
# Right arrow — JPEG frames
ax2.annotate('', xy=(6.78, 3.1), xytext=(5.22, 3.1),
             arrowprops=dict(arrowstyle='->', color='#3b82f6', lw=2.5, mutation_scale=18))
ax2.text(6.0, 3.32, 'JPEG frames (30 FPS)',
         fontsize=8.5, color='#1d4ed8', ha='center', fontweight='bold')

# Left arrow — JSON predictions
ax2.annotate('', xy=(5.22, 2.5), xytext=(6.78, 2.5),
             arrowprops=dict(arrowstyle='->', color='#16a34a', lw=2.5, mutation_scale=18))
ax2.text(6.0, 2.26, 'JSON predictions  (<32 ms)',
         fontsize=8.5, color='#15803d', ha='center', fontweight='bold')

# Caption
ax2.text(6.0, 0.14,
         'SETU — Client–Server Architecture  ·  100% local execution  ·  no cloud dependency',
         fontsize=8.5, color='#94a3b8', ha='center')

plt.tight_layout(pad=0.2)
fig2.savefig(OUT / 'setu_system_overview.png', dpi=150, bbox_inches='tight',
             facecolor='white', edgecolor='none')
plt.close(fig2)
print("OK  setu_system_overview.png")
