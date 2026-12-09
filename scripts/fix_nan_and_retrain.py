"""
Fix NaN sequences in isl_dynamic_53class.npz then retrain.
Run: python scripts/fix_nan_and_retrain.py
"""
import numpy as np
import collections
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NPZ  = ROOT / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
BAK  = ROOT / "data" / "processed" / "dynamic" / "isl_dynamic_53class_prefix.npz.bak"

print("=== Loading NPZ ===")
d = np.load(NPZ, allow_pickle=True)
X       = d["X"]
y       = d["y"]
splits  = d["splits"]
classes = d["classes"]

total = len(X)
print(f"Total sequences: {total}")

# Find sequences with any NaN
nan_mask  = np.isnan(X).any(axis=(1, 2))   # (N,) bool — True if sequence has NaN
good_mask = ~nan_mask

nan_count  = int(nan_mask.sum())
good_count = int(good_mask.sum())
print(f"Sequences with NaN : {nan_count}")
print(f"Clean sequences    : {good_count}")

# Show which classes lost sequences
nan_classes = collections.Counter(y[nan_mask].tolist())
print("\nClasses affected by NaN removal:")
for ci, cnt in sorted(nan_classes.items()):
    print(f"  {str(classes[ci]):<22}  lost {cnt} sequences")

# Keep only clean sequences
X_clean      = X[good_mask]
y_clean      = y[good_mask]
splits_clean = splits[good_mask]

print(f"\nClean dataset: {len(X_clean)} sequences")

# Verify no NaN remain
remaining_nan = int(np.isnan(X_clean).sum())
print(f"NaN remaining after fix: {remaining_nan}")

# Backup and save
import shutil
shutil.copy2(NPZ, BAK)
print(f"Backed up to {BAK.name}")

np.savez_compressed(NPZ, X=X_clean, y=y_clean, splits=splits_clean, classes=classes)
mb = NPZ.stat().st_size / 1_048_576
print(f"Saved clean NPZ: {NPZ.name} ({mb:.1f} MB)")

# Per-class counts after fix
counts = collections.Counter(y_clean.tolist())
zeros  = [str(classes[i]) for i in range(len(classes)) if counts.get(i, 0) == 0]
print(f"\nClasses still at zero: {zeros}")
print(f"\nAll good — running retraining now...")
