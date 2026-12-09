"""Show dynamic dataset breakdown by source, class, and split."""
import json
import numpy as np
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "models/metadata/dynamic_master_label_map.json") as f:
    lm = json.load(f)
idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}

d = np.load(ROOT / "data/processed/dynamic/isl_dynamic_53class.npz")
X_tr, y_tr = d["X_train"], d["y_train"]
X_va, y_va = d["X_val"],   d["y_val"]
X_te, y_te = d["X_test"],  d["y_test"]

tr_c = Counter(y_tr.tolist())
va_c = Counter(y_va.tolist())
te_c = Counter(y_te.tolist())
all_c = Counter(y_tr.tolist() + y_va.tolist() + y_te.tolist())

total = len(y_tr) + len(y_va) + len(y_te)

print("=" * 65)
print("  SETU Dynamic Dataset Summary")
print("=" * 65)
print(f"  NPZ file  : isl_dynamic_53class.npz  ({(ROOT / 'data/processed/dynamic/isl_dynamic_53class.npz').stat().st_size / 1e6:.1f} MB)")
print(f"  Sequences : {total}  (train={len(y_tr)}, val={len(y_va)}, test={len(y_te)})")
print(f"  Classes   : {len(idx_to_label)} in label map, {len(all_c)} have data")
print()
print(f"  {'Idx':<5} {'Class':<22} {'Train':>6} {'Val':>5} {'Test':>5} {'Total':>6}")
print("  " + "-" * 50)
for i in sorted(idx_to_label):
    lbl = idx_to_label[i]
    tr  = tr_c.get(i, 0)
    va  = va_c.get(i, 0)
    te  = te_c.get(i, 0)
    tot = tr + va + te
    flag = "  << NO DATA" if tot == 0 else ""
    print(f"  {i:<5} {lbl:<22} {tr:>6} {va:>5} {te:>5} {tot:>6}{flag}")
print("=" * 65)
print(f"  TOTAL                        {len(y_tr):>6} {len(y_va):>5} {len(y_te):>5} {total:>6}")
print("=" * 65)
print()

# Sources breakdown
print("  Data sources contributing to this NPZ:")
print("  1. Amrita 50-word sign project videos  (data/raw/dynamic/amrita_50word_videos)")
print("  2. Dynamic 10GB dataset                (data/raw/dynamic/dynamic 10gb)")
print("     Classes: hello, good_morning, thank_you, name, wrong")
print("  3. INCLUDE holistic landmarks          (data/raw/INCLUDE/landmarks/extracted/keypoints)")
print("     Classes: 29 matched from 15 categories (adjectives, animals, colours,")
print("              days_and_time, greetings, home, jobs, people, pronouns)")
print()

no_data = [idx_to_label[i] for i in sorted(idx_to_label) if all_c.get(i, 0) == 0]
if no_data:
    print(f"  Classes with NO sequences ({len(no_data)}):")
    for c in no_data:
        print(f"    - {c}")
