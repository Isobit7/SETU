"""
Quick verification script — counts sign project videos per class
and checks that all 49 folders map correctly to canonical labels.
Run with: python scripts/verify_step1.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.ingest_sign_project_videos import SIGN_PROJECT_DIR, FOLDER_TO_LABEL, folder_name_to_label

print("=" * 60)
print("SETU — Step 1 Dry-Run Verification")
print("=" * 60)
print(f"Source: {SIGN_PROJECT_DIR}")
print()

mapped   = []
unknown  = []
total_videos = 0

for class_dir in sorted(SIGN_PROJECT_DIR.iterdir()):
    if not class_dir.is_dir():
        continue
    label = folder_name_to_label(class_dir.name)
    mp4s  = list(class_dir.glob("*.mp4")) + list(class_dir.glob("*.MP4"))
    if label:
        mapped.append((class_dir.name, label, len(mp4s)))
        total_videos += len(mp4s)
    else:
        unknown.append(class_dir.name)

print(f"{'Folder':<30}  {'Canonical Label':<25}  Videos")
print("-" * 65)
for folder, label, count in mapped:
    print(f"  {folder:<28}  {label:<25}  {count}")

if unknown:
    print()
    print("UNKNOWN (no mapping):", unknown)

print()
print(f"Classes mapped : {len(mapped)} / 49")
print(f"Total videos   : {total_videos}")
print()
print("All good!" if not unknown else f"WARNING: {len(unknown)} folders have no mapping")
