"""
prepare_sample_list.py
Day 1 — Step 3: Randomly sample audio file paths from the existing FLAC
folder and write two lists:
  - tflite_study/calibration_files.txt  (N_CALIBRATION paths)
  - tflite_study/validation_files.txt   (N_VALIDATION  paths)

Run from the project root:
    python tflite_study/prepare_sample_list.py
"""

import os
import sys
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (AUDIO_DIR, OUTPUT_DIR, N_CALIBRATION, N_VALIDATION,
                    RANDOM_SEED, ensure_dirs)

ensure_dirs()

# ── Collect all FLAC files ───────────────────────────────────────────────────
print(f"Scanning {AUDIO_DIR} ...")
all_files = sorted([
    os.path.join(AUDIO_DIR, f)
    for f in os.listdir(AUDIO_DIR)
    if f.endswith(".flac")
])
total = len(all_files)
print(f"  Found {total:,} FLAC files.")

need = N_CALIBRATION + N_VALIDATION
if total < need:
    raise RuntimeError(
        f"Not enough files: need {need}, found {total}."
    )

# ── Random sample (reproducible) ─────────────────────────────────────────────
random.seed(RANDOM_SEED)
sampled = random.sample(all_files, need)

calibration_files = sampled[:N_CALIBRATION]
validation_files  = sampled[N_CALIBRATION:]

# ── Write lists ───────────────────────────────────────────────────────────────
cal_path = os.path.join(OUTPUT_DIR, "calibration_files.txt")
val_path = os.path.join(OUTPUT_DIR, "validation_files.txt")

with open(cal_path, "w") as f:
    f.write("\n".join(calibration_files) + "\n")

with open(val_path, "w") as f:
    f.write("\n".join(validation_files) + "\n")

# ── Summary ──────────────────────────────────────────────────────────────────
print(f"  Calibration list : {N_CALIBRATION} files  →  {cal_path}")
print(f"  Validation list  : {N_VALIDATION}  files  →  {val_path}")
print("Done.")
