"""
config.py
Central configuration for the TFLite feasibility study.
All scripts import from here — never hardcode paths elsewhere.
"""

import os

# ── Paths to the pre-trained AASIST-L model ─────────────────────────────────
AASIST_WEIGHTS   = "code/aasist/models/weights/AASIST-L.pth"
AASIST_MODEL_FILE = "code/aasist/models/AASIST.py"
AASIST_CONFIG    = "code/aasist/config/AASIST-L.conf"

# ── Existing audio files (no download needed) ────────────────────────────────
AUDIO_DIR = "dataset/ASVspoof2021_LA_eval/flac/"

# ── Labelled dataset for accuracy testing (ASVspoof 5 dev set) ───────────────
# The ASVspoof2021 eval set above ships WITHOUT ground-truth keys, so it cannot
# be used to measure accuracy. The ASVspoof 5 dev protocol DOES contain a
# bonafide/spoof label for every file, so we use it for the accuracy report.
ASVSPOOF5_AUDIO_DIR = "dataset/ASVspoof 5/flac_D_aa/flac_D/"
ASVSPOOF5_PROTOCOL  = "dataset/ASVspoof 5/ASVspoof5_protocols/ASVspoof5.dev.track_1.tsv"
# Column indices (0-based) in the whitespace-separated protocol file:
#   0=speaker_id  1=file_id  2=gender  ...  8=label(bonafide/spoof)
ASVSPOOF5_FILEID_COL = 1
ASVSPOOF5_LABEL_COL  = 8

# ── Output directories (all created under tflite_study/) ────────────────────
OUTPUT_DIR  = "tflite_study/"
MODELS_DIR  = "tflite_study/models/"
RESULTS_DIR = "tflite_study/results/"
FIGURES_DIR = "tflite_study/results/figures/"

# ── Audio / model constants ──────────────────────────────────────────────────
SAMPLE_RATE = 16000
NB_SAMP     = 64600   # 4.0375 seconds — as required by AASIST-L config

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ── Sample sizes ─────────────────────────────────────────────────────────────
N_CALIBRATION = 100   # audio samples used for INT8 calibration (Day 2)
N_VALIDATION  = 200   # audio samples used for score comparison  (Day 1 + 2)


def ensure_dirs():
    """Create all output directories if they do not already exist."""
    for d in [OUTPUT_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)


def frame_audio(audio, nb_samp=NB_SAMP):
    """Split a 1-D audio array into consecutive fixed-size windows of nb_samp.

    The fixed-input TFLite model only accepts exactly nb_samp (4.0375 s) samples,
    so recordings longer than one window are sliced into back-to-back 4-second
    windows here; each window is scored separately and the scores are aggregated
    by the caller.

    Rules:
      * audio shorter than/equal to nb_samp -> padded (repeat) up to one window
      * audio longer than nb_samp           -> sliced into ceil(len/nb_samp)
                                               windows; the final partial window
                                               is repeat-padded up to nb_samp
    Returns a list of float32 numpy arrays, each of length nb_samp.
    """
    import numpy as np

    audio = np.asarray(audio).astype(np.float32)
    x_len = audio.shape[0]

    if x_len == 0:
        return [np.zeros(nb_samp, dtype=np.float32)]

    if x_len <= nb_samp:
        n_repeat = (nb_samp // x_len) + 1
        return [np.tile(audio, n_repeat)[:nb_samp].astype(np.float32)]

    windows = []
    for start in range(0, x_len, nb_samp):
        chunk = audio[start:start + nb_samp]
        if chunk.shape[0] < nb_samp:
            n_repeat = (nb_samp // chunk.shape[0]) + 1
            chunk = np.tile(chunk, n_repeat)[:nb_samp]
        windows.append(chunk.astype(np.float32))
    return windows


def frame_audio(audio, nb_samp=NB_SAMP):
    """Split a 1-D audio array into consecutive fixed-size windows of nb_samp.

    The fixed-input TFLite model only accepts exactly nb_samp (4.0375 s) samples,
    so recordings longer than one window are sliced into back-to-back 4-second
    windows here; each window is scored separately and the scores are aggregated
    by the caller.

    Rules:
      * audio shorter than nb_samp  -> padded (repeat) up to one full window
      * audio longer than nb_samp   -> sliced into ceil(len/nb_samp) windows;
                                       the final partial window is repeat-padded
    Returns a list of float32 numpy arrays, each of length nb_samp.
    """
    import numpy as np

    audio = np.asarray(audio).astype(np.float32)
    x_len = audio.shape[0]

    if x_len == 0:
        return [np.zeros(nb_samp, dtype=np.float32)]

    if x_len <= nb_samp:
        n_repeat = (nb_samp // x_len) + 1
        return [np.tile(audio, n_repeat)[:nb_samp].astype(np.float32)]

    windows = []
    for start in range(0, x_len, nb_samp):
        chunk = audio[start:start + nb_samp]
        if chunk.shape[0] < nb_samp:
            n_repeat = (nb_samp // chunk.shape[0]) + 1
            chunk = np.tile(chunk, n_repeat)[:nb_samp]
        windows.append(chunk.astype(np.float32))
    return windows
