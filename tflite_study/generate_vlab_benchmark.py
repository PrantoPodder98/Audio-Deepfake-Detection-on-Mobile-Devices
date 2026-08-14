"""
generate_vlab_benchmark.py
Parses the on-device benchmark results downloaded from the vlab service
(TFLite models, Raspberry Pi 5 target) and builds a single comparison
table + figures for the feasibility study.

Each *.json in tflite_study/vlab/ is one on-device run for one
(model, precision) pair: inference latency, RAM/flash usage, CPU load and
model size, measured directly on the rpi5 board.

wav2vec2 FP32 (1.2 GB on disk) could not be run on the board — it is too
large to load on the RPi5 — so it is included in the report using its
on-disk size only, with every runtime metric left blank (N/A).

Every model uses a fixed-length input window (same PyTorch -> ONNX ->
TFLite pipeline on PC and on the RPi5, so the window is identical on both):
64,600 samples (4.0375 s @ 16 kHz) for AASIST-L, AASIST, RawGAT-ST and
Wav2Vec2/XLS-R; 64,000 samples (4.0 s) for RawNet2. Combined with the
measured RPi5 latency this gives the Real-Time Factor (RTF = inference
time / audio duration): RTF < 1 means the model processes one window
faster than the audio itself plays back.

Outputs:
  tflite_study/results/vlab_rpi5_benchmark.csv
  tflite_study/results/figures/vlab_latency.png
  tflite_study/results/figures/vlab_model_size.png
  tflite_study/results/figures/vlab_ram_cpu.png
  tflite_study/results/figures/vlab_real_time_factor.png

Run from the project root:
    python tflite_study/generate_vlab_benchmark.py
"""

import glob
import json
import os
import sys

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS_DIR, FIGURES_DIR, MODELS_DIR, ensure_dirs

HERE = os.path.dirname(os.path.abspath(__file__))
VLAB_DIR = os.path.join(HERE, "vlab")
CSV_PATH = os.path.join(RESULTS_DIR, "vlab_rpi5_benchmark.csv")

PALETTE = {"blue": "#2C7BB6", "orange": "#D7191C", "green": "#1A9641",
           "grey": "#7F7F7F", "light_grey": "#EFEFEF"}

# Order models should appear in on every chart/table (smallest -> largest).
MODEL_ORDER = ["aasist_l", "assist", "rawgat", "rawnet2", "wav2vec2"]
MODEL_DISPLAY_NAMES = {
    "aasist_l": "AASIST-L",
    "assist": "AASIST",
    "rawgat": "RawGAT-ST",
    "rawnet2": "RawNet2",
    "wav2vec2": "Wav2Vec2",
}

SAMPLE_RATE = 16000
# Fixed input window each model's TFLite graph expects — a model property,
# so it is the same window on the RPi5 as it was measured to be on PC.
FIXED_WINDOW_SAMPLES = {
    "aasist_l": 64600,
    "assist": 64600,
    "rawgat": 64600,
    "rawnet2": 64000,
    "wav2vec2": 64600,
}


def get_model_size_bytes(path):
    """Return the true object size for a (possibly un-smudged) Git LFS file.

    If LFS content hasn't been fetched, the file on disk is just a small
    pointer stub ('version https://git-lfs.github.com/spec/v1\\noid ...\\n
    size N\\n') rather than the real binary — os.path.getsize() would then
    report ~130 bytes instead of the true model size. The pointer text
    always embeds the real size, so fall back to parsing that.
    """
    with open(path, "rb") as f:
        head = f.read(200)
    if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
        for line in head.split(b"\n"):
            if line.startswith(b"size "):
                return int(line.split(b" ")[1])
        raise ValueError(f"Unparseable LFS pointer: {path}")
    return os.path.getsize(path)


def parse_model_file_name(name):
    """'aasist_l_fp32.tflite' -> ('aasist_l', 'fp32')"""
    stem = name[:-len(".tflite")] if name.endswith(".tflite") else name
    for precision in ("fp32", "int8"):
        suffix = f"_{precision}"
        if stem.endswith(suffix):
            return stem[: -len(suffix)], precision
    raise ValueError(f"Unrecognised model file name: {name}")


def load_vlab_results():
    rows = []
    for path in sorted(glob.glob(os.path.join(VLAB_DIR, "*.json"))):
        with open(path) as f:
            data = json.load(f)
        key, precision = parse_model_file_name(data["model_file_name"])
        lat = data["inference_latency"]
        rows.append({
            "model_key": key,
            "model": MODEL_DISPLAY_NAMES.get(key, key),
            "precision": precision,
            "benchmarked": True,
            "model_size_kb": data["model_size"] / 1024,
            "model_size_mb": data["model_size"] / 1024 / 1024,
            "ram_peak_pct": data["ram_peak_usage"],
            "flash_usage_pct": data["flash_usage"],
            "load_cpu_pct": data["load_cpu"],
            "latency_mean_ms": lat["mean"] / 1000,
            "latency_std_ms": lat["std"] / 1000,
            "latency_min_ms": lat["min"] / 1000,
            "latency_max_ms": lat["max"] / 1000,
            "nb_inference": data["nb_inference"],
        })
    return pd.DataFrame(rows)


def add_missing_wav2vec2_fp32(df):
    """wav2vec2 FP32 could not be benchmarked on the RPi5 (too large to
    load). Add a placeholder row with the on-disk size only, so the model
    still shows up in the comparison instead of silently disappearing."""
    path = os.path.join(MODELS_DIR, "wav2vec2_fp32.tflite")
    if not os.path.exists(path):
        print(f"  Warning: {path} not found — wav2vec2 FP32 row omitted entirely.")
        return df

    size_bytes = get_model_size_bytes(path)
    row = {
        "model_key": "wav2vec2", "model": "Wav2Vec2", "precision": "fp32",
        "benchmarked": False,
        "model_size_kb": size_bytes / 1024,
        "model_size_mb": size_bytes / 1024 / 1024,
        "ram_peak_pct": np.nan, "flash_usage_pct": np.nan, "load_cpu_pct": np.nan,
        "latency_mean_ms": np.nan, "latency_std_ms": np.nan,
        "latency_min_ms": np.nan, "latency_max_ms": np.nan, "nb_inference": 0,
    }
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def sort_df(df):
    df["_order"] = df["model_key"].map({k: i for i, k in enumerate(MODEL_ORDER)})
    df = df.sort_values(["_order", "precision"]).drop(columns="_order")
    return df.reset_index(drop=True)


def add_realtime_columns(df):
    """Attach the fixed input window (samples/seconds) and, where the model
    was actually benchmarked, the Real-Time Factor on the RPi5."""
    df = df.copy()
    df["fixed_window_samples"] = df["model_key"].map(FIXED_WINDOW_SAMPLES)
    df["audio_duration_s"] = df["fixed_window_samples"] / SAMPLE_RATE
    df["rtf"] = (df["latency_mean_ms"] / 1000) / df["audio_duration_s"]
    df["realtime_multiplier"] = 1 / df["rtf"]
    return df


# ── Figure 1: Inference latency (fp32 vs int8) ───────────────────────────────
def fig_latency(df):
    bench = df[df["benchmarked"]]
    models = [m for m in MODEL_ORDER if m in bench["model_key"].values]
    fp32 = [bench[(bench.model_key == m) & (bench.precision == "fp32")]["latency_mean_ms"]
            .pipe(lambda s: s.iloc[0] if len(s) else np.nan) for m in models]
    int8 = [bench[(bench.model_key == m) & (bench.precision == "int8")]["latency_mean_ms"]
            .pipe(lambda s: s.iloc[0] if len(s) else np.nan) for m in models]
    labels = [MODEL_DISPLAY_NAMES[m] for m in models]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width / 2, fp32, width, label="FP32", color=PALETTE["blue"])
    b2 = ax.bar(x + width / 2, int8, width, label="INT8", color=PALETTE["orange"])

    for bars, vals in ((b1, fp32), (b2, int8)):
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.0f}",
                        ha="center", va="bottom", fontsize=8)

    # wav2vec2 FP32 could not be measured — annotate the gap.
    if "wav2vec2" in models:
        wi = models.index("wav2vec2")
        ax.annotate("not run\n(1.2 GB, too\nlarge for RPi5)",
                    xy=(x[wi] - width / 2, 0), xytext=(x[wi] - width / 2, max(int8) * 0.15),
                    ha="center", fontsize=8, color=PALETTE["grey"],
                    arrowprops=dict(arrowstyle="-", color=PALETTE["grey"], lw=0.8))

    ax.set_ylabel("Mean inference latency (ms)", fontsize=12)
    ax.set_title("On-Device Inference Latency — Raspberry Pi 5 (TFLite)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "vlab_latency.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 2: Model size (log scale, includes the un-benchmarked wav2vec2 FP32) ──
def fig_model_size(df):
    models = MODEL_ORDER
    fp32 = [df[(df.model_key == m) & (df.precision == "fp32")]["model_size_mb"]
            .pipe(lambda s: s.iloc[0] if len(s) else np.nan) for m in models]
    int8 = [df[(df.model_key == m) & (df.precision == "int8")]["model_size_mb"]
            .pipe(lambda s: s.iloc[0] if len(s) else np.nan) for m in models]
    labels = [MODEL_DISPLAY_NAMES[m] for m in models]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width / 2, fp32, width, label="FP32", color=PALETTE["blue"])
    b2 = ax.bar(x + width / 2, int8, width, label="INT8", color=PALETTE["orange"])

    for bars, vals in ((b1, fp32), (b2, int8)):
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f}",
                        ha="center", va="bottom", fontsize=8)

    wi = models.index("wav2vec2")
    ax.annotate("size only —\nnot benchmarked\non-device",
                xy=(x[wi] - width / 2, fp32[wi]), xytext=(x[wi] - width / 2 - 1.0, fp32[wi] * 0.35),
                ha="center", fontsize=8, color=PALETTE["grey"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=0.8))

    ax.set_yscale("log")
    ax.set_ylabel("Model size (MB, log scale)", fontsize=12)
    ax.set_title("TFLite Model Size — FP32 vs INT8", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3, which="both")
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "vlab_model_size.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 3: RAM peak usage & CPU load (benchmarked models only) ───────────
def fig_ram_cpu(df):
    bench = sort_df(df[df["benchmarked"]].copy())
    labels = [f"{MODEL_DISPLAY_NAMES[m]}\n{p.upper()}" for m, p in
              zip(bench["model_key"], bench["precision"])]
    x = np.arange(len(labels))

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    b1 = ax1.bar(x - 0.2, bench["ram_peak_pct"], 0.4, label="RAM peak (% of 4 GB)",
                 color=PALETTE["blue"])
    b2 = ax2.bar(x + 0.2, bench["load_cpu_pct"], 0.4, label="CPU load (%)",
                 color=PALETTE["green"])

    ax1.set_ylabel("RAM peak usage (%)", fontsize=11, color=PALETTE["blue"])
    ax2.set_ylabel("CPU load (%)", fontsize=11, color=PALETTE["green"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_title("On-Device Resource Usage — Raspberry Pi 5", fontsize=13, fontweight="bold")

    lines = [b1, b2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "vlab_ram_cpu.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Figure 4: Real-Time Factor (inference time / fixed-window audio duration) ──
def fig_real_time_factor(df):
    bench = sort_df(df[df["benchmarked"]].copy())
    labels = [f"{MODEL_DISPLAY_NAMES[m]}\n{p.upper()}" for m, p in
              zip(bench["model_key"], bench["precision"])]
    x = np.arange(len(labels))
    colors = [PALETTE["blue"] if p == "fp32" else PALETTE["orange"] for p in bench["precision"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, bench["rtf"], color=colors, width=0.6)
    for bar, val in zip(bars, bench["rtf"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.2f}×",
                ha="center", va="bottom", fontsize=8)

    ax.axhline(1.0, color=PALETTE["grey"], linestyle="--", linewidth=1.5)
    ax.text(len(labels) - 0.5, 1.03, "real-time boundary (RTF = 1)",
            ha="right", fontsize=8, color=PALETTE["grey"])

    ax.set_ylabel("Real-Time Factor (inference time / audio duration)", fontsize=11)
    ax.set_title("Real-Time Factor — Raspberry Pi 5 (lower = faster than real-time)",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    fp32_patch = plt.Rectangle((0, 0), 1, 1, color=PALETTE["blue"], label="FP32")
    int8_patch = plt.Rectangle((0, 0), 1, 1, color=PALETTE["orange"], label="INT8")
    ax.legend(handles=[fp32_patch, int8_patch], fontsize=10)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "vlab_real_time_factor.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def print_summary(df):
    bench = sort_df(df[df["benchmarked"]].copy())

    print("\n" + "=" * 100)
    print("  VLAB ON-DEVICE BENCHMARK — Raspberry Pi 5, TFLite runtime")
    print("=" * 100)
    header = f"{'Model':<11}{'Prec':<6}{'Size (MB)':>10}{'Latency mean (ms)':>20}{'Latency std (ms)':>18}{'RAM peak %':>12}{'CPU load %':>12}"
    print(header)
    print("-" * len(header))
    for _, r in bench.iterrows():
        print(f"{r['model']:<11}{r['precision'].upper():<6}{r['model_size_mb']:>10.2f}"
              f"{r['latency_mean_ms']:>20.1f}{r['latency_std_ms']:>18.1f}"
              f"{r['ram_peak_pct']:>12.2f}{r['load_cpu_pct']:>12.2f}")

    missing = df[~df["benchmarked"]]
    for _, r in missing.iterrows():
        print(f"{r['model']:<11}{r['precision'].upper():<6}{r['model_size_mb']:>10.2f}"
              f"{'N/A (not run)':>20}{'':>18}{'':>12}{'':>12}")

    print("\n  FP32 -> INT8 change per model:")
    for key in MODEL_ORDER:
        fp32 = df[(df.model_key == key) & (df.precision == "fp32") & (df.benchmarked)]
        int8 = df[(df.model_key == key) & (df.precision == "int8") & (df.benchmarked)]
        if fp32.empty or int8.empty:
            continue
        fp32, int8 = fp32.iloc[0], int8.iloc[0]
        size_reduction = (1 - int8["model_size_mb"] / fp32["model_size_mb"]) * 100
        latency_change = (int8["latency_mean_ms"] / fp32["latency_mean_ms"] - 1) * 100
        direction = "faster" if latency_change < 0 else "slower"
        print(f"    {MODEL_DISPLAY_NAMES[key]:<11}"
              f"size -{size_reduction:5.1f}%   "
              f"latency {abs(latency_change):5.1f}% {direction}")

    wav_fp32 = df[(df.model_key == "wav2vec2") & (df.precision == "fp32")]
    if not wav_fp32.empty and not wav_fp32.iloc[0]["benchmarked"]:
        size_mb = wav_fp32.iloc[0]["model_size_mb"]
        print(f"\n  Note: Wav2Vec2 FP32 ({size_mb:.0f} MB on disk) could not be benchmarked "
              f"on the RPi5 — the file is too large to load within the board's available RAM. "
              f"Only Wav2Vec2 INT8 ({df[(df.model_key=='wav2vec2') & (df.precision=='int8')].iloc[0]['model_size_mb']:.0f} MB) was run.")
    print("=" * 100)


def print_realtime_summary(df):
    """Fixed input window (same on PC and RPi5, it's a model property) next
    to the measured RPi5 latency and Real-Time Factor for that window."""
    bench = sort_df(df[df["benchmarked"]].copy())

    print("\n" + "=" * 100)
    print("  FIXED INPUT WINDOW vs RASPBERRY PI 5 INFERENCE TIME")
    print("=" * 100)
    header = (f"{'Model':<11}{'Prec':<6}{'Window (samples)':>18}{'Duration (s)':>14}"
              f"{'RPi5 latency (s)':>18}{'RTF':>8}{'Speed vs real-time':>22}")
    print(header)
    print("-" * len(header))
    for _, r in bench.iterrows():
        speed_str = f"{r['realtime_multiplier']:.2f}x real-time"
        print(f"{r['model']:<11}{r['precision'].upper():<6}{r['fixed_window_samples']:>18,}"
              f"{r['audio_duration_s']:>14.4f}{r['latency_mean_ms'] / 1000:>18.3f}"
              f"{r['rtf']:>8.3f}{speed_str:>22}")

    missing = df[~df["benchmarked"]]
    for _, r in missing.iterrows():
        print(f"{r['model']:<11}{r['precision'].upper():<6}{r['fixed_window_samples']:>18,}"
              f"{r['audio_duration_s']:>14.4f}{'N/A (not run)':>18}{'':>8}{'':>22}")
    print("=" * 100)


def main():
    ensure_dirs()
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("Loading vlab on-device benchmark results ...")
    df = load_vlab_results()
    df = add_missing_wav2vec2_fp32(df)
    df = sort_df(df)
    df = add_realtime_columns(df)

    df.to_csv(CSV_PATH, index=False)
    print(f"  Saved: {CSV_PATH}")

    print("\nGenerating figures ...")
    fig_latency(df)
    fig_model_size(df)
    fig_ram_cpu(df)
    fig_real_time_factor(df)

    print_summary(df)
    print_realtime_summary(df)


if __name__ == "__main__":
    main()
