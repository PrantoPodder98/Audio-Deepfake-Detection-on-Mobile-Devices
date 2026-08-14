"""
make_figures.py
Builds every results figure used in the dissertation, straight from the
result files so that a figure can never drift from the data behind it.

Sources:
    tflite_study/results/vlab_rpi5_benchmark.csv   Raspberry Pi 5, Cortex-A76
    tflite_study/results/a53_kria_benchmark.csv    Xilinx Kria, Cortex-A53
    tflite_study/results/results_accuracy_table.md accuracy (values mirrored below)

Output:
    Report/latex/figures/*.png   at 200 dpi

No figure carries a title or subtitle inside the image. The LaTeX caption
below each one does that job, so the two can never disagree.

Run from the project root:
    python tflite_study/make_figures.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tflite_study" / "results"
OUT = ROOT / "Report" / "latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# --- palette (validated categorical slots 1 and 2, light surface) -------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8880"
FAINT = "#c9c7bf"
GRID = "#e6e5e1"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
RED = "#d03b3b"
GOOD = "#0ca30c"

MODELS = ["AASIST-L", "AASIST", "RawGAT-ST", "RawNet2", "Wav2Vec2"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
})


def load_csv(name):
    return [r for r in csv.DictReader(
        l for l in open(RESULTS / name) if not l.startswith("#"))]


RPI = {(r["model"], r["precision"]): r for r in load_csv("vlab_rpi5_benchmark.csv")}
A53 = {(r["model"], r["precision"], r["threads"]): r
       for r in load_csv("a53_kria_benchmark.csv")}

# Accuracy, mirrored from results_accuracy_table.md (Tables 1 and 2).
EER = {                       # PyTorch, TFLite FP32, TFLite INT8
    "AASIST-L":  [2.0, 2.0, 14.0],
    "AASIST":    [1.6, 1.6, 3.2],
    "RawGAT-ST": [0.8, 2.8, 4.4],
    "RawNet2":   [6.0, 6.0, 5.6],
    "Wav2Vec2":  [0.8, 0.8, 2.8],
}
CONF_INT8 = {"AASIST-L": (36, 32), "AASIST": (9, 8), "RawGAT-ST": (11, 9),
             "RawNet2": (17, 14), "Wav2Vec2": (7, 2)}
CONF_TORCH = {"AASIST-L": (6, 5), "AASIST": (4, 3), "RawGAT-ST": (2, 1),
              "RawNet2": (15, 14), "Wav2Vec2": (3, 2)}


def num(row, key):
    v = row[key]
    return float(v) if v not in ("", None) else None


# --- shared chrome ------------------------------------------------------
def frame(ax, xlabel=None, ylabel=None, vertical_grid=True):
    ax.set_axisbelow(True)
    if vertical_grid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.9)
        ax.yaxis.grid(False)
    else:
        ax.yaxis.grid(True, color=GRID, linewidth=0.9)
        ax.xaxis.grid(False)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=10.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10.5, color=INK2, labelpad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10.5, color=INK2, labelpad=10)


def keyline(ax, entries, loc="lower right", ncol=1):
    lg = ax.legend(handles=[a for _, a in entries],
                   labels=[l for l, _ in entries],
                   loc=loc, frameon=False, ncol=ncol, fontsize=10.5,
                   handletextpad=0.7, columnspacing=1.8, borderpad=0.3)
    for t in lg.get_texts():
        t.set_color(INK2)


def dot(color, size=10):
    return plt.Line2D([0], [0], marker="o", linestyle="none", markersize=size,
                      markerfacecolor=color, markeredgecolor=color)


def place_labels(ax, items, x, ha, min_gap):
    """items: (value, text, colour, weight). Nudges labels apart vertically."""
    items = sorted(items, key=lambda t: t[0])
    y, last = [], -1e9
    for v, *_ in items:
        pos = max(v, last + min_gap)
        y.append(pos)
        last = pos
    for (v, text, colour, weight), pos in zip(items, y):
        ax.text(x, pos, text, ha=ha, va="center", fontsize=10.5,
                color=colour, fontweight=weight)


def save(fig, name, transparent=False):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.22,
                transparent=transparent)
    plt.close(fig)
    print("wrote", name)


# =======================================================================
# 1. Accuracy through the three formats  -- multi-series line chart
# =======================================================================
def fig_accuracy():
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    stages = [0, 1, 2]

    # blue / orange / aqua are the validated trio; the last two are
    # lightness-separated rather than new hues, and every series also
    # carries its own marker so identity never rests on colour alone.
    series = [
        ("AASIST-L",  "#eb6834", "o", "-"),
        ("AASIST",    "#2a78d6", "s", "-"),
        ("RawGAT-ST", "#1baf7a", "^", "--"),
        ("RawNet2",   "#104281", "D", "-."),
        ("Wav2Vec2",  "#52514e", "v", ":"),
    ]

    # performance bands
    ax.axhspan(0, 1, color="#0ca30c", alpha=0.10, zorder=0)
    ax.axhspan(1, 3, color="#eda100", alpha=0.12, zorder=0)
    ax.axhspan(3, 15.8, color="#d03b3b", alpha=0.07, zorder=0)
    for y, txt, col in ((0.5, "Excellent", "#0a7a0a"),
                        (2.0, "Good", "#a06b00"),
                        (9.4, "Fair", "#a82f2f")):
        ax.text(-0.70, y, txt, ha="left", va="center", fontsize=10,
                color=col, fontweight="bold", zorder=2)

    right = []
    for name, col, mk, ls in series:
        vals = EER[name]
        ax.plot(stages, vals, color=col, lw=2.2, linestyle=ls, marker=mk,
                markersize=8, markerfacecolor=col, markeredgecolor=SURFACE,
                markeredgewidth=1.3, zorder=4, label=name)
        right.append((vals[2], f"{vals[2]:.1f}", col, "bold"))
    place_labels(ax, right, 2.09, "left", 0.68)

    ax.set_xticks(stages)
    ax.set_xticklabels(["Original\nPyTorch", "Converted\nTFLite FP32",
                        "Compressed\nTFLite INT8"], fontsize=11)
    ax.set_xlim(-0.78, 2.42)
    ax.set_ylim(0, 15.8)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14])
    frame(ax, ylabel="Equal Error Rate (%), lower is better",
          vertical_grid=False)

    lg = ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=3,
                   frameon=True, fontsize=10.5, handlelength=2.6,
                   columnspacing=1.6, borderpad=0.7, labelspacing=0.55)
    lg.get_frame().set_edgecolor(GRID)
    lg.get_frame().set_facecolor(SURFACE)
    lg.get_frame().set_linewidth(1.2)
    for t in lg.get_texts():
        t.set_color(INK2)
    save(fig, "fig01_accuracy_formats.png")


# =======================================================================
# 2. Where the compressed models go wrong  -- diverging bars
# =======================================================================
def fig_errors():
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ys = list(range(len(MODELS)))[::-1]
    h = 0.52
    for y, m in zip(ys, MODELS):
        fa, mi = CONF_INT8[m]
        fa0, mi0 = CONF_TORCH[m]
        ax.barh(y, -fa, height=h, color=BLUE, zorder=3, linewidth=0)
        ax.barh(y, mi, height=h, color=ORANGE, zorder=3, linewidth=0)
        ax.plot([-fa0], [y], marker="|", markersize=17, color=INK2, mew=2.2,
                zorder=6)
        ax.plot([mi0], [y], marker="|", markersize=17, color=INK2, mew=2.2,
                zorder=6)
        ax.text(-fa - 1.4, y, f"{fa}", ha="right", va="center", fontsize=10.5,
                color=INK2)
        ax.text(mi + 1.4, y, f"{mi}", ha="left", va="center", fontsize=10.5,
                color=INK2)
    ax.axvline(0, color=MUTED, lw=1.2, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS, fontsize=11)
    ax.set_xlim(-48, 42)
    ax.set_ylim(-0.95, len(MODELS) - 0.05)
    ax.set_xticks([-40, -30, -20, -10, 0, 10, 20, 30, 40])
    ax.set_xticklabels(["40", "30", "20", "10", "0", "10", "20", "30", "40"])
    frame(ax, xlabel="Number of clips wrong, out of 250 real and 250 fake")
    ax.text(-24, len(MODELS) - 0.42, "REAL VOICE WRONGLY FLAGGED AS FAKE",
            ha="center", va="bottom", fontsize=10, color=BLUE,
            fontweight="bold")
    ax.text(21, len(MODELS) - 0.42, "FAKE VOICE MISSED", ha="center",
            va="bottom", fontsize=10, color=ORANGE, fontweight="bold")
    keyline(ax, [("mistakes made before compression",
                  plt.Line2D([0], [0], marker="|", linestyle="none",
                             markersize=14, color=INK2, mew=2.2))],
            loc="lower right")
    save(fig, "fig02_error_types.png")


# =======================================================================
# 3. File size before and after  -- dumbbell, log scale
# =======================================================================
def fig_size():
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ys = list(range(len(MODELS)))[::-1]
    for y, m in zip(ys, MODELS):
        a = float(RPI[(m, "fp32")]["model_size_kb"]) / 1024
        b = float(RPI[(m, "int8")]["model_size_kb"]) / 1024
        ax.plot([b, a], [y, y], color=FAINT, lw=3.4, zorder=2,
                solid_capstyle="round")
        ax.plot([a], [y], "o", markersize=11, color=BLUE, zorder=4)
        ax.plot([b], [y], "o", markersize=11, color=ORANGE, zorder=4)

        def f(v):
            if v >= 10:
                return f"{v:,.0f} MB"
            return f"{v:.1f} MB" if v >= 1 else f"{v * 1024:.0f} KB"

        ax.text(a * 1.30, y, f(a), ha="left", va="center", fontsize=10,
                color=INK2)
        ax.text(b * 0.76, y, f(b), ha="right", va="center", fontsize=10,
                color=INK2)
        ax.text(4600, y, f"{100 * (a - b) / a:.0f}% smaller", ha="right",
                va="center", fontsize=10.5, color=GOOD, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.14, 8000)
    ax.set_xticks([0.5, 5, 50, 500])
    ax.set_xticklabels(["500 KB", "5 MB", "50 MB", "500 MB"])
    ax.minorticks_off()
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS, fontsize=11)
    ax.set_ylim(-0.85, len(MODELS) - 0.15)
    frame(ax, xlabel="File size (logarithmic scale)")
    keyline(ax, [("full size (FP32)", dot(BLUE)),
                 ("compressed (INT8)", dot(ORANGE))],
            loc="lower left", ncol=2)
    save(fig, "fig03_model_size.png")


# =======================================================================
# 4. Raspberry Pi 5 latency  -- horizontal bars
# =======================================================================
def fig_rpi_latency():
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ys = list(range(len(MODELS)))[::-1]
    h = 0.34
    for y, m in zip(ys, MODELS):
        a = num(RPI[(m, "fp32")], "latency_mean_ms")
        b = num(RPI[(m, "int8")], "latency_mean_ms")
        ya, yb = y + h / 2 + 0.02, y - h / 2 - 0.02
        if a is not None:
            ax.barh(ya, a, height=h, color=BLUE, zorder=3, linewidth=0)
            ax.text(a + 60, ya, f"{a:,.0f}", ha="left", va="center",
                    fontsize=10, color=INK2)
        else:
            ax.text(60, ya, "no FP32 file, too large to load", ha="left",
                    va="center", fontsize=9.5, color=MUTED, style="italic")
        ax.barh(yb, b, height=h, color=ORANGE, zorder=3, linewidth=0)
        ax.text(b + 60, yb, f"{b:,.0f}", ha="left", va="center", fontsize=10,
                color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS, fontsize=11)
    ax.set_ylim(-0.95, len(MODELS) - 0.15)
    ax.set_xlim(0, 4050)
    frame(ax, xlabel="Time to check one clip (milliseconds)")
    keyline(ax, [("full size (FP32)", plt.Rectangle((0, 0), 1, 1, color=BLUE)),
                 ("compressed (INT8)",
                  plt.Rectangle((0, 0), 1, 1, color=ORANGE))],
            loc="lower right", ncol=2)
    save(fig, "fig04_rpi5_latency.png")


# =======================================================================
# 5 & 6. Real-Time Factor  -- lollipop with the real-time limit
# =======================================================================
def rtf_lollipop(ax, get, xmax, xticks):
    ys = list(range(len(MODELS)))[::-1]
    off = 0.19
    for y, m in zip(ys, MODELS):
        a, b = get(m)
        if a is not None:
            ax.plot([0, a], [y + off, y + off], color=FAINT, lw=2.4, zorder=2)
            ax.plot([a], [y + off], "o", markersize=11, color=BLUE, zorder=4)
            ax.text(a + xmax * 0.018, y + off, f"{a:.2f}", ha="left",
                    va="center", fontsize=10, color=INK2)
        else:
            ax.text(xmax * 0.014, y + off, "no FP32 file, too large to load",
                    ha="left", va="center", fontsize=9.5, color=MUTED,
                    style="italic")
        ax.plot([0, b], [y - off, y - off], color=FAINT, lw=2.4, zorder=2)
        ax.plot([b], [y - off], "o", markersize=11, color=ORANGE, zorder=4)
        ax.text(b + xmax * 0.018, y - off, f"{b:.2f}", ha="left", va="center",
                fontsize=10, color=INK2)
    ax.axvspan(1.0, xmax, color=RED, alpha=0.055, zorder=0)
    ax.axvline(1.0, color=RED, lw=1.8, linestyle=(0, (5, 3)), zorder=5)
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS, fontsize=11)
    ax.set_ylim(-0.95, len(MODELS) - 0.15)
    ax.set_xlim(0, xmax)
    ax.set_xticks(xticks)
    frame(ax, xlabel="Real-Time Factor (1.0 means the check takes exactly as "
                     "long as the clip)")
    keyline(ax, [("full size (FP32)", dot(BLUE)),
                 ("compressed (INT8)", dot(ORANGE))],
            loc="lower right", ncol=2)


def fig_rpi_rtf():
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    rtf_lollipop(ax, lambda m: (num(RPI[(m, "fp32")], "rtf"),
                                num(RPI[(m, "int8")], "rtf")),
                 1.32, [0, 0.25, 0.5, 0.75, 1.0, 1.25])
    ax.text(1.02, len(MODELS) - 0.35, "too slow\nfor a live call", ha="left",
            va="top", fontsize=10, color=RED, fontweight="bold")
    save(fig, "fig05_rpi5_realtime.png")


def fig_a53_rtf():
    fig, ax = plt.subplots(figsize=(8.6, 4.6))

    def get(m):
        k = (m, "fp32", "4")
        return (num(A53[k], "rtf") if k in A53 else None,
                num(A53[(m, "int8", "4")], "rtf"))

    rtf_lollipop(ax, get, 6.4, [0, 1, 2, 3, 4, 5, 6])
    ax.text(1.14, len(MODELS) - 0.3, "too slow for a live call", ha="left",
            va="top", fontsize=11, color=RED, fontweight="bold")
    ax.annotate("RawNet2 is the only model\nthat stays under the limit",
                xy=(0.88, 1.0), xytext=(2.55, 1.30), fontsize=10.5,
                color=GOOD, ha="left", va="center", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=1.6,
                                shrinkA=6, shrinkB=8))
    save(fig, "fig06_a53_realtime.png")


# =======================================================================
# 7. One core against four  -- grouped horizontal bars
# =======================================================================
def fig_a53_threads():
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ys = list(range(len(MODELS)))[::-1]
    h = 0.34
    for y, m in zip(ys, MODELS):
        one = num(A53[(m, "int8", "1")], "latency_mean_ms") / 1000
        four = num(A53[(m, "int8", "4")], "latency_mean_ms") / 1000
        ax.barh(y + h / 2 + 0.02, one, height=h, color=ORANGE, zorder=3,
                linewidth=0)
        ax.barh(y - h / 2 - 0.02, four, height=h, color=BLUE, zorder=3,
                linewidth=0)
        ax.text(one + 0.5, y + h / 2 + 0.02, f"{one:.1f} s", ha="left",
                va="center", fontsize=10, color=INK2)
        ax.text(four + 0.5, y - h / 2 - 0.02, f"{four:.1f} s", ha="left",
                va="center", fontsize=10, color=INK2)
    ax.axvspan(0, 4.0, color=GOOD, alpha=0.06, zorder=0)
    ax.axvline(4.0, color=RED, lw=1.8, linestyle=(0, (5, 3)), zorder=5)
    ax.text(19.5, len(MODELS) - 0.30,
            "a clip lasts 4 seconds, so anything to\nthe right of the red line is too slow",
            ha="left", va="center", fontsize=10, color=RED, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS, fontsize=11)
    ax.set_ylim(-0.95, len(MODELS) - 0.15)
    ax.set_xlim(0, 42)
    frame(ax, xlabel="Time to check one clip (seconds)")
    keyline(ax, [("one core", plt.Rectangle((0, 0), 1, 1, color=ORANGE)),
                 ("all four cores", plt.Rectangle((0, 0), 1, 1, color=BLUE))],
            loc="lower right", ncol=2)
    save(fig, "fig07_a53_threads.png")


# =======================================================================
# 8. Energy per check  -- grouped bars
# =======================================================================
def fig_a53_energy():
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    w, gap = 0.34, 0.02
    for x, m in enumerate(MODELS):
        k = (m, "fp32", "4")
        a = num(A53[k], "net_energy_mj") if k in A53 else None
        b = num(A53[(m, "int8", "4")], "net_energy_mj")
        if a is not None:
            ax.bar(x - w / 2 - gap, a, width=w, color=BLUE, zorder=3,
                   linewidth=0)
            ax.text(x - w / 2 - gap, a + 200, f"{a:,.0f}", ha="center",
                    va="bottom", fontsize=10, color=INK2)
            ax.text(x, max(a, b) + 1350, f"{100 * (a - b) / a:.0f}% less",
                    ha="center", va="bottom", fontsize=10.5, color=GOOD,
                    fontweight="bold")
        else:
            ax.text(x - w / 2 - gap, 200, "no FP32\nfile", ha="center",
                    va="bottom", fontsize=9, color=MUTED, style="italic")
        ax.bar(x + w / 2 + gap, b, width=w, color=ORANGE, zorder=3,
               linewidth=0)
        ax.text(x + w / 2 + gap, b + 200, f"{b:,.0f}", ha="center",
                va="bottom", fontsize=10, color=INK2)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS, fontsize=11)
    ax.set_xlim(-0.65, len(MODELS) - 0.35)
    ax.set_ylim(0, 13800)
    frame(ax, ylabel="Battery used to check one clip (millijoules)",
          vertical_grid=False)
    keyline(ax, [("full size (FP32)", plt.Rectangle((0, 0), 1, 1, color=BLUE)),
                 ("compressed (INT8)",
                  plt.Rectangle((0, 0), 1, 1, color=ORANGE))],
            loc="upper left", ncol=2)
    save(fig, "fig08_a53_energy.png")


# =======================================================================
# 9. How much slower the cheap processor is  -- grouped horizontal bars
# =======================================================================
def fig_platforms():
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ys = list(range(len(MODELS)))[::-1]
    h = 0.34
    ratios = []
    for y, m in zip(ys, MODELS):
        for prec, col, dy in (("fp32", BLUE, h / 2 + 0.02),
                              ("int8", ORANGE, -h / 2 - 0.02)):
            k = (m, prec, "4")
            a = num(RPI[(m, prec)], "latency_mean_ms")
            b = num(A53[k], "latency_mean_ms") if k in A53 else None
            if a is None or b is None:
                ax.text(0.12, y + dy, "no FP32 file, too large to load",
                        ha="left", va="center", fontsize=9.5, color=MUTED,
                        style="italic")
                continue
            r = b / a
            ratios.append(r)
            bar_col = RED if r > 5 else col
            ax.barh(y + dy, r, height=h, color=bar_col, zorder=3, linewidth=0)
            ax.text(r + 0.09, y + dy, f"{r:.1f} times", ha="left",
                    va="center", fontsize=10, color=INK2,
                    fontweight="bold" if r > 5 else "normal")
    avg = sum(x for x in ratios if x < 5) / len([x for x in ratios if x < 5])
    ax.axvline(avg, color=INK2, lw=1.6, linestyle=(0, (5, 3)), zorder=5)
    ax.text(avg + 0.14, len(MODELS) - 0.42,
            f"average for the four\nsmaller models, {avg:.1f} times",
            ha="left", va="center", fontsize=10, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(MODELS, fontsize=11)
    ax.set_ylim(-1.15, len(MODELS) - 0.15)
    ax.set_xlim(0, 7.6)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    frame(ax, xlabel="How many times slower the same file runs on the "
                     "Cortex-A53 than on the Cortex-A76")
    keyline(ax, [("full size (FP32)", plt.Rectangle((0, 0), 1, 1, color=BLUE)),
                 ("compressed (INT8)",
                  plt.Rectangle((0, 0), 1, 1, color=ORANGE))],
            loc="lower right", ncol=2)
    save(fig, "fig09_platform_comparison.png")




# =======================================================================
# 0b. Deepfake taxonomy  (Chapter 2)
# =======================================================================
def fig_taxonomy():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.8, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    groups = [
        ("Visual", BLUE, "#e8f1fc", "#f4f8fd",
         ["Face swapping", "Face generation", "Lip syncing",
          "Puppeteering", "Attribute editing"]),
        ("Audio", ORANGE, "#fdeee7", "#fdf5f1",
         ["Text to speech", "Voice conversion", "Emotion change",
          "Scene change", "Partial fake"]),
        ("Text", BLUE, "#e8f1fc", "#f4f8fd",
         ["Synthetic text", "Automated bots"]),
    ]

    lh, lgap, ggap = 5.2, 1.2, 4.0
    root_x, root_w = 1.0, 25.0
    cat_x, cat_w = 31.0, 18.0
    leaf_x, leaf_w = 54.5, 43.5
    root_spine, cat_spine = 28.5, 51.5

    # vertical positions, laid out downwards
    y = 93.0
    centres = []
    for gi, g in enumerate(groups):
        if gi:
            y -= ggap
        cs = []
        for _ in g[4]:
            cs.append(y - lh / 2)
            y -= lh + lgap
        y += lgap
        centres.append(cs)

    cat_centres = [(c[0] + c[-1]) / 2 for c in centres]
    root_centre = (cat_centres[0] + cat_centres[-1]) / 2

    # root
    ax.add_patch(FancyBboxPatch((root_x, root_centre - 8.0), root_w, 16,
                                boxstyle="round,pad=0,rounding_size=2.2",
                                facecolor="#e4f6ef", edgecolor=AQUA,
                                linewidth=2.4, zorder=3))
    ax.text(root_x + root_w / 2, root_centre, "Deepfake\ntypes",
            ha="center", va="center", fontsize=15, color=INK,
            fontweight="bold", zorder=4, linespacing=1.4)
    ax.plot([root_x + root_w, root_spine], [root_centre, root_centre],
            color=MUTED, lw=1.6, zorder=1)
    ax.plot([root_spine, root_spine], [cat_centres[0], cat_centres[-1]],
            color=MUTED, lw=1.6, zorder=1)

    for (name, edge, cat_fill, leaf_fill, leaves), cy, cs in zip(
            groups, cat_centres, centres):
        ax.plot([root_spine, cat_x], [cy, cy], color=MUTED, lw=1.6, zorder=1)
        ax.add_patch(FancyBboxPatch((cat_x, cy - 5.5), cat_w, 11.0,
                                    boxstyle="round,pad=0,rounding_size=1.8",
                                    facecolor=cat_fill, edgecolor=edge,
                                    linewidth=2.0, zorder=3))
        ax.text(cat_x + cat_w / 2, cy, name, ha="center", va="center",
                fontsize=12.5, color=INK, fontweight="bold", zorder=4)
        ax.plot([cat_x + cat_w, cat_spine], [cy, cy], color=MUTED, lw=1.5,
                zorder=1)
        ax.plot([cat_spine, cat_spine], [cs[0], cs[-1]], color=MUTED,
                lw=1.5, zorder=1)
        for ly, text in zip(cs, leaves):
            ax.plot([cat_spine, leaf_x], [ly, ly], color=MUTED, lw=1.5,
                    zorder=1)
            ax.add_patch(FancyBboxPatch((leaf_x, ly - lh / 2), leaf_w, lh,
                                        boxstyle="round,pad=0,rounding_size=1.5",
                                        facecolor=leaf_fill, edgecolor=edge,
                                        linewidth=1.3, zorder=3))
            ax.text(leaf_x + leaf_w / 2, ly, text, ha="center", va="center",
                    fontsize=11, color=INK2, zorder=4)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    save(fig, "fig00b_deepfake_types.png", transparent=True)


# =======================================================================
# 0. The experimental pipeline  (Chapter 3)
# =======================================================================
def fig_pipeline():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(9.0, 2.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 24)
    ax.axis("off")

    TINT = "#e8f1fc"
    steps = [("Dataset", "ASVspoof 2019\nLogical Access"),
             ("Models", "five published\nPyTorch models"),
             ("Conversion", "TFLite in\nFP32 and INT8"),
             ("Measurement", "accuracy, speed\nand energy"),
             ("Selection", "best model for\neach processor")]
    w, h, gap = 17.5, 15.0, 3.0
    x0 = (100 - (len(steps) * w + (len(steps) - 1) * gap)) / 2
    for i, (title, sub) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 4.5), w, h,
                                    boxstyle="round,pad=0,rounding_size=1.8",
                                    facecolor=TINT, edgecolor=BLUE,
                                    linewidth=1.8, zorder=3))
        ax.text(x + w / 2, 4.5 + h * 0.72, title, ha="center", va="center",
                fontsize=10.5, color=INK, fontweight="bold", zorder=4)
        ax.text(x + w / 2, 4.5 + h * 0.33, sub, ha="center", va="center",
                fontsize=9.0, color=INK2, zorder=4, linespacing=1.5)
        if i:
            ax.add_patch(FancyArrowPatch((x - gap + 0.4, 4.5 + h / 2),
                                         (x - 0.4, 4.5 + h / 2),
                                         arrowstyle="-|>", mutation_scale=16,
                                         color=MUTED, linewidth=1.8, zorder=2))
    save(fig, "fig00_pipeline.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_taxonomy()
    fig_accuracy()
    fig_errors()
    fig_size()
    fig_rpi_latency()
    fig_rpi_rtf()
    fig_a53_rtf()
    fig_a53_threads()
    fig_a53_energy()
    fig_platforms()
    print("\nAll figures written to", OUT)
