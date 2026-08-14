"""Collect metrics for AASIST-L and AASIST and produce a comparison chart.

Reads:
- code/models/assist-l/benchmark_results/benchmark_report.txt
- code/models/assist/benchmark_results/benchmark_report.txt
- code/models/assist/results/validation_2019_la.csv (PyTorch vs TFLite FP32/INT8
  accuracy + latency on a matched subset, from validate_2019_tflite.py)
- code/aasist/models/weights/{AASIST.pth, AASIST-L.pth}
- tflite_study/models/{aasist_l,assist}_{fp32,int8}.tflite

Writes:
- code/models/assist/results/summary_metrics.csv
- code/models/assist/results/comparison.png

Run:
    PYTHONPATH=code/aasist ./venv/bin/python code/models/assist/collect_metrics.py
"""
import csv
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

ASSISTL_REPORT = ROOT / "code" / "models" / "assist-l" / "benchmark_results" / "benchmark_report.txt"
ASSIST_REPORT = ROOT / "code" / "models" / "assist" / "benchmark_results" / "benchmark_report.txt"
VALIDATION_CSV = HERE / "results" / "validation_2019_la.csv"

WEIGHTS_DIR = ROOT / "code" / "aasist" / "models" / "weights"
TF_DIR = ROOT / "tflite_study" / "models"

OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Known from benchmark_assist.py / benchmark_aasist_l.py "Model params:" printouts.
PARAMS = {"AASIST-L": 85_306, "AASIST": 297_866}


def parse_report(path):
    """Full-set (or largest available) EER/accuracy from a benchmark_report.txt."""
    if not path.exists():
        return None
    text = path.read_text()
    m_table = re.search(r"\|\s*ASVspoof2019 LA eval.*?\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*%", text)
    if m_table:
        return {"eer": float(m_table.group(1)), "accuracy": float(m_table.group(2))}
    return None


def parse_validation_csv():
    """model -> {eer, accuracy, mean_ms} from the matched PyTorch/FP32/INT8 subset run."""
    if not VALIDATION_CSV.exists():
        return {}
    out = {}
    with open(VALIDATION_CSV) as fh:
        for row in csv.DictReader(fh):
            out[row["model"]] = {
                "eer": float(row["eer"]) * 100,
                "accuracy": float(row["accuracy"]) * 100,
                "mean_ms": float(row["mean_ms"]) if row.get("mean_ms") else None,
            }
    return out


def file_size_kb(path):
    return path.stat().st_size / 1024 if path.exists() else 0.0


def main():
    full_reports = {
        "AASIST-L": parse_report(ASSISTL_REPORT),
        "AASIST": parse_report(ASSIST_REPORT),
    }
    val = parse_validation_csv()

    sizes = {
        "AASIST-L": {
            "pth_kb": file_size_kb(WEIGHTS_DIR / "AASIST-L.pth"),
            "fp32_kb": file_size_kb(TF_DIR / "aasist_l_fp32.tflite"),
            "int8_kb": file_size_kb(TF_DIR / "aasist_l_int8.tflite"),
        },
        "AASIST": {
            "pth_kb": file_size_kb(WEIGHTS_DIR / "AASIST.pth"),
            "fp32_kb": file_size_kb(TF_DIR / "assist_fp32.tflite"),
            "int8_kb": file_size_kb(TF_DIR / "assist_int8.tflite"),
        },
    }

    rows = []
    for name in ("AASIST-L", "AASIST"):
        full = full_reports[name]
        pt_val = val.get(f"{name} PyTorch", {})
        fp32_val = val.get(f"{name} TFLite FP32", {})
        int8_val = val.get(f"{name} TFLite INT8", {})
        rows.append({
            "model": name,
            "params": PARAMS[name],
            "pth_kb": round(sizes[name]["pth_kb"], 1),
            "fp32_kb": round(sizes[name]["fp32_kb"], 1),
            "int8_kb": round(sizes[name]["int8_kb"], 1),
            "int8_reduction_x": round(sizes[name]["fp32_kb"] / sizes[name]["int8_kb"], 2)
                if sizes[name]["int8_kb"] else None,
            "full_set_eer_pct": full["eer"] if full else None,
            "full_set_accuracy_pct": full["accuracy"] if full else None,
            "subset_pytorch_eer_pct": pt_val.get("eer"),
            "subset_fp32_eer_pct": fp32_val.get("eer"),
            "subset_int8_eer_pct": int8_val.get("eer"),
            "subset_fp32_mean_ms": fp32_val.get("mean_ms"),
            "subset_int8_mean_ms": int8_val.get("mean_ms"),
        })

    csv_out = OUT_DIR / "summary_metrics.csv"
    with open(csv_out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary -> {csv_out}")
    for r in rows:
        print(r)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        models = [r["model"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

        # Panel 1: parameter count
        axes[0].bar(models, [r["params"] for r in rows], color=["#4c72b0", "#dd8452"])
        axes[0].set_title("Parameters")
        axes[0].set_ylabel("count")
        for i, r in enumerate(rows):
            axes[0].text(i, r["params"], f"{r['params']:,}", ha="center", va="bottom")

        # Panel 2: size across formats
        width = 0.25
        import numpy as np
        x = np.arange(len(models))
        axes[1].bar(x - width, [r["pth_kb"] for r in rows], width, label="PyTorch .pth")
        axes[1].bar(x, [r["fp32_kb"] for r in rows], width, label="TFLite FP32")
        axes[1].bar(x + width, [r["int8_kb"] for r in rows], width, label="TFLite INT8")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(models)
        axes[1].set_ylabel("KB")
        axes[1].set_title("Model size by format")
        axes[1].legend()

        # Panel 3: EER by format (subset-matched where available, else full-set PyTorch)
        eer_pt = [r["subset_pytorch_eer_pct"] if r["subset_pytorch_eer_pct"] is not None
                  else r["full_set_eer_pct"] for r in rows]
        eer_fp32 = [r["subset_fp32_eer_pct"] for r in rows]
        eer_int8 = [r["subset_int8_eer_pct"] for r in rows]
        axes[2].bar(x - width, eer_pt, width, label="PyTorch")
        axes[2].bar(x, eer_fp32, width, label="TFLite FP32")
        axes[2].bar(x + width, eer_int8, width, label="TFLite INT8")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(models)
        axes[2].set_ylabel("EER (%)")
        axes[2].set_title("EER by format\n(matched validation subset)")
        axes[2].legend()

        plt.tight_layout()
        out_png = OUT_DIR / "comparison.png"
        plt.savefig(out_png, dpi=150)
        print(f"Saved comparison chart -> {out_png}")
    except Exception as e:
        print("Could not generate chart:", e)


if __name__ == "__main__":
    main()
