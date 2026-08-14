"""Validate AASIST and AASIST-L TFLite models on ASVspoof2019 LA eval.

This script computes EER and accuracy at the EER threshold for:
- AASIST PyTorch
- AASIST-L PyTorch
- AASIST TFLite FP32
- AASIST TFLite INT8
- AASIST-L TFLite FP32
- AASIST-L TFLite INT8

Usage:
  PYTHONPATH=code/aasist ./venv/bin/python code/assist/validate_2019_tflite.py
"""
import argparse
import json
import os
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

from evaluation import compute_eer

try:
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
except ImportError:
    Interpreter = None
    OpResolverType = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATASET_DIR = ROOT / "dataset"

AASIST_CONFIG = ROOT / "code" / "aasist" / "config" / "AASIST.conf"
AASIST_WEIGHTS = ROOT / "code" / "aasist" / "models" / "weights" / "AASIST.pth"
AASISTL_CONFIG = ROOT / "code" / "aasist" / "config" / "AASIST-L.conf"
AASISTL_WEIGHTS = ROOT / "code" / "aasist" / "models" / "weights" / "AASIST-L.pth"

TF_DIR = ROOT / "tflite_study" / "models"
AASIST_TFLITE_FP32 = TF_DIR / "assist_fp32.tflite"
AASIST_TFLITE_INT8 = TF_DIR / "assist_int8.tflite"
AASISTL_TFLITE_FP32 = TF_DIR / "aasist_l_fp32.tflite"
AASISTL_TFLITE_INT8 = TF_DIR / "aasist_l_int8.tflite"

DS2019_FLAC = DATASET_DIR / "2019" / "LA" / "ASVspoof2019_LA_eval" / "flac"
DS2019_PROTO = (DATASET_DIR / "2019" / "LA" /
                "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt")

CUT = 64600


def pad_audio(x, max_len=CUT):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return np.tile(x, num_repeats)[:max_len]


class EvalDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        utt_id, path, label = self.items[idx]
        x, _ = sf.read(path)
        x = pad_audio(x)
        return torch.FloatTensor(x), label, idx


def build_items_2019(max_per_class=None):
    items = []
    counts = {0: 0, 1: 0}
    with open(DS2019_PROTO) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            utt_id, label = parts[1], parts[4]
            lab = 1 if label == "bonafide" else 0
            if max_per_class is not None and counts[lab] >= max_per_class:
                continue
            path = DS2019_FLAC / f"{utt_id}.flac"
            if not path.exists():
                continue
            items.append((utt_id, str(path), lab))
            counts[lab] += 1
    return items


def load_model(config_path, weights_path):
    with open(config_path, "r") as f:
        config = json.load(f)
    model_config = config["model_config"]
    module = import_module("models.{}".format(model_config["architecture"]))
    model = getattr(module, "Model")(model_config)
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def run_pytorch(model, items, batch_size=16, num_workers=2):
    loader = DataLoader(EvalDataset(items), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers,
                        pin_memory=False)
    scores = np.zeros(len(items), dtype=np.float64)
    labels = np.zeros(len(items), dtype=np.int64)
    with torch.no_grad():
        for batch_x, batch_lab, idx in loader:
            _, out = model(batch_x)
            scores[idx.numpy()] = out[:, 1].cpu().numpy().ravel()
            labels[idx.numpy()] = batch_lab.numpy()
    return scores, labels


def make_interpreter(tflite_path):
    if Interpreter is None:
        raise RuntimeError("ai_edge_litert is required for TFLite inference")
    interpreter = Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    return interpreter


def quantize_input(x, detail):
    """Cast a float32 array to whatever dtype/scale the input tensor expects.
    Float-I/O models (e.g. aasist_l_int8.tflite) pass through unchanged;
    fully-quantized-I/O models (e.g. a static-PT2E int8 export) need the
    audio quantized with the tensor's own scale/zero_point first."""
    if detail["dtype"] == np.float32:
        return x.astype(np.float32)
    scale, zero_point = detail["quantization"]
    q = np.round(x / scale + zero_point)
    info = np.iinfo(detail["dtype"])
    q = np.clip(q, info.min, info.max)
    return q.astype(detail["dtype"])


def dequantize_output(out, detail):
    if detail["dtype"] == np.float32:
        return out
    scale, zero_point = detail["quantization"]
    return (out.astype(np.float32) - zero_point) * scale


def run_tflite(tflite_path, items):
    interp = make_interpreter(tflite_path)
    input_details = interp.get_input_details()
    output_details = interp.get_output_details()

    scores = np.zeros(len(items), dtype=np.float64)
    labels = np.zeros(len(items), dtype=np.int64)

    logits_idx = None
    for i, od in enumerate(output_details):
        if od["shape"].tolist() == [1, 2]:
            logits_idx = i
            break
    if logits_idx is None:
        logits_idx = len(output_details) - 1
    out_detail = output_details[logits_idx]

    # warm-up
    utt_id, path, label = items[0]
    x, _ = sf.read(path)
    x = pad_audio(x).astype(np.float32)
    inp = quantize_input(x.reshape(1, CUT), input_details[0])
    interp.set_tensor(input_details[0]["index"], inp)
    interp.invoke()

    t0 = time.perf_counter()
    for i, (_, path, label) in enumerate(items):
        x, _ = sf.read(path)
        x = pad_audio(x).astype(np.float32)
        inp = quantize_input(x.reshape(1, CUT), input_details[0])
        interp.set_tensor(input_details[0]["index"], inp)
        interp.invoke()
        out = interp.get_tensor(out_detail["index"])
        out = dequantize_output(out, out_detail)
        scores[i] = float(out[0, 1])
        labels[i] = label
    t_delta = time.perf_counter() - t0
    return scores, labels, (t_delta / len(items)) * 1000


def evaluate_scores(name, scores, labels):
    bona = scores[labels == 1]
    spoof = scores[labels == 0]
    eer, thr = compute_eer(bona, spoof)
    pred = (scores >= thr).astype(np.int64)
    acc = np.mean(pred == labels)
    tp = int(np.sum((pred == 1) & (labels == 1)))
    tn = int(np.sum((pred == 0) & (labels == 0)))
    fp = int(np.sum((pred == 1) & (labels == 0)))
    fn = int(np.sum((pred == 0) & (labels == 1)))
    print(f"\n{name}")
    print(f"  items: {len(labels)} (bonafide {int((labels==1).sum())}, spoof {int((labels==0).sum())})")
    print(f"  EER: {eer*100:.3f}%  thr: {thr:.4f}")
    print(f"  ACC@thr: {acc*100:.3f}%")
    print(f"  TP {tp}, TN {tn}, FP {fp}, FN {fn}")
    return {
        "model": name,
        "eer": eer,
        "accuracy": acc,
        "threshold": thr,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main():
    ap = argparse.ArgumentParser(description="Validate AASIST/AASIST-L TFLite models on 2019 LA")
    ap.add_argument("--max-per-class", type=int, default=250,
                    help="Limit utterances per class for speed (balanced subset)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    items = build_items_2019(args.max_per_class)
    print(f"Using {len(items)} total items ({args.max_per_class} per class)")

    summary = []

    # PyTorch AASIST
    model = load_model(AASIST_CONFIG, AASIST_WEIGHTS)
    scores, labels = run_pytorch(model, items, batch_size=args.batch_size, num_workers=args.num_workers)
    info = evaluate_scores("AASIST PyTorch", scores, labels)
    info["mean_ms"] = None
    summary.append(info)

    # PyTorch AASIST-L
    model = load_model(AASISTL_CONFIG, AASISTL_WEIGHTS)
    scores, labels = run_pytorch(model, items, batch_size=args.batch_size, num_workers=args.num_workers)
    info = evaluate_scores("AASIST-L PyTorch", scores, labels)
    info["mean_ms"] = None
    summary.append(info)

    # TFLite variants
    for path, name in [
        (AASIST_TFLITE_FP32, "AASIST TFLite FP32"),
        (AASIST_TFLITE_INT8, "AASIST TFLite INT8"),
        (AASISTL_TFLITE_FP32, "AASIST-L TFLite FP32"),
        (AASISTL_TFLITE_INT8, "AASIST-L TFLite INT8"),
    ]:
        if not path.exists():
            print(f"Skipping missing file: {path}")
            continue
        scores, labels, ms = run_tflite(path, items)
        info = evaluate_scores(name, scores, labels)
        info["mean_ms"] = ms
        summary.append(info)
        print(f"  Mean inference time per sample: {ms:.1f} ms")

    out_csv = HERE / "results" / "validation_2019_la.csv"
    os.makedirs(HERE / "results", exist_ok=True)
    import csv
    keys = ["model", "eer", "accuracy", "threshold", "tp", "tn", "fp", "fn", "mean_ms"]
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved summary to {out_csv}")


if __name__ == "__main__":
    main()
