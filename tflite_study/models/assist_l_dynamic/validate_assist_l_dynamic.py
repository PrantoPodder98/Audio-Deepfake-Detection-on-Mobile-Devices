"""Validate the assist_l_dynamic experiment (per-tensor static quant) against
PyTorch AASIST, on the same 500-item standardized subset used elsewhere in
this benchmark round.

Usage:
  PYTHONPATH=code/aasist ./venv/bin/python tflite_study/models/assist_dynamic/validate_assist_dynamic.py
"""
import json
import os
import sys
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

AASIST_CONFIG = ROOT / "code" / "aasist" / "config" / "AASIST-L.conf"
AASIST_WEIGHTS = ROOT / "code" / "aasist" / "models" / "weights" / "AASIST-L.pth"

FP32_PATH = HERE / "assist_l_dynamic_fp32.tflite"
INT8_PATH = HERE / "assist_l_dynamic_int8.tflite"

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


def load_pytorch_model():
    with open(AASIST_CONFIG, "r") as f:
        config = json.load(f)
    model_config = config["model_config"]
    module = import_module("models.{}".format(model_config["architecture"]))
    model = getattr(module, "Model")(model_config)
    state = torch.load(AASIST_WEIGHTS, map_location="cpu")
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
    interpreter = Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    return interpreter


def quantize_input(x, detail):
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
        if (i + 1) % 50 == 0:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed
            eta = (len(items) - i - 1) / rate
            print(f"\r  {i+1}/{len(items)}  ({rate:.2f} it/s, ETA {eta/60:.1f} min)",
                  end="", flush=True)
    print()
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
    return eer, acc


def main():
    torch.set_num_threads(os.cpu_count() or 4)
    items = build_items_2019(250)
    print(f"Using {len(items)} total items (250 per class)")

    model = load_pytorch_model()
    scores, labels = run_pytorch(model, items)
    evaluate_scores("AASIST-L PyTorch (reference)", scores, labels)

    for path, name in [(FP32_PATH, "assist_l_dynamic FP32 (per-tensor static)"),
                        (INT8_PATH, "assist_l_dynamic INT8 (per-tensor static)")]:
        scores, labels, ms = run_tflite(path, items)
        evaluate_scores(name, scores, labels)
        print(f"  Mean inference time per sample: {ms:.1f} ms")


if __name__ == "__main__":
    main()
