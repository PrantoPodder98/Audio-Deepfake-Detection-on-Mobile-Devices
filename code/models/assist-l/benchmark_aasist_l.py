"""
Benchmark the pre-trained AASIST-L PyTorch model.

  * 2019  -> ASVspoof2019 LA evaluation set  (model was trained on this DB)
  * 2024  -> ASVspoof 5 development set       (cross-database generalisation)

Runs on CPU. Computes EER (equal error rate, the standard CM metric) plus
accuracy / confusion at the set's own EER threshold.

Usage examples
--------------
# quick balanced sanity check (1000 bonafide + 1000 spoof per set)
python benchmark_aasist_l.py --dataset both --max-per-class 1000

# full benchmark
python benchmark_aasist_l.py --dataset both
"""
import argparse
import glob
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

# ---- default locations -----------------------------------------------------
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]                      # .../Thesis
DATASET_DIR = WORKSPACE / "dataset"

CONFIG_PATH = WORKSPACE / "code" / "aasist" / "config" / "AASIST-L.conf"
WEIGHTS_PATH = WORKSPACE / "code" / "aasist" / "models" / "weights" / "AASIST-L.pth"

DS2019_FLAC = DATASET_DIR / "ASVspoof2019_LA" / "LA" / "ASVspoof2019_LA_eval" / "flac"
DS2019_PROTO = (DATASET_DIR / "ASVspoof2019_LA" / "LA" /
                "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt")

CUT = 64600  # ~4 s @ 16 kHz, the model's fixed input length


def pad(x, max_len=CUT):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return np.tile(x, (num_repeats))[:max_len]


class EvalDataset(Dataset):
    """items: list of (utt_id, flac_path, label_int) where label 1=bonafide."""

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        _, path, label = self.items[index]
        x, _ = sf.read(path)
        x = pad(x, CUT)
        return torch.FloatTensor(x), label, index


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


def load_model():
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    model_config = config["model_config"]
    module = import_module("models.{}".format(model_config["architecture"]))
    model = getattr(module, "Model")(model_config)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    return model


def run_inference(model, items, batch_size, num_workers):
    loader = DataLoader(EvalDataset(items), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers,
                        pin_memory=False)
    n = len(items)
    scores = np.zeros(n, dtype=np.float64)
    labels = np.zeros(n, dtype=np.int64)
    done = 0
    t0 = time.time()
    with torch.no_grad():
        for batch_x, batch_lab, idx in loader:
            _, out = model(batch_x)
            s = out[:, 1].cpu().numpy().ravel()  # bonafide score
            idx = idx.numpy()
            scores[idx] = s
            labels[idx] = batch_lab.numpy()
            done += len(idx)
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta = (n - done) / rate if rate > 0 else 0
            print(f"\r  {done}/{n}  ({rate:5.1f} utt/s, ETA {eta/60:5.1f} min)",
                  end="", flush=True)
    print()
    return scores, labels


def evaluate(name, scores, labels):
    bona = scores[labels == 1]
    spoof = scores[labels == 0]
    eer, thr = compute_eer(bona, spoof)

    # accuracy at the EER threshold (predict bonafide if score >= thr)
    pred = (scores >= thr).astype(np.int64)
    tp = int(np.sum((pred == 1) & (labels == 1)))   # bonafide correct
    tn = int(np.sum((pred == 0) & (labels == 0)))   # spoof correct
    fp = int(np.sum((pred == 1) & (labels == 0)))   # spoof -> bonafide
    fn = int(np.sum((pred == 0) & (labels == 1)))   # bonafide -> spoof
    acc = (tp + tn) / len(labels)

    print(f"\n===== {name} =====")
    print(f"  utterances        : {len(labels)}  "
          f"(bonafide {int((labels==1).sum())}, spoof {int((labels==0).sum())})")
    print(f"  EER               : {eer*100:.3f} %   (threshold {thr:.4f})")
    print(f"  accuracy @EER-thr : {acc*100:.3f} %")
    print(f"  confusion @EER-thr:")
    print(f"     bonafide correct (TP): {tp:6d}   bonafide->spoof (FN): {fn:6d}")
    print(f"     spoof    correct (TN): {tn:6d}   spoof->bonafide (FP): {fp:6d}")
    return {"name": name, "eer": eer, "threshold": thr, "accuracy": acc,
            "scores": scores, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="limit utterances per class for a quick benchmark")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-dir", default=str(HERE / "benchmark_results"))
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading AASIST-L from {WEIGHTS_PATH}")
    model = load_model()
    nb = sum(p.view(-1).size()[0] for p in model.parameters())
    print(f"Model params: {nb}")

    print("\nBuilding ASVspoof2019 LA eval list ...")
    items = build_items_2019(args.max_per_class)
    print(f"  {len(items)} utterances")
    scores, labels = run_inference(model, items, args.batch_size, args.num_workers)
    results = {"2019": evaluate("ASVspoof2019 LA eval (in-domain)", scores, labels)}

    # save score files
    for tag, r in results.items():
        out = Path(args.out_dir) / f"scores_{tag}.txt"
        with open(out, "w") as fh:
            for sc, lb in zip(r["scores"], r["labels"]):
                fh.write(f"{'bonafide' if lb==1 else 'spoof'} {sc}\n")
        print(f"Saved scores -> {out}")


if __name__ == "__main__":
    main()
