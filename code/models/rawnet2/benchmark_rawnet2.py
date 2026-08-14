"""
Benchmark the (locally-trained) RawNet2 PyTorch model on ASVspoof2019 LA
evaluation set. Mirrors code/models/rawgat/benchmark_rawgat.py.

No pretrained RawNet2 weights were available anywhere (official eurecom-asp
repo ships no checkpoint); this model was trained from scratch for 100
epochs on ASVspoof2019 LA train, on an RTX 4090. Epoch 99 had the best dev
accuracy (99.76%) and is used here.

Usage:
  python3 code/models/rawnet2/benchmark_rawnet2.py [--max-per-class N]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
DATASET_DIR = WORKSPACE / "dataset"

RAWNET2_DIR = WORKSPACE / "code" / "rawnet2-antispoofing"
sys.path.insert(0, str(RAWNET2_DIR))
from model import RawNet  # noqa: E402

sys.path.insert(0, str(WORKSPACE / "code" / "aasist"))
from evaluation import compute_eer  # noqa: E402

CONFIG_PATH = RAWNET2_DIR / "model_config_RawNet2.yaml"
WEIGHTS_PATH = (RAWNET2_DIR / "models" /
                "model_logical_weighted_CCE_100_32_0.0001_full_run" / "epoch_99.pth")

DS2019_FLAC = DATASET_DIR / "2019" / "LA" / "ASVspoof2019_LA_eval" / "flac"
DS2019_PROTO = (DATASET_DIR / "2019" / "LA" /
                "ASVspoof2019_LA_cm_protocols" / "ASVspoof2019.LA.cm.eval.trl.txt")

CUT = 64000  # RawNet2's nb_samp (note: 64000, not 64600 like AASIST/RawGAT-ST)


def pad(x, max_len=CUT):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    return np.tile(x, (num_repeats))[:max_len]


class EvalDataset(Dataset):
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


def load_model(device):
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    model = RawNet(cfg["model"], device)
    state = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def run_inference(model, items, batch_size, num_workers, device):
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
            batch_x = batch_x.to(device)
            out = model(batch_x)
            s = out[:, 1].cpu().numpy().ravel()
            idx = idx.numpy()
            scores[idx] = s
            labels[idx] = batch_lab.numpy()
            done += len(idx)
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            eta = (n - done) / rate if rate > 0 else 0
            print(f"\r  {done}/{n}  ({rate:6.1f} utt/s, ETA {eta/60:5.1f} min)",
                  end="", flush=True)
    print()
    return scores, labels


def evaluate(name, scores, labels):
    bona = scores[labels == 1]
    spoof = scores[labels == 0]
    eer, thr = compute_eer(bona, spoof)

    pred = (scores >= thr).astype(np.int64)
    tp = int(np.sum((pred == 1) & (labels == 1)))
    tn = int(np.sum((pred == 0) & (labels == 0)))
    fp = int(np.sum((pred == 1) & (labels == 0)))
    fn = int(np.sum((pred == 0) & (labels == 1)))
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
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=str(HERE / "benchmark_results"))
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading RawNet2 (epoch 99, best dev acc 99.76%) from {WEIGHTS_PATH}")
    model = load_model(args.device)
    nb = sum(p.view(-1).size()[0] for p in model.parameters())
    print(f"Model params: {nb}  device: {args.device}")

    print("\nBuilding ASVspoof2019 LA eval list ...")
    items = build_items_2019(args.max_per_class)
    print(f"  {len(items)} utterances")
    scores, labels = run_inference(model, items, args.batch_size, args.num_workers, args.device)
    result = evaluate("ASVspoof2019 LA eval (in-domain)", scores, labels)

    out = Path(args.out_dir) / "scores_2019.txt"
    with open(out, "w") as fh:
        for sc, lb in zip(result["scores"], result["labels"]):
            fh.write(f"{'bonafide' if lb==1 else 'spoof'} {sc}\n")
    print(f"Saved scores -> {out}")


if __name__ == "__main__":
    main()
