"""
Fine-tune Wav2Vec2/XLS-R + AASIST back-end on ASVspoof2019 LA.

Adapted from `code/wav2vec 2.0/main_SSL_LA.py` (TakHemlata/SSL_Anti-spoofing):
identical training loop, data pipeline (genSpoof_list, Dataset_ASVspoof2019_train,
RawBoost augmentation), and hyperparameters -- the only change is importing
`Model` from `model_hf.py` (HF transformers front-end) instead of the
fairseq-based `model.py`, since fairseq does not import on Python 3.12.

Usage (run from this directory):
  python3 train_ssl.py --database_path <repo>/dataset/2019/LA/ \
      --protocols_path "<repo>/code/wav2vec 2.0/database/" \
      --num_epochs 100 --batch_size 14
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
W2V_DIR = ROOT / "code" / "wav2vec 2.0"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(W2V_DIR))

from data_utils_SSL import genSpoof_list, Dataset_ASVspoof2019_train  # noqa: E402
from model_hf import Model  # noqa: E402
from core_scripts.startup_config import set_random_seed  # noqa: E402


def train_epoch(train_loader, model, optim, device):
    running_loss = 0
    num_total = 0.0
    model.train()
    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    for i, (batch_x, batch_y) in enumerate(train_loader):
        batch_size = batch_x.size(0)
        num_total += batch_size
        batch_x = batch_x.to(device)
        batch_y = batch_y.view(-1).type(torch.int64).to(device)
        batch_out = model(batch_x)
        batch_loss = criterion(batch_out, batch_y)
        running_loss += (batch_loss.item() * batch_size)
        optim.zero_grad()
        batch_loss.backward()
        optim.step()
        if i % 50 == 0:
            print(f"  step {i}/{len(train_loader)}  running_loss={running_loss/num_total:.4f}",
                  flush=True)

    running_loss /= num_total
    return running_loss


def evaluate_accuracy(dev_loader, model, device):
    val_loss = 0.0
    num_total = 0.0
    model.eval()
    weight = torch.FloatTensor([0.1, 0.9]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    with torch.no_grad():
        for batch_x, batch_y in dev_loader:
            batch_size = batch_x.size(0)
            num_total += batch_size
            batch_x = batch_x.to(device)
            batch_y = batch_y.view(-1).type(torch.int64).to(device)
            batch_out = model(batch_x)
            batch_loss = criterion(batch_out, batch_y)
            val_loss += (batch_loss.item() * batch_size)
    val_loss /= num_total
    return val_loss


def main():
    parser = argparse.ArgumentParser(description="Wav2Vec2/XLS-R fine-tuning (HF front-end)")
    parser.add_argument("--database_path", type=str, required=True)
    parser.add_argument("--protocols_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=14)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.000001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--comment", type=str, default=None)
    parser.add_argument("--track", type=str, default="LA")
    parser.add_argument("--cudnn-deterministic-toggle", action="store_false",
                        default=True, dest="cudnn_deterministic_toggle")
    parser.add_argument("--cudnn-benchmark-toggle", action="store_true",
                        default=False, dest="cudnn_benchmark_toggle")
    parser.add_argument("--algo", type=int, default=5)
    parser.add_argument("--nBands", type=int, default=5)
    parser.add_argument("--minF", type=int, default=20)
    parser.add_argument("--maxF", type=int, default=8000)
    parser.add_argument("--minBW", type=int, default=100)
    parser.add_argument("--maxBW", type=int, default=1000)
    parser.add_argument("--minCoeff", type=int, default=10)
    parser.add_argument("--maxCoeff", type=int, default=100)
    parser.add_argument("--minG", type=int, default=0)
    parser.add_argument("--maxG", type=int, default=0)
    parser.add_argument("--minBiasLinNonLin", type=int, default=5)
    parser.add_argument("--maxBiasLinNonLin", type=int, default=20)
    parser.add_argument("--N_f", type=int, default=5)
    parser.add_argument("--P", type=int, default=10)
    parser.add_argument("--g_sd", type=int, default=2)
    parser.add_argument("--SNRmin", type=int, default=10)
    parser.add_argument("--SNRmax", type=int, default=40)
    args = parser.parse_args()

    models_dir = HERE / "models"
    models_dir.mkdir(exist_ok=True)

    set_random_seed(args.seed, args)

    track = args.track
    prefix = "ASVspoof_{}".format(track)
    prefix_2019 = "ASVspoof2019.{}".format(track)

    model_tag = "model_{}_{}_{}_{}".format(track, args.num_epochs, args.batch_size, args.lr)
    if args.comment:
        model_tag += "_{}".format(args.comment)
    model_save_path = models_dir / model_tag
    model_save_path.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, flush=True)

    model = Model(args, device).to(device)
    nb_params = sum(p.view(-1).size()[0] for p in model.parameters())
    print("nb_params:", nb_params, flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    d_label_trn, file_train = genSpoof_list(
        dir_meta=args.protocols_path + "{}_cm_protocols/{}.cm.train.trn.txt".format(prefix, prefix_2019),
        is_train=True, is_eval=False)
    print("no. of training trials", len(file_train), flush=True)
    train_set = Dataset_ASVspoof2019_train(
        args, list_IDs=file_train, labels=d_label_trn,
        base_dir=args.database_path + "{}_{}_train/".format(prefix_2019.split(".")[0], args.track),
        algo=args.algo)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=8,
                              shuffle=True, drop_last=True)

    d_label_dev, file_dev = genSpoof_list(
        dir_meta=args.protocols_path + "{}_cm_protocols/{}.cm.dev.trl.txt".format(prefix, prefix_2019),
        is_train=False, is_eval=False)
    print("no. of validation trials", len(file_dev), flush=True)
    dev_set = Dataset_ASVspoof2019_train(
        args, list_IDs=file_dev, labels=d_label_dev,
        base_dir=args.database_path + "{}_{}_dev/".format(prefix_2019.split(".")[0], args.track),
        algo=args.algo)
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, num_workers=8, shuffle=False)

    best_val = float("inf")
    for epoch in range(args.num_epochs):
        running_loss = train_epoch(train_loader, model, optimizer, device)
        val_loss = evaluate_accuracy(dev_loader, model, device)
        print(f"\nEPOCH {epoch} - train_loss={running_loss:.4f} - val_loss={val_loss:.4f}",
              flush=True)
        ckpt_path = model_save_path / f"epoch_{epoch}.pth"
        torch.save(model.state_dict(), ckpt_path)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), model_save_path / "best.pth")
            print(f"  new best (val_loss={val_loss:.4f}) -> {model_save_path / 'best.pth'}", flush=True)


if __name__ == "__main__":
    main()
