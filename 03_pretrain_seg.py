"""Step 3 - pretrain the 3D ViT encoder by segmentation (UNETR) on the 4-label masks.

Why: no pretrained 3D medical ViT is dropped in for free, and a randomly
initialised ViT on ~140 training patients will not learn useful features from
report text alone. The masks give dense supervision for the encoder.

usage: python 03_pretrain_seg.py --data work --epochs 100
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader, Dataset

from common import build_unetr, load_meta


class SegSet(Dataset):
    def __init__(self, data, split, train):
        m = pd.read_csv(Path(data) / "manifest.csv", keep_default_na=False)
        self.ids = m[m.split == split].case_id.tolist()
        self.d, self.train = Path(data), train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        c = self.ids[i]
        x = torch.from_numpy(np.load(self.d / "vols" / f"{c}.npy").astype(np.float32))
        y = torch.from_numpy(np.load(self.d / "masks" / f"{c}.npy").astype(np.int64))
        if self.train:
            x = x * (1 + 0.1 * torch.randn(4, 1, 1, 1)) + 0.1 * torch.randn(4, 1, 1, 1)
        return x, y


def dice_per_label(logits, y):
    pred = logits.argmax(1)
    out = []
    for l in range(1, 5):
        p, g = pred == l, y == l
        if g.sum() == 0 and p.sum() == 0:
            out.append(float("nan"))
        else:
            out.append((2 * (p & g).sum() / (p.sum() + g.sum() + 1e-6)).item())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work")
    ap.add_argument("--out", default="ckpt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    size = load_meta(a.data)["size"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Path(a.out).mkdir(exist_ok=True, parents=True)

    net = build_unetr(size).to(dev)
    tr = DataLoader(SegSet(a.data, "train", True), a.bs, shuffle=True,
                    num_workers=a.workers, drop_last=len(SegSet(a.data, "train", True)) > a.bs)
    va = DataLoader(SegSet(a.data, "val", False), 1, num_workers=a.workers)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    best = -1.0
    for ep in range(a.epochs):
        net.train()
        tot = 0.0
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                loss = loss_fn(net(x).float(), y[:, None])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        net.eval()
        dices = []
        with torch.no_grad():
            for x, y in va:
                with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                    lg = net(x.to(dev)).float()
                dices.append(dice_per_label(lg, y.to(dev)))
        dm = np.nanmean(np.array(dices, dtype=float), axis=0) if dices else np.zeros(4)
        score = float(np.nanmean(dm)) if dices else -tot
        print(f"ep {ep+1:3d} loss {tot/max(len(tr),1):.4f} val dice NETC/SNFH/ET/RC "
              f"{np.round(dm,3).tolist()} mean {score:.3f}")
        if score > best:
            best = score
            torch.save({"model": net.state_dict(), "size": size}, Path(a.out) / "seg_unetr.pt")
    print(f"best val mean Dice {best:.3f} -> {a.out}/seg_unetr.pt")


if __name__ == "__main__":
    main()
