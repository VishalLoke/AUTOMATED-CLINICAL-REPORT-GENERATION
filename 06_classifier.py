"""Step 6 - image classifier: "does this scan show a problem?"

Two outputs from the segmentation-pretrained 3D ViT features:
  et_present   : enhancing (active) tumour tissue present on this scan   [every scan]
  progression  : suspicious for progression vs the previous scan          [needs a prior scan]

Labels come from the same mask-derived facts as the reports (NOT from pathology).
Train / evaluate:
  python 06_classifier.py train   --data work --seg_ckpt ckpt/seg_unetr.pt --out clf
Predict on a NEW case (folders that contain the 4 NIfTI sequences; prior optional):
  python 06_classifier.py predict --seg_ckpt ckpt/seg_unetr.pt --clf clf --size 96 \
        --new /path/new_case [--prior /path/previous_case]
"""
import argparse
import importlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import SEQ_REGEX, SEQS, load_meta, read_jsonl
from model import load_vit

P1 = importlib.import_module("01_preprocess")
NII = re.compile(r"\.nii(\.gz)?$", re.I)


@torch.no_grad()
def encode(vit, vol, dev):
    """vol: (4,S,S,S) float -> 1536-d feature (mean + max pooled ViT tokens)."""
    out = vit(torch.as_tensor(vol, dtype=torch.float32)[None].to(dev))
    tok = out[0] if isinstance(out, (tuple, list)) else out
    return torch.cat([tok.mean(1), tok.max(1).values], 1)[0].cpu()


def pair_feature(cur, prior):
    has = prior is not None
    d = (cur - prior) if has else torch.zeros_like(cur)
    return torch.cat([cur, d, torch.tensor([float(has)])])


class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 256), nn.GELU(),
                                 nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, x):
        return self.net(x)


def metrics(y, p, thr):
    from sklearn.metrics import confusion_matrix, roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    out = {"n": int(len(y)), "positives": int(y.sum()), "threshold": round(float(thr), 3)}
    if len(set(y.tolist())) == 2:
        out["AUC"] = round(float(roc_auc_score(y, p)), 3)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out |= {"accuracy": round(float((pred == y).mean()), 3),
            "sensitivity": round(float(tp / max(tp + fn, 1)), 3),
            "specificity": round(float(tn / max(tn + fp, 1)), 3),
            "confusion[[TN,FP],[FN,TP]]": [[int(tn), int(fp)], [int(fn), int(tp)]]}
    return out


def youden(y, p):
    best, thr = -1, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        pr = (np.asarray(p) >= t)
        y_ = np.asarray(y)
        se = (pr & (y_ == 1)).sum() / max((y_ == 1).sum(), 1)
        sp = (~pr & (y_ == 0)).sum() / max((y_ == 0).sum(), 1)
        if se + sp - 1 > best:
            best, thr = se + sp - 1, t
    return thr


def train(a):
    d = Path(a.data)
    size = load_meta(d)["size"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vit = load_vit(a.seg_ckpt, size).to(dev).eval()
    man = pd.read_csv(d / "manifest.csv", keep_default_na=False)
    facts = {r["case_id"]: r["facts"] for r in read_jsonl(d / "reports.jsonl")}
    cache = {}
    for cid in man.case_id:
        cache[cid] = encode(vit, np.load(d / "vols" / f"{cid}.npy"), dev)
    X, Y, M, S = [], [], [], []
    for r in man.itertuples():
        f = facts[r.case_id]
        pri = cache[r.prior_case_id] if r.prior_case_id else None
        X.append(pair_feature(cache[r.case_id], pri))
        Y.append([float(f["structures"]["ET"]["present"]), float(f["impression_key"] == "progression")])
        M.append([1.0, float(bool(r.prior_case_id))])
        S.append(r.split)
    X, Y, M, S = torch.stack(X), torch.tensor(Y), torch.tensor(M), np.array(S)
    tr = torch.tensor(S == "train")
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = (X - mu) / sd
    pw = []
    for j in range(2):
        pos = ((Y[:, j] == 1) & (M[:, j] == 1) & tr).sum().item()
        neg = ((Y[:, j] == 0) & (M[:, j] == 1) & tr).sum().item()
        pw.append(neg / max(pos, 1))
    pw = torch.tensor(pw)
    torch.manual_seed(a.seed)
    head = Head(X.size(1))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(a.epochs):
        head.train()
        idx = tr.nonzero().flatten()[torch.randperm(int(tr.sum()))]
        for i in range(0, len(idx), 32):
            b = idx[i:i + 32]
            l = F.binary_cross_entropy_with_logits(head(Xn[b]), Y[b], pos_weight=pw, reduction="none")
            loss = (l * M[b]).sum() / M[b].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        P = torch.sigmoid(head(Xn)).numpy()
    res, thr = {}, {}
    for j, name in enumerate(["et_present", "progression"]):
        ok = (M[:, j] == 1).numpy().astype(bool)
        va, te = ok & (S == "val"), ok & (S == "test")
        thr[name] = float(youden(Y[va, j].numpy(), P[va, j])) if va.sum() and len(set(Y[va, j].tolist())) == 2 else 0.5
        res[name] = {"val": metrics(Y[va, j].numpy(), P[va, j], thr[name]) if va.sum() else None,
                     "test": metrics(Y[te, j].numpy(), P[te, j], thr[name]) if te.sum() else None}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "mu": mu, "sd": sd, "thr": thr, "dim": X.size(1)}, out / "clf.pt")
    json.dump(res, open(out / "classifier_metrics.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def load_case_volume(folder, size):
    """Preprocess one folder of 4 NIfTI sequences exactly like step 1 (no mask needed)."""
    import nibabel as nib
    folder = Path(folder)
    arrs = []
    for s in SEQS:
        hits = sorted(f for f in os.listdir(folder) if NII.search(f) and re.search(SEQ_REGEX[s], f, re.I)
                      and "mask" not in f.lower())
        if not hits:
            raise FileNotFoundError(f"{folder}: no file for sequence {s}")
        arrs.append(np.squeeze(P1.load_ras(folder / hits[0]).get_fdata(dtype=np.float32)))
    brain = np.any(np.stack(arrs) != 0, axis=0)
    idx = np.argwhere(brain)
    lo, hi = idx.min(0), idx.max(0) + 1
    side = int((hi - lo).max()) + 8
    start = np.round((lo + hi) / 2.0 - side / 2.0).astype(int)
    vol = np.zeros((4, size, size, size), np.float32)
    for i, a_ in enumerate(arrs):
        c = P1.crop_cube(P1.zscore(a_), start, side)
        vol[i] = F.interpolate(torch.from_numpy(c)[None, None], size=(size,) * 3, mode="trilinear",
                               align_corners=False)[0, 0].numpy()
    return vol


def predict(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vit = load_vit(a.seg_ckpt, a.size).to(dev).eval()
    ck = torch.load(Path(a.clf) / "clf.pt", map_location="cpu")
    head = Head(ck["dim"]); head.load_state_dict(ck["head"]); head.eval()
    cur = encode(vit, load_case_volume(a.new, a.size), dev)
    pri = encode(vit, load_case_volume(a.prior, a.size), dev) if a.prior else None
    with torch.no_grad():
        p = torch.sigmoid(head((pair_feature(cur, pri) - ck["mu"]) / ck["sd"])[None])[0]
    et, pg = float(p[0]), float(p[1])
    print(f"Enhancing (active) tissue probability: {et:.2f} -> "
          f"{'PROBLEM FLAGGED' if et >= ck['thr']['et_present'] else 'no active enhancement detected'}")
    if pri is not None:
        print(f"Progression-suspicious probability:    {pg:.2f} -> "
              f"{'PROBLEM FLAGGED' if pg >= ck['thr']['progression'] else 'not suspicious'}")
    else:
        print("Progression check skipped (needs --prior, the patient's previous scan).")
    print("Screening aid only; requires radiologist review.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--data", default="work")
    ap.add_argument("--seg_ckpt", required=True)
    ap.add_argument("--out", default="clf")
    ap.add_argument("--clf", default="clf")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--new")
    ap.add_argument("--prior")
    a = ap.parse_args()
    train(a) if a.mode == "train" else predict(a)
