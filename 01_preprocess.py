"""Step 1 - discover cases, normalise volumes, compute segmentation-derived stats.

MU-Glioma-Post is already skull-stripped and registered (BraTS-style), so this
script does NOT re-register. It: reorients to RAS, z-scores each sequence,
crops the brain to a cube, resizes to SIZE^3 and saves .npy files. Quantitative
stats (volumes, side, region) are computed on the FULL-RES mask.

usage: python 01_preprocess.py --root /data/MU-Glioma-Post --out work
"""
import argparse
import json
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage
from tqdm import tqdm

from common import (LABEL_ID, MASK_REGEX, MIN_PRESENT_ML, SEQ_REGEX, SEQS,
                    STRUCT_ORDER)

NII = re.compile(r"\.nii(\.gz)?$", re.I)


def discover(root):
    """One case per directory that contains a tumor mask."""
    cases = []
    for dp, _, files in os.walk(root):
        d = Path(dp)
        masks = [f for f in files if NII.search(f) and re.search(MASK_REGEX, f, re.I)]
        if not masks:
            continue
        s = str(d)
        pid = re.search(r"PatientID[_-]?(\d+)", s, re.I)
        tp = re.search(r"Timepoint[_-]?(\d+)", s, re.I)
        if not (pid and tp):
            print(f"[skip] cannot parse patient/timepoint from {s}")
            continue
        case = {"patient_id": f"P{pid[1]}", "timepoint": int(tp[1]),
                "mask": d / masks[0]}
        ok = True
        for sq in SEQS:
            hits = sorted(f for f in files if NII.search(f)
                          and re.search(SEQ_REGEX[sq], f, re.I)
                          and not re.search(MASK_REGEX, f, re.I))
            if not hits:
                print(f"[skip] {s}: missing sequence {sq}")
                ok = False
                break
            case[sq] = d / hits[0]
        if ok:
            case["case_id"] = f"{case['patient_id']}_t{case['timepoint']:02d}"
            cases.append(case)
    return sorted(cases, key=lambda c: (c["patient_id"], c["timepoint"]))


def load_ras(path):
    return nib.as_closest_canonical(nib.load(str(path)))


def zscore(a):
    nz = a != 0
    if nz.sum() < 100:
        return np.zeros_like(a)
    lo, hi = np.percentile(a[nz], [0.5, 99.5])
    a = np.where(nz, np.clip(a, lo, hi), 0)
    mu, sd = a[nz].mean(), a[nz].std() + 1e-6
    return np.where(nz, (a - mu) / sd, 0).astype(np.float32)


def crop_cube(a, start, side):
    out = np.zeros((side,) * 3, a.dtype)
    s_lo = np.maximum(start, 0)
    s_hi = np.minimum(start + side, a.shape)
    d_lo = s_lo - start
    d_hi = d_lo + (s_hi - s_lo)
    out[tuple(slice(l, h) for l, h in zip(d_lo, d_hi))] = \
        a[tuple(slice(l, h) for l, h in zip(s_lo, s_hi))]
    return out


def structure_stats(m, label, lo, hi, voxel_ml, with_foci=False):
    sel = m == label
    n = int(sel.sum())
    vol = n * voxel_ml
    d = {"vol_ml": round(float(vol), 3), "present": bool(vol >= MIN_PRESENT_ML),
         "side": None, "frac_right": None, "ap": None, "si": None, "n_foci": 0}
    if n == 0:
        return d
    xyz = np.argwhere(sel)
    mid_x = (lo[0] + hi[0] - 1) / 2.0
    d["frac_right"] = round(float((xyz[:, 0] > mid_x).mean()), 3)
    fr = d["frac_right"]
    d["side"] = "right" if fr >= 0.85 else "left" if fr <= 0.15 else "bilateral"
    cen = xyz.mean(0)
    ap = (cen[1] - lo[1]) / max(hi[1] - lo[1] - 1, 1)
    si = (cen[2] - lo[2]) / max(hi[2] - lo[2] - 1, 1)
    d["ap"] = "anterior" if ap >= 2 / 3 else "posterior" if ap <= 1 / 3 else "central"
    d["si"] = "superior" if si >= 0.5 else "inferior"
    if with_foci:
        lab, k = ndimage.label(sel)
        if k:
            sizes = np.bincount(lab.ravel())[1:] * voxel_ml
            d["n_foci"] = int((sizes >= 0.1).sum())
    return d


def process(case, size, out):
    orig = nib.load(str(case["t1c"]))
    arrs = [np.squeeze(load_ras(case[s]).get_fdata(dtype=np.float32)) for s in SEQS]
    mimg = load_ras(case["mask"])
    m = np.rint(np.squeeze(np.asarray(mimg.dataobj))).astype(np.int16)
    if any(a.shape != m.shape for a in arrs):
        raise ValueError(f"shape mismatch {[a.shape for a in arrs]} vs mask {m.shape}")
    voxel_ml = float(np.prod(mimg.header.get_zooms()[:3])) / 1000.0
    brain = np.any(np.stack(arrs) != 0, axis=0)
    idx = np.argwhere(brain)
    lo, hi = idx.min(0), idx.max(0) + 1

    stats = {"case_id": case["case_id"], "patient_id": case["patient_id"],
             "timepoint": case["timepoint"], "voxel_ml": voxel_ml,
             "orig_axcodes": "".join(nib.aff2axcodes(orig.affine)),
             "shape": list(m.shape), "brain_lo": lo.tolist(), "brain_hi": hi.tolist(),
             "label_hist": {int(k): int(v) for k, v in
                            zip(*np.unique(m, return_counts=True))},
             "structures": {k: structure_stats(m, LABEL_ID[k], lo, hi, voxel_ml,
                                               with_foci=(k == "ET"))
                            for k in STRUCT_ORDER}}

    margin = 4
    side = int((hi - lo).max()) + 2 * margin
    start = np.round((lo + hi) / 2.0 - side / 2.0).astype(int)
    vol = np.zeros((4, size, size, size), np.float16)
    for i, a in enumerate(arrs):
        c = crop_cube(zscore(a), start, side)
        t = F.interpolate(torch.from_numpy(c)[None, None], size=(size,) * 3,
                          mode="trilinear", align_corners=False)
        vol[i] = t[0, 0].numpy().astype(np.float16)
    mc = crop_cube(m, start, side).astype(np.float32)
    mt = F.interpolate(torch.from_numpy(mc)[None, None], size=(size,) * 3, mode="nearest")
    np.save(out / "vols" / f"{case['case_id']}.npy", vol)
    np.save(out / "masks" / f"{case['case_id']}.npy", mt[0, 0].numpy().astype(np.uint8))
    with open(out / "stats" / f"{case['case_id']}.json", "w") as f:
        json.dump(stats, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="work")
    ap.add_argument("--size", type=int, default=128, help="must be divisible by 16")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N cases")
    a = ap.parse_args()
    assert a.size % 16 == 0
    out = Path(a.out)
    for s in ["vols", "masks", "stats"]:
        (out / s).mkdir(parents=True, exist_ok=True)

    cases = discover(a.root)
    if a.limit:
        cases = cases[:a.limit]
    print(f"found {len(cases)} cases / {len({c['patient_id'] for c in cases})} patients")
    bad = []
    for c in tqdm(cases):
        if (out / "stats" / f"{c['case_id']}.json").exists():
            continue
        try:
            process(c, a.size, out)
        except Exception as e:
            print(f"[fail] {c['case_id']}: {e}")
            bad.append(c["case_id"])

    rows = [{"case_id": c["case_id"], "patient_id": c["patient_id"],
             "timepoint": c["timepoint"]} for c in cases
            if (out / "stats" / f"{c['case_id']}.json").exists()]
    df = pd.DataFrame(rows).sort_values(["patient_id", "timepoint"])
    df["prior_case_id"] = df.groupby("patient_id")["case_id"].shift(1).fillna("")
    pats = sorted(df.patient_id.unique())
    rng = np.random.RandomState(a.seed)
    rng.shuffle(pats)
    n_te, n_va = int(len(pats) * a.test_frac), int(len(pats) * a.val_frac)
    split = {p: "test" for p in pats[:n_te]}
    split.update({p: "val" for p in pats[n_te:n_te + n_va]})
    df["split"] = df.patient_id.map(lambda p: split.get(p, "train"))
    df.to_csv(out / "manifest.csv", index=False)
    with open(out / "meta.json", "w") as f:
        json.dump({"size": a.size, "seed": a.seed}, f)
    print(df.split.value_counts().to_string())
    print(f"failed: {bad}")


if __name__ == "__main__":
    main()
