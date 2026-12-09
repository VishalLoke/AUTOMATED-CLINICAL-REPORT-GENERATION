"""Step 2 - build structured 'silver-standard' reports from the masks.

MU-Glioma-Post ships NO radiology reports, so Findings/Impression targets are
generated deterministically from the expert-verified segmentations, including
change versus the previous visit of the same patient.

usage: python 02_make_reports.py --data work
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from common import (CHANGE_ABS_ML, CHANGE_PCT, MIN_PRESENT_ML, SIDE_TXT, STRUCT_ORDER,
                    STRUCT_TEXT, parse_report, write_jsonl)


def change_of(cur, pri):
    """Return (category, pct) comparing one structure across two visits."""
    if pri is None:
        return None, None
    c, p = cur["vol_ml"], pri["vol_ml"]
    if cur["present"] and not pri["present"]:
        return "new", None
    if pri["present"] and not cur["present"]:
        return "resolved", None
    if not cur["present"] and not pri["present"]:
        return None, None
    pct = (c - p) / max(p, 1e-6) * 100.0
    if pct >= CHANGE_PCT and (c - p) >= CHANGE_ABS_ML:
        return "increased", pct
    if pct <= -CHANGE_PCT and (p - c) >= CHANGE_ABS_ML:
        return "decreased", pct
    return "stable", pct


def build_facts(cur, pri):
    f = {"has_prior": pri is not None, "structures": {}}
    for k in STRUCT_ORDER:
        s = cur["structures"][k]
        p = pri["structures"][k] if pri else None
        ch, pct = change_of(s, p)
        f["structures"][k] = {
            "present": s["present"],
            "vol": round(s["vol_ml"], 1) if s["present"] else None,
            "side": s["side"] if s["present"] else None,
            "ap": s["ap"] if s["present"] else None,
            "si": s["si"] if s["present"] else None,
            "n_foci": s["n_foci"] if (k == "ET" and s["present"]) else (1 if s["present"] else 0),
            "change": ch, "pct": None if pct is None else round(pct, 0),
            "prior_vol": round(p["vol_ml"], 1) if (p and p["present"]) else None,
        }
    return f


def loc(s):
    return f"{SIDE_TXT[s['side']]}, {s['ap']}, {s['si']}"


def render_findings(f):
    comp = ("Prior study available for comparison." if f["has_prior"]
            else "No prior study available for comparison.")
    lines = ["FINDINGS:",
             f"Technique: Multi-sequence brain MRI (T1, post-contrast T1, T2, FLAIR). {comp}"]
    for k in STRUCT_ORDER:
        s, name = f["structures"][k], STRUCT_TEXT[k]
        line = (f"{name}: present, {s['vol']:.1f} mL, {loc(s)}." if s["present"]
                else f"{name}: not identified.")
        if k == "ET" and s["present"] and s["n_foci"] >= 2:
            line += f" Multifocal ({s['n_foci']} foci)."
        ch, pv = s["change"], s["prior_vol"]
        if ch == "new":
            line += " New compared with the prior study."
        elif ch == "resolved":
            line += f" No longer identified compared with the prior study (prior {pv:.1f} mL)."
        elif ch == "increased":
            line += (f" Increased in volume by {abs(s['pct']):.0f}% compared with the "
                     f"prior study (prior {pv:.1f} mL).")
        elif ch == "decreased":
            line += (f" Decreased in volume by {abs(s['pct']):.0f}% compared with the "
                     f"prior study (prior {pv:.1f} mL).")
        elif ch == "stable":
            line += f" Stable in volume compared with the prior study (prior {pv:.1f} mL)."
        lines.append(line)
    return "\n".join(lines)


def render_impression(f):
    S = f["structures"]
    et, sn, rc = S["ET"], S["SNFH"], S["RC"]
    if et["present"]:
        where = f"{et['vol']:.1f} mL, {loc(et)}"
        if et["change"] in ("new", "increased"):
            key = "progression"
            verb = "New" if et["change"] == "new" else "Interval increase in"
            i1 = f"{verb} enhancing tissue ({where}), suspicious for tumor progression or recurrence."
        elif et["change"] == "decreased":
            key, i1 = "decrease", f"Interval decrease in enhancing tissue ({where})."
        elif et["change"] == "stable":
            key, i1 = "stable", f"Stable enhancing tissue ({where})."
        else:
            key, i1 = "present_no_prior", f"Enhancing tissue present ({where}); no prior study for comparison."
    else:
        key = "absent"
        i1 = ("No enhancing tissue identified; previously enhancing tissue has resolved."
              if et["change"] == "resolved" else "No enhancing tissue identified.")
    if sn["present"]:
        tail = {"new": "is new", "increased": "has increased", "decreased": "has decreased",
                "stable": "is stable", None: "is present"}[sn["change"]]
        i2 = f"Surrounding FLAIR hyperintensity {tail}, measuring {sn['vol']:.1f} mL."
    else:
        i2 = "No surrounding FLAIR hyperintensity."
    i3 = (f"Resection cavity present ({rc['vol']:.1f} mL, {SIDE_TXT[rc['side']]})."
          if rc["present"] else "No resection cavity identified.")
    i4 = "Quantitative findings derive from automated segmentation and require radiologist review."
    return "IMPRESSION:\n" + "\n".join(f"{n}. {t}" for n, t in enumerate([i1, i2, i3, i4], 1)), key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work")
    a = ap.parse_args()
    d = Path(a.data)
    man = pd.read_csv(d / "manifest.csv", keep_default_na=False)
    stats = {r.case_id: json.load(open(d / "stats" / f"{r.case_id}.json"))
             for r in man.itertuples()}
    rows, bad = [], 0
    for r in man.itertuples():
        pri = stats[r.prior_case_id] if r.prior_case_id else None
        f = build_facts(stats[r.case_id], pri)
        findings = render_findings(f)
        impression, key = render_impression(f)
        f["impression_key"] = key
        p = parse_report(findings + "\n" + impression)
        for k in STRUCT_ORDER:
            g, q = f["structures"][k], p["structures"].get(k)
            if q is None or g["present"] != q["present"] or g["change"] != q["change"] \
               or g["vol"] != q["vol"] or g["side"] != q["side"]:
                bad += 1
                break
        else:
            if key != p["impression_key"]:
                bad += 1
        rows.append({"case_id": r.case_id, "split": r.split, "findings": findings,
                     "impression": impression, "facts": f})
    write_jsonl(d / "reports.jsonl", rows)
    print(f"wrote {len(rows)} reports; parser round-trip failures: {bad}")
    ex = rows[-1]
    print("\n" + ex["findings"] + "\n" + ex["impression"])
    keys = pd.Series([r["facts"]["impression_key"] for r in rows]).value_counts()
    print("\nimpression classes:\n" + keys.to_string())
    et_p = sum(r["facts"]["structures"]["ET"]["present"] for r in rows) / len(rows)
    print(f"ET present in {et_p:.0%} of scans (min volume {MIN_PRESENT_ML} mL)")


if __name__ == "__main__":
    main()
