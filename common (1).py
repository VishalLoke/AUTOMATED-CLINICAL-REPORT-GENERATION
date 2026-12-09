"""Shared constants, small I/O helpers and the report parser.

The parser is what makes hallucination measurable: every Findings/Impression
text (ground truth or generated) is turned back into structured facts.
"""
import json
import re
from pathlib import Path

SEQS = ["t1n", "t1c", "t2w", "t2f"]
SEQ_REGEX = {"t1n": r"t1n", "t1c": r"t1c", "t2w": r"t2w", "t2f": r"t2f|flair"}
MASK_REGEX = r"tumormask"

LABEL_ID = {"NETC": 1, "SNFH": 2, "ET": 3, "RC": 4}
STRUCT_ORDER = ["RC", "ET", "NETC", "SNFH"]
STRUCT_TEXT = {
    "RC": "Resection cavity",
    "ET": "Enhancing tissue",
    "NETC": "Non-enhancing tumor core",
    "SNFH": "Surrounding FLAIR hyperintensity",
}
TEXT_STRUCT = {v: k for k, v in STRUCT_TEXT.items()}

MIN_PRESENT_ML = 0.2
CHANGE_PCT = 25.0
CHANGE_ABS_ML = 0.5

SIDE_TXT = {"right": "right hemisphere", "left": "left hemisphere",
            "bilateral": "bilateral, crossing the midline"}
TXT_SIDE = {v: k for k, v in SIDE_TXT.items()}


def make_prompt(target="both"):
    what = "FINDINGS and IMPRESSION" if target == "both" else "FINDINGS"
    return (f"Write the {what} sections of the radiology report for this "
            f"post-operative glioma follow-up brain MRI.\n")


def make_target(rec, target="both"):
    if target == "both":
        return rec["findings"] + "\n" + rec["impression"]
    return rec["findings"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_meta(data_dir):
    with open(Path(data_dir) / "meta.json") as f:
        return json.load(f)


def build_unetr(size):
    """UNETR whose ViT is later reused as the report-generation encoder."""
    from monai.networks.nets import UNETR
    return UNETR(in_channels=4, out_channels=5, img_size=(size,) * 3,
                 feature_size=16, hidden_size=768, mlp_dim=3072, num_heads=12)


_PRES = re.compile(
    r"^(?P<name>[^:]+): present, (?P<vol>[\d.]+) mL, "
    r"(?P<side>right hemisphere|left hemisphere|bilateral, crossing the midline), "
    r"(?P<ap>anterior|central|posterior), (?P<si>superior|inferior)")
_ABS = re.compile(r"^(?P<name>[^:]+): not identified")
_CHG = [("New compared", "new"), ("No longer identified", "resolved"),
        ("Increased in volume", "increased"), ("Decreased in volume", "decreased"),
        ("Stable in volume", "stable")]
_PRIORV = re.compile(r"\(prior ([\d.]+) mL\)")
_FOCI = re.compile(r"Multifocal \((\d+) foci\)")


def parse_report(text):
    """Return {'structures': {...}, 'impression_key': str, 'n_parsed': int}."""
    parts = re.split(r"IMPRESSION:", text, maxsplit=1)
    findings = parts[0]
    impression = parts[1] if len(parts) > 1 else ""
    out = {"structures": {}, "impression_key": None}
    for line in findings.splitlines():
        line = line.strip()
        m = _PRES.match(line)
        if m and m["name"] in TEXT_STRUCT:
            d = {"present": True, "vol": float(m["vol"]), "side": TXT_SIDE[m["side"]],
                 "ap": m["ap"], "si": m["si"]}
        else:
            m = _ABS.match(line)
            if not (m and m["name"] in TEXT_STRUCT):
                continue
            d = {"present": False, "vol": None, "side": None, "ap": None, "si": None}
        d["change"] = None
        for key, val in _CHG:
            if key in line:
                d["change"] = val
        pv = _PRIORV.search(line)
        d["prior_vol"] = float(pv[1]) if pv else None
        fo = _FOCI.search(line)
        d["n_foci"] = int(fo[1]) if fo else (1 if d["present"] else 0)
        out["structures"][TEXT_STRUCT[m["name"]]] = d
    first = impression.strip().splitlines()[0] if impression.strip() else ""
    if "suspicious for tumor progression" in first:
        key = "progression"
    elif "Interval decrease" in first:
        key = "decrease"
    elif "Stable enhancing" in first:
        key = "stable"
    elif "no prior study" in first:
        key = "present_no_prior"
    elif "No enhancing tissue" in first:
        key = "absent"
    else:
        key = "unparsed"
    out["impression_key"] = key
    out["n_parsed"] = len(out["structures"])
    return out
