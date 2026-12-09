"""Step 5 - generate reports for a split and score them.

Scores: BLEU-4, ROUGE-L, plus FACT-LEVEL metrics from the parser (the ones that
answer RQ2): presence accuracy, false-positive / false-negative lesion rate,
laterality accuracy, change-direction accuracy, volume MAE, false 'progression'
rate, and format adherence.

  --shuffle_images  gives every case another patient's scan -> if scores do not
                    drop, the model is ignoring the image (text-prior only).

usage: python 05_evaluate.py --data work --run runs/both --split test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from torch.utils.data import DataLoader

from common import STRUCT_ORDER, make_prompt, parse_report, read_jsonl, write_jsonl
from model import BrainVLM, load_llm, load_vit
import importlib
T = importlib.import_module("04_train_vlm")


def text_metrics(preds, refs):
    from nltk.tokenize import RegexpTokenizer
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    from rouge_score import rouge_scorer
    tk = RegexpTokenizer(r"\w+|[^\w\s]").tokenize
    bleu = corpus_bleu([[tk(r)] for r in refs], [tk(p) for p in preds],
                       weights=(.25, .25, .25, .25), smoothing_function=SmoothingFunction().method1)
    sc = rouge_scorer.RougeScorer(["rougeL"])
    rl = np.mean([sc.score(r, p)["rougeL"].fmeasure for r, p in zip(refs, preds)])
    return {"BLEU-4": round(float(bleu), 4), "ROUGE-L": round(float(rl), 4)}


def fact_metrics(preds, facts, with_impression=True):
    P = [parse_report(p) for p in preds]
    m = {"format_adherence": float(np.mean([p["n_parsed"] == 4 and
                                            (p["impression_key"] != "unparsed" or not with_impression)
                                            for p in P]))}
    for k in STRUCT_ORDER:
        rows = [(p["structures"].get(k), f["structures"][k]) for p, f in zip(P, facts)]
        ok = [(q, g) for q, g in rows if q is not None]
        if not ok:
            continue
        pres = [q["present"] == g["present"] for q, g in ok]
        both = [(q, g) for q, g in ok if q["present"] and g["present"]]
        m[f"{k}_present_acc"] = round(float(np.mean(pres)), 3)
        m[f"{k}_false_pos_rate"] = round(float(np.mean([q["present"] and not g["present"]
                                                         for q, g in ok])), 3)
        m[f"{k}_false_neg_rate"] = round(float(np.mean([g["present"] and not q["present"]
                                                         for q, g in ok])), 3)
        if both:
            m[f"{k}_laterality_acc"] = round(float(np.mean([q["side"] == g["side"] for q, g in both])), 3)
            m[f"{k}_region_acc"] = round(float(np.mean([(q["ap"], q["si"]) == (g["ap"], g["si"])
                                                         for q, g in both])), 3)
            m[f"{k}_volume_MAE_mL"] = round(float(np.mean([abs(q["vol"] - g["vol"]) for q, g in both])), 3)
        chg = [(q, g) for q, g in ok if g["change"] is not None]
        if chg:
            m[f"{k}_change_acc"] = round(float(np.mean([q["change"] == g["change"] for q, g in chg])), 3)
    if not with_impression:
        return m
    keys = [(p["impression_key"], f["impression_key"]) for p, f in zip(P, facts)]
    m["impression_acc"] = round(float(np.mean([a == b for a, b in keys])), 3)
    m["false_progression_rate"] = round(float(np.mean([a == "progression" and b != "progression"
                                                       for a, b in keys])), 3)
    m["missed_progression_rate"] = round(float(np.mean([a != "progression" and b == "progression"
                                                        for a, b in keys])), 3)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work")
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=640)
    ap.add_argument("--shuffle_images", action="store_true")
    ap.add_argument("--load_4bit", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.load(open(run / "config.json"))

    llm, tok, dev, dtype = load_llm(cfg["llm"], a.load_4bit)
    llm = PeftModel.from_pretrained(llm, run / "lora").eval()
    model = BrainVLM(load_vit(None, cfg["size"]), llm, cfg["n_query"],
                     use_vision=not cfg["no_vision"], train_vit=cfg["train_vit"])
    print(model.load_state_dict(torch.load(run / "vis.pt", map_location="cpu"), strict=False).unexpected_keys)
    model.resampler.to(dev), model.vit.to(dev)
    model.type_emb.data, model.no_prior.data = model.type_emb.data.to(dev), model.no_prior.data.to(dev)
    model.eval()

    ds = T.ReportSet(a.data, a.split, tok, cfg["target"], 640)
    dl = DataLoader(ds, a.bs, collate_fn=T.collate_fn(tok, cfg["target"]))
    recs, preds, refs = [], [], []
    for cur, prior, has, pr, _, _, cids in dl:
        if a.shuffle_images and len(cids) > 1:
            cur, prior, has = cur.roll(1, 0), prior.roll(1, 0), has.roll(1, 0)
        with torch.autocast(dev, dtype=dtype, enabled=dev == "cuda"):
            gen = model.generate(cur.to(dev), prior.to(dev), has.to(dev), pr.to(dev),
                                 max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        for cid, g in zip(cids, tok.batch_decode(gen, skip_special_tokens=True)):
            preds.append(g.strip())
            r = ds.recs[cid]
            refs.append(r["findings"] + "\n" + r["impression"] if cfg["target"] == "both" else r["findings"])
            recs.append({"case_id": cid, "prediction": g.strip(), "reference": refs[-1]})
    facts = [ds.recs[r["case_id"]]["facts"] for r in recs]
    res = {"n": len(preds), "split": a.split, "shuffle_images": a.shuffle_images}
    res |= text_metrics(preds, refs)
    res |= fact_metrics(preds, facts, cfg["target"] == "both")
    tag = f"{a.split}{'_shuffled' if a.shuffle_images else ''}"
    write_jsonl(run / f"preds_{tag}.jsonl", recs)
    json.dump(res, open(run / f"metrics_{tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
