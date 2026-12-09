"""Step 4 - train the vision-language model (encoder -> resampler -> LLM+LoRA).

  --target findings|both   (the two pipelines in your Figure 2)
  --no_vision              text-only baseline for RQ2 (same LLM, no image tokens)
  --train_vit              also fine-tune the encoder (needs more memory)

usage: python 04_train_vlm.py --data work --seg_ckpt ckpt/seg_unetr.pt \
           --llm Qwen/Qwen2.5-1.5B-Instruct --out runs/both --target both
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset

from common import load_meta, make_prompt, make_target, read_jsonl
from model import BrainVLM, load_llm, load_vit


class ReportSet(Dataset):
    def __init__(self, data, split, tok, target, max_len):
        d = Path(data)
        man = pd.read_csv(d / "manifest.csv", keep_default_na=False)
        man = man[man.split == split]
        recs = {r["case_id"]: r for r in read_jsonl(d / "reports.jsonl")}
        self.rows = [(r.case_id, r.prior_case_id) for r in man.itertuples()]
        self.recs, self.d, self.tok, self.target, self.max_len = recs, d, tok, target, max_len

    def __len__(self):
        return len(self.rows)

    def vol(self, cid):
        return torch.from_numpy(np.load(self.d / "vols" / f"{cid}.npy").astype(np.float32))

    def __getitem__(self, i):
        cid, pid = self.rows[i]
        cur = self.vol(cid)
        prior = self.vol(pid) if pid else cur
        txt = make_target(self.recs[cid], self.target)
        ids = self.tok(txt, add_special_tokens=False)["input_ids"][:self.max_len - 1]
        ids = ids + [self.tok.eos_token_id]
        return cur, prior, bool(pid), torch.tensor(ids), cid


def collate_fn(tok, target):
    p = tok(make_prompt(target), return_tensors="pt")["input_ids"][0]

    def f(batch):
        cur = torch.stack([b[0] for b in batch])
        prior = torch.stack([b[1] for b in batch])
        has = torch.tensor([b[2] for b in batch])
        L = max(len(b[3]) for b in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id)
        mask = torch.zeros(len(batch), L, dtype=torch.long)
        for i, b in enumerate(batch):
            ids[i, :len(b[3])] = b[3]
            mask[i, :len(b[3])] = 1
        return cur, prior, has, p.unsqueeze(0).expand(len(batch), -1), ids, mask, [b[4] for b in batch]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="work")
    ap.add_argument("--llm", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seg_ckpt", default=None)
    ap.add_argument("--out", default="runs/both")
    ap.add_argument("--target", choices=["findings", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--n_query", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--no_vision", action="store_true")
    ap.add_argument("--train_vit", action="store_true")
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    size = load_meta(a.data)["size"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    llm, tok, dev, dtype = load_llm(a.llm, a.load_4bit)
    if a.load_4bit:
        from peft import prepare_model_for_kbit_training
        llm = prepare_model_for_kbit_training(llm, use_gradient_checkpointing=False)
    llm = get_peft_model(llm, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    llm.print_trainable_parameters()
    model = BrainVLM(load_vit(a.seg_ckpt, size), llm, a.n_query,
                     use_vision=not a.no_vision, train_vit=a.train_vit)
    model.resampler.to(dev), model.vit.to(dev)
    model.type_emb.data, model.no_prior.data = model.type_emb.data.to(dev), model.no_prior.data.to(dev)

    mk = lambda s, shuf: DataLoader(ReportSet(a.data, s, tok, a.target, a.max_len), a.bs, shuffle=shuf,
                                    num_workers=a.workers, collate_fn=collate_fn(tok, a.target))
    tr, va = mk("train", True), mk("val", False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    total = max(1, math.ceil(len(tr) / a.accum) * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) *
        0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp and dtype == torch.float16)
    with open(out / "config.json", "w") as f:
        json.dump(vars(a) | {"size": size}, f, indent=1)

    def step_loss(b):
        cur, prior, has, pr, ids, mask, _ = [x.to(dev) if torch.is_tensor(x) else x for x in b]
        with torch.autocast(dev, dtype=dtype, enabled=amp):
            return model(cur, prior, has, pr, ids, mask)

    best = 1e9
    for ep in range(a.epochs):
        model.train()
        run, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(tr):
            loss = step_loss(b)
            scaler.scale(loss / a.accum).backward()
            run, n = run + loss.item(), n + 1
            if (i + 1) % a.accum == 0 or i + 1 == len(tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([step_loss(b).item() for b in va])) if len(va) else float("nan")
        print(f"epoch {ep+1:2d}  train loss {run/max(n,1):.4f}  val loss {vl:.4f}")
        if vl < best or math.isnan(vl):
            best = vl
            model.llm.save_pretrained(out / "lora")
            torch.save(model.vis_state(), out / "vis.pt")
    print(f"done; best val loss {best:.4f}; saved to {out}")


if __name__ == "__main__":
    main()
