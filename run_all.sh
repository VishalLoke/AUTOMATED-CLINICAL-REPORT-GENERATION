#!/usr/bin/env bash
# Full pipeline. Edit ROOT and (optionally) LLM. Run from this folder.
set -e
ROOT=/path/to/MU-Glioma-Post          # folder you downloaded from TCIA
LLM=Qwen/Qwen2.5-1.5B-Instruct        # any HF causal LM with q_proj/k_proj/... (Llama-3.2-1B/3B, Mistral, ...)
python 01_preprocess.py   --root $ROOT --out work --size 128
python 02_make_reports.py --data work
python 03_pretrain_seg.py --data work --out ckpt --epochs 100
# main model (Findings + Impression)
python 04_train_vlm.py --data work --llm $LLM --seg_ckpt ckpt/seg_unetr.pt --out runs/both --target both
# ablation: findings-only model (your Figure 2, left branch)
python 04_train_vlm.py --data work --llm $LLM --seg_ckpt ckpt/seg_unetr.pt --out runs/findings --target findings
# RQ2 baseline: same LLM, no image tokens
python 04_train_vlm.py --data work --llm $LLM --out runs/text_only --target both --no_vision
# evaluation (test split)
python 05_evaluate.py --data work --run runs/both
python 05_evaluate.py --data work --run runs/both --shuffle_images    # does the model really use the image?
python 05_evaluate.py --data work --run runs/text_only
python 05_evaluate.py --data work --run runs/findings

# image classifier: "does this scan show a problem?" (uses the segmentation-pretrained encoder)
python 06_classifier.py train --data work --seg_ckpt ckpt/seg_unetr.pt --out clf
# new patient scan (folder with the 4 NIfTI sequences; --prior = previous scan, optional):
# python 06_classifier.py predict --seg_ckpt ckpt/seg_unetr.pt --clf clf --size 128 --new /path/new_case --prior /path/prev_case
