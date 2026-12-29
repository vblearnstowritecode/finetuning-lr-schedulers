# Agent Replication Guide

## Repo Contents

- `schedulers_from_scratch.py` — Pure-Python implementations (`constant_lr`, `warmup_linear_lr`, `warmup_cosine_lr`) + 5 local unit tests.
- `gpu_lr_boolq_lab.py` — Live GPU lab on `mistralai/Mistral-7B-v0.1` (`bf16`, LoRA `r=8`, `alpha=16`, `q_proj`/`v_proj`, `3.4M` trainable params = `0.047%`) and `google/boolq` (`200` train / `100` strictly unseen balanced val, prompt-masked `-100`).
- `boolq_lr_results.json` — Raw per-step loss, LR, and validation metrics captured on `NVIDIA L4` (`23 GB` VRAM).
- `plot_results.py` — Reproduces `assets/boolq_lr_results.png` from `boolq_lr_results.json`.
- `gpu_epochs_rank_lab.py` — Completed live L4 lab (Epochs `1/2/3/6` overfitting arc + LoRA rank sweep `r=1, 8, 32`); raw outputs saved in `epochs_rank_results.json`.
- `gpu_pubmedqa_lab.py` — Queued next-session lab (`qiaojin/PubMedQA`, `pqa_labeled`, 3-way `Yes/No/Maybe`).

## 1. Local Verification (CPU, < 2s)

```bash
python schedulers_from_scratch.py
python plot_results.py
```

Expected: `All 5 scheduler unit tests PASSED!`

## 2. Live GPU Replication (NVIDIA L4 / A100 / H100, >= 22 GB VRAM)

```bash
pip install -q torch transformers peft datasets accelerate
python gpu_lr_boolq_lab.py
```

- Model: `mistralai/Mistral-7B-v0.1` (ungated on HuggingFace, ~`14.5 GB` in `bf16`).
- Peak VRAM: `~16 GB` with `gradient_checkpointing_enable()`.
- Runtime on `NVIDIA L4`: `~47s` per LoRA run (`~4 min` total including model download).
- Output: writes `boolq_lr_results.json` in the working directory.

## 3. Queued Next-Session Labs

```bash
python gpu_epochs_rank_lab.py
python gpu_pubmedqa_lab.py
```
