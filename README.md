# Learning Rate & Schedulers Lab: Mistral-7B on BoolQ

## For Humans

Fine-tuning a 7B LLM with one fixed learning rate forces a bad trade-off: crawl slowly and waste GPU budget, or jump too far and bounce past the best weights.

### 1. Learning Rate Schedules Compared

![Learning Rate Schedules Compared](assets/lr_schedulers_compare.png)

- **Constant LR:** No warmup at Step 1; keeps bouncing at the bottom of the loss valley.
- **Warmup + Cosine Decay:** Ramps up gently, stays fast longer in the middle, then glides smoothly to `0` so weights settle cleanly.

### 2. Model: Mistral-7B (`7.2B` Dense)

![Mistral-7B Architecture](assets/mistral_7b_architecture.png)

- **GQA (4:1):** `32` Query heads share `8` KV heads (4x smaller KV memory).
- **Sliding Window (`4,096`):** Each of the `32` stacked layers looks back `4,096` tokens, relaying context up to `131K` tokens deep.

### 3. Live NVIDIA L4 Results (`100` Unseen BoolQ Questions, LoRA `r=8`)

![BoolQ LR Experiment Results](assets/boolq_lr_results.png)

| Run | Unseen BoolQ Acc | Unseen Val Loss | Time (L4) |
|---|---:|---:|---:|
| 0. Untouched Base (`Mistral-7B-v0.1`) | 61.0% | 1.4182 | -- |
| 1. Too Slow (`1e-6` Constant) | 67.0% | 1.2943 | 45.0s |
| 2. Goldilocks Flat (`2e-4` Constant) | 80.0% | 0.4237 | 47.0s |
| 3. Goldilocks Cosine (`2e-4` Warmup + Cosine) | **83.0%** | 0.7466 | 48.0s |
| 4. Too Fast / Crash (`5e-3` Constant) | 50.0% | 1.1307 | 47.6s |

**Key Takeaways:**
- One knob (`LR`) moved the exact same `47s` L4 run from a random coin flip (`50%`, Step-2 loss spike `15.97`) to **`83%`**.
- **Warmup + Cosine** beat Flat by **`+3%`** unseen accuracy (`83%` vs `80%`), while sharper predictions raised validation loss (`0.75` vs `0.42`) on the `17` missed items — showing why both accuracy and loss matter.

### 4. Epochs Overfitting Arc (`r=8`, Cosine `2e-4`)

| Epoch | Train Loss | Unseen BoolQ Acc | Unseen Val Loss | Time |
|---:|---:|---:|---:|---:|
| **1** | 0.7702 | **89.0%** | **0.3607** | 44.8s |
| 2 | 0.2743 | 84.0% | 0.9280 | 91.4s |
| 3 | 0.0538 | 85.0% | 1.1571 | 139.4s |
| 6 | 0.0000 | 85.0% | 1.2941 | 264.5s |

### 5. LoRA Rank Sweep (`1` Epoch, Cosine `2e-4`)

| Rank | Trainable Params | Adapter (`bf16`) | Unseen BoolQ Acc | Unseen Val Loss |
|---:|---:|---:|---:|---:|
| **`r = 1`** | `425,984` | **`0.85 MB`** | **85.0%** | **0.4622** |
| `r = 8` | `3,407,872` | `6.82 MB` | 83.0% | 0.7466 |
| `r = 32` | `13,631,488` | `27.26 MB` | 80.0% | 0.5602 |

---

## For Agents

Exact setup, local unit tests, Colab GPU replication commands, and staged follow-up scripts (`gpu_epochs_rank_lab.py` and `gpu_pubmedqa_lab.py`) are documented in [AGENT_REPLICATE.md](AGENT_REPLICATE.md).
