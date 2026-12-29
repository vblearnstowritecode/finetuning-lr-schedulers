"""
Day 21C — Live Domain Fine-Tuning Lab on NVIDIA L4
Model:     mistralai/Mistral-7B-v0.1 (7.2B Dense, bf16 + LoRA r=8)
Benchmark: qiaojin/PubMedQA (pqa_labeled — 1,000 doctor-labeled clinical papers)
Task:      3-way clinical verdict (Yes / No / Maybe)
"""

import json
import math
import random
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "mistralai/Mistral-7B-v0.1"
SEED = 42
TRAIN_N = 250
VAL_N = 100
BATCH_SIZE = 4
PEAK_LR = 2e-4
MAX_ABSTRACT_CHARS = 700

LABEL_MAP = {"yes": " Yes", "no": " No", "maybe": " Maybe"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_prompt(row: dict) -> str:
    ctx = row["context"]
    abstract = " ".join(ctx["contexts"]) if isinstance(ctx, dict) else str(ctx)
    abstract = abstract.strip().replace("\n", " ")[:MAX_ABSTRACT_CHARS]
    question = row["question"].strip()
    return f"Abstract: {abstract}\nQuestion: {question}\nVerdict (Yes, No, or Maybe):"


def cosine_lr(step: int, total_steps: int, peak_lr: float) -> float:
    warmup = max(1, int(0.10 * total_steps))
    if step < warmup:
        return peak_lr * ((step + 1) / warmup)
    progress = min(max((step - warmup) / max(1, total_steps - warmup), 0.0), 1.0)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_pubmedqa(model, tokenizer, val_data, class_ids: dict) -> dict:
    model.eval()
    correct = 0
    total_loss = 0.0
    per_class = {k: {"correct": 0, "total": 0} for k in ("yes", "no", "maybe")}

    for row in val_data:
        gold = row["final_decision"].strip().lower()
        inputs = tokenizer(format_prompt(row), return_tensors="pt").to(model.device)
        logits = model(**inputs).logits[0, -1, :]

        target_id = class_ids[gold]
        total_loss += F.cross_entropy(
            logits.float().unsqueeze(0), torch.tensor([target_id], device=model.device)
        ).item()

        scores = {k: logits[tid].item() for k, tid in class_ids.items()}
        pred = max(scores, key=scores.get)
        per_class[gold]["total"] += 1
        if pred == gold:
            correct += 1
            per_class[gold]["correct"] += 1

    model.train()
    class_acc = {
        k: round(100.0 * v["correct"] / max(1, v["total"]), 1) for k, v in per_class.items()
    }
    return {
        "val_acc": round(100.0 * correct / len(val_data), 2),
        "val_loss": round(total_loss / len(val_data), 4),
        "per_class_acc": class_acc,
        "per_class_counts": {k: v["total"] for k, v in per_class.items()},
    }


def prepare_batch(batch_rows, tokenizer, device):
    input_ids_list, labels_list = [], []
    for row in batch_rows:
        gold = row["final_decision"].strip().lower()
        prompt_ids = tokenizer.encode(format_prompt(row), add_special_tokens=True)
        ans_ids = tokenizer.encode(LABEL_MAP[gold], add_special_tokens=False)
        input_ids_list.append(prompt_ids + ans_ids)
        labels_list.append([-100] * len(prompt_ids) + ans_ids)

    max_len = max(len(x) for x in input_ids_list)
    pad_id = tokenizer.pad_token_id
    p_ids, p_labs, masks = [], [], []
    for ids, labs in zip(input_ids_list, labels_list):
        pad_n = max_len - len(ids)
        p_ids.append(ids + [pad_id] * pad_n)
        p_labs.append(labs + [-100] * pad_n)
        masks.append([1] * len(ids) + [0] * pad_n)
    return (
        torch.tensor(p_ids, dtype=torch.long, device=device),
        torch.tensor(masks, dtype=torch.long, device=device),
        torch.tensor(p_labs, dtype=torch.long, device=device),
    )


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    class_ids = {k: tokenizer.encode(v, add_special_tokens=False)[-1] for k, v in LABEL_MAP.items()}
    print("Class token IDs:", {k: (tid, tokenizer.decode([tid])) for k, tid in class_ids.items()})

    ds = list(load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train"))
    rng = random.Random(SEED)
    rng.shuffle(ds)
    train_data = ds[:TRAIN_N]
    val_data = ds[TRAIN_N : TRAIN_N + VAL_N]
    print(f"Loaded PubMedQA (pqa_labeled): {len(train_data)} train, {len(val_data)} strictly unseen val")

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")

    print("\n=== 0. Untouched Base (Zero-Shot PubMedQA) ===")
    base_res = evaluate_pubmedqa(base_model, tokenizer, val_data, class_ids)
    print(f"  Base Acc: {base_res['val_acc']}% | Loss: {base_res['val_loss']} | Per-class: {base_res['per_class_acc']}")

    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base_model, cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    max_epochs = 3
    steps_per_epoch = len(train_data) // BATCH_SIZE
    total_steps = steps_per_epoch * max_epochs
    step = 0
    t0 = time.time()
    checkpoints = []

    print("\n=== Training LoRA r=8 (Cosine 2e-4, 3 Epochs) on PubMedQA ===")
    for ep in range(1, max_epochs + 1):
        rng_ep = random.Random(SEED + ep)
        shuffled = list(train_data)
        rng_ep.shuffle(shuffled)
        ep_losses = []
        for i in range(0, len(shuffled), BATCH_SIZE):
            batch = shuffled[i : i + BATCH_SIZE]
            if len(batch) < BATCH_SIZE:
                continue
            cur_lr = cosine_lr(step, total_steps, PEAK_LR)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            ids, mask, labs = prepare_batch(batch, tokenizer, model.device)
            optimizer.zero_grad()
            loss = model(input_ids=ids, attention_mask=mask, labels=labs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_losses.append(loss.item())
            step += 1

        ev = evaluate_pubmedqa(model, tokenizer, val_data, class_ids)
        rec = {
            "epoch": ep,
            "train_loss": round(sum(ep_losses) / len(ep_losses), 4),
            "val_acc": ev["val_acc"],
            "val_loss": ev["val_loss"],
            "per_class_acc": ev["per_class_acc"],
            "elapsed_s": round(time.time() - t0, 1),
        }
        checkpoints.append(rec)
        print(f"  Epoch {ep} | train_loss={rec['train_loss']:.4f} | val_acc={rec['val_acc']}% | val_loss={rec['val_loss']:.4f} | per_class={rec['per_class_acc']} ({rec['elapsed_s']}s)")

    results = {"model": MODEL_ID, "benchmark": "qiaojin/PubMedQA (pqa_labeled)", "gpu": torch.cuda.get_device_name(0), "base": base_res, "checkpoints": checkpoints}
    with open("pubmedqa_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved pubmedqa_results.json!")


if __name__ == "__main__":
    main()
