"""
Day 21A — Live GPU Lab: Learning Rate Crash Test & Scheduler Race
Model:     mistralai/Mistral-7B-v0.1 (7.2B Dense, bf16 + LoRA)
Benchmark: google/boolq (Real Google Search Yes/No Reading Comprehension)

Runs 4 fast LoRA fine-tuning races on the exact same 200 train / 100 unseen val examples:
  0. Untouched Base (zero-shot baseline)
  1. Too Slow:          LR = 1e-6  (Constant)
  2. Goldilocks Flat:   LR = 2e-4  (Constant, no warmup)
  3. Goldilocks Cosine: LR = 2e-4  (10% Warmup + Cosine Decay)
  4. Too Fast / Crash:  LR = 5e-3  (Constant)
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
TRAIN_N = 200
VAL_N = 100
BATCH_SIZE = 4
NUM_EPOCHS = 1
MAX_PASSAGE_CHARS = 550


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_prompt(example: dict) -> str:
    passage = example["passage"].strip().replace("\n", " ")[:MAX_PASSAGE_CHARS]
    question = example["question"].strip()
    if not question.endswith("?"):
        question += "?"
    return f"Passage: {passage}\nQuestion: {question}\nAnswer (Yes or No):"


def load_balanced_boolq(split: str, n: int, seed: int) -> list[dict]:
    ds = load_dataset("google/boolq", split=split)
    yes_rows = [row for row in ds if row["answer"] is True]
    no_rows = [row for row in ds if row["answer"] is False]
    rng = random.Random(seed)
    rng.shuffle(yes_rows)
    rng.shuffle(no_rows)
    half = n // 2
    picked = yes_rows[:half] + no_rows[:half]
    rng.shuffle(picked)
    return picked


def get_lr(step: int, total_steps: int, peak_lr: float, schedule: str) -> float:
    if schedule == "constant":
        return peak_lr
    warmup_steps = max(1, int(0.10 * total_steps))
    if step < warmup_steps:
        return peak_lr * ((step + 1) / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_boolq(model, tokenizer, val_data, yes_id: int, no_id: int) -> dict:
    model.eval()
    correct = 0
    total_loss = 0.0
    valid_count = 0

    for row in val_data:
        prompt = format_prompt(row)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        logits = model(**inputs).logits[0, -1, :]  # next-token logits after "Answer (Yes or No):"
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            continue

        target_id = yes_id if row["answer"] else no_id
        loss = F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([target_id], device=model.device))
        total_loss += loss.item()
        valid_count += 1

        pred_yes = logits[yes_id].item() > logits[no_id].item()
        if pred_yes == bool(row["answer"]):
            correct += 1

    acc = 100.0 * correct / len(val_data)
    avg_loss = total_loss / max(1, valid_count) if valid_count > 0 else float("nan")
    return {"val_acc": round(acc, 2), "val_loss": round(avg_loss, 4), "nan_examples": len(val_data) - valid_count}


def prepare_batch(batch_rows, tokenizer, device):
    """Prompt-masked batch: -100 on all prompt tokens, real token ID on ' Yes'/' No'."""
    input_ids_list = []
    labels_list = []

    for row in batch_rows:
        prompt = format_prompt(row)
        answer_str = " Yes" if row["answer"] else " No"
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        ans_ids = tokenizer.encode(answer_str, add_special_tokens=False)

        ids = prompt_ids + ans_ids
        labels = [-100] * len(prompt_ids) + ans_ids
        input_ids_list.append(ids)
        labels_list.append(labels)

    max_len = max(len(x) for x in input_ids_list)
    pad_id = tokenizer.pad_token_id
    padded_ids = []
    padded_labels = []
    attn_masks = []

    for ids, labs in zip(input_ids_list, labels_list):
        pad_n = max_len - len(ids)
        padded_ids.append(ids + [pad_id] * pad_n)
        padded_labels.append(labs + [-100] * pad_n)
        attn_masks.append([1] * len(ids) + [0] * pad_n)

    return (
        torch.tensor(padded_ids, dtype=torch.long, device=device),
        torch.tensor(attn_masks, dtype=torch.long, device=device),
        torch.tensor(padded_labels, dtype=torch.long, device=device),
    )


def run_lora_experiment(base_model, tokenizer, train_data, val_data, yes_id, no_id, name, peak_lr, schedule):
    print(f"\n=== Running: {name} (peak_lr={peak_lr}, schedule={schedule}) ===")
    set_seed(SEED)
    t0 = time.time()

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01)
    total_steps = (len(train_data) // BATCH_SIZE) * NUM_EPOCHS

    step_losses = []
    step_lrs = []
    step = 0

    for epoch in range(NUM_EPOCHS):
        for i in range(0, len(train_data), BATCH_SIZE):
            batch_rows = train_data[i : i + BATCH_SIZE]
            if len(batch_rows) < BATCH_SIZE:
                continue

            cur_lr = get_lr(step, total_steps, peak_lr, schedule)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            input_ids, attn_mask, labels = prepare_batch(batch_rows, tokenizer, model.device)
            optimizer.zero_grad()
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = out.loss
            loss_val = float(loss.item())

            if math.isnan(loss_val) or math.isinf(loss_val):
                step_losses.append(None)
                step_lrs.append(cur_lr)
                print(f"  step {step:02d} | lr={cur_lr:.2e} | LOSS EXPLODED (NaN/Inf)!")
                step += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step_losses.append(round(loss_val, 4))
            step_lrs.append(cur_lr)
            if step % 10 == 0 or step == total_steps - 1:
                print(f"  step {step:02d}/{total_steps-1} | lr={cur_lr:.2e} | train_loss={loss_val:.4f}")
            step += 1

    eval_res = evaluate_boolq(model, tokenizer, val_data, yes_id, no_id)
    elapsed = round(time.time() - t0, 1)
    print(f"  --> Done in {elapsed}s | Unseen BoolQ Acc: {eval_res['val_acc']}% | Unseen Val Loss: {eval_res['val_loss']}")

    # Unload LoRA adapter cleanly so base_model stays untouched for the next run
    model.unload()
    del model, optimizer
    torch.cuda.empty_cache()

    return {
        "name": name,
        "peak_lr": peak_lr,
        "schedule": schedule,
        "elapsed_s": elapsed,
        "val_acc": eval_res["val_acc"],
        "val_loss": eval_res["val_loss"],
        "nan_examples": eval_res["nan_examples"],
        "step_losses": step_losses,
        "step_lrs": step_lrs,
    }


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    set_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[-1]
    print(f"Answer token IDs -> ' Yes': {yes_id} ({tokenizer.decode([yes_id])!r}), ' No': {no_id} ({tokenizer.decode([no_id])!r})")

    train_data = load_balanced_boolq("train", TRAIN_N, SEED)
    val_data = load_balanced_boolq("validation", VAL_N, SEED + 1)
    print(f"Loaded BoolQ: {len(train_data)} train (50/50), {len(val_data)} strictly unseen val (50/50)")

    print(f"Loading {MODEL_ID} in bf16...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    print(f"Model loaded! Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    print("\n=== Evaluating Untouched Base (Zero-Shot) ===")
    base_res = evaluate_boolq(base_model, tokenizer, val_data, yes_id, no_id)
    print(f"  --> Base Unseen BoolQ Acc: {base_res['val_acc']}% | Val Loss: {base_res['val_loss']}")

    runs = [
        ("Too Slow (1e-6 Constant)", 1e-6, "constant"),
        ("Goldilocks Flat (2e-4 Constant)", 2e-4, "constant"),
        ("Goldilocks Cosine (2e-4 Warmup+Cosine)", 2e-4, "cosine"),
        ("Too Fast / Crash (5e-3 Constant)", 5e-3, "constant"),
    ]

    results = {
        "model": MODEL_ID,
        "benchmark": "google/boolq",
        "gpu": torch.cuda.get_device_name(0),
        "train_n": TRAIN_N,
        "val_n": VAL_N,
        "base": base_res,
        "runs": [],
    }

    for name, lr, sched in runs:
        res = run_lora_experiment(base_model, tokenizer, train_data, val_data, yes_id, no_id, name, lr, sched)
        results["runs"].append(res)

    with open("boolq_lr_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n================ FINAL SUMMARY (100 Unseen BoolQ) ================")
    print(f"{'Run':<40} | {'Val Acc':>8} | {'Val Loss':>9} | {'Time':>6}")
    print("-" * 72)
    print(f"{'0. Untouched Base':<40} | {base_res['val_acc']:>7.1f}% | {base_res['val_loss']:>9.4f} | {'--':>6}")
    for r in results["runs"]:
        print(f"{r['name']:<40} | {r['val_acc']:>7.1f}% | {r['val_loss']:>9.4f} | {r['elapsed_s']:>5.1f}s")
    print("Saved boolq_lr_results.json!")


if __name__ == "__main__":
    main()
