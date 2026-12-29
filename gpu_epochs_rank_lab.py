"""
Day 21B — Follow-Up GPU Labs on NVIDIA L4 (Mistral-7B-v0.1 + BoolQ)
  Lab A: Epochs Overfitting Arc (1, 2, 3, 6 epochs in one continuous run)
  Lab B: LoRA Rank Sweep (r=1 vs r=8 vs r=32, 1 epoch, Warmup+Cosine 2e-4)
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
PEAK_LR = 2e-4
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


def cosine_lr(step: int, total_steps: int, peak_lr: float) -> float:
    warmup = max(1, int(0.10 * total_steps))
    if step < warmup:
        return peak_lr * ((step + 1) / warmup)
    progress = min(max((step - warmup) / max(1, total_steps - warmup), 0.0), 1.0)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_boolq(model, tokenizer, val_data, yes_id: int, no_id: int) -> dict:
    model.eval()
    correct = 0
    total_loss = 0.0
    for row in val_data:
        inputs = tokenizer(format_prompt(row), return_tensors="pt").to(model.device)
        logits = model(**inputs).logits[0, -1, :]
        target_id = yes_id if row["answer"] else no_id
        total_loss += F.cross_entropy(logits.float().unsqueeze(0), torch.tensor([target_id], device=model.device)).item()
        if (logits[yes_id].item() > logits[no_id].item()) == bool(row["answer"]):
            correct += 1
    model.train()
    return {"val_acc": round(100.0 * correct / len(val_data), 2), "val_loss": round(total_loss / len(val_data), 4)}


def prepare_batch(batch_rows, tokenizer, device):
    input_ids_list, labels_list = [], []
    for row in batch_rows:
        prompt_ids = tokenizer.encode(format_prompt(row), add_special_tokens=True)
        ans_ids = tokenizer.encode(" Yes" if row["answer"] else " No", add_special_tokens=False)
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


def run_epochs_arc(base_model, tokenizer, train_data, val_data, yes_id, no_id):
    print("\n=== LAB A: Epochs Overfitting Arc (1 -> 2 -> 3 -> 6 epochs, r=8) ===")
    set_seed(SEED)
    t0 = time.time()
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base_model, cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    max_epochs = 6
    steps_per_epoch = len(train_data) // BATCH_SIZE
    total_steps = steps_per_epoch * max_epochs
    step = 0
    checkpoints = []

    for ep in range(1, max_epochs + 1):
        rng = random.Random(SEED + ep)
        shuffled = list(train_data)
        rng.shuffle(shuffled)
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

        avg_train_loss = round(sum(ep_losses) / len(ep_losses), 4)
        if ep in (1, 2, 3, 6):
            ev = evaluate_boolq(model, tokenizer, val_data, yes_id, no_id)
            row = {"epoch": ep, "train_loss": avg_train_loss, "val_acc": ev["val_acc"], "val_loss": ev["val_loss"], "elapsed_s": round(time.time() - t0, 1)}
            checkpoints.append(row)
            print(f"  Epoch {ep} | train_loss={avg_train_loss:.4f} | val_acc={ev['val_acc']}% | val_loss={ev['val_loss']:.4f} ({row['elapsed_s']}s)")

    model.unload()
    del model, optimizer
    torch.cuda.empty_cache()
    return checkpoints


def run_rank_sweep(base_model, tokenizer, train_data, val_data, yes_id, no_id):
    print("\n=== LAB B: LoRA Rank Sweep (r=1 vs r=8 vs r=32, 1 epoch, Cosine 2e-4) ===")
    ranks = [1, 8, 32]
    out = []
    for r in ranks:
        set_seed(SEED)
        t0 = time.time()
        cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(base_model, cfg)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False
        model.train()

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
        total_steps = len(train_data) // BATCH_SIZE
        step = 0
        losses = []

        for i in range(0, len(train_data), BATCH_SIZE):
            batch = train_data[i : i + BATCH_SIZE]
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
            losses.append(loss.item())
            step += 1

        ev = evaluate_boolq(model, tokenizer, val_data, yes_id, no_id)
        elapsed = round(time.time() - t0, 1)
        rec = {
            "rank": r,
            "alpha": 2 * r,
            "trainable_params": trainable,
            "adapter_mb_bf16": round(trainable * 2 / 1e6, 2),
            "train_loss": round(sum(losses) / len(losses), 4),
            "val_acc": ev["val_acc"],
            "val_loss": ev["val_loss"],
            "elapsed_s": elapsed,
        }
        out.append(rec)
        print(f"  r={r:2d} | params={trainable:,} ({rec['adapter_mb_bf16']} MB) | val_acc={ev['val_acc']}% | val_loss={ev['val_loss']:.4f} | {elapsed}s")

        model.unload()
        del model, optimizer
        torch.cuda.empty_cache()
    return out


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    yes_id = tokenizer.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tokenizer.encode(" No", add_special_tokens=False)[-1]

    train_data = load_balanced_boolq("train", TRAIN_N, SEED)
    val_data = load_balanced_boolq("validation", VAL_N, SEED + 1)

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    epochs_res = run_epochs_arc(base_model, tokenizer, train_data, val_data, yes_id, no_id)
    rank_res = run_rank_sweep(base_model, tokenizer, train_data, val_data, yes_id, no_id)

    results = {"model": MODEL_ID, "benchmark": "google/boolq", "gpu": torch.cuda.get_device_name(0), "epochs_arc": epochs_res, "rank_sweep": rank_res}
    with open("epochs_rank_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved epochs_rank_results.json!")


if __name__ == "__main__":
    main()
