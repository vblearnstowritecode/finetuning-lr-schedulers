"""
Day 21A — Learning Rate Schedulers From Scratch (Pure Python)
Simple, readable implementations of Constant, Warmup+Linear, and Warmup+Cosine
schedules, tested locally before running Mistral-7B on BoolQ.
"""

import math


def constant_lr(step: int, total_steps: int, peak_lr: float) -> float:
    """Flat learning rate from step 0 to total_steps."""
    return peak_lr


def warmup_linear_lr(
    step: int, total_steps: int, warmup_steps: int, peak_lr: float
) -> float:
    """Linearly ramp up during warmup, then drop in a straight line to 0."""
    if step < warmup_steps and warmup_steps > 0:
        return peak_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * (1.0 - progress)


def warmup_cosine_lr(
    step: int, total_steps: int, warmup_steps: int, peak_lr: float
) -> float:
    """Linearly ramp up during warmup, then curve smoothly down to 0 via cosine."""
    if step < warmup_steps and warmup_steps > 0:
        return peak_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_tests() -> None:
    total = 100
    warmup = 10
    peak = 2e-4

    # 1. Constant stays flat everywhere
    for s in [0, 1, 10, 55, 100]:
        assert constant_lr(s, total, peak) == peak

    # 2. Warmup starts at 0 and reaches exact peak at step == warmup_steps
    assert warmup_linear_lr(0, total, warmup, peak) == 0.0
    assert warmup_cosine_lr(0, total, warmup, peak) == 0.0
    assert abs(warmup_linear_lr(warmup, total, warmup, peak) - peak) < 1e-12
    assert abs(warmup_cosine_lr(warmup, total, warmup, peak) - peak) < 1e-12

    # 3. Halfway through decay (step 55), both Linear and Cosine hit exact 50% of peak
    mid = (warmup + total) // 2  # 55
    assert abs(warmup_linear_lr(mid, total, warmup, peak) - 0.5 * peak) < 1e-12
    assert abs(warmup_cosine_lr(mid, total, warmup, peak) - 0.5 * peak) < 1e-12

    # 4. Cosine stays HIGHER than Linear early (more fast learning)
    #    and LOWER than Linear late (gentler landing)
    early_step = 30
    late_step = 85
    assert warmup_cosine_lr(early_step, total, warmup, peak) > warmup_linear_lr(
        early_step, total, warmup, peak
    )
    assert warmup_cosine_lr(late_step, total, warmup, peak) < warmup_linear_lr(
        late_step, total, warmup, peak
    )

    # 5. Both land cleanly at 0.0 at total_steps
    assert abs(warmup_linear_lr(total, total, warmup, peak)) < 1e-12
    assert abs(warmup_cosine_lr(total, total, warmup, peak)) < 1e-12

    # 6. Print a tiny 5-row comparison table so we can eyeball the numbers
    print("All 5 scheduler unit tests PASSED!")
    print(f"\n{'Step':>4} | {'Constant':>10} | {'Linear':>10} | {'Cosine':>10}")
    print("-" * 44)
    for s in [0, 5, 10, 30, 55, 85, 100]:
        c = constant_lr(s, total, peak)
        l = warmup_linear_lr(s, total, warmup, peak)
        cos = warmup_cosine_lr(s, total, warmup, peak)
        print(f"{s:4d} | {c:10.6f} | {l:10.6f} | {cos:10.6f}")


if __name__ == "__main__":
    run_tests()
