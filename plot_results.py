"""Plot clean white-background visual results from boolq_lr_results.json."""
import json
import matplotlib.pyplot as plt

with open(r"C:\Users\vivek\.gemini\antigravity\scratch\finetuning-lr-schedulers\boolq_lr_results.json") as f:
    data = json.load(f)

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

# Panel 1: Unseen BoolQ Accuracy Bar Chart
labels = [
    "Untouched\nBase",
    "Too Slow\n(1e-6)",
    "Goldilocks\nFlat (2e-4)",
    "Goldilocks\nCosine (2e-4)",
    "Too Fast\n(5e-3 Crash)",
]
accs = [data["base"]["val_acc"]] + [r["val_acc"] for r in data["runs"]]
colors = ["#94a3b8", "#f59e0b", "#3b82f6", "#16a34a", "#dc2626"]

bars = ax1.bar(labels, accs, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)
ax1.axhline(50.0, color="#94a3b8", linestyle="--", linewidth=1.1, label="Random Coin Flip (50%)")
ax1.set_ylim(0, 100)
ax1.set_ylabel("Unseen BoolQ Accuracy (%)")
ax1.set_title("100 Unseen BoolQ Questions (Mistral-7B LoRA, NVIDIA L4)", fontweight="bold")
ax1.grid(axis="y", alpha=0.25)
ax1.legend(loc="lower right", frameon=True)
for bar, val in zip(bars, accs):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 2.2, f"{val:.0f}%", ha="center", fontweight="bold", color="#0f172a")

# Panel 2: Early Training Loss Spike (Steps 0-15)
steps = list(range(16))
ax2.plot(steps, data["runs"][0]["step_losses"][:16], label="1e-6 (Too Slow)", color="#f59e0b", linewidth=2.2)
ax2.plot(steps, data["runs"][1]["step_losses"][:16], label="2e-4 Flat", color="#3b82f6", linewidth=2.2)
ax2.plot(steps, data["runs"][2]["step_losses"][:16], label="2e-4 Warmup+Cosine", color="#16a34a", linewidth=2.5)
ax2.plot(steps, data["runs"][3]["step_losses"][:16], label="5e-3 (Crash!)", color="#dc2626", linewidth=2.4, linestyle="--")
ax2.annotate("Step 2 spike:\nloss = 15.97!", xy=(2, 15.97), xytext=(4.5, 13.5),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5),
             fontweight="bold", color="#dc2626")
ax2.set_xlabel("Training Step (First 16 Steps)")
ax2.set_ylabel("Training Loss (Lower = Better)")
ax2.set_title("First 16 Steps: Why 5e-3 Crashes Immediately", fontweight="bold")
ax2.grid(alpha=0.25)
ax2.legend(loc="upper right", frameon=True)

plt.tight_layout()
out_path = r"C:\Users\vivek\.gemini\antigravity\scratch\finetuning-lr-schedulers\boolq_lr_results.png"
plt.savefig(out_path, dpi=150, facecolor="white")
print(f"Saved {out_path}")
