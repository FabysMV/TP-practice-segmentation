"""Side-by-side convergence curves of U-Net (64, 4) with BN, seed 42, without and
with data augmentation (Section 'Effect of data augmentation'). Same y-axis and
colours in both panels. The y-axis is clipped at 0.6: the test-loss spike of the
run with augmentation (epoch 17) is marked with an arrow."""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [
    ("(a) Without augmentation", "ablations/4_UNet64-4_BN_noAug_seed42/training_history_UNet.csv"),
    ("(b) With augmentation", "ablations/5_UNet64-4_BN_aug_seed42/training_history_UNet.csv"),
]
COLORS = {"train_loss": "#d62728", "val_loss": "#1f77b4", "test_loss": "#9467bd"}
LABELS = {"train_loss": "train loss", "val_loss": "val loss", "test_loss": "test loss"}
YMAX = 0.6

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (title, path) in zip(axes, RUNS):
    rows = list(csv.DictReader(open(os.path.join(ROOT, path))))
    epochs = range(len(rows))
    for key in ("train_loss", "val_loss", "test_loss"):
        ax.plot(epochs, [float(r[key]) for r in rows], marker="o", markersize=3,
                color=COLORS[key], label=LABELS[key])
    val = [float(r["val_loss"]) for r in rows]
    best = val.index(min(val))
    ax.axvline(best, color="gray", linestyle="--", linewidth=1, label="best epoch (lowest val loss)")
    # mark values outside the plotted range
    for i, r in enumerate(rows):
        t = float(r["test_loss"])
        if t > YMAX:
            ax.annotate(f"test loss {t:.2f}", xy=(i, YMAX * 0.98), xytext=(i - 9, YMAX * 0.9),
                        arrowprops=dict(arrowstyle="->", color=COLORS["test_loss"]),
                        color=COLORS["test_loss"], fontsize=8)
    ax.set_ylim(0, YMAX)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("loss (BCE)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
out = os.path.join(ROOT, "figures", "aug_curves.pdf")
fig.savefig(out)
print("saved", out)
