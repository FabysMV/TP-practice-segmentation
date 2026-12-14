"""Side-by-side convergence curves of U-Net (32, 3) with the frame-level and
video-level splits (Section 'Effect of data leakage'). Same y-axis and colours
in both panels so that the train/test gap can be compared directly."""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [
    ("(a) Frame-level split", "ablations/1_frameSplit_noBN/output_UNet_32_3/training_history_UNet.csv"),
    ("(b) Video-level split", "output_UNet_32_3_aug_seed1/training_history_UNet.csv"),
]
COLORS = {"train_loss": "#d62728", "val_loss": "#1f77b4", "test_loss": "#9467bd"}
LABELS = {"train_loss": "train loss", "val_loss": "val loss", "test_loss": "test loss"}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (title, path) in zip(axes, RUNS):
    rows = list(csv.DictReader(open(os.path.join(ROOT, path))))
    epochs = range(len(rows))
    for key in ("train_loss", "val_loss", "test_loss"):
        if key in rows[0]:
            ax.plot(epochs, [float(r[key]) for r in rows], marker="o", markersize=3,
                    color=COLORS[key], label=LABELS[key])
    if "val_loss" in rows[0]:
        val = [float(r["val_loss"]) for r in rows]
        best = val.index(min(val))
        ax.axvline(best, color="gray", linestyle="--", linewidth=1,
                   label=f"best epoch ({best})")
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel("loss (BCE)")
fig.tight_layout()
out = os.path.join(ROOT, "figures", "leakage_curves.pdf")
fig.savefig(out)
print("saved", out)
