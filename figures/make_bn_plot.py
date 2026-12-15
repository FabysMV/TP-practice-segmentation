"""Training and validation loss of the four BN / augmentation ablations of
U-Net (64, 4) (Section 'Effect of Batch Normalization').
Colour = Batch Normalization (red: without, blue: with).
Line style = data augmentation (solid: without, dashed: with)."""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [
    ("No BN, no aug", "ablations/2_UNet64-4_noBN_noAug", "#d62728", "-"),
    ("No BN, aug",    "ablations/3_UNet64-4_noBN_aug",   "#d62728", "--"),
    ("BN, no aug",    "ablations/4_UNet64-4_BN_noAug_seed42", "#1f77b4", "-"),
    ("BN, aug",       "ablations/5_UNet64-4_BN_aug_seed42",   "#1f77b4", "--"),
]
PANELS = [("(a) Training loss", "train_loss"), ("(b) Validation loss", "val_loss")]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (title, key) in zip(axes, PANELS):
    for label, folder, color, style in RUNS:
        path = os.path.join(ROOT, folder, "training_history_UNet.csv")
        values = [float(r[key]) for r in csv.DictReader(open(path))]
        ax.plot(range(len(values)), values, color=color, linestyle=style,
                marker="o", markersize=3, label=label)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("loss (BCE)")
axes[0].legend(loc="upper right", bbox_to_anchor=(1, 0.9))
fig.tight_layout()
out = os.path.join(ROOT, "figures", "bn_curves.pdf")
fig.savefig(out)
print("saved", out)
