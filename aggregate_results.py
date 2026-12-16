# Recopila los resultados por semilla de UNet y HourGlass y genera
# tablas y graficas con media y desviacion estandar en results_plots/
# (incluidas loss_curves_HourGlass.png y loss_curves_UNet.png, usadas en el informe).
#
# Uso:  python aggregate_results.py
#
# Lee las carpetas output_{red}_{features}_{depth}_aug_seed{n}/:
#   training_history_{red}.csv  -> train_loss, val_loss, test_loss por epoca
#   test_metrics.txt            -> IoU y Dice medios (lo escribe predict.py)
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_plots")
EXPECTED_SEEDS = 3
# 0 = desviacion estandar poblacional (igual que run_exp.py), 1 = muestral
DDOF = 0

FOLDER_RE = re.compile(r"^output_(UNet|HourGlass)_(\d+)_(\d+)_aug_seed(\d+)$")
COLORS = {"UNet": "#2a78d6", "HourGlass": "#eb6834"}
LOSSES = {"train_loss": "Train loss", "val_loss": "Validation loss", "test_loss": "Test loss"}
KEYS = ["model", "features", "depth"]


def read_metrics(folder):
    """IoU y Dice medios de test_metrics.txt (NaN si no existe)."""
    path = os.path.join(folder, "test_metrics.txt")
    if not os.path.exists(path):
        return np.nan, np.nan
    with open(path) as f:
        text = f.read()
    iou = float(re.search(r"Mean IoU\s*:\s*([\d.]+)", text).group(1))
    dice = float(re.search(r"Mean Dice\s*:\s*([\d.]+)", text).group(1))
    return iou, dice


def load_runs():
    """Devuelve (historial por epoca, resumen por semilla)."""
    histories, seeds = [], []
    for folder in sorted(glob.glob(os.path.join(ROOT, "output_*"))):
        m = FOLDER_RE.match(os.path.basename(folder))
        if not m:
            continue
        model, features, depth, seed = m[1], int(m[2]), int(m[3]), int(m[4])
        csv = os.path.join(folder, f"training_history_{model}.csv")
        if not os.path.exists(csv):
            print(f"[WARN] falta {csv}")
            continue
        h = pd.read_csv(csv)
        info = dict(model=model, features=features, depth=depth, seed=seed)
        histories.append(h.assign(epoch=np.arange(len(h)), **info))

        # la "mejor epoca" es la de menor val loss (la del best_model.pth)
        best = int(h["val_loss"].idxmin())
        iou, dice = read_metrics(folder)
        seeds.append(dict(**info, epochs=len(h), best_epoch=best,
                          **{k: h.loc[best, k] for k in LOSSES},
                          iou=iou, dice=dice))
    if not seeds:
        raise SystemExit(f"No se encontraron carpetas output_*_aug_seed* en {ROOT}")
    return pd.concat(histories, ignore_index=True), pd.DataFrame(seeds)


def mean_std(df, by, columns):
    """Media y desviacion estandar de `columns` agrupando por `by`."""
    g = df.groupby(by)[columns]
    return pd.concat([g.mean().add_suffix("_mean"), g.std(ddof=DDOF).add_suffix("_std")],
                     axis=1).reset_index()


def configurations(df):
    """Lista ordenada de (features, depth) presentes."""
    return sorted(set(zip(df["features"], df["depth"])))


def plot_curves(curves):
    """Filas: train / val / test loss. Columnas: configuracion (features, depth)."""
    configs = configurations(curves)
    fig, axes = plt.subplots(len(LOSSES), len(configs), figsize=(4 * len(configs), 9),
                             sharex=True, sharey="row", squeeze=False)
    for col, (features, depth) in enumerate(configs):
        for row, (loss, label) in enumerate(LOSSES.items()):
            ax = axes[row, col]
            for model, color in COLORS.items():
                d = curves[(curves.model == model) & (curves.features == features)
                           & (curves.depth == depth)]
                if d.empty:
                    continue
                mean, std = d[f"{loss}_mean"], d[f"{loss}_std"]
                ax.plot(d.epoch, mean, color=color, linewidth=2, label=model)
                ax.fill_between(d.epoch, mean - std, mean + std, color=color,
                                alpha=0.2, linewidth=0)
            ax.grid(color="#e5e5e5", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(f"features={features}, depth={depth}")
            if col == 0:
                ax.set_ylabel(f"{label} (BCE)")
            if row == len(LOSSES) - 1:
                ax.set_xlabel("epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.text(0.5, 0.005, "Line: mean over seeds. Band: ±1 standard deviation.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(os.path.join(OUT, "loss_curves_mean_std.png"), dpi=200)
    plt.close(fig)


LOSS_COLORS = {"train_loss": "#2a78d6", "val_loss": "#eb6834", "test_loss": "#4a3aa8"}


def plot_model_curves(curves):
    """Una figura por red (figuras del informe): train / val / test loss por configuracion."""
    configs = configurations(curves)
    # mismo eje Y para las dos redes, para poder compararlas
    ymax = max((curves[f"{k}_mean"] + curves[f"{k}_std"]).max() for k in LOSSES) * 1.05
    for model in COLORS:
        dm = curves[curves.model == model]
        if dm.empty:
            continue
        fig, axes = plt.subplots(1, len(configs), figsize=(4.5 * len(configs), 4.2),
                                 sharey=True, squeeze=False)
        for col, (features, depth) in enumerate(configs):
            ax = axes[0, col]
            d = dm[(dm.features == features) & (dm.depth == depth)]
            for loss, label in LOSSES.items():
                mean, std = d[f"{loss}_mean"], d[f"{loss}_std"]
                ax.plot(d.epoch, mean, color=LOSS_COLORS[loss], linewidth=2, label=label)
                ax.fill_between(d.epoch, mean - std, mean + std, color=LOSS_COLORS[loss],
                                alpha=0.2, linewidth=0)
            ax.set_title(f"features={features}, depth={depth}")
            ax.set_xlabel("epoch")
            ax.set_ylim(0, ymax)
            ax.grid(color="#e5e5e5", linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].set_ylabel("loss (BCE)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
        fig.text(0.01, 0.97, model, fontweight="bold", fontsize=12, va="top")
        fig.text(0.5, 0.01, "Line: mean over seeds. Band: ±1 standard deviation.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 0.88))
        fig.savefig(os.path.join(OUT, f"loss_curves_{model}.png"), dpi=200)
        plt.close(fig)


def plot_metrics(seeds, summary):
    """IoU y Dice en test: media ± std y el valor de cada semilla."""
    configs = configurations(summary)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    offsets = {"UNet": -0.15, "HourGlass": 0.15}
    for ax, (metric, title) in zip(axes, [("iou", "Test IoU"), ("dice", "Test Dice")]):
        for model, color in COLORS.items():
            for i, (features, depth) in enumerate(configs):
                sel = (summary.model == model) & (summary.features == features) & (summary.depth == depth)
                if not sel.any():
                    continue
                row = summary[sel].iloc[0]
                x = i + offsets[model]
                runs = seeds[(seeds.model == model) & (seeds.features == features)
                             & (seeds.depth == depth)][metric]
                ax.scatter([x - 0.06] * len(runs), runs, s=14, color=color, alpha=0.45)
                ax.errorbar(x, row[f"{metric}_mean"], yerr=row[f"{metric}_std"], fmt="o",
                            color=color, markersize=8, capsize=4, linewidth=2,
                            label=model if i == 0 else None)
                ax.annotate(f"{row[f'{metric}_mean']:.3f}", (x, row[f"{metric}_mean"]),
                            textcoords="offset points", xytext=(6, -3), fontsize=8)
        ax.set_xticks(range(len(configs)), [f"({f}, {d})" for f, d in configs])
        ax.set_xlim(-0.5, len(configs) - 0.4)
        ax.set_xlabel("(features, depth)")
        ax.set_title(title)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.text(0.5, 0.01, "Large dot: mean over seeds. Bar: ±1 standard deviation. Small dots: each seed.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(os.path.join(OUT, "test_iou_dice_mean_std.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    history, seeds = load_runs()

    counts = seeds.groupby(KEYS).size()
    for key, n in counts[counts != EXPECTED_SEEDS].items():
        print(f"[WARN] {key}: {n} semillas (se esperaban {EXPECTED_SEEDS})")

    curves = mean_std(history, KEYS + ["epoch"], list(LOSSES))
    summary = mean_std(seeds, KEYS, list(LOSSES) + ["iou", "dice"])

    seeds.sort_values(KEYS + ["seed"]).to_csv(os.path.join(OUT, "results_per_seed.csv"), index=False)
    curves.to_csv(os.path.join(OUT, "curves_mean_std.csv"), index=False)
    summary.to_csv(os.path.join(OUT, "summary_mean_std.csv"), index=False)

    plot_curves(curves)
    plot_model_curves(curves)
    plot_metrics(seeds, summary)

    print(summary.to_string(index=False, float_format="%.4f"))
    print(f"\n{len(seeds)} corridas procesadas. Resultados en {OUT}")


if __name__ == "__main__":
    main()
