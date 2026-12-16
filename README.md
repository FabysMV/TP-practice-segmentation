Practical Work on Segmentation - HourGlass vs U-Net
===================================================

Fabiola Muñoz Vera, Pau Gálvez Reina

Binary person/background segmentation on TikTok dance sequences with two
encoder-decoder architectures: HourGlass (no skip connections) and U-Net (with
skip connections). The report is `main.pdf`; in the submission it is next to
the `src/` folder, which contains everything else (this README included).
All the commands below are run from `src/`.

## Contents

| Path | Description |
|---|---|
| `model/config.py` | Hyperparameters and paths (dataset path, splits, epochs, learning rate, ...) |
| `model/dataset.py` | Dataset class and data augmentation |
| `model/network.py` | `Block` (conv-BN-ReLU), `SimpleConv`, `HourGlass`, `UNet` |
| `train.py` | Trains one model and saves the best checkpoint (by validation loss) |
| `predict.py` | Evaluates a trained model on the test set (IoU, Dice) and saves example predictions |
| `run_exp.py` | Runs every configuration of the report (6 configurations x 3 seeds) |
| `aggregate_results.py` | Mean and standard deviation over the seeds: tables and loss/metric plots in `results_plots/` |
| `figures/` | Scripts (`make_leakage_plot.py`, `make_bn_plot.py`, `make_aug_plot.py`) and PDFs of the ablation figures |
| `output_<Model>_<features>_<depth>_aug_seed<N>/` | Results of each run: training history, test metrics, plots |
| `output_SimpleConv_64_4_aug_seed1/` | Single run of the template network (SimpleConv), used as a baseline |
| `ablations/` | Runs of the ablation studies (data leakage, Batch Normalization, data augmentation); see `ablations/README.txt` |
| `results_plots/` | Output of `aggregate_results.py` |
| `dataset_stats.py` | Prints the dataset statistics (videos, frames, resolution, masks) and saves the figures in `dataset_stats/` |
| `dataset_stats/` | Output of `dataset_stats.py` |
| `logs/` | Training and evaluation logs of `run_exp.py`, and `summary.txt` (mean and standard deviation over the 3 seeds) |

Only the checkpoints listed in "Provided weights" are included; the other runs
contain their results but not their weights.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.12 on the Ensimag GPU cluster. A GPU is used automatically
if available.

**Dataset.** The code expects the dataset at `/matieres/5MMVORF/04-dataset`
(`images/` and `masks/`, files named `<video>_<frame>.png`), as on the Ensimag
machines. To use another location, change `BASE_PATH` in `model/config.py`.

## Provided weights

We provide the weights of one run of each architecture, with the best
configuration of the report (64 base features, depth 4, seed 1):

| Model | Checkpoint | Test IoU | Test Dice |
|---|---|---|---|
| HourGlass (64, 4) | `output_HourGlass_64_4_aug_seed1/best_model.pth` | 0.824 | 0.899 |
| U-Net (64, 4) | `output_UNet_64_4_aug_seed1/best_model.pth` | 0.802 | 0.883 |

To evaluate them:

```bash
python3 predict.py --model hourglass --features 64 --depth 4 --seed 1
python3 predict.py --model unet      --features 64 --depth 4 --seed 1
```

This writes `test_metrics.txt` (mean IoU and Dice, and per-video results) and
10 example predictions to the same folder.

Notes:
- The checkpoints store the whole model object (`torch.save(model)`), so they
  must be loaded with the code of `model/network.py` provided here.
- `test_data.csv` contains absolute paths to the dataset. If the dataset is in
  another location, update them, e.g.
  `sed -i 's#/matieres/5MMVORF/04-dataset#/new/path#' output_*/test_data.csv`.

## Training

Train one model (on the Ensimag cluster, prefix the commands with
`srun --gres=shard:1 --cpus-per-task=8 --mem=12GB`):

```bash
python3 train.py --model unet --features 64 --depth 4 --seed 1
python3 predict.py --model unet --features 64 --depth 4 --seed 1
```

`--model` is `unet`, `hourglass` or `simpleconv`. The results go to
`output_<Model>_<features>_<depth>_aug_seed<N>/`.

Reproduce all the experiments of the report (HourGlass and U-Net with
(32, 3), (64, 4) and (128, 5), seeds 1, 2 and 3; training and evaluation):

```bash
python3 run_exp.py
```

It launches every run through `srun`, stores the logs in `logs/` and writes
the summary table to `logs/summary.txt`. A (128, 5) run takes about 35 minutes
on the cluster.

Regenerate the plots and tables of the report from the `output_*` and
`ablations/` folders (no GPU needed):

```bash
python3 aggregate_results.py        # results_plots/ (loss curves, IoU/Dice per seed)
python3 figures/make_leakage_plot.py
python3 figures/make_bn_plot.py
python3 figures/make_aug_plot.py
```

The dataset statistics and figures need the dataset:

```bash
python3 dataset_stats.py            # dataset_stats/ (frames per video, person area, examples)
```

## Experimental setup

- Video-level split with `GroupShuffleSplit` (`random_state=42`): 23 videos for
  training, 5 for validation and 5 for test. The split is the same for every run.
- 128x128 images, batch size 16, Adam, initial learning rate 1e-3,
  `ReduceLROnPlateau` (factor 0.5, patience 3) on the validation loss, 30 epochs,
  `BCEWithLogitsLoss`.
- Data augmentation on the training set only (flip, random resized crop,
  rotation, colour jitter, grayscale).
- The checkpoint with the lowest validation loss is kept; the test set is only
  used for the final evaluation.
- Seeds fix the weight initialization and the batch order
  (`cudnn.deterministic=True`). Small differences may still appear on other GPUs.

## Results

Test set (5 videos, 1634 frames), mean and standard deviation over 3 seeds:

| Model | (features, depth) | Parameters | IoU | Dice |
|---|---|---|---|---|
| HourGlass | (32, 3) | 0.43 M | 0.719 ± 0.022 | 0.824 ± 0.018 |
| U-Net | (32, 3) | 0.82 M | 0.743 ± 0.020 | 0.843 ± 0.014 |
| HourGlass | (64, 4) | 6.96 M | 0.827 ± 0.025 | 0.901 ± 0.016 |
| U-Net | (64, 4) | 13.24 M | 0.799 ± 0.024 | 0.879 ± 0.018 |
| HourGlass | (128, 5) | 111.71 M | 0.787 ± 0.013 | 0.872 ± 0.008 |
| U-Net | (128, 5) | 212.36 M | 0.789 ± 0.022 | 0.871 ± 0.018 |

See the report for the discussion and for the ablation studies (data leakage,
Batch Normalization, data augmentation).
