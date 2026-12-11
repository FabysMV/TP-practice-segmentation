# run_exp.py
# Runs every (model, features, depth) configuration with several seeds:
#   1. train.py   -> trains the model and saves the best one (by validation loss)
#   2. predict.py -> IoU / Dice on the whole test set + 10 example plots
# and finally prints a summary table (mean +- std over seeds).
#
# Data augmentation is controlled by AUGMENT in model/config.py (not here).
import os
import re
import subprocess
import statistics
from model import config

# Paired configurations: HourGlass and U-Net with the SAME (features, depth),
# so that the only difference between them is the skip connections.
# Size progression: (32,3) -> (64,4) -> (128,5); latent 16x16 -> 8x8 -> 4x4.
experiments = [
    {"model": "hourglass",  "features": 32,  "depth": 3},
    {"model": "unet",       "features": 32,  "depth": 3},
    {"model": "hourglass",  "features": 64,  "depth": 4},
    {"model": "unet",       "features": 64,  "depth": 4},
    {"model": "hourglass",  "features": 128, "depth": 5},
    {"model": "unet",       "features": 128, "depth": 5},
]

# each configuration is trained once per seed (different weight init / batch order)
SEEDS = [1, 2, 3]

SRUN = ["srun", "--gres=shard:1", "--cpus-per-task=8", "--mem=12GB"]
MODEL_NAMES = {"unet": "UNet", "hourglass": "HourGlass", "simpleconv": "SimpleConv"}
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)


def run(command, log_path):
    """Run a command, showing its output and also saving it to log_path."""
    print(" ".join(command))
    with open(log_path, "w") as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)


def read_num_params(base_output, model_name):
    """Read the total number of parameters written by train.py."""
    path = os.path.join(base_output, f"num_params_{model_name}.txt")
    if not os.path.exists(path):
        return None
    return int(re.search(r"total:\s*(\d+)", open(path).read()).group(1))


def read_metrics(base_output):
    """Read mean IoU and Dice from the test_metrics.txt written by predict.py."""
    path = os.path.join(base_output, "test_metrics.txt")
    if not os.path.exists(path):
        return None
    text = open(path).read()
    iou = float(re.search(r"Mean IoU\s*:\s*([\d.]+)", text).group(1))
    dice = float(re.search(r"Mean Dice\s*:\s*([\d.]+)", text).group(1))
    return iou, dice


results = {}  # (model, features, depth) -> list of (iou, dice), one per seed
num_params = {}  # (model, features, depth) -> number of parameters
print(f"[INFO] data augmentation (config.AUGMENT): {'ON' if config.AUGMENT else 'OFF'}")

for exp in experiments:
    model, features, depth = exp["model"], str(exp["features"]), str(exp["depth"])
    for seed in SEEDS:
        name = f"{model}_{features}_{depth}_seed{seed}"
        print(f"\n{'='*60}")
        print(f"Starting experiment: {model} (Features: {features}, Depth: {depth}, Seed: {seed})")
        print(f"{'='*60}")
        args = ["--model", model, "--features", features, "--depth", depth, "--seed", str(seed)]

        try:
            run(SRUN + ["--time=02:00:00", "python3", "train.py"] + args,  # 30 epochs; (128,5) is slow
                os.path.join(LOG_DIR, f"train_{name}.txt"))
            run(SRUN + ["--time=00:15:00", "python3", "predict.py"] + args,
                os.path.join(LOG_DIR, f"predict_{name}.txt"))
            print("Experiment completed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Experiment failed with error: {e}")

        base_output, *_ = config.get_paths_for_experiment(MODEL_NAMES[model], int(features), int(depth), seed)
        metrics = read_metrics(base_output)
        if metrics is not None:
            results.setdefault((model, features, depth), []).append(metrics)
        n = read_num_params(base_output, MODEL_NAMES[model])
        if n is not None:
            num_params[(model, features, depth)] = n

# summary table: mean +- std over the seeds that finished
lines = [f"{'model':<12}{'feat':>5}{'depth':>6}{'params':>10}{'runs':>6}   {'IoU (mean +- std)':<20}{'Dice (mean +- std)':<20}"]
for (model, features, depth), vals in results.items():
    ious, dices = [v[0] for v in vals], [v[1] for v in vals]
    n = num_params.get((model, features, depth))
    params = f"{n/1e6:.2f}M" if n is not None else "?"
    lines.append(f"{model:<12}{features:>5}{depth:>6}{params:>10}{len(vals):>6}   "
                 f"{statistics.mean(ious):.4f} +- {statistics.pstdev(ious):.4f}    {statistics.mean(dices):.4f} +- {statistics.pstdev(dices):.4f}")
summary = "\n".join(lines)
print("\n" + summary)
with open(os.path.join(LOG_DIR, "summary.txt"), "w") as f:
    f.write(f"AUGMENT = {config.AUGMENT}\n" + summary + "\n")
