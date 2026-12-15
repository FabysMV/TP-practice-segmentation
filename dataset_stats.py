# Prints the main characteristics of the segmentation dataset and saves
# a few example figures for the report.
# Run on the cluster:  srun --cpus-per-task=8 --mem=12GB python3 dataset_stats.py
import os
from collections import Counter

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imutils import paths

from model import config

OUT = "dataset_stats"
os.makedirs(OUT, exist_ok=True)

imagePaths = sorted(paths.list_images(config.IMAGES_PATH))
maskPaths = sorted(paths.list_images(config.MASKS_PATH))

print("=== Files ===")
print(f"images: {len(imagePaths)}   masks: {len(maskPaths)}")
imgNames = {os.path.splitext(os.path.basename(p))[0] for p in imagePaths}
mskNames = {os.path.splitext(os.path.basename(p))[0] for p in maskPaths}
print(f"images without mask: {len(imgNames - mskNames)}   masks without image: {len(mskNames - imgNames)}")
print("file extensions:", Counter(os.path.splitext(p)[1] for p in imagePaths))
print("example names:", [os.path.basename(p) for p in imagePaths[:3]])

# --- videos (same grouping as train.py: prefix before the first "_") ---
videos = Counter(os.path.basename(p).split("_")[0] for p in imagePaths)
counts = np.array(list(videos.values()))
print("\n=== Videos ===")
print(f"number of videos: {len(videos)}")
print(f"frames per video: min {counts.min()}, median {np.median(counts):.0f}, "
      f"mean {counts.mean():.1f}, max {counts.max()}")

# --- per-image statistics ---
sizes, maskVals, fgRatios = Counter(), Counter(), []
chanSum, chanSqSum, nPix = np.zeros(3), np.zeros(3), 0
for ip, mp in zip(imagePaths, maskPaths):
    img = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
    msk = cv2.imread(mp, 0)
    sizes[(img.shape[1], img.shape[0], msk.shape[1], msk.shape[0])] += 1
    maskVals.update(np.unique(msk).tolist())
    fgRatios.append((msk > 127).mean())
    px = img.reshape(-1, 3).astype(np.float64) / 255.0
    chanSum += px.sum(0)
    chanSqSum += (px ** 2).sum(0)
    nPix += px.shape[0]

fgRatios = np.array(fgRatios)
mean = chanSum / nPix
std = np.sqrt(chanSqSum / nPix - mean ** 2)

print("\n=== Resolution (img W x H, mask W x H): count ===")
for s, c in sizes.most_common(10):
    print(f"  {s[0]}x{s[1]}, {s[2]}x{s[3]}: {c}")
print("\n=== Masks ===")
print(f"distinct pixel values (over all masks): {len(maskVals)} "
      f"-> {sorted(maskVals)[:10]}{' ...' if len(maskVals) > 10 else ''}")
print(f"foreground (person) fraction: mean {fgRatios.mean():.3f}, "
      f"min {fgRatios.min():.3f}, max {fgRatios.max():.3f}")
print(f"empty masks: {(fgRatios == 0).sum()}")
print("\n=== RGB images (values in [0,1]) ===")
print(f"mean: {np.round(mean, 3)}   std: {np.round(std, 3)}")

# --- figures for the report ---
plt.figure(); plt.hist(counts, bins=30)
plt.xlabel("frames per video"); plt.ylabel("# videos"); plt.title("Frames per video")
plt.savefig(os.path.join(OUT, "frames_per_video.png"), bbox_inches="tight")

plt.figure(); plt.hist(fgRatios, bins=50)
plt.xlabel("foreground fraction"); plt.ylabel("# images"); plt.title("Person area per image")
plt.savefig(os.path.join(OUT, "foreground_ratio.png"), bbox_inches="tight")

rng = np.random.default_rng(0)
idx = rng.choice(len(imagePaths), size=4, replace=False)
fig, ax = plt.subplots(2, 4, figsize=(12, 6))
for k, i in enumerate(idx):
    ax[0, k].imshow(cv2.cvtColor(cv2.imread(imagePaths[i]), cv2.COLOR_BGR2RGB))
    ax[1, k].imshow(cv2.imread(maskPaths[i], 0), cmap="gray")
    ax[0, k].set_title(os.path.basename(imagePaths[i]), fontsize=8)
    ax[0, k].axis("off"); ax[1, k].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "dataset_examples.png"), bbox_inches="tight")
print(f"\nFigures saved in {OUT}/")
