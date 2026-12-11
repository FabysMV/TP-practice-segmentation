# USAGE
# python predict.py

# Hyperparameter management
import argparse
import os

# import the necessary packages
from model import config
import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
import os
from collections import defaultdict
from torch.utils.data import DataLoader
from torchvision import transforms
from model.dataset import SegmentationDataset

from PyQt5.QtCore import QLibraryInfo
# from PySide2.QtCore import QLibraryInfo

def parse_args():
    parser = argparse.ArgumentParser(description="Train Image Segmentation Models")
    parser.add_argument("--model", type=str, choices=["unet", "hourglass", "simpleconv"], required=True)
    parser.add_argument("--features", type=int, default=64, help="Number of base features")
    parser.add_argument("--depth", type=int, default=4, help="Depth of encoding layers")
    parser.add_argument("--seed", type=int, default=None, help="Seed used in train.py (selects the *_seed<N> folder)")
    return parser.parse_args()


args = parse_args()

# train.py names the output folder after the model class (UNet, HourGlass, SimpleConv)
MODEL_NAMES = {"unet": "UNet", "hourglass": "HourGlass", "simpleconv": "SimpleConv"}
BASE_OUTPUT, BEST_MODEL_PATH, PLOT_PATH, PLOT_PREDICT_PATH, TEST_PATH, VAL_PATH, TRAIN_PATH = config.get_paths_for_experiment(MODEL_NAMES[args.model], args.features, args.depth, args.seed)


def get_img_name(imagePath):
        #print(imagePath)
        imagePathR = "".join(reversed(imagePath))
        pos=imagePathR.find('/')
        #print(imagePath[len(imagePath)-pos:len(imagePath)-4])
        return imagePath[len(imagePath)-pos:len(imagePath)-4]

def prepare_plot(origImage, origMask, predMask, predProb, imagePath):
        fig, axs = plt.subplots(nrows=2, ncols=2, figsize=(10, 10))
        #fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(10, 10))
        axs = axs.flatten()

        # plot the original image, its mask, and the predicted mask
        axs[0].imshow(origImage)
        axs[1].imshow(origMask)
        axs[2].imshow(predMask)
        axs[3].imshow(predProb)

        # set the titles of the subplots
        axs[0].set_title("Image")
        axs[1].set_title("Original Mask")
        axs[2].set_title("Predicted Mask")
        axs[3].set_title("Predicted Probability")

        # set the layout of the figure and display it
        fig.tight_layout()
        fig.show()
        # PLOT_PATH is the per-experiment path returned by config.get_paths_for_experiment
        # (config itself no longer defines a PLOT_PATH)
        plotPath=PLOT_PATH.replace(get_img_name(PLOT_PATH),'predict_plot_' + get_img_name(imagePath))
        fig.savefig(plotPath)
        plt.close(fig)

def evaluate_metrics(model, imagePaths, eps=1e-7):
        """Compute IoU and Dice on the WHOLE given set of images.

        Uses the same preprocessing as train.py (resize to 128x128, no augmentation).
        Predictions and ground-truth masks are binarized with config.THRESHOLD.
        Returns per-image metrics, so they can also be averaged per video.
        """
        maskPaths = [os.path.join(config.MASKS_PATH, os.path.basename(p)) for p in imagePaths]
        data_transforms = transforms.Compose([transforms.ToPILImage(),
                                              transforms.Resize((config.INPUT_IMAGE_HEIGHT, config.INPUT_IMAGE_WIDTH)),
                                              transforms.ToTensor()])
        ds = SegmentationDataset(imagePaths=imagePaths, maskPaths=maskPaths, transforms=data_transforms)
        loader = DataLoader(ds, shuffle=False, batch_size=config.BATCH_SIZE,
                            num_workers=len(os.sched_getaffinity(0)))

        model.eval()
        ious, dices = [], []
        with torch.no_grad():
                for (x, y) in loader:
                        x, y = x.to(config.DEVICE), y.to(config.DEVICE)
                        pred = torch.sigmoid(model(x)) > config.THRESHOLD
                        gt = y > 0.5   # masks have soft edges after resizing
                        # per-image sums over (channel, height, width)
                        inter = (pred & gt).sum(dim=(1, 2, 3)).float()
                        predSum = pred.sum(dim=(1, 2, 3)).float()
                        gtSum = gt.sum(dim=(1, 2, 3)).float()
                        union = predSum + gtSum - inter
                        # if both masks are empty the prediction is perfect -> 1
                        ious += ((inter + eps) / (union + eps)).tolist()
                        dices += ((2 * inter + eps) / (predSum + gtSum + eps)).tolist()
        return ious, dices

def report_metrics(imagePaths, ious, dices):
        """Print the mean metrics (global and per video) and save them to BASE_OUTPUT."""
        perVideo = defaultdict(lambda: ([], []))
        for p, iou, dice in zip(imagePaths, ious, dices):
                video = os.path.basename(p).split("_")[0]
                perVideo[video][0].append(iou)
                perVideo[video][1].append(dice)

        lines = [f"Test set: {len(imagePaths)} images, {len(perVideo)} videos",
                 f"Mean IoU : {np.mean(ious):.4f} (std {np.std(ious):.4f})",
                 f"Mean Dice: {np.mean(dices):.4f} (std {np.std(dices):.4f})",
                 "",
                 "Per video (video, #frames, mean IoU, mean Dice):"]
        for video in sorted(perVideo):
                vi, vd = perVideo[video]
                lines.append(f"{video}\t{len(vi)}\t{np.mean(vi):.4f}\t{np.mean(vd):.4f}")
        text = "\n".join(lines)
        print(text)
        with open(os.path.join(BASE_OUTPUT, "test_metrics.txt"), "w") as f:
                f.write(text + "\n")

def make_predictions(model, imagePath):
        # set model to evaluation mode
        model.eval()

        # turn off gradient tracking
        with torch.no_grad():
                # load the image from disk, swap its color channels, cast it
                # to float data type, and scale its pixel values
                image = cv2.imread(imagePath)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = image.astype("float32") / 255.0
                
                # resize the image and make a copy of it for visualization
                image = cv2.resize(image, (128, 128))
                orig = image.copy()
                
                # find the filename and generate the path to ground truth
                # mask
                filename = imagePath.split(os.path.sep)[-1]
                groundTruthPath = os.path.join(config.MASKS_PATH,filename)
                
                # load the ground-truth segmentation mask in grayscale mode
                # and resize it
                gtMask = cv2.imread(groundTruthPath, 0)
                gtMask = cv2.resize(gtMask, (config.INPUT_IMAGE_HEIGHT,config.INPUT_IMAGE_HEIGHT))
                
                # make the channel axis to be the leading one, add a batch
                # dimension, create a PyTorch tensor, and flash it to the
                # current device
                image = np.transpose(image, (2, 0, 1))
                image = np.expand_dims(image, 0)
                image = torch.from_numpy(image).to(config.DEVICE)
                
                # make the prediction, pass the results through the sigmoid
                # function, and convert the result to a NumPy array
                predMask = model(image).squeeze()
                predMask = torch.sigmoid(predMask)
                predMask = predMask.cpu().numpy()
                
                # filter out the weak predictions and convert them to integers
                predProb = predMask * 255
                predMask = (predMask > config.THRESHOLD) * 255
                predMask = predMask.astype(np.uint8)

                # prepare a plot for visualization
                prepare_plot(orig, gtMask, predMask, predProb, imagePath)


if __name__ == '__main__':

        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
                
        # load the image paths in our testing file
        print("[INFO] loading up test image paths...")
        allImagePaths = open(TEST_PATH).read().strip().split("\n")

        # load our model from disk and flash it to the current device
        print("[INFO] load up model...")
        unet = torch.load(BEST_MODEL_PATH, weights_only=False).to(config.DEVICE)

        # quantitative evaluation (IoU / Dice) on the whole test set
        print("[INFO] computing IoU and Dice on the whole test set...")
        ious, dices = evaluate_metrics(unet, allImagePaths)
        report_metrics(allImagePaths, ious, dices)

        # randomly select 10 test images to visualize. Fixed seed so that every
        # model is shown the same images (the test set is the same for all of them),
        # and no repetitions (replace=False)
        np.random.seed(42)
        imagePaths = np.random.choice(allImagePaths, size=10, replace=False)

        # iterate over the randomly selected test image paths
        for path in imagePaths:
	        # make predictions and visualize the results
	        make_predictions(unet, path)
