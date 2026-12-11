# USAGE
# python train.py

# Hyperparameter management
import argparse
import os

# import the necessary packages
# from networkx import config
from model.dataset import SegmentationDataset
from model.network import UNet
from model.network import HourGlass
from model.network import SimpleConv

from model import config
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
from imutils import paths
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
import time
import os
import pandas as pd

from PyQt5.QtCore import QLibraryInfo
# from PySide2.QtCore import QLibraryInfo

from sklearn.model_selection import GroupShuffleSplit # Queremos evitar data leakage porque distintos frames salen de un mismo vídeo
def parse_args():
    parser = argparse.ArgumentParser(description="Train Image Segmentation Models")
    parser.add_argument("--model", type=str, choices=["unet", "hourglass", "simpleconv"], required=True)
    parser.add_argument("--features", type=int, default=64, help="Number of base features")
    parser.add_argument("--depth", type=int, default=4, help="Depth of encoding layers")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (weights init, batch order, augmentation). Output goes to a *_seed<N> folder")
    return parser.parse_args()


def set_seed(seed):
    """Make a run reproducible: weight initialization, batch order and data
    augmentation (DataLoader workers derive their seeds from torch's RNG)."""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic cuDNN algorithms (a bit slower). Some GPU ops can still
    # introduce tiny differences between runs.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    args = parse_args()
    # the seed must be set BEFORE building the model (weights are initialized there)
    if args.seed is not None:
        set_seed(args.seed)
    print(f"[INFO] seed: {args.seed if args.seed is not None else 'not set (random)'}")
    if args.model == "unet":
        model = UNet(num_features=args.features, depth_enc=args.depth)
        model_name = model.__class__.__name__
    elif args.model == "hourglass":
        model = HourGlass(num_features=args.features, depth_enc=args.depth)
        model_name = model.__class__.__name__
    else:
        model = SimpleConv()
        model_name = model.__class__.__name__

    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
    BASE_OUTPUT, BEST_MODEL_PATH, PLOT_PATH, PLOT_PREDICT_PATH, TEST_PATH, VAL_PATH, TRAIN_PATH = config.get_paths_for_experiment(model_name, args.features, args.depth, args.seed)
    if(not(os.path.exists(BASE_OUTPUT))):
        os.mkdir(BASE_OUTPUT)
        
    # load the image and mask filepaths in a sorted manner
    imagePaths = sorted(list(paths.list_images(config.IMAGES_PATH)))
    maskPaths = sorted(list(paths.list_images(config.MASKS_PATH)))

    # partition the data into training and testing splits using 85% of
    # the data for training and the remaining 15% for testing
    #split = train_test_split(imagePaths, maskPaths,
    #                         test_size=config.TEST_SPLIT, random_state=42)
    groups = [os.path.basename(p).split("_")[0] for p in imagePaths]  # Assuming the video ID is the first part of the filename
    gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SPLIT, random_state=42) # This ensures that frames from the same video are not split between train and test
    train_idx, test_idx = next(gss.split(imagePaths, maskPaths, groups)) # groups is the ID of the video
    testImages  = [imagePaths[i] for i in test_idx]
    testMasks   = [maskPaths[i] for i in test_idx]

    # split the remaining videos into train and validation, again by video.
    # The test set is unchanged with respect to the previous version (same seed),
    # so test results stay comparable.
    trainValImages = [imagePaths[i] for i in train_idx]
    trainValMasks  = [maskPaths[i] for i in train_idx]
    trainValGroups = [groups[i] for i in train_idx]
    gss_val = GroupShuffleSplit(n_splits=1, test_size=config.VAL_SPLIT, random_state=42)
    tr_idx, val_idx = next(gss_val.split(trainValImages, trainValMasks, trainValGroups))
    trainImages = [trainValImages[i] for i in tr_idx]
    trainMasks  = [trainValMasks[i] for i in tr_idx]
    valImages   = [trainValImages[i] for i in val_idx]
    valMasks    = [trainValMasks[i] for i in val_idx]
    # unpack the data split
    #(trainImages, testImages) = split[:2]
    #(trainMasks, testMasks) = split[2:]

    # write the testing and validation image paths to disk so that we can use
    # them when evaluating/testing our model
    print("[INFO] saving testing and validation image paths...")
    with open(TEST_PATH, "w") as f:
        f.write("\n".join(testImages))
    with open(VAL_PATH, "w") as f:
        f.write("\n".join(valImages))

    # define transformations (renamed to avoid shadowing the torchvision.transforms module)
    data_transforms = transforms.Compose([transforms.ToPILImage(),transforms.Resize((config.INPUT_IMAGE_HEIGHT,config.INPUT_IMAGE_WIDTH)),transforms.ToTensor()])

    # create the train and test datasets
    # data augmentation only on the training set (config.AUGMENT)
    trainDS = SegmentationDataset(imagePaths=trainImages, maskPaths=trainMasks,transforms=data_transforms, augment=config.AUGMENT)
    print(f"[INFO] data augmentation: {'ON' if config.AUGMENT else 'OFF'}")
    valDS = SegmentationDataset(imagePaths=valImages, maskPaths=valMasks,transforms=data_transforms)
    testDS = SegmentationDataset(imagePaths=testImages, maskPaths=testMasks,transforms=data_transforms)
    print(f"[INFO] found {len(trainDS)} examples ({len(set(trainValGroups[i] for i in tr_idx))} videos) in the training set...")
    print(f"[INFO] found {len(valDS)} examples ({len(set(trainValGroups[i] for i in val_idx))} videos) in the validation set...")
    print(f"[INFO] found {len(testDS)} examples ({len(set(groups[i] for i in test_idx))} videos) in the test set...")

    # create the training, validation and test data loaders
    # use only the CPUs assigned by Slurm (--cpus-per-task), not all the CPUs of the node
    NUM_WORKERS = len(os.sched_getaffinity(0))
    trainLoader = DataLoader(trainDS, shuffle=True,batch_size=config.BATCH_SIZE, pin_memory=config.PIN_MEMORY,num_workers=NUM_WORKERS)
    valLoader = DataLoader(valDS, shuffle=False,batch_size=config.BATCH_SIZE, pin_memory=config.PIN_MEMORY,num_workers=NUM_WORKERS)
    testLoader = DataLoader(testDS, shuffle=False,batch_size=config.BATCH_SIZE, pin_memory=config.PIN_MEMORY,num_workers=NUM_WORKERS)

    # initialize the UNet or HourGlass model
    # model = SimpleConv((3,16),(16,1))
    # model = HourGlass((3,16,32,64),(64,32,16,1))
    # model = UNet((3,16,32,64),(64,32,16,1)) # <-- debería dejarse así?
    # model = SimpleConv()
    # model_name = model.__class__.__name__
    cnnet = model.to(config.DEVICE)
    # number of parameters (BatchNorm's gamma/beta included; running stats are buffers, not parameters)
    numParams = sum(p.numel() for p in cnnet.parameters())
    numTrainable = sum(p.numel() for p in cnnet.parameters() if p.requires_grad)
    print(f"[INFO] model {model_name} ({args.features}, {args.depth}): {numParams:,} parameters ({numParams/1e6:.2f}M)")
    # print(model)

    # initialize loss function and optimizer
    lossFunc = BCEWithLogitsLoss()
    opt = Adam(cnnet.parameters(), lr=config.INIT_LR)
    # halve the lr when the VALIDATION loss stops improving (never uses the test loss)
    scheduler = ReduceLROnPlateau(opt, mode='min', factor=config.LR_FACTOR, patience=config.LR_PATIENCE)

    # number of batches per epoch (len(loader) also counts the last, incomplete batch)
    trainSteps = len(trainLoader)
    valSteps = len(valLoader)
    testSteps = len(testLoader)

    # initialize a dictionary to store training history
    H = {"train_loss": [], "val_loss": [], "test_loss": [], "lr": []}

    # best model selection is done on the VALIDATION loss, never on the test loss
    bestValLoss = float("inf")
    bestEpoch = -1

    # loop over epochs
    print("[INFO] training the network...")
    startTime = time.time()
    for e in tqdm(range(config.NUM_EPOCHS)):
        # set the model in training mode
        cnnet.train()

        # initialize the total training and validation loss
        totalTrainLoss = 0
        totalValLoss = 0
        totalTestLoss = 0

        # loop over the training set
        for (i, (x, y)) in enumerate(trainLoader):
            # send the input to the device
            (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))

            # perform a forward pass and calculate the training loss
            pred = cnnet(x)
            loss = lossFunc(pred, y)

            # first, zero out any previously accumulated gradients, then
            # perform backpropagation, and then update model parameters
            opt.zero_grad()
            loss.backward()
            opt.step()

            # use .item() to extract scalar and avoid retaining the computation graph in GPU memory
            totalTrainLoss += loss.item()

        # switch off autograd
        with torch.no_grad():
           # set the model in evaluation mode
           cnnet.eval()
           #
           # loop over the validation set (used to select the best model)
           for (x, y) in valLoader:
                (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
                pred = cnnet(x)
                totalValLoss += lossFunc(pred, y).item()
           #
           # loop over the test set (only recorded, never used for decisions)
           for (x, y) in testLoader:
                (x, y) = (x.to(config.DEVICE), y.to(config.DEVICE))
                pred = cnnet(x)
                totalTestLoss += lossFunc(pred, y).item()
        #
        # calculate the average losses (after full loop)
        avgTrainLoss = totalTrainLoss / trainSteps
        avgValLoss = totalValLoss / valSteps
        avgTestLoss = totalTestLoss / testSteps

        # update our training history
        # the averages are plain Python floats (from .item()), no need to convert
        H["train_loss"].append(avgTrainLoss)
        H["val_loss"].append(avgValLoss)
        H["test_loss"].append(avgTestLoss)
        # lr used during this epoch (before the scheduler step)
        H["lr"].append(opt.param_groups[0]["lr"])

        # save the model only when the validation loss improves
        if avgValLoss < bestValLoss:
            bestValLoss = avgValLoss
            bestEpoch = e
            torch.save(cnnet, BEST_MODEL_PATH)

        # scheduler step with the validation loss
        scheduler.step(avgValLoss)
        newLr = opt.param_groups[0]["lr"]
        if newLr < H["lr"][-1]:
            print(f"[INFO] epoch {e}: val loss did not improve for {config.LR_PATIENCE} epochs -> lr reduced to {newLr:.2e}")

    # display the total time needed to perform the training
    endTime = time.time()
    print("[INFO] total time taken to train the model: {:.2f}s".format(endTime - startTime))
    print(f"[INFO] best epoch: {bestEpoch} | val loss: {bestValLoss:.4f} | test loss at that epoch: {H['test_loss'][bestEpoch]:.4f}")

    # plot the training loss and accuracy
    plt.style.use("ggplot")
    plt.figure()
    plt.plot(H['train_loss'],'o', ls='-', ms=4, markevery=None, linewidth=2.0,label='train loss')
    plt.plot(H['val_loss'],'o', ls='-', ms=4, markevery=None, linewidth=2.0,label='val loss')
    plt.plot(H['test_loss'],'o', ls='-', ms=4, markevery=None, linewidth=2.0,label='test loss')
    plt.axvline(bestEpoch, color='gray', ls='--', linewidth=1.0, label=f'best epoch ({bestEpoch})')
    plt.title("training loss on dataset")
    plt.xlabel("epoch #")
    plt.ylabel("loss")
    plt.legend()
    
    plt.savefig(PLOT_PATH)
    # plt.show()

    # save history to csv
    df = pd.DataFrame(H)
    df.to_csv(os.path.join(BASE_OUTPUT,f"training_history_{model_name}.csv"), index=False)

    # the best model (lowest validation loss) was already saved during training

    # Guardar el tamaño del latent space
    with open(os.path.join(BASE_OUTPUT,f"latent_size_{model_name}.txt"), "w") as f:
        f.write(str(cnnet.latent_size))

    # Guardar el número de parámetros del modelo (para la tabla del informe)
    with open(os.path.join(BASE_OUTPUT,f"num_params_{model_name}.txt"), "w") as f:
        f.write(f"total: {numParams}\ntrainable: {numTrainable}\n")
