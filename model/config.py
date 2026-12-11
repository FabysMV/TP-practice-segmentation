# import the necessary packages
import os
# torch is only installed on the GPU nodes, not on the login node (nash).
# run_exp.py runs on the login node and only needs the paths, so torch is optional here.
try:
    import torch
except ImportError:
    torch = None

# salines
#BASE_PATH = "/matieres/5MMVORF/03-dataset"
# dancers
BASE_PATH = "/matieres/5MMVORF/04-dataset"
IMAGES_PATH = os.path.join(BASE_PATH, "images")
MASKS_PATH = os.path.join(BASE_PATH, "masks")
# define the test split
TEST_SPLIT = 0.15
# fraction of the remaining (non-test) videos used for validation
VAL_SPLIT = 0.15

# data augmentation on the training set (flip, crop, rotation, color jitter)
AUGMENT = True
TEST_VAL_SPLIT = [0.1, 0.1]

# determine the device to be used for training and evaluation
DEVICE = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"

# determine if we will be pinning memory during data loading
PIN_MEMORY = True if DEVICE == "cuda" else False

# define the number of channels in the input, number of classes,
# and number of levels in the U-Net model
NUM_CHANNELS = 1
NUM_CLASSES = 1
NUM_LEVELS = 3

# initialize learning rate, number of epochs to train for, and the
# batch size
INIT_LR = 0.001
NUM_EPOCHS = 30
# learning rate scheduler (ReduceLROnPlateau on the validation loss):
# if val loss does not improve for LR_PATIENCE epochs, lr is multiplied by LR_FACTOR
LR_PATIENCE = 3
LR_FACTOR = 0.5
# BATCH_SIZE = 256
BATCH_SIZE =16

# define the input image dimensions
INPUT_IMAGE_WIDTH = 128
INPUT_IMAGE_HEIGHT = 128

# define threshold to filter weak predictions
THRESHOLD = 0.5


def get_paths_for_experiment(model_name, features, depth, seed=None):
    # define the path to the base output directory personalized for each architecture
    BASE_OUTPUT = f"output_{model_name}_{features}_{depth}"
    # separate folder for augmented runs, so they do not overwrite the non-augmented ones
    if AUGMENT:
        BASE_OUTPUT += "_aug"
    # separate folder for each seed, so repeated runs do not overwrite each other
    if seed is not None:
        BASE_OUTPUT += f"_seed{seed}"
    # define paths to output model, plot and testing image paths
    BEST_MODEL_PATH = os.path.join(BASE_OUTPUT, "best_model.pth")
    PLOT_PATH = os.path.join(BASE_OUTPUT, "convergence_plot.png")
    PLOT_PREDICT_PATH = os.path.join(BASE_OUTPUT, "predict_plot.png")
    TEST_PATH = os.path.join(BASE_OUTPUT, "test_data.csv")
    VAL_PATH = os.path.join(BASE_OUTPUT, "val_data.csv")
    TRAIN_PATH = os.path.join(BASE_OUTPUT, "training_data.cv")
    return BASE_OUTPUT, BEST_MODEL_PATH, PLOT_PATH, PLOT_PREDICT_PATH, TEST_PATH, VAL_PATH, TRAIN_PATH