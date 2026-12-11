# import the necessary packages
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as F
import torch
import cv2

class SegmentationDataset(Dataset):
	def __init__(self, imagePaths, maskPaths, transforms, augment=False):
		# store the image and mask filepaths, and augmentation
		# transforms
		self.imagePaths = imagePaths
		self.maskPaths = maskPaths
		self.transforms = transforms
		# data augmentation: only meant for the TRAINING set
		self.augment = augment
		# photometric augmentation, applied to the image only
		self.colorJitter = T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05)
		self.grayscale = T.RandomGrayscale(p=0.1)

	def __len__(self):
		# return the number of total samples contained in the dataset
		return len(self.imagePaths)

	def _augment(self, image, mask):
		# NOTE: torch's RNG is used (not numpy/random) so that every DataLoader
		# worker gets different random augmentations.

		# --- geometric: SAME random parameters for image and mask ---
		# random horizontal flip
		if torch.rand(1).item() < 0.5:
			image = F.hflip(image)
			mask = F.hflip(mask)

		# random crop + resize back to the original size (scale / position change)
		_, h, w = image.shape
		i, j, ch, cw = T.RandomResizedCrop.get_params(image, scale=(0.7, 1.0), ratio=(3/4, 4/3))
		image = F.resized_crop(image, i, j, ch, cw, [h, w], antialias=True)
		mask = F.resized_crop(mask, i, j, ch, cw, [h, w], antialias=True)

		# small random rotation
		angle = (torch.rand(1).item() * 2 - 1) * 10  # degrees in [-10, 10]
		image = F.rotate(image, angle, fill=0)
		mask = F.rotate(mask, angle, fill=0)

		# --- photometric: image only (the mask must not change) ---
		image = self.colorJitter(image)
		image = self.grayscale(image)

		return image, mask

	def __getitem__(self, idx):
		# grab the image path from the current index
		imagePath = self.imagePaths[idx]

		# load the image from disk, swap its channels from BGR to RGB,
		# and read the associated mask from disk in grayscale mode
		image = cv2.imread(imagePath)
		image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
		mask = cv2.imread(self.maskPaths[idx], 0)

		# check to see if we are applying any transformations
		if self.transforms is not None:
			# apply the (deterministic) transformations to both image and its mask
			image = self.transforms(image)
			mask = self.transforms(mask)

		# random data augmentation (training set only)
		if self.augment:
			image, mask = self._augment(image, mask)

		# return a tuple of the image and its mask
		return (image, mask)
