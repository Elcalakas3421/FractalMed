import cv2
import nibabel as nib
import numpy as np


def load_image(path):

    if path.endswith(".nii") or path.endswith(".nii.gz"):

        volume = load_nifti_volume(path)

        slice_idx = volume.shape[2] // 2

        image = volume[:, :, slice_idx]

        return normalize_image(image)

    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def load_nifti_volume(path):

    img = nib.load(path)

    volume = img.get_fdata()

    return volume


def normalize_image(image):

    image = image.astype(np.float32)

    image = image - image.min()

    if image.max() > 0:
        image = image / image.max()

    image = (image * 255).astype(np.uint8)

    return image