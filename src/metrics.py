import cv2
import numpy as np


def get_tumor_mask(image):

    mask = (image > 0).astype(np.uint8)

    return mask


def tumor_metrics(image):

    mask = get_tumor_mask(image)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return 0, 0

    cnt = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(cnt)

    perimeter = cv2.arcLength(
        cnt,
        True
    )

    return area, perimeter


def irregularity_index(area, perimeter):

    if area == 0:
        return 0

    return perimeter / np.sqrt(area)