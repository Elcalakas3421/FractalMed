import numpy as np


def calculate_fai(fd, area, perimeter):

    if area == 0:
        return 0

    irregularity = perimeter / np.sqrt(area)

    fai = (
        0.6 * fd +
        0.4 * irregularity
    )

    return fai


def classify(score):

    if score > 6:
        return "Alta"

    elif score > 3:
        return "Media"

    return "Baja"