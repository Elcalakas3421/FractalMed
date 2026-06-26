import numpy as np

from src.metrics import (
    tumor_metrics,
    irregularity_index
)

from src.fractal import (
    fractal_dimension,
    fractal_dimension_3d
)

from src.classifier import (
    classify
)


def analyze_volume(segmentation_volume):

    areas = []
    perimeters = []
    irregularities = []
    fractals_2d = []

    total_voxels = 0

    n_slices = segmentation_volume.shape[2]

    for i in range(n_slices):

        mask = segmentation_volume[:, :, i]

        binary = (
            mask > 0
        ).astype(np.uint8) * 255

        voxel_count = np.sum(
            binary > 0
        )

        total_voxels += voxel_count

        if voxel_count < 10:
            continue

        area, perimeter = tumor_metrics(
            binary
        )

        fd = fractal_dimension(
            binary
        )

        irr = irregularity_index(
            area,
            perimeter
        )

        areas.append(area)
        perimeters.append(perimeter)
        irregularities.append(irr)
        fractals_2d.append(fd)

    if len(areas) == 0:

        return {

            "volume_voxels": 0,
            "mean_area": 0,
            "max_area": 0,
            "mean_perimeter": 0,
            "mean_fd": 0,
            "max_fd": 0,
            "fd3d": 0,
            "mean_irregularity": 0,
            "fai": 0,
            "risk": "Sin tumor"
        }

    mean_area = float(
        np.mean(areas)
    )

    max_area = float(
        np.max(areas)
    )

    mean_perimeter = float(
        np.mean(perimeters)
    )

    mean_fd = float(
        np.mean(fractals_2d)
    )

    max_fd = float(
        np.max(fractals_2d)
    )

    mean_irregularity = float(
        np.mean(irregularities)
    )

    # ======================================
    # FRACTAL 3D
    # ======================================

    fd3d = fractal_dimension_3d(
        segmentation_volume
    )

    # ======================================
    # FAI GLOBAL
    # ======================================

    fai = (
        0.6 * fd3d +
        0.4 * mean_irregularity
    )

    risk = classify(
        fai
    )

    return {

        "volume_voxels": int(
            total_voxels
        ),

        "mean_area": mean_area,

        "max_area": max_area,

        "mean_perimeter": mean_perimeter,

        "mean_fd": mean_fd,

        "max_fd": max_fd,

        "fd3d": fd3d,

        "mean_irregularity": mean_irregularity,

        "fai": fai,

        "risk": risk
    }