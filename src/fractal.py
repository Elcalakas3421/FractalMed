import numpy as np


# =====================================================
# FRACTAL 2D
# =====================================================

def boxcount(Z, k):

    S = np.add.reduceat(
        np.add.reduceat(
            Z,
            np.arange(0, Z.shape[0], k),
            axis=0
        ),
        np.arange(0, Z.shape[1], k),
        axis=1
    )

    return len(
        np.where(
            (S > 0) &
            (S < k * k)
        )[0]
    )


def fractal_dimension(image):

    Z = image > 0

    if np.sum(Z) < 10:
        return 0

    p = min(Z.shape)

    n = int(
        np.floor(
            np.log2(p)
        )
    )

    sizes = 2 ** np.arange(
        n,
        1,
        -1
    )

    counts = []

    valid_sizes = []

    for size in sizes:

        c = boxcount(
            Z,
            size
        )

        if c > 0:

            counts.append(c)
            valid_sizes.append(size)

    if len(counts) < 2:
        return 0

    coeffs = np.polyfit(
        np.log(valid_sizes),
        np.log(counts),
        1
    )

    return -coeffs[0]


# =====================================================
# FRACTAL 3D
# =====================================================

def boxcount_3d(volume, box_size):

    sx, sy, sz = volume.shape

    count = 0

    for x in range(0, sx, box_size):

        for y in range(0, sy, box_size):

            for z in range(0, sz, box_size):

                cube = volume[
                    x:min(x + box_size, sx),
                    y:min(y + box_size, sy),
                    z:min(z + box_size, sz)
                ]

                if np.any(cube):
                    count += 1

    return count


def fractal_dimension_3d(volume):

    volume = volume > 0

    if np.sum(volume) < 20:
        return 0

    p = min(volume.shape)

    max_power = int(
        np.floor(
            np.log2(p)
        )
    )

    sizes = [
        2 ** i
        for i in range(
            max_power,
            1,
            -1
        )
    ]

    counts = []

    valid_sizes = []

    for size in sizes:

        n = boxcount_3d(
            volume,
            size
        )

        if n > 0:

            counts.append(n)
            valid_sizes.append(size)

    if len(counts) < 2:
        return 0

    coeffs = np.polyfit(
        np.log(valid_sizes),
        np.log(counts),
        1
    )

    return -coeffs[0]