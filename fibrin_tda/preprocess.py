"""Cropping, smoothing and normalisation of z-stacks.

Stacks have axes (z, y, x).
"""

import numpy as np
from scipy import ndimage

CROP_SIZE = 400


def intensity_centre(stack):
    # Median of the cumulative intensity along y and along x.
    weights = np.clip(stack, 0, None)
    centre = []
    for axis in (1, 2):
        other = tuple(a for a in range(3) if a != axis)
        cumulative = np.cumsum(weights.sum(axis=other))
        centre.append(int(np.searchsorted(cumulative, cumulative[-1] / 2)))
    return tuple(centre)


def crop_origin(shape, centre, size=CROP_SIZE):
    # Corner of the window, moved so the window stays inside the stack.
    _, ny, nx = shape
    y0 = int(np.clip(centre[0] - size // 2, 0, ny - size))
    x0 = int(np.clip(centre[1] - size // 2, 0, nx - size))
    return y0, x0


def crop_window(stack, centre, size=CROP_SIZE):
    y0, x0 = crop_origin(stack.shape, centre, size)
    return stack[:, y0:y0 + size, x0:x0 + size]


def smooth_axial(stack, width=3, stride=2):
    smoothed = ndimage.uniform_filter1d(stack, size=width, axis=0, mode="nearest")
    return smoothed[::stride]


def normalise(stack, lower=1, upper=99):
    lo, hi = np.percentile(stack, [lower, upper])
    return (np.clip(stack, lo, hi) - lo) / (hi - lo)


def preprocess(stack, centre=None, size=CROP_SIZE, sigma=1.0):
    """Crop around centre (default: the intensity centre), smooth,
    normalise and invert, so fibres are dark and enter the sublevel set
    filtration first."""
    if centre is None:
        centre = intensity_centre(stack)
    image = crop_window(stack, centre, size)
    image = smooth_axial(image)
    image = ndimage.gaussian_filter(image, sigma=(0, sigma, sigma))
    image = normalise(image)
    return 1.0 - image


def random_centres(shape, n, size=CROP_SIZE, rng=None):
    rng = np.random.default_rng(rng)
    _, ny, nx = shape
    # Draw the window's corner, then move to its centre.
    ys = rng.integers(0, ny - size + 1, size=n) + size // 2
    xs = rng.integers(0, nx - size + 1, size=n) + size // 2
    return list(zip(ys.tolist(), xs.tolist()))
