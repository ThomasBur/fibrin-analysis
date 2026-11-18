"""Synthetic fibre-network z-stacks for testing the pipeline without data."""

import csv
from pathlib import Path

import numpy as np
from scipy import ndimage

from .io import TIMEPOINTS, save_stack


def fibre_stack(shape=(20, 200, 200), n_fibres=150, length=60, thickness=1.0,
                noise=0.05, falloff=None, rng=None):
    """Random straight fibres, after the Pickup Sticks Simulator (STIX) of
    Berry et al., J. Appl. Comput. Topol. 4 (2020). falloff dims the edges
    like the microscope does."""
    rng = np.random.default_rng(rng)
    stack = np.zeros(shape)
    upper = np.array(shape) - 1
    for _ in range(n_fibres):
        start = rng.uniform(0, upper)
        direction = rng.normal(size=3)
        direction[0] *= 0.2  # fibres lie mostly in the imaging plane
        direction /= np.linalg.norm(direction)
        steps = np.linspace(0, length, 2 * length)[:, None]
        points = np.round(start + steps * direction).astype(int)
        inside = np.all((points >= 0) & (points <= upper), axis=1)
        z, y, x = points[inside].T
        stack[z, y, x] = 1.0
    stack = ndimage.gaussian_filter(stack, sigma=(0.5 * thickness, thickness, thickness))
    if falloff is not None:
        y = np.linspace(-0.5, 0.5, shape[1])[:, None]
        x = np.linspace(-0.5, 0.5, shape[2])[None, :]
        stack *= np.exp(-(x ** 2 + y ** 2) / (2 * falloff ** 2))
    stack += noise * rng.random(shape)
    return stack


def make_dataset(directory, n_patients=10, groups=("standard", "intervention"),
                 shape=(20, 200, 200), rng=0):
    """Write stacks/{patient}_sample_{draw}.mat and groups.csv, laid out like
    the real data."""
    rng = np.random.default_rng(rng)
    directory = Path(directory)
    stack_dir = directory / "stacks"
    stack_dir.mkdir(parents=True, exist_ok=True)

    with open(directory / "groups.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id", "group"])
        for p in range(n_patients):
            patient = f"{p + 1:02d}"
            writer.writerow([patient, groups[p % len(groups)]])
            for draw in TIMEPOINTS:
                n_fibres = int(rng.integers(100, 200))
                save_stack(stack_dir / f"{patient}_sample_{draw}.mat",
                           fibre_stack(shape, n_fibres=n_fibres, rng=rng))
