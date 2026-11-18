"""Loading z-stacks and finding the samples in a directory."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io

MAT_VARIABLE = "Greyscale_16Bit"
FIBRIN_CHANNEL = 1  # 0-based index of the fibrin channel in the stacks

# Stacks are named {patient}_sample_{draw}.mat, with draws numbered in the
# order before surgery, immediately after, one day after and 30 days after.
FILENAME_PATTERN = re.compile(r"^(?P<patient>.+)_sample_(?P<draw>[1-4])\.mat$")
TIMEPOINTS = {"1": "pre", "2": "post", "3": "day1", "4": "day30"}


@dataclass(frozen=True)
class Sample:
    sample_id: str
    patient_id: str
    group: str
    timepoint: str
    path: Path


def read_groups(path):
    with open(path, newline="") as f:
        return {row["patient_id"]: row["group"] for row in csv.DictReader(f)}


def find_samples(stack_dir, groups):
    samples = []
    for path in sorted(Path(stack_dir).glob("*.mat")):
        match = FILENAME_PATTERN.match(path.name)
        if match:
            patient, draw = match["patient"], match["draw"]
            samples.append(Sample(f"{patient}_{draw}", patient, groups[patient],
                                  TIMEPOINTS[draw], path))
    return samples


def load_stack(path, channel=FIBRIN_CHANNEL):
    # The .mat array has axes (y, x, z, channel, time); return (z, y, x).
    array = scipy.io.loadmat(path, variable_names=[MAT_VARIABLE])[MAT_VARIABLE]
    return np.transpose(array[:, :, :, channel, 0], (2, 0, 1)).astype(np.float64)


def save_stack(path, stack):
    # Volocity layout, with the stack in both channels.
    array = np.transpose(np.asarray(stack), (1, 2, 0))[:, :, :, None, None]
    array = np.clip(array, 0, None) / array.max() * np.iinfo(np.uint16).max
    array = np.repeat(array, 2, axis=3)
    scipy.io.savemat(path, {MAT_VARIABLE: array.astype(np.uint16)})
