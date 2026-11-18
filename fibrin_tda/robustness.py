"""Experiments assessing the validity of the centre crop."""

from dataclasses import dataclass, field
from itertools import combinations, product

import numpy as np
from scipy import stats

from .distances import distance_matrix, total_wasserstein
from .persistence import cubical_persistence, filter_persistence
from .preprocess import CROP_SIZE, intensity_centre, preprocess, random_centres

SHIFTS = range(-100, 101, 20)


def crop_diagram(stack, centre, size=CROP_SIZE):
    image = preprocess(stack, centre=centre, size=size)
    return filter_persistence(cubical_persistence(image))


def shift_distances(stack, shifts=SHIFTS, size=CROP_SIZE):
    """Distances from the centre crop to crops shifted by each (dy, dx)."""
    cy, cx = intensity_centre(stack)
    reference = crop_diagram(stack, (cy, cx), size)
    magnitudes, distances = [], []
    for dy, dx in product(shifts, repeat=2):
        if dy == 0 and dx == 0:
            continue
        shifted = crop_diagram(stack, (cy + dy, cx + dx), size)
        magnitudes.append(np.hypot(dy, dx))
        distances.append(total_wasserstein(reference, shifted))
    return np.array(magnitudes), np.array(distances)


def summarise_shifts(magnitudes, distances):
    magnitudes = np.concatenate(magnitudes)
    distances = np.concatenate(distances)
    levels = np.unique(np.round(magnitudes, 6))
    rounded = np.round(magnitudes, 6)
    means = np.array([distances[rounded == m].mean() for m in levels])
    sds = np.array([distances[rounded == m].std(ddof=1) for m in levels])
    r, p = stats.pearsonr(magnitudes, distances)
    return {"magnitude": levels, "mean": means, "sd": sds, "r": r, "p": p}


@dataclass
class RandomCropDistances:
    centre_to_random: np.ndarray
    between_random: np.ndarray
    centre_diagram: dict = field(repr=False)

    @property
    def ratio(self):
        return self.centre_to_random.mean() / self.between_random.mean()


def random_crop_distances(stack, n_crops=10, size=CROP_SIZE, rng=None):
    centre = crop_diagram(stack, intensity_centre(stack), size)
    crops = [
        crop_diagram(stack, c, size)
        for c in random_centres(stack.shape, n_crops, size, rng)
    ]
    return RandomCropDistances(
        centre_to_random=np.array([total_wasserstein(centre, c) for c in crops]),
        between_random=np.array([total_wasserstein(a, b) for a, b in combinations(crops, 2)]),
        centre_diagram=centre,
    )


def centre_crop_bias(results):
    """t-test of the ratio of mean centre-to-random to mean between-random
    distance against 1."""
    ratios = np.array([r.ratio for r in results])
    test = stats.ttest_1samp(ratios, 1.0)
    return {
        "centre_to_random": np.array([r.centre_to_random.mean() for r in results]),
        "between_random": np.array([r.between_random.mean() for r in results]),
        "ratio": ratios,
        "t": test.statistic,
        "p": test.pvalue,
    }


def intra_versus_inter(results, individuals=None, n_jobs=1):
    """Paired t-test of each stack's mean centre-to-random distance against
    its mean distance to the centre crops of other patients' stacks."""
    n = len(results)
    individuals = np.arange(n) if individuals is None else np.asarray(individuals)
    between = distance_matrix([r.centre_diagram for r in results], n_jobs=n_jobs)
    inter = np.array([between[i, individuals != individuals[i]].mean() for i in range(n)])
    intra = np.array([r.centre_to_random.mean() for r in results])
    test = stats.ttest_rel(intra, inter)
    return {"intra": intra, "inter": inter, "between": between,
            "t": test.statistic, "p": test.pvalue}
