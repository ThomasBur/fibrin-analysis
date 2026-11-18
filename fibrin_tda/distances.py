"""Total 2-Wasserstein distances between persistence diagrams."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from gudhi.hera import wasserstein_distance

RELATIVE_ERROR = 0.01


def total_wasserstein(a, b):
    # Square root of the sum of squared distances over dimensions.
    squared = [
        wasserstein_distance(a[d], b[d], order=2, internal_p=2, delta=RELATIVE_ERROR) ** 2
        for d in sorted(a)
    ]
    return float(np.sqrt(sum(squared)))


def _pair_distance(pair):
    return total_wasserstein(*pair)


def distance_matrix(diagrams, n_jobs=1):
    n = len(diagrams)
    pairs = list(combinations(range(n), 2))
    tasks = [(diagrams[i], diagrams[j]) for i, j in pairs]
    if n_jobs == 1:
        values = [_pair_distance(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            values = list(pool.map(_pair_distance, tasks))
    matrix = np.zeros((n, n))
    for (i, j), value in zip(pairs, values):
        matrix[i, j] = matrix[j, i] = value
    return matrix
