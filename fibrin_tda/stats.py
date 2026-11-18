"""PERMANOVA on a distance matrix."""

from dataclasses import dataclass
from itertools import combinations
from math import factorial, prod

import numpy as np


@dataclass
class PermanovaResult:
    statistic: float
    p_value: float
    permutations: int
    exact: bool


def pseudo_f(sq_distances, codes, n_groups):
    n = len(codes)
    ss_total = sq_distances.sum() / (2 * n)
    ss_within = 0.0
    for g in range(n_groups):
        members = codes == g
        ss_within += sq_distances[np.ix_(members, members)].sum() / (2 * members.sum())
    return ((ss_total - ss_within) / (n_groups - 1)) / (ss_within / (n - n_groups))


def _distinct_arrangements(codes):
    counts = np.bincount(codes)
    n = len(codes)
    current = np.empty(n, dtype=codes.dtype)

    def fill(position):
        if position == n:
            yield current.copy()
            return
        for g in range(len(counts)):
            if counts[g]:
                counts[g] -= 1
                current[position] = g
                yield from fill(position + 1)
                counts[g] += 1

    yield from fill(0)


def _arrangement_count(codes):
    counts = np.bincount(codes)
    return factorial(len(codes)) // prod(factorial(int(c)) for c in counts)


def _shuffle(codes, strata, rng):
    if strata is None:
        return rng.permutation(codes)
    shuffled = codes.copy()
    for stratum in np.unique(strata):
        idx = np.flatnonzero(strata == stratum)
        shuffled[idx] = rng.permutation(codes[idx])
    return shuffled


def permanova(distances, labels, permutations=9999, exact=None, strata=None,
              max_exact=100_000, rng=None):
    """One-way PERMANOVA. Exact (every distinct labelling) when there are at
    most max_exact labellings, otherwise Monte Carlo. strata keeps
    permutations within blocks, such as patients, and forces Monte Carlo."""
    distances = np.asarray(distances, dtype=np.float64)
    codes = np.unique(np.asarray(labels), return_inverse=True)[1]
    n_groups = codes.max() + 1
    sq = distances ** 2
    observed = pseudo_f(sq, codes, n_groups)

    if strata is not None:
        strata = np.asarray(strata)
        exact = False
    if exact is None:
        exact = _arrangement_count(codes) <= max_exact

    if exact:
        statistics = np.array([pseudo_f(sq, c, n_groups) for c in _distinct_arrangements(codes)])
        hits = np.sum(statistics >= observed - 1e-12)
        return PermanovaResult(observed, hits / len(statistics), len(statistics), True)

    rng = np.random.default_rng(rng)
    statistics = np.array([
        pseudo_f(sq, _shuffle(codes, strata, rng), n_groups) for _ in range(permutations)
    ])
    hits = np.sum(statistics >= observed - 1e-12)
    return PermanovaResult(observed, (hits + 1) / (permutations + 1), permutations, False)


def pairwise_permanova(distances, labels, strata=None, **kwargs):
    """PERMANOVA for each pair of groups, Bonferroni corrected."""
    labels = np.asarray(labels)
    pairs = list(combinations(np.unique(labels), 2))
    results = {}
    for a, b in pairs:
        idx = np.flatnonzero((labels == a) | (labels == b))
        sub_strata = None if strata is None else np.asarray(strata)[idx]
        result = permanova(distances[np.ix_(idx, idx)], labels[idx], strata=sub_strata, **kwargs)
        result.p_value = min(1.0, result.p_value * len(pairs))
        results[(a, b)] = result
    return results
