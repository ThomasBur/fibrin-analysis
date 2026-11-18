"""Vectorisations of persistence diagrams.

Each function takes a list of diagrams and returns a feature matrix with one
row per diagram, with the features of each homological dimension side by
side. Grids are shared by the whole collection, so that each entry of a
feature vector refers to the same filtration value for every diagram.
"""

import numpy as np
from gudhi.representations import Landscape, PersistenceImage

DIMS = (0, 1, 2)
BETTI_RESOLUTION = 1000
NUM_LANDSCAPES = 3
LANDSCAPE_RESOLUTION = 200
IMAGE_BANDWIDTH = 0.1
IMAGE_RESOLUTION = 50
IMAGE_POINTS = 1000
RANK_RESOLUTION = 80
RANK_DIMS = (0, 1)


def betti_curve(intervals, t):
    betti = np.zeros(len(t))
    for b, d in intervals:
        betti[(t >= b) & (t < d)] += 1
    return betti


def betti_curves(diagrams, resolution=BETTI_RESOLUTION):
    # Images are normalised to [0, 1] and essential classes die at 1, so
    # [0, 1] covers every diagram.
    t = np.linspace(0, 1, resolution)
    return np.array([np.concatenate([betti_curve(d[dim], t) for dim in DIMS]) for d in diagrams])


def birth_death_range(points):
    stacked = np.vstack(points)
    return [stacked[:, 0].min(), stacked[:, 1].max()]


def persistence_landscapes(diagrams):
    blocks = []
    for dim in DIMS:
        points = [d[dim] for d in diagrams]
        land = Landscape(num_landscapes=NUM_LANDSCAPES, resolution=LANDSCAPE_RESOLUTION,
                         sample_range=birth_death_range(points))
        blocks.append(land.fit_transform(points))
    return np.hstack(blocks)


def most_persistent(points, n=IMAGE_POINTS):
    persistence = points[:, 1] - points[:, 0]
    return points[np.argsort(persistence)[-n:]]


def persistence_image_transformer(points):
    """Weights are persistence over the collection's largest persistence.
    Returns the fitted transformer and the points kept."""
    points = [most_persistent(p) for p in points]
    max_persistence = max(np.max(p[:, 1] - p[:, 0]) for p in points)
    pim = PersistenceImage(bandwidth=IMAGE_BANDWIDTH, resolution=[IMAGE_RESOLUTION] * 2,
                           weight=lambda point: point[1] / max_persistence)
    return pim.fit(points), points


def persistence_images(diagrams):
    blocks = []
    for dim in DIMS:
        pim, points = persistence_image_transformer([d[dim] for d in diagrams])
        blocks.append(pim.transform(points))
    return np.hstack(blocks)


def rank_function(points, grid):
    births, deaths = points[:, 0], points[:, 1]
    ranks = np.zeros((len(grid), len(grid)))
    for i, s in enumerate(grid):
        for j, t in enumerate(grid):
            if t >= s:
                ranks[i, j] = np.sum((births <= s) & (deaths >= t))
    return ranks


def rank_functions(diagrams):
    grid = np.linspace(0, 1, RANK_RESOLUTION)
    return np.array([np.concatenate([rank_function(d[dim], grid).ravel() for dim in RANK_DIMS])
                     for d in diagrams])


VECTORISATIONS = {
    "betti_curves": betti_curves,
    "landscapes": persistence_landscapes,
    "persistence_images": persistence_images,
    "rank_functions": rank_functions,
}
