"""Persistence diagrams of greyscale images as cubical complexes.

A diagram is stored as a dict mapping homological dimension to an (n, 2)
array of (birth, death) pairs.
"""

from pathlib import Path

import gudhi
import numpy as np

MIN_PERSISTENCE = 0.02


def cubical_persistence(image):
    # Voxels are top-dimensional cells. Images are in [0, 1], so essential
    # classes die at 1.
    complex_ = gudhi.CubicalComplex(top_dimensional_cells=image)
    complex_.compute_persistence(homology_coeff_field=2, min_persistence=0)
    diagram = {}
    for dim in range(image.ndim):
        intervals = complex_.persistence_intervals_in_dimension(dim)
        intervals = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
        intervals[np.isinf(intervals[:, 1]), 1] = 1.0
        diagram[dim] = intervals
    return diagram


def filter_persistence(diagram, min_persistence=MIN_PERSISTENCE):
    return {
        dim: points[points[:, 1] - points[:, 0] >= min_persistence]
        for dim, points in diagram.items()
    }


def save_diagram(path, diagram):
    np.savez_compressed(path, **{f"H{dim}": points for dim, points in diagram.items()})


def load_diagram(path):
    with np.load(path) as data:
        return {int(key[1:]): data[key] for key in data.files}


def cached_diagram(path, compute):
    path = Path(path)
    if path.exists():
        return load_diagram(path)
    diagram = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_diagram(path, diagram)
    return diagram
