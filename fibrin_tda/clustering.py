"""K-means clustering of vectorised diagrams with the elbow method."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

MAX_CLUSTERS = 10


def _kmeans(k):
    return KMeans(n_clusters=k, n_init=10, random_state=0)


def inertias(features):
    max_k = min(MAX_CLUSTERS, len(features) - 1)
    return np.array([_kmeans(k).fit(features).inertia_ for k in range(1, max_k + 1)])


def elbow(values):
    # The point furthest from the chord joining the ends of the curve.
    values = np.asarray(values, dtype=np.float64)
    k = np.arange(1, len(values) + 1)
    start = np.array([k[0], values[0]])
    chord = np.array([k[-1], values[-1]]) - start
    chord /= np.linalg.norm(chord)
    offsets = np.column_stack([k, values]) - start
    distances = np.abs(offsets[:, 0] * chord[1] - offsets[:, 1] * chord[0])
    return int(k[np.argmax(distances)])


def cluster(features):
    """Standardise each feature, then cluster with k at the elbow.
    Returns the labels, k and the inertia curve."""
    features = StandardScaler().fit_transform(features)
    curve = inertias(features)
    k = elbow(curve)
    return _kmeans(k).fit_predict(features), k, curve
