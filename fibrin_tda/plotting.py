import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch, Rectangle
from scipy.spatial.distance import pdist
from sklearn.manifold import MDS

from .vectorise import (
    BETTI_RESOLUTION,
    LANDSCAPE_RESOLUTION,
    NUM_LANDSCAPES,
    RANK_RESOLUTION,
    betti_curves,
    birth_death_range,
    persistence_image_transformer,
    persistence_landscapes,
    rank_function,
)


# Display names and order of groups and blood draw times in figures.
LABELS = {
    "standard": "Standard (10 days)",
    "intervention": "Intervention (30 days)",
    "pre": "Before surgery",
    "post": "Immediately after surgery",
    "day1": "One day after surgery",
    "day30": "30 days after surgery",
}
ORDER = list(LABELS)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
MARKERS = ["o", "^", "s", "D"]


def _categories(labels):
    present = set(labels)
    known = [c for c in ORDER if c in present]
    return known + sorted(present - set(known))


def _style(labels):
    return {
        c: (LABELS.get(c, str(c)), COLORS[i % len(COLORS)], MARKERS[i % len(MARKERS)])
        for i, c in enumerate(_categories(labels))
    }


def heat_matrix(distances, names, labels, path):
    style = _style(labels)
    rank = {c: i for i, c in enumerate(style)}
    order = sorted(range(len(names)), key=lambda i: (rank[labels[i]], str(names[i])))
    distances = np.asarray(distances)[np.ix_(order, order)]
    names = [names[i] for i in order]
    labels = [labels[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(distances, cmap="viridis")
    fontsize = 8 if len(names) <= 20 else 6
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=fontsize)
    ax.set_yticks(range(len(names)), names, fontsize=fontsize)
    for ticks in (ax.get_xticklabels(), ax.get_yticklabels()):
        for tick, label in zip(ticks, labels):
            tick.set_color(style[label][1])
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            ax.axhline(i - 0.5, color="black", linestyle=":", linewidth=1)
            ax.axvline(i - 0.5, color="black", linestyle=":", linewidth=1)
    fig.colorbar(im, ax=ax, label="2-Wasserstein distance")
    handles = [Patch(color=color, label=name) for name, color, _ in style.values()]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=len(handles), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _draw_diagram(ax, diagram, size=8):
    for dim, points in sorted(diagram.items()):
        ax.scatter(points[:, 0], points[:, 1], s=size, alpha=0.6, linewidths=0,
                   label=f"$H_{dim}$")
    ax.plot([0, 1], [0, 1], color="grey", linewidth=0.8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("Birth")
    ax.set_ylabel("Death")
    ax.legend(loc="lower right", markerscale=max(1, 8 / size))


# Style for figures printed at the text width of the paper.
PRINT_STYLE = {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
               "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
               "lines.linewidth": 1}


def pipeline_figure(raw, crop, image, diagram, path, dim=1):
    """crop is the (y0, x0, size) of the analysed window, image the
    pre-processed crop and diagram its filtered persistence diagram."""
    with plt.rc_context(PRINT_STYLE):
        fig = plt.figure(figsize=(7, 4), layout="constrained")
        top, bottom = fig.subfigures(2, 1)
        top = top.subplots(1, 3)
        bottom = bottom.subplots(1, 4)

        ax = top[0]
        y0, x0, size = crop
        ax.imshow(raw.max(axis=0), cmap="gray")
        ax.add_patch(Rectangle((x0, y0), size, size, fill=False, edgecolor="tab:orange", linewidth=1))
        ax.set_title("(a) Raw z-stack (maximum projection)")
        ax.axis("off")

        ax = top[1]
        ax.imshow(image[len(image) // 2], cmap="gray", vmin=0, vmax=1)
        ax.set_title("(b) Pre-processed crop (middle slice)")
        ax.axis("off")

        ax = top[2]
        _draw_diagram(ax, diagram, size=2)
        ax.set_title("(c) Persistence diagram")

        ax = bottom[0]
        curves = betti_curves([diagram]).reshape(len(diagram), BETTI_RESOLUTION)
        grid = np.linspace(0, 1, BETTI_RESOLUTION)
        for d, curve in zip(sorted(diagram), curves):
            ax.plot(grid, curve, label=f"$H_{d}$")
        ax.set_xlabel("Filtration value")
        ax.set_ylabel("Betti number")
        ax.legend()
        ax.set_title("(d) Betti curves")

        points = diagram[dim]
        ax = bottom[1]
        landscapes = persistence_landscapes([diagram])
        landscapes = landscapes.reshape(-1, NUM_LANDSCAPES, LANDSCAPE_RESOLUTION)[dim]
        grid = np.linspace(*birth_death_range([points]), LANDSCAPE_RESOLUTION)
        for k, landscape in enumerate(landscapes, start=1):
            ax.plot(grid, landscape, label=rf"$\lambda_{k}$")
        ax.set_xlabel("Filtration value")
        ax.legend()
        ax.set_title(f"(e) Persistence landscapes ($H_{dim}$)")

        ax = bottom[2]
        transformer, prominent = persistence_image_transformer([points])
        resolution = transformer.resolution
        pixels = transformer.transform(prominent)[0].reshape(resolution[1], resolution[0])
        im = ax.imshow(pixels, origin="lower", extent=transformer.im_range_fixed_, aspect="auto",
                       cmap="viridis")
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("Birth")
        ax.set_ylabel("Persistence")
        ax.set_title(f"(f) Persistence image ($H_{dim}$)")

        ax = bottom[3]
        grid = np.linspace(0, 1, RANK_RESOLUTION)
        ranks = rank_function(points, grid)
        ranks = np.ma.masked_where(ranks == 0, ranks)
        im = ax.imshow(ranks.T, origin="lower", extent=[0, 1, 0, 1], aspect="auto",
                       cmap="viridis", norm=LogNorm())
        fig.colorbar(im, ax=ax, label="Rank")
        ax.set_xlabel("Birth")
        ax.set_ylabel("Death")
        ax.set_title(f"(g) Rank function ($H_{dim}$)")

        fig.savefig(path)
        plt.close(fig)


def mds_embedding(distances):
    mds = MDS(n_components=3, metric="precomputed", init="classical_mds", random_state=0)
    return mds.fit_transform(distances)


def kruskal_stress(distances, coords):
    original = np.asarray(distances)[np.triu_indices(len(coords), 1)]
    embedded = pdist(coords)
    return float(np.sqrt(np.sum((original - embedded) ** 2) / np.sum(original ** 2)))


def mds_plot(distances, names, labels, path, legend_title=None):
    coords = mds_embedding(distances)
    labels = np.asarray(labels)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    for label, (name, color, marker) in _style(labels).items():
        members = labels == label
        ax.scatter(*coords[members].T, label=name, color=color, marker=marker, s=40,
                   depthshade=False)
    for name, point in zip(names, coords):
        ax.text(*point, f" {name}", fontsize=7, fontweight="bold")
    for i in range(3):
        getattr(ax, f"set_{'xyz'[i]}label")(f"MDS dimension {i + 1}")
    ax.legend(title=legend_title, loc="upper left")
    fig.text(0.95, 0.05, f"Stress = {kruskal_stress(distances, coords):.4f}",
             ha="right", fontsize=8, style="italic")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def elbow_plot(curves, chosen, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, curve in curves.items():
        k = np.arange(1, len(curve) + 1)
        ax.plot(k, curve / curve[0], marker="o", label=f"{name} (k={chosen[name]})")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia (relative to k = 1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def shift_plot(summary, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    m, mean, sd = summary["magnitude"], summary["mean"], summary["sd"]
    ax.plot(m, mean, marker="o", markersize=3)
    ax.fill_between(m, mean - sd, mean + sd, alpha=0.25, linewidth=0)
    ax.set_xlabel("Spatial shift (pixels)")
    ax.set_ylabel("2-Wasserstein distance")
    ax.grid(linestyle=":", linewidth=0.5)
    p = "p < 0.0001" if summary["p"] < 1e-4 else f"p = {summary['p']:.4f}"
    ax.text(0.97, 0.05, f"r = {summary['r']:.3f}, {p}", transform=ax.transAxes,
            ha="right", fontsize=8, color="grey")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def distributions_plot(between_random, center_to_random, between_patient, path):
    groups = {
        "Between-random\n(within-image)": (between_random, "grey"),
        "Center to random\n(within-image)": (center_to_random, "#9ecae1"),
        "Between-patient": (between_patient, "#D55E00"),
    }
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (values, color) in enumerate(groups.values()):
        parts = ax.violinplot(values, positions=[i], showextrema=False, widths=0.7)
        for body in parts["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(0.8)
        ax.hlines(np.median(values), i - 0.2, i + 0.2, color="black")
    ax.set_xticks(range(len(groups)), groups.keys())
    ax.set_ylabel("2-Wasserstein distance")
    ax.grid(axis="y", linestyle=":", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
