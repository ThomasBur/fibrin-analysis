"""Command-line interface reproducing the analyses.

    python -m fibrin_tda synthetic   --out data/synthetic
    python -m fibrin_tda treatment   --stacks data/stacks --groups data/groups.csv
    python -m fibrin_tda timepoints  --stacks data/stacks --groups data/groups.csv
    python -m fibrin_tda robustness  --stacks data/stacks --groups data/groups.csv
    python -m fibrin_tda figure
"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from . import plotting
from .clustering import cluster
from .distances import distance_matrix
from .io import FIBRIN_CHANNEL, find_samples, load_stack, read_groups
from .persistence import cached_diagram, cubical_persistence, filter_persistence
from .preprocess import CROP_SIZE, crop_origin, intensity_centre, preprocess
from .robustness import (
    centre_crop_bias,
    intra_versus_inter,
    random_crop_distances,
    shift_distances,
    summarise_shifts,
)
from .stats import pairwise_permanova, permanova
from .synthetic import fibre_stack, make_dataset
from .vectorise import VECTORISATIONS


def _centre_diagram(sample, cache, crop_size, channel):
    def compute():
        stack = load_stack(sample.path, channel)
        return cubical_persistence(preprocess(stack, size=crop_size))
    return cached_diagram(Path(cache) / f"{sample.sample_id}_ch{channel}.npz", compute)


def compute_diagrams(samples, cache, crop_size=CROP_SIZE, channel=FIBRIN_CHANNEL, n_jobs=1):
    work = partial(_centre_diagram, cache=cache, crop_size=crop_size, channel=channel)
    if n_jobs == 1:
        return [work(s) for s in samples]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        return list(pool.map(work, samples))


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=float)
    print(json.dumps(data, indent=2, default=float))


def _cluster_vectorisations(diagrams, names, out):
    curves, chosen, rows = {}, {}, {}
    for method, vectorise in VECTORISATIONS.items():
        labels, k, curve = cluster(vectorise(diagrams))
        curves[method], chosen[method], rows[method] = curve, k, labels
    plotting.elbow_plot(curves, chosen, out / "elbow.pdf")
    with open(out / "clusters.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", *VECTORISATIONS])
        for i, name in enumerate(names):
            writer.writerow([name, *(int(rows[m][i]) for m in VECTORISATIONS)])
    return chosen


def _select_samples(args, select=lambda s: True):
    excluded = set(args.exclude)
    samples = find_samples(args.stacks, read_groups(args.groups))
    return [s for s in samples if select(s) and s.patient_id not in excluded]


def _output_name(name, args):
    if args.exclude:
        name = f"{name}_without_{'-'.join(args.exclude)}"
    return name


def _prepare(args, select, order=None):
    samples = _select_samples(args, select)
    if order is not None:
        samples.sort(key=order)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    diagrams = compute_diagrams(samples, out / "diagrams", args.crop_size, args.channel, args.jobs)
    diagrams = [filter_persistence(d) for d in diagrams]
    distances = distance_matrix(diagrams, n_jobs=args.jobs)
    return samples, diagrams, distances, out


def run_treatment(args):
    samples, diagrams, distances, out = _prepare(args, lambda s: s.timepoint == args.timepoint)
    out = out / _output_name(f"treatment_{args.timepoint}", args)
    out.mkdir(exist_ok=True)
    names = [s.patient_id for s in samples]
    groups = [s.group for s in samples]
    np.savetxt(out / "distances.csv", distances, delimiter=",")
    plotting.heat_matrix(distances, names, groups, out / "heat_matrix.pdf")
    plotting.mds_plot(distances, names, groups, out / "mds.pdf", legend_title="Treatment")
    result = permanova(distances, groups, permutations=args.permutations, rng=args.seed)
    chosen = _cluster_vectorisations(diagrams, names, out)
    _write_json(out / "summary.json", {
        "pseudo_f": result.statistic,
        "p_value": result.p_value,
        "permutations": result.permutations,
        "exact": result.exact,
        "excluded": args.exclude,
        "clusters": chosen,
    })


def run_timepoints(args):
    rank = {t: i for i, t in enumerate(args.timepoints)}
    samples, diagrams, distances, out = _prepare(
        args, lambda s: s.timepoint in rank, order=lambda s: (rank[s.timepoint], s.patient_id)
    )
    name = f"timepoints_{'-'.join(args.timepoints)}"
    if args.within_patient:
        name += "_within-patient"
    out = out / _output_name(name, args)
    out.mkdir(exist_ok=True)
    names = [s.patient_id for s in samples]
    times = [s.timepoint for s in samples]
    strata = [s.patient_id for s in samples] if args.within_patient else None
    np.savetxt(out / "distances.csv", distances, delimiter=",")
    plotting.heat_matrix(distances, names, times, out / "heat_matrix.pdf")
    plotting.mds_plot(distances, names, times, out / "mds.pdf", legend_title="Blood draw time")
    overall = permanova(distances, times, permutations=args.permutations, exact=False,
                        strata=strata, rng=args.seed)
    pairwise = pairwise_permanova(distances, times, permutations=args.permutations,
                                  exact=False, strata=strata, rng=args.seed)
    chosen = _cluster_vectorisations(diagrams, [s.sample_id for s in samples], out)
    _write_json(out / "summary.json", {
        "pseudo_f": overall.statistic,
        "p_value": overall.p_value,
        "within_patient": args.within_patient,
        "excluded": args.exclude,
        "pairwise": {
            f"{a} vs {b}": {"pseudo_f": r.statistic, "p_bonferroni": r.p_value}
            for (a, b), r in pairwise.items()
        },
        "clusters": chosen,
    })


def _crop_experiments(sample, rng, channel, size, n_crops):
    print(f"robustness: {sample.sample_id}", flush=True)
    stack = load_stack(sample.path, channel)
    magnitudes, distances = shift_distances(stack, size=size)
    crops = random_crop_distances(stack, n_crops, size, rng)
    return magnitudes, distances, crops


def run_robustness(args):
    samples = _select_samples(args)
    out = Path(args.out) / _output_name("robustness", args)
    out.mkdir(parents=True, exist_ok=True)
    rngs = np.random.default_rng(args.seed).spawn(len(samples))
    work = partial(_crop_experiments, channel=args.channel, size=args.crop_size,
                   n_crops=args.n_crops)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        magnitudes, distances, crops = zip(*pool.map(work, samples, rngs))

    shifts = summarise_shifts(magnitudes, distances)
    bias = centre_crop_bias(crops)
    individuals = [s.patient_id for s in samples]
    spread = intra_versus_inter(crops, individuals, n_jobs=args.jobs)

    plotting.shift_plot(shifts, out / "fig_shift.pdf")
    plotting.distributions_plot(
        np.concatenate([c.between_random for c in crops]),
        np.concatenate([c.centre_to_random for c in crops]),
        spread["between"][np.not_equal.outer(individuals, individuals)],
        out / "fig_distributions.pdf",
    )

    def mean_sd(x):
        return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1))}

    _write_json(out / "summary.json", {
        "shift": {
            "by_magnitude": {f"{m:.1f}": {"mean": mu, "sd": sd}
                             for m, mu, sd in zip(shifts["magnitude"], shifts["mean"], shifts["sd"])},
            "pearson_r": shifts["r"],
            "p": shifts["p"],
        },
        "centre_crop_bias": {
            "centre_to_random": mean_sd(bias["centre_to_random"]),
            "between_random": mean_sd(bias["between_random"]),
            "ratio": mean_sd(bias["ratio"]),
            "t": bias["t"],
            "p": bias["p"],
        },
        "intra_versus_inter": {
            "intra": mean_sd(spread["intra"]),
            "inter": mean_sd(spread["inter"]),
            "t": spread["t"],
            "p": spread["p"],
        },
    })


def run_figure(args):
    if args.stack:
        raw = load_stack(args.stack, args.channel)
    else:
        raw = fibre_stack((21, 1000, 1000), n_fibres=4000, falloff=0.3, rng=args.seed)
    centre = intensity_centre(raw)
    y0, x0 = crop_origin(raw.shape, centre, args.crop_size)
    image = preprocess(raw, centre=centre, size=args.crop_size)
    diagram = filter_persistence(cubical_persistence(image))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plotting.pipeline_figure(raw, (y0, x0, args.crop_size), image, diagram, args.out)
    print(f"wrote {args.out}")


def run_synthetic(args):
    make_dataset(args.out, rng=args.seed)
    print(f"wrote {args.out}")


def build_parser():
    parser = argparse.ArgumentParser(prog="fibrin_tda", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--stacks", required=True, help="directory of {patient}_sample_{1-4}.mat")
    common.add_argument("--groups", required=True, help="CSV with columns patient_id, group")
    common.add_argument("--out", default="results")
    common.add_argument("--crop-size", type=int, default=CROP_SIZE)
    common.add_argument("--channel", type=int, default=FIBRIN_CHANNEL,
                        help=f"channel of .mat stacks to analyse (0-based; default {FIBRIN_CHANNEL})")
    common.add_argument("--permutations", type=int, default=9999)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--jobs", type=int, default=1)
    common.add_argument("--exclude", nargs="+", default=[], metavar="PATIENT",
                        help="patients to leave out of the analysis")

    p = commands.add_parser("treatment", parents=[common], help="compare treatment groups")
    p.add_argument("--timepoint", default="day30")
    p.set_defaults(func=run_treatment)

    p = commands.add_parser("timepoints", parents=[common], help="compare blood draw times")
    p.add_argument("--timepoints", nargs="+", default=["pre", "post", "day1"])
    p.add_argument("--within-patient", action="store_true",
                   help="permute labels within patients (repeated measures)")
    p.set_defaults(func=run_timepoints)

    p = commands.add_parser("robustness", parents=[common], help="crop robustness experiments")
    p.add_argument("--n-crops", type=int, default=10)
    p.set_defaults(func=run_robustness)

    p = commands.add_parser("figure", help="figure illustrating the pipeline")
    p.add_argument("--stack", help="stack to illustrate (default: a synthetic one)")
    p.add_argument("--channel", type=int, default=FIBRIN_CHANNEL)
    p.add_argument("--crop-size", type=int, default=CROP_SIZE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/fig_pipeline.pdf")
    p.set_defaults(func=run_figure)

    p = commands.add_parser("synthetic", help="write a synthetic dataset")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=run_synthetic)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
