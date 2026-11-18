# Persistent homology of fibrin networks

Code to accompany *Persistent Homology as a Morphological Signature of Fibrin
Networks*. It computes persistence diagrams of 3D confocal z-stacks of fibrin
networks, compares them using total 2-Wasserstein distances and PERMANOVA,
clusters vectorised diagrams, and runs the manuscript's crop-robustness
experiments.


## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Stacks are MATLAB files, each holding a variable `Greyscale_16Bit` with axes
(y, x, z, channel, time). Our fibrin images were in the second channel.

Stacks are named `{patient}_sample_{draw}.mat`, where draws 1 to 4 are taken
before surgery (`pre`), immediately after (`post`), one day after (`day1`) and
30 days after (`day30`). Treatment groups are given in a CSV file:

```
patient_id,group
12,standard
17,intervention
...
```

To try the pipeline without data, generate synthetic data with the same layout
(stacks in `data/synthetic/stacks`, groups in `data/synthetic/groups.csv`):

```bash
python -m fibrin_tda synthetic --out data/synthetic
```

## Analyses

```bash
# Treatment groups at 30 days post-surgery (exact PERMANOVA, clustering)
python -m fibrin_tda treatment --stacks data/stacks --groups data/groups.csv

# Before, immediately after and one day after surgery
python -m fibrin_tda timepoints --stacks data/stacks --groups data/groups.csv

# Robustness of the centre crop
python -m fibrin_tda robustness --stacks data/stacks --groups data/groups.csv
```

Each command writes a `summary.json` and figures under `results/`. Use
`--jobs N` to parallelise, and `--crop-size` for stacks smaller than the
default 400 pixels (e.g. `--crop-size 80` with the synthetic data).

Further options:

- `figure` draws the pipeline, from the raw stack to persistence
  signatures, for a synthetic stack.
- `--exclude 17 58` leaves the given patients out
- `timepoints --within-patient` restricts permutations to within patients,
  accounting for repeated measures.
- `timepoints --timepoints pre post day1 day30` includes all four draws.

## Method

Pre-processing (`fibrin_tda/preprocess.py`):

1. Find the centre of the stack as the median of the cumulative intensity
   along each lateral axis, and crop a 400 by 400 pixel window.
2. Average neighbouring slices with a 3-slice box filter and subsample in z
   with stride 2.
3. Apply a Gaussian filter with sigma = 1 in x and y.
4. Clip to the 1st and 99th percentiles and rescale to [0, 1].
5. Invert, so that fibres are dark.

Persistence diagrams in dimensions 0, 1 and 2 are computed from the sublevel
set filtration of the cubical complex of the image with GUDHI. Essential
classes die at 1. Before comparison, points with persistence below 0.02 are
removed.

Diagrams are vectorised as Betti curves (resolution 1000), the first three
persistence landscapes (resolution 200), persistence images (bandwidth 0.1,
50 by 50, the 1000 most persistent points, weighted linearly by persistence)
and rank functions of dimensions 0 and 1 (80 by 80). Each feature is
standardised, and the vectors are clustered with k-means, with k chosen at
the elbow of the within-cluster sum of squares.

## Tests

```bash
python -m pytest
```
