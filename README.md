# Differentiable Hyperbolicity

[![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-4b44ce)](https://openreview.net/forum?id=rIudtwY0VM)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of the paper **“Bridging Arbitrary and Tree Metrics via Differentiable Gromov Hyperbolicity”** (accepted to NeurIPS 2025). The library provides differentiable estimators of Gromov hyperbolicity and several tree-metric fitting algorithms for graph data. If you build on this work, please cite the paper.

![Figure 1 from the paper](expes/figures/fig1.png)


## Installation

Requires Python 3.11 (the dependencies are pinned for this version).

```bash
git clone https://github.com/pierrehouedry/DifferentiableHyperbolicity.git
cd DifferentiableHyperbolicity
pip install -e .
```

## Usage

All examples below use the distance matrix of a small toy graph:

```python
import torch
import networkx as nx

graph = nx.random_geometric_graph(20, 0.35, seed=0)
distances = nx.floyd_warshall_numpy(graph)               # (20 x 20) shortest-path distances
distances_t = torch.tensor(distances, dtype=torch.float32)
```

### Computing the Gromov hyperbolicity

`compute_hyperbolicity` computes δ with the four-point condition. With `scale=0` the maximum is exact; with `scale > 0` it is replaced by a smooth maximum, which makes δ differentiable with respect to the distances.

```python
from differentiable_hyperbolicity.delta import compute_hyperbolicity

delta = compute_hyperbolicity(distances_t)                    # exact: 1.0
delta_smooth = compute_hyperbolicity(distances_t, scale=10)   # smooth approximation
```

This function builds all quadruples of points, so its memory grows as N⁴: use it on small matrices, or on random subsets of points as done in DeltaZero.

### Fitting a tree with DeltaZero

`deltazero_tree` optimizes the distances to lower their smooth hyperbolicity while staying close to the input, then extracts a tree rooted at `root`. It returns the matrix of distances in the tree.

```python
from differentiable_hyperbolicity.tree_fitting_methods.deltazero import deltazero_tree

tree = deltazero_tree(
    distances=distances_t,
    root=0,
    lr=0.1,
    n_batches=1,
    batch_size=64,
    scale_delta=1e-2,
    distance_reg=1.0,
    num_epochs=200,
    gpu=False,
    verbose=False,
)

compute_hyperbolicity(torch.tensor(tree, dtype=torch.float32))   # ~0: the result is a tree metric
```

### Fitting a tree with the baseline methods

The other methods compared in the paper are in `differentiable_hyperbolicity/tree_fitting_methods/` (Gromov, HCC, TreeRep, Layering, Neighbor Joining). For example:

```python
from differentiable_hyperbolicity.tree_fitting_methods.gromov import gromov_tree
from differentiable_hyperbolicity.tree_fitting_methods.hccfit import HccLinkage

tree_gromov = gromov_tree(distances, 0)   # tree distances, root 0

hcc = HccLinkage(distances)
hcc.fit_tree(0)
tree_hcc = hcc.d_T
```

### Reproducing the experiments of the paper

The distance matrices and graphs of the C. elegans and CS PhD datasets are included in `datasets/`. Run the commands from the root of the repository.

The baselines are compared with `expes/benchmark.py`, which writes the average L1 error, distortion and run time to `expes/results_expes/benchmark_<dataset>.txt`:

```bash
mkdir -p expes/results_expes
python expes/benchmark.py --dataset celegan --methods hcc gromov treerep layering --num_expe 20
```

DeltaZero is run with `expes/grid_search.py`, over the hyperparameters listed in `expes/configs/grid_search.yaml`. Set the `dataset` field of this file to the distance matrix to use (for instance `datasets/D_celegan.pkl`), then run:

```bash
python expes/grid_search.py --config-path expes/configs/grid_search.yaml
```

The results are saved in `expes/results_expes/<dataset>_<timestamp>/`.

## Repository structure

```
.
├── differentiable_hyperbolicity/   # Core library (delta computation, utilities, tree fitting)
├── datasets/                       # C. elegans and CS PhD datasets
└── expes/
    ├── benchmark.py                # Baseline tree fitting methods
    ├── grid_search.py              # DeltaZero hyperparameter search
    ├── configs/                    # Configuration of the grid search
    └── figures/                    # Figure 1 of the paper
```

## Citation

```bibtex
@inproceedings{houedry2025bridging,
  title     = {Bridging Arbitrary and Tree Metrics via Differentiable Gromov Hyperbolicity},
  author    = {Houedry, Pierre and Courty, Nicolas and Martin-Baillon, Florestan and Chapel, Laetitia and Vayer, Titouan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025}
}
```

## License

This project is licensed under the MIT License (see [LICENSE](LICENSE)).
