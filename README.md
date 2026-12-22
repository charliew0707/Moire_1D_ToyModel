# Moiré 1D Toy Model

A small Python toolkit for exploring the **Aubry–André–Harper (AAH) chain**: a one-dimensional
tight-binding model with a quasi-periodic, moiré-type potential. Despite its simplicity, the model
shows localization, a fractal energy spectrum (the Hofstadter butterfly) and topological edge states.

I built it as the capstone for a computational-physics course that follows Mark Newman's
*Computational Physics*. The core numerical methods (the eigensolvers, integration, fitting and
so on) are written from scratch in plain NumPy and kept short and well commented. Each one can be
swapped for its SciPy/NumPy counterpart with a command-line flag, which makes the library version
a cross-check on the hand-written one.

## The model

An open chain of N sites with Hamiltonian

```
H = -t (hopping between neighbours) + 2 λ cos(2π β n + φ) (on-site potential)
```

with β = (√5 − 1)/2, the golden mean. The ratio λ/t controls everything:

- **λ < t**: states are extended over the whole chain
- **λ = t**: the critical point, where the spectrum is a Cantor set
- **λ > t**: all states are localized

## What the code does

Eight scripts, one per stage, each writing CSV tables to `data/` and black-and-white figures to `figures/`:

| Stage | Script | What it looks at |
|------:|--------|------------------|
| 1 | `stage1_eigensolver` | Accuracy and cost of the hand-written eigensolver |
| 2 | `stage2_spectrum` | Spectrum versus λ, density of states, gaps |
| 3 | `stage3_localization` | Inverse participation ratio and localization length |
| 4 | `stage4_butterfly` | The fractal band structure from periodic approximants |
| 5 | `stage5_zak` | Zak phases and Chern numbers |
| 6 | `stage6_edge_states` | Edge states crossing the gaps as the phase φ varies |
| 7 | `stage7_montecarlo` | Random (Anderson) disorder and Monte Carlo error estimates |
| 8 | `stage8_duality` | Aubry–André duality seen with the Fourier transform |

## Who it is for

- Students in a computational-physics course who want to see these methods in readable code
- Instructors who want a worked example that ties numerics to real physics
- Anyone curious about localization or topology in quasi-periodic systems

You need basic Python and some quantum mechanics. No prior knowledge of the model is assumed;
the reports below explain it.

## Getting started

You need Python 3 and the packages NumPy, SciPy, pandas, matplotlib, seaborn and pytest.
The project uses [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/charliew0707/Moire_1D_ToyModel.git
cd Moire_1D_ToyModel
uv sync
uv run python -m pytest -q
```

All tests should pass. Then run any stage from the repository folder:

```
uv run python -m scripts.stage3_localization
```

Add `--help` to see the options of a script. Most scripts take `--eigensolver own` (our code,
the default for the smaller stages) or `--eigensolver scipy` (the library, faster for big
systems). Without uv, install the packages with pip and use `python` in place of `uv run python`.

You can also use the library directly:

```python
from moire.models import aah_chain
from moire.linalg import eigh_tridiagonal
from moire.observables import ipr

d, e = aah_chain(N=377, lam=2.0)
E, Z = eigh_tridiagonal(d, e, method="own")   # or method="scipy"
print(ipr(Z).mean())
```

## The reports

Three PDFs in `paper/` go with the code (LaTeX sources are alongside):

- **`explainer.pdf`**: the physics explained from the ground up, with worked examples
- **`capstone.pdf`**: the project written as a research-style paper: methods, benchmarks, results
- **`manual.pdf`**: the code and user manual: every technique used, how to run each stage, what to expect

## Repository layout

```
moire/       the library (models, eigensolvers, observables, topology, Monte Carlo, ...)
scripts/     the eight stage scripts, plus make_schematics.py
tests/       one test file per stage
data/        CSV output of the scripts
figures/     PDF figures
paper/       the three reports (.tex and .pdf), shared style file and references
```

## Conventions

- Energies are in units of the hopping t = 1, and the chain has open ends.
- Eigenvalues come back in ascending order, and eigenvectors are the columns of the returned matrix.
- Random numbers use a fixed seed, so Monte Carlo results repeat exactly.

## Author

Charlie Wade, MS student at The City College of New York (CCNY), CUNY.

Thanks to the course and to Mark Newman's *Computational Physics*, which the methods follow.
Parts of the code and writing were developed with the help of an AI assistant (Claude).
