# Moiré 1D Toy Model

What happens to an electron when two repeating patterns don't line up? This project computes the answer for the simplest case I could find, and builds the numerical tools from scratch to do it.

Charlie Wade, MS, City College of New York
Final project for a computational physics course based on Mark Newman's *Computational Physics*.

## The idea

If you lay two grids on top of each other with slightly different spacings, a new, much larger pattern appears. That's a moiré pattern. In twisted bilayer graphene, a moiré pattern like this changes the electronic behavior so dramatically that at a particular "magic" twist angle the material can become a superconductor.

I wanted to see the core of that idea in the simplest setting possible. So this project looks at a single electron hopping along a one-dimensional row of atoms. The energy of each site rises and falls like a cosine wave, but the wave's period doesn't match the spacing of the atoms. This is called the Aubry–André–Harper model. When the mismatch is an irrational number (I use the golden ratio), the pattern never repeats. There is no repeating unit, no band-structure formula, and no way to write down the energy levels. You have to compute them.

## What you find when you compute them

Even in one dimension, the model does a lot:

- **The electron can get stuck.** If the cosine is weak, the electron spreads across the whole chain. If it's strong, the electron is trapped near one spot. The switch happens at exactly one value of the strength, and that value is known exactly, so it makes a good test of the code.
- **The energy levels form a fractal.** The allowed energies have gaps, and gaps inside the gaps, forever. Plot them against the mismatch and you get the famous Hofstadter butterfly.
- **Special states live at the ends of the chain.** On a finite chain, some states sit at the two ends with energies inside the gaps. They are tied to a quantized number that can be computed, and which comes from a hidden second dimension of the problem.

## What this project is, and isn't

This is a numerical methods project first. Everything important is written by hand: the eigenvalue solvers, integration, differentiation, interpolation, curve fitting, Fourier transforms, and Monte Carlo sampling. The only libraries doing real work are numpy, scipy and pandas for arrays and data, and matplotlib and seaborn for plots. Every result is checked against a case with a known answer.

It is not a model of twisted bilayer graphene. The chain has no Dirac cones, no two-dimensional structure and no interactions between electrons. It borrows the moiré idea and nothing more.

## How the project is organized

The work is split into seven stages. Each has its own script and its own tests.

1. Eigenvalue solvers: a QR algorithm for the chain and a Jacobi method for small matrices. **(done)**
2. How the energy levels change as the cosine gets stronger, and where the gaps are.
3. Measuring how spread out or trapped an electron is, and how far a trapped one reaches.
4. The Hofstadter butterfly.
5. The Zak phase, a quantity that tells you whether a band is topological.
6. The edge states, and counting how they cross the gaps.
7. Monte Carlo: random disorder instead of a cosine, to see how it compares.

I'll update this list as stages are finished.

## Using your own code or the library's

By default, every numerical method is my own code. Each one can be switched to the numpy or scipy version from the command line, which is useful both for speed and for checking that my code gives the same answer.

```bash
uv run python -m scripts.stage1_eigensolver                      # my QR solver (default)
uv run python -m scripts.stage1_eigensolver --eigensolver scipy  # the library's solver
```

For scale: on a 987-site chain, my solver takes about 4 seconds and the library's takes about 0.05. The answers agree to about 14 decimal places.

## Running it

You'll need [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
git clone https://github.com/charliew0707/Moire_1D_ToyModel.git
cd Moire_1D_ToyModel
uv sync
```

Run the tests:

```bash
uv run python -m tests.test_stage1
```

Run a stage:

```bash
uv run python -m scripts.stage1_eigensolver
```

Add `--help` to any script to see its options. Data are saved as CSV files in `data/` and figures as PDFs in `figures/`.

## What's where

```
moire/      the library: eigenvalue solvers, the Hamiltonians, shared plot style
scripts/    one script per stage
tests/      checks against known answers
data/       output data
figures/    output figures
paper/      the written report (LaTeX)
```

## Who this is for

Anyone learning computational physics who would like to see numerical methods applied to something more interesting than a textbook exercise. Anyone curious how localization, fractals and topology can show up in a simple model. And anyone who wants to rerun the calculations with different numbers: every parameter is an option you can change, and the code is commented so it can be read.

## References

- S. Aubry and G. André, *Ann. Israel Phys. Soc.* **3**, 133 (1980).
- P. G. Harper, *Proc. Phys. Soc. A* **68**, 874 (1955).
- D. R. Hofstadter, *Phys. Rev. B* **14**, 2239 (1976).
- J. Zak, *Phys. Rev. Lett.* **62**, 2747 (1989).
- Y. E. Kraus et al., *Phys. Rev. Lett.* **109**, 106402 (2012).
- R. Bistritzer and A. H. MacDonald, *Proc. Natl. Acad. Sci. USA* **108**, 12233 (2011).
- M. Newman, *Computational Physics* (2013).
