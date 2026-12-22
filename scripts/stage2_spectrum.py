"""
Stage 2 -- spectrum versus modulation strength, IDS, DOS and gaps.
Author: Charlie Wade, MS CCNY

What this script does
  1. Diagonalises the open AAH chain (golden-mean beta, phase phi) for a grid of
     modulation strengths lambda and saves all levels  -> Fig. 1 (left) of the primer.
  2. At lambda = t: integrated density of states (IDS), density of states
     (DOS = d IDS / dE, two ways), and the table of gaps at IDS = frac(m beta).
  3. Size of the first gap versus lambda, compared with the weak-modulation
     (Bragg) prediction  gap = 2 lambda.

Every numerical method can be switched between our code ("own", default) and the
library ("scipy"/"numpy"):
    --eigensolver own|scipy   --integrator own|scipy
    --derivative own|numpy    --interp own|numpy

Usage:
    python -m scripts.stage2_spectrum
    python -m scripts.stage2_spectrum --eigensolver scipy --n-gaps 987
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain, GOLDEN
from moire.numerics import trapezoid, simpson
from moire.observables import (ids_on_grid, dos_from_ids, dos_gaussian,
                               gap_label_table, energy_at_ids)
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eigensolver", choices=["own", "scipy"], default="own")
    ap.add_argument("--integrator", choices=["own", "scipy"], default="own")
    ap.add_argument("--derivative", choices=["own", "numpy"], default="own")
    ap.add_argument("--interp", choices=["own", "numpy"], default="own")
    ap.add_argument("--n-spectrum", type=int, default=233, help="chain length, spectrum plot")
    ap.add_argument("--n-gaps", type=int, default=610, help="chain length, gap/DOS analysis")
    ap.add_argument("--phi", type=float, default=0.0, help="phase of the cosine")
    ap.add_argument("--n-lam", type=int, default=81, help="number of lambda values, spectrum")
    ap.add_argument("--lam-max", type=float, default=2.0)
    ap.add_argument("--outdir", default=".", help="repo root for data/ and figures/")
    return ap.parse_args()


def levels_of(N, lam, phi, solver):
    d, e = aah_chain(N, lam, phi=phi)
    return eigh_tridiagonal(d, e, vectors=False, method=solver)


def main():
    a = parse_args()
    out = a.outdir

    # ---- 1. spectrum versus lambda ------------------------------------------
    lams = np.linspace(0.0, a.lam_max, a.n_lam)
    spec = np.array([levels_of(a.n_spectrum, l, a.phi, a.eigensolver) for l in lams])
    pd.DataFrame({"lam": np.repeat(lams, a.n_spectrum),
                  "level": np.tile(np.arange(a.n_spectrum), a.n_lam),
                  "E": spec.ravel()}).to_csv(f"{out}/data/stage2_spectrum.csv", index=False)

    # ---- 2. IDS, DOS and gap table at lambda = t ----------------------------
    N = a.n_gaps
    E1 = levels_of(N, 1.0, a.phi, a.eigensolver)
    grid = np.linspace(-4.5, 4.5, 3001)
    h = grid[1] - grid[0]
    ids = ids_on_grid(E1, grid)
    dos_a = dos_from_ids(E1, grid, width=31, deriv_method=a.derivative)
    dos_b = dos_gaussian(E1, grid, sigma=0.03)
    pd.DataFrame({"E": grid, "IDS": ids, "DOS_from_IDS": dos_a,
                  "DOS_gaussian": dos_b}).to_csv(f"{out}/data/stage2_dos.csv", index=False)

    area = {"trapezoid": trapezoid(dos_a, grid, a.integrator),
            "simpson": simpson(dos_a, h, a.integrator),
            "gaussian (trapezoid)": trapezoid(dos_b, grid, a.integrator)}
    print("integral of DOS over all energies (should be 1):")
    for k, v in area.items():
        print(f"   {k:22s} {v:.10f}")

    table = pd.DataFrame(gap_label_table(E1, mmax=8, interp_method=a.interp))
    table.to_csv(f"{out}/data/stage2_gap_table.csv", index=False)
    print("\ngaps at IDS = frac(m beta), lambda = t, N =", N)
    print(table.sort_values("gap", ascending=False).head(6).round(4).to_string(index=False))

    # ---- 3. first gap versus lambda ----------------------------------------
    lam_g = np.linspace(0.05, a.lam_max, 40)
    rows = []
    for l in lam_g:
        t = pd.DataFrame(gap_label_table(levels_of(N, l, a.phi, a.eigensolver),
                                         mmax=1, interp_method=a.interp)).set_index("m")
        rows.append(dict(lam=l, gap_m_plus1=t.gap[1], gap_m_minus1=t.gap[-1],
                         bragg=2 * l))
    gaps = pd.DataFrame(rows)
    gaps.to_csv(f"{out}/data/stage2_first_gap.csv", index=False)

    # centre of the two big gaps traced through the spectrum (reuses `spec`)
    centre = np.array([[energy_at_ids(levels, x, a.interp)
                        for x in (GOLDEN % 1, (-GOLDEN) % 1)] for levels in spec])

    # ---- figures ------------------------------------------------------------
    plotting.set_style()
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    ax[0].plot(np.repeat(lams, a.n_spectrum), spec.ravel(), ".", color="black",
               ms=1.0, rasterized=True)
    ax[0].plot(lams, centre[:, 0], "-", color="0.55", lw=0.8)
    ax[0].plot(lams, centre[:, 1], "-", color="0.55", lw=0.8)
    ax[0].axvline(1.0, color="black", lw=0.6, ls=":")
    ax[0].set(xlabel=r"$\lambda/t$", ylabel=r"$E/t$",
              title=rf"open chain, $N={a.n_spectrum}$, $\phi={a.phi:g}$")
    ax[1].plot(gaps.lam, gaps.bragg, "--", color="0.5", label=r"$2\lambda$ (Bragg)")
    ax[1].plot(gaps.lam, gaps.gap_m_minus1, "o-", color="black", ms=3,
               label=r"gap at IDS $=1-\beta$")
    ax[1].plot(gaps.lam, gaps.gap_m_plus1, "s-", color="0.4", ms=3, mfc="white",
               label=r"gap at IDS $=\beta$")
    ax[1].set(xlabel=r"$\lambda/t$", ylabel="gap size", ylim=(0, 2.3))
    ax[1].legend(loc="lower right")
    plotting.save(fig, f"{out}/figures/stage2_spectrum.pdf")

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    ax[0].plot(grid, ids, color="black", lw=1)
    for x in ((GOLDEN) % 1, (-GOLDEN) % 1):
        ax[0].axhline(x, color="0.6", lw=0.6, ls=":")
    ax[0].set(xlabel=r"$E/t$", ylabel="integrated DOS", title=r"IDS at $\lambda=t$")
    ax[1].plot(grid, dos_a, color="black", lw=1, label=r"$d\,$IDS$/dE$ (smoothed)")
    ax[1].plot(grid, dos_b, "--", color="0.5", lw=1, label="Gaussian, $\\sigma=0.03$")
    ax[1].set(xlabel=r"$E/t$", ylabel="DOS", title=r"density of states, $\lambda=t$",
              ylim=(0, 2.4))
    ax[1].legend(loc="upper center", fontsize=8)
    big = table.sort_values("gap", ascending=False).head(8)
    ax[2].vlines(table.ids, 0, table.gap, color="0.6", lw=1)
    ax[2].plot(table.ids, table.gap, "o", color="black", ms=3.5)
    for _, r in big.head(4).iterrows():
        ax[2].annotate(f"$m={int(r.m)}$", (r.ids, r.gap), textcoords="offset points",
                       xytext=(4, 4), fontsize=8)
    ax[2].set(xlabel="IDS position  frac$(m\\beta)$", ylabel="gap size",
              title="gap labelling")
    plotting.save(fig, f"{out}/figures/stage2_dos_gaps.pdf")
    print("\nwrote data/stage2_*.csv and figures/stage2_*.pdf")


if __name__ == "__main__":
    main()