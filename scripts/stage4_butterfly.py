"""
Stage 4 -- the Hofstadter butterfly from periodic approximants.
Author: Charlie Wade, MS CCNY

For a rational modulation frequency beta = p/q the potential repeats every q
sites, Bloch's theorem applies, and the spectrum is q bands: the eigenvalues
of a q x q matrix h(k, phi).  We
  1. compute the band edges of every approximant p/q with q <= qmax and plot
     them against beta = p/q  (the butterfly);
  2. add up the band widths of the Fibonacci approximants 1/2, 2/3, 3/5, ...
     of the golden mean.  For lambda != t the total converges to 4|1 - lambda|;
     at lambda = t it shrinks like 1/q: the spectrum is a Cantor set of
     zero total width.

Usage:
    python -m scripts.stage4_butterfly
    python -m scripts.stage4_butterfly --lam 0.5 --qmax 50
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from moire.observables import (rational_approximants, fibonacci_approximants,
                               band_edges, total_bandwidth)
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lam", type=float, default=1.0, help="lambda/t for the butterfly")
    ap.add_argument("--qmax", type=int, default=34, help="largest q in the butterfly")
    ap.add_argument("--q-fib", type=int, default=377, help="largest q for the width study")
    ap.add_argument("--grid", type=int, default=5, help="(k, phi) grid size (odd)")
    ap.add_argument("--outdir", default=".", help="repo root for data/ and figures/")
    return ap.parse_args()


def main():
    a = parse_args()
    out = a.outdir

    # ---- 1. the butterfly ---------------------------------------------------
    rows = []
    for p, q in rational_approximants(a.qmax):
        lo, hi = band_edges(p, q, a.lam, a.grid)
        for b in range(q):
            rows.append(dict(p=p, q=q, beta=p / q, band=b, E_min=lo[b], E_max=hi[b]))
    bands = pd.DataFrame(rows)
    bands.to_csv(f"{out}/data/stage4_bands_lam{a.lam:g}.csv", index=False)
    print(f"{bands.groupby(['p', 'q']).ngroups} fractions p/q with q <= {a.qmax}, "
          f"{len(bands)} bands")

    # ---- 2. total width of the Fibonacci approximants -----------------------
    rows = []
    for lam in (0.5, 1.0, 2.0):
        for p, q in fibonacci_approximants(a.q_fib):
            rows.append(dict(lam=lam, p=p, q=q, width=total_bandwidth(p, q, lam, a.grid)))
    widths = pd.DataFrame(rows)
    widths.to_csv(f"{out}/data/stage4_widths.csv", index=False)

    print("\ntotal band width of the Fibonacci approximants:")
    print(widths.pivot(index="q", columns="lam", values="width").round(5).to_string())
    print("exact measure 4|1-lambda|:", {l: 4 * abs(1 - l) for l in (0.5, 1.0, 2.0)})
    w1 = widths[(widths.lam == 1.0) & (widths.q >= 34)]
    slope, _ = np.polyfit(np.log(w1.q), np.log(w1.width), 1)
    print(f"\nlambda = t: width ~ q^{slope:.3f}   (q * width = "
          f"{(w1.q * w1.width).mean():.3f} +- {(w1.q * w1.width).std():.3f})")

    # ---- figures ------------------------------------------------------------
    plotting.set_style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].vlines(bands.beta, bands.E_min, bands.E_max, color="black", lw=0.9,
                 rasterized=True)
    ax[0].set(xlabel=r"$\beta = p/q$", ylabel=r"$E/t$", xlim=(0, 1),
              title=rf"spectra of approximants, $\lambda/t={a.lam:g}$, $q\leq{a.qmax}$")
    for (lam, g), mk, gr in zip(widths.groupby("lam"), plotting.MARKERS, plotting.GREYS):
        ax[1].loglog(g.q, g.width, mk + "-", color=gr, ms=4, lw=0.8,
                     label=rf"$\lambda/t={lam:g}$")
        if lam != 1.0:
            ax[1].axhline(4 * abs(1 - lam), color=gr, lw=0.6, ls=":")
    c = (w1.q * w1.width).mean()                      # q * width is constant at lambda = t
    q = np.array([13, a.q_fib])
    ax[1].loglog(q, c / q, "--", color="0.5", lw=1, label=rf"${c:.2f}/q$")
    ax[1].set(xlabel="$q$", ylabel="total band width",
              title="total width of Fibonacci approximants")
    ax[1].legend(fontsize=8)
    plotting.save(fig, f"{out}/figures/stage4_butterfly.pdf")
    print("\nwrote data/stage4_*.csv and figures/stage4_butterfly.pdf")


if __name__ == "__main__":
    main()