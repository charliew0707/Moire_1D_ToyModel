"""
Stage 7 -- Monte Carlo: Anderson disorder, and random-phase integration.
Author: Charlie Wade, MS CCNY

  A. Anderson chain (random on-site energies in [-W/2, W/2]), averaged over M
     random realizations.  In one dimension every state localizes for ANY W > 0
     (no threshold), unlike the AAH chain, which is extended below lambda = t.
       - mean IPR versus N: Anderson saturates, AAH (lambda = 0.5) falls as 1/N
       - localization length at band centre: xi = 105 / W^2  (weak disorder)
  B. Statistical error of those averages falls as 1/sqrt(M).
  C. Monte Carlo integration: the phi-average of the AAH mean IPR, estimated
     from M random phases, compared with a 256-point uniform grid (reference).
     Error ~ sigma / sqrt(M).

Randomness comes from numpy's Generator with a fixed --seed, so runs repeat.
Many diagonalizations are needed, so the library eigensolver is the default here;
add  --eigensolver own  to use our QR solver (much slower).

Usage:
    python -m scripts.stage7_montecarlo
    python -m scripts.stage7_montecarlo --M 20 --sizes 50 100 200 400   # quicker
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from moire.montecarlo import (anderson_mean_ipr, anderson_xi, aah_mean_ipr,
                              standard_error, block_rms_error)
from moire.numerics import line_fit
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eigensolver", choices=["scipy", "own"], default="scipy")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--M", type=int, default=40, help="disorder realizations per point")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400, 800, 1600])
    ap.add_argument("--W", type=float, nargs="+", default=[1.5, 2.0, 3.0, 4.0, 5.0],
                    help="disorder strengths for the xi study")
    ap.add_argument("--n-xi", type=int, default=610, help="chain length for xi")
    ap.add_argument("--M-conv", type=int, default=200, help="realizations for the error study")
    ap.add_argument("--N-phi", type=int, default=144, help="chain length for the phi integral")
    ap.add_argument("--n-pool", type=int, default=12800, help="random phases for the phi integral")
    ap.add_argument("--outdir", default=".", help="repo root for data/ and figures/")
    return ap.parse_args()


def main():
    a = parse_args()
    out, s = a.outdir, a.eigensolver
    rng = np.random.default_rng(a.seed)

    # ---- A1. mean IPR versus N: Anderson versus AAH -------------------------
    rows = []
    for N in a.sizes:
        for W in (1.0, 2.0, 4.0):
            v = anderson_mean_ipr(max(a.M // 4, 5), N, W, rng, s)
            rows.append(dict(model=f"Anderson W={W:g}", N=N, mean_ipr=v.mean(),
                             se=standard_error(v)))
        rows.append(dict(model="AAH lambda=0.5", N=N,
                         mean_ipr=aah_mean_ipr(N, 0.5, [0.0], s)[0], se=0.0))
        print("IPR vs N done: N =", N)
    ipr_df = pd.DataFrame(rows)
    ipr_df.to_csv(f"{out}/data/stage7_ipr_vs_N.csv", index=False)

    # ---- A2. localization length versus W ------------------------------------
    rows = []
    for W in a.W:
        xi = anderson_xi(a.M, a.n_xi, W, rng, solver=s)
        rows.append(dict(W=W, xi=xi.mean(), se=standard_error(xi),
                         xi_W2=xi.mean() * W**2))
    xi_df = pd.DataFrame(rows)
    xi_df.to_csv(f"{out}/data/stage7_xi_vs_W.csv", index=False)
    slope, _ = line_fit(np.log(xi_df.W), np.log(xi_df.xi))
    print(f"\nAnderson localization length, N = {a.n_xi}, M = {a.M} realizations:")
    print(xi_df.round(3).to_string(index=False))
    print(f"fitted exponent  xi ~ W^{slope:.3f}   (theory: -2;  xi*W^2 theory: 105, "
          "our fit reads about 5% low)")

    # ---- B. standard error versus number of realizations --------------------
    xi_all = anderson_xi(a.M_conv, a.n_xi, 3.0, rng, solver=s)
    ms = np.unique(np.round(np.logspace(np.log10(5), np.log10(a.M_conv), 15)).astype(int))
    conv_df = pd.DataFrame({"M": ms, "se": [standard_error(xi_all[:m]) for m in ms]})
    conv_df.to_csv(f"{out}/data/stage7_xi_error_vs_M.csv", index=False)

    # ---- C. random-phase Monte Carlo integration ----------------------------
    pool = aah_mean_ipr(a.N_phi, 1.0, rng.uniform(0, 2 * np.pi, a.n_pool), s)
    reference = aah_mean_ipr(a.N_phi, 1.0, 2 * np.pi * np.arange(256) / 256, s).mean()
    Ms = [10, 20, 40, 80, 160, 320]            # at least 20 blocks of M from the pool
    phi_df = pd.DataFrame({"M": Ms,
                           "rms_error": [block_rms_error(pool, m, reference) for m in Ms],
                           "sigma_over_sqrtM": [pool.std() / np.sqrt(m) for m in Ms]})
    phi_df.to_csv(f"{out}/data/stage7_phi_integral.csv", index=False)
    print(f"\nphi-average of the mean IPR (N = {a.N_phi}, lambda = t):")
    print(f"   uniform grid (256 phases, reference): {reference:.6f}")
    print(f"   Monte Carlo, M = 1600 random phases : {pool[:1600].mean():.6f} "
          f"+- {standard_error(pool[:1600]):.6f}")
    print(phi_df.round(6).to_string(index=False))

    # ---- figures ------------------------------------------------------------
    plotting.set_style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for (name, g), mk, gr in zip(ipr_df.groupby("model"), plotting.MARKERS, ["0.6", "0.35", "black", "0.6"]):
        dashed = name.startswith("AAH")
        ax[0].errorbar(g.N, g.mean_ipr, yerr=g.se, fmt=mk + ("--" if dashed else "-"),
                       color="black" if dashed else gr, ms=4, lw=0.8, capsize=2,
                       mfc="white" if dashed else None, label=name)
    ax[0].set(xscale="log", yscale="log", xlabel="chain length $N$", ylabel="mean IPR",
              title="Anderson saturates, AAH $(\\lambda<t)$ falls as $1/N$")
    ax[0].legend(fontsize=7)
    ax[1].errorbar(xi_df.W, xi_df.xi, yerr=xi_df.se, fmt="o", color="black", ms=4, capsize=2,
                   label=f"Monte Carlo, $M={a.M}$")
    Wl = np.linspace(a.W[0] * 0.9, a.W[-1] * 1.1, 50)
    ax[1].plot(Wl, 105 / Wl**2, "--", color="0.5", label="$105/W^2$")
    ax[1].set(xscale="log", yscale="log", xlabel="disorder strength $W/t$",
              ylabel=r"localization length $\xi$", title=rf"band centre, fitted $\xi\sim W^{{{slope:.2f}}}$")
    ax[1].legend(fontsize=8)
    plotting.save(fig, f"{out}/figures/stage7_anderson.pdf")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].loglog(conv_df.M, conv_df.se, "o", color="black", ms=4,
                 label=r"standard error of $\xi$ ($W=3t$)")
    ax[0].loglog(conv_df.M, xi_all.std(ddof=1) / np.sqrt(conv_df.M),
                 "--", color="0.5", label=r"$\sigma/\sqrt{M}$")
    ax[0].set(xlabel="number of disorder realizations $M$", ylabel="standard error",
              title="Anderson ensemble")
    ax[0].legend(fontsize=8)
    ax[1].loglog(phi_df.M, phi_df.rms_error, "s", color="black", ms=4,
                 label="rms error of the Monte Carlo estimate")
    ax[1].loglog(phi_df.M, phi_df.sigma_over_sqrtM, "--", color="0.5",
                 label=r"$\sigma/\sqrt{M}$")
    ax[1].set(xlabel="number of random phases $M$", ylabel="error",
              title=r"Monte Carlo average over $\phi$")
    ax[1].legend(fontsize=8)
    plotting.save(fig, f"{out}/figures/stage7_mc_convergence.pdf")
    print("\nwrote data/stage7_*.csv and figures/stage7_*.pdf")


if __name__ == "__main__":
    main()