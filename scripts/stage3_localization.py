"""
Stage 3 -- localization: inverse participation ratio (IPR) and localization length.
Author: Charlie Wade, MS CCNY

  A. mean IPR versus lambda for several chain lengths N
        extended (lambda < t):  IPR ~ 1/N      -> N*IPR is the same for every N
        localized (lambda > t): IPR ~ constant -> IPR is the same for every N
  B. localization length xi from the decay of the eigenstates, compared with
     the exact result  xi = 1/ln(lambda/t)  (Aubry-Andre)
  C. one mid-spectrum eigenstate at lambda = 0.5, 1, 2 (extended, critical, localized)

Methods can be switched between our code (default) and the library:
    --eigensolver own|scipy      --fit own|numpy

Usage:
    python -m scripts.stage3_localization
    python -m scripts.stage3_localization --eigensolver scipy
    python -m scripts.stage3_localization --sizes 144 377      # quicker
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain
from moire.observables import ipr, localization_length
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eigensolver", choices=["own", "scipy"], default="own")
    ap.add_argument("--fit", choices=["own", "numpy"], default="own")
    ap.add_argument("--sizes", type=int, nargs="+", default=[144, 377, 987])
    ap.add_argument("--n-xi", type=int, default=610, help="chain length for xi and state plots")
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--outdir", default=".", help="repo root for data/ and figures/")
    return ap.parse_args()


def eigenstates(N, lam, phi, solver):
    d, e = aah_chain(N, lam, phi=phi)
    return eigh_tridiagonal(d, e, vectors=True, method=solver)


def main():
    a = parse_args()
    out = a.outdir

    # ---- A. mean IPR versus lambda ------------------------------------------
    lams = np.round(np.linspace(0.0, 2.0, 21), 10)        # step 0.1
    rows = []
    for N in a.sizes:
        for lam in lams:
            _, Z = eigenstates(N, lam, a.phi, a.eigensolver)
            m = ipr(Z).mean()
            rows.append(dict(N=N, lam=lam, mean_ipr=m, N_times_ipr=N * m))
        print("done N =", N)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/data/stage3_ipr.csv", index=False)

    print("\nmean IPR (compare primer table):")
    table = df[df.lam.isin([0.5, 0.9, 1.0, 1.1, 2.0])].pivot(
        index="N", columns="lam", values="mean_ipr")
    print(table.round(4).to_string())
    print("\nN * mean IPR at lambda = 0.5 (extended, expect about 2.4-2.5):")
    print(df[df.lam == 0.5].set_index("N").N_times_ipr.round(3).to_string())

    # ---- B. localization length ---------------------------------------------
    rows = []
    for lam in (1.5, 2.0, 3.0):
        _, Z = eigenstates(a.n_xi, lam, a.phi, a.eigensolver)
        xi, count = localization_length(Z, fit_method=a.fit)
        rows.append(dict(lam=lam, xi_fit=xi, xi_exact=1 / np.log(lam),
                         ratio=xi * np.log(lam), n_rates=count))
    xi_df = pd.DataFrame(rows)
    xi_df.to_csv(f"{out}/data/stage3_xi.csv", index=False)
    print(f"\nlocalization length, N = {a.n_xi}:")
    print(xi_df.round(3).to_string(index=False))

    # ---- C. one eigenstate in the middle of the spectrum ---------------------
    states = {}
    for lam in (0.5, 1.0, 2.0):
        _, Z = eigenstates(a.n_xi, lam, a.phi, a.eigensolver)
        states[lam] = Z[:, a.n_xi // 2] ** 2
    pd.DataFrame({"site": np.arange(a.n_xi),
                  **{f"psi2_lam{l}": v for l, v in states.items()}}
                 ).to_csv(f"{out}/data/stage3_states.csv", index=False)

    # ---- figures ------------------------------------------------------------
    plotting.set_style()
    marks = {a.sizes[i]: (plotting.MARKERS[i], plotting.GREYS[i % 3]) for i in range(len(a.sizes))}

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    for N in a.sizes:
        s = df[df.N == N]
        mk, gr = marks[N]
        ax[0].semilogy(s.lam, s.mean_ipr, mk + "-", color=gr, ms=3.5, lw=0.8, label=f"$N={N}$")
        ax[1].plot(s.lam, s.N_times_ipr, mk + "-", color=gr, ms=3.5, lw=0.8, label=f"$N={N}$")
    for x in ax:
        x.axvline(1.0, color="black", lw=0.6, ls=":")
        x.set_xlabel(r"$\lambda/t$")
    ax[0].set(ylabel="mean IPR", title="IPR: collapses for $\\lambda>t$")
    ax[1].set(ylabel=r"$N\times$ mean IPR", ylim=(0, 6),
              title=r"$N\cdot$IPR: collapses for $\lambda<t$")
    ax[0].legend()
    plotting.save(fig, f"{out}/figures/stage3_ipr.pdf")

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    for x, (lam, p) in zip(ax, states.items()):
        x.plot(np.arange(a.n_xi), p, color="black", lw=0.8)
        x.set(xlabel="site $n$", title=rf"$\lambda/t={lam:g}$")
    ax[0].set_ylabel(r"$|\psi_n|^2$")
    plotting.save(fig, f"{out}/figures/stage3_states.pdf")

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
    p = states[2.0]
    n0 = int(np.argmax(p))
    n = np.arange(a.n_xi)
    ax[0].semilogy(n, p, color="black", lw=0.8, label=r"$|\psi_n|^2$, $\lambda=2t$")
    ax[0].semilogy(n, p[n0] * np.exp(-2 * np.abs(n - n0) * np.log(2.0)), "--",
                   color="0.5", lw=1, label=r"$e^{-2|n-n_0|\ln\lambda}$")
    ax[0].set(xlabel="site $n$", ylim=(1e-24, 2), xlim=(n0 - 45, n0 + 45),
              ylabel=r"$|\psi_n|^2$")
    ax[0].legend(loc="upper right", fontsize=8)
    lam_line = np.linspace(1.2, 3.2, 100)
    ax[1].plot(lam_line, 1 / np.log(lam_line), "-", color="0.5", label=r"$1/\ln(\lambda/t)$")
    ax[1].plot(xi_df.lam, xi_df.xi_fit, "o", color="black", label="fit to eigenstates")
    ax[1].set(xlabel=r"$\lambda/t$", ylabel=r"localization length $\xi$")
    ax[1].legend()
    plotting.save(fig, f"{out}/figures/stage3_xi.pdf")
    print("\nwrote data/stage3_*.csv and figures/stage3_*.pdf")


if __name__ == "__main__":
    main()