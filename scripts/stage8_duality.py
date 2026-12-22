"""
Stage 8 -- Aubry-Andre duality seen with the FFT.
Author: Charlie Wade, MS CCNY

The Fourier transform swaps the roles of hopping t and potential lambda, so
    lambda < t : extended in x,  localized in k (sharp peaks at +-k0 + 2 pi beta m)
    lambda > t : localized in x, extended in k
    lambda = t : critical in both (self-dual)

Output:
  data/stage8_ipr_xk.csv        mean IPR in x and in k versus N, for several lambda
  data/stage8_exponents.csv     fitted exponents  IPR ~ N^slope  in x and in k
  figures/stage8_duality_ipr.pdf     IPR_x and IPR_k versus N
  figures/stage8_duality_states.pdf  one eigenstate in x and in k, lambda = 0.5 and 2

Usage:
    python -m scripts.stage8_duality
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain, GOLDEN
from moire.observables import ipr
from moire.numerics import line_fit
from moire.duality import momentum_ipr, momentum_amplitudes, dominant_momenta
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eigensolver", choices=["scipy", "own"], default="scipy")
    ap.add_argument("--lams", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400, 800, 1600])
    ap.add_argument("--phi", type=float, default=0.3)
    ap.add_argument("--N-state", type=int, default=987, help="chain length for the state plots")
    ap.add_argument("--outdir", default=".")
    return ap.parse_args()


def main():
    a = parse_args()
    rows = []
    for lam in a.lams:
        for N in a.sizes:
            _, Z = eigh_tridiagonal(*aah_chain(N, lam, phi=a.phi), vectors=True, method=a.eigensolver)
            rows.append(dict(lam=lam, N=N, ipr_x=ipr(Z).mean(), ipr_k=momentum_ipr(Z).mean()))
    df = pd.DataFrame(rows)
    df.to_csv(f"{a.outdir}/data/stage8_ipr_xk.csv", index=False)

    ex = []
    for lam, g in df.groupby("lam"):
        sx, _ = line_fit(np.log(g.N), np.log(g.ipr_x))
        sk, _ = line_fit(np.log(g.N), np.log(g.ipr_k))
        ex.append(dict(lam=lam, slope_x=sx, slope_k=sk))
    ex = pd.DataFrame(ex)
    ex.to_csv(f"{a.outdir}/data/stage8_exponents.csv", index=False)
    print("Fitted exponents, mean IPR ~ N^slope  (0 = localized, -1 = extended):")
    print(ex.round(3).to_string(index=False))

    plotting.set_style()
    # ---- IPR in x and in k versus N -----------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for lam, g, mk, ls in zip(a.lams, [df[df.lam == l] for l in a.lams],
                              plotting.MARKERS, plotting.LINES):
        for axis, col in zip(ax, ["ipr_x", "ipr_k"]):
            axis.loglog(g.N, g[col], mk + ls, color="black", ms=4, lw=0.8,
                        label=rf"$\lambda={lam:g}\,t$")
    ax[0].set(xlabel="chain length $N$", ylabel="mean IPR", title="real space $x$")
    ax[1].set(xlabel="chain length $N$", title="momentum space $k$")
    ax[0].legend(fontsize=8)
    plotting.save(fig, f"{a.outdir}/figures/stage8_duality_ipr.pdf")

    # ---- one state in x and in k ---------------------------------------------
    N = a.N_state
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.4))
    for row, lam in enumerate([0.5, 2.0]):
        E, Z = eigh_tridiagonal(*aah_chain(N, lam, phi=a.phi), vectors=True, method=a.eigensolver)
        j = N // 2 + 37
        psi = Z[:, j]
        nk = 8 * N
        P = np.abs(momentum_amplitudes(psi, nk)) ** 2
        k = 2 * np.pi * np.arange(nk) / nk
        ax[row, 0].semilogy(np.arange(N), psi**2 + 1e-18, color="black", lw=0.6)
        ax[row, 0].set(xlabel="site $n$", ylabel=r"$|\psi_n|^2$", ylim=(1e-14, 1),
                       title=rf"$\lambda={lam:g}\,t$,  $E={E[j]:.2f}$")
        ax[row, 1].plot(k, P, color="black", lw=0.6)
        ax[row, 1].set(xlabel="momentum $k$", ylabel=r"$|\tilde\psi(k)|^2$",
                       xlim=(0, 2 * np.pi))
        if lam < 1:
            kk, _ = dominant_momenta(psi, n_peaks=6)
            k0 = kk[0]
            m = np.arange(-4, 5)
            dual = np.concatenate([k0 + 2 * np.pi * GOLDEN * m, -k0 + 2 * np.pi * GOLDEN * m]) % (2 * np.pi)
            ax[row, 1].plot(dual, np.full(dual.size, -0.03 * P.max()), "|", color="0.4", ms=8,
                            clip_on=False, label=r"$\pm k_0 + 2\pi\beta m$")
            ax[row, 1].legend(fontsize=8, loc="upper center")
    fig.tight_layout()
    plotting.save(fig, f"{a.outdir}/figures/stage8_duality_states.pdf")
    print("wrote data/stage8_*.csv and figures/stage8_*.pdf")


if __name__ == "__main__":
    main()