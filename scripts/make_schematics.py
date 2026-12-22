"""
Explanatory sketches for the write-ups (no heavy computation).
Author: Charlie Wade, MS CCNY

  figures/schem_bands.pdf      tight-binding band E = -2t cos k and its density of states
  figures/schem_potential.pdf  the on-site energies 2*lambda*cos(2 pi beta n) seen by the electron
  figures/schem_golden.pdf     rational approximants p/q of the golden number beta
  figures/schem_pump.pdf       the potential (q = 3) as the phase phi winds from 0 to 2 pi

Usage:
    python -m scripts.make_schematics
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt

from moire.models import GOLDEN
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=".", help="repo root (figures/ is written inside it)")
    return ap.parse_args()


def bands(out):
    """Chain band and DOS.  DOS per site: g(E) = 1 / (pi sqrt(4 t^2 - E^2))."""
    t = 1.0
    k = np.linspace(-np.pi, np.pi, 400)
    E = np.linspace(-1.98, 1.98, 400)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax[0].plot(k, -2 * t * np.cos(k), color="black")
    ax[0].set(xlabel="wavenumber $k$", ylabel="energy $E/t$", xticks=[-np.pi, 0, np.pi],
              xticklabels=[r"$-\pi$", "0", r"$\pi$"], title=r"$E(k)=-2t\cos k$")
    ax[1].plot(1 / (np.pi * np.sqrt(4 * t**2 - E**2)), E, color="black")
    ax[1].set(xlabel="density of states $g(E)$", ylabel="energy $E/t$", xlim=(0, 1.2),
              title="van Hove peaks at the band edges")
    plotting.save(fig, f"{out}/figures/schem_bands.pdf")


def potential(out):
    """On-site energies of the moire chain: lattice period 1, potential period 1/beta."""
    n = np.arange(0, 31)
    x = np.linspace(0, 30, 600)
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True)
    for a, beta, name in zip(ax, [0.25, GOLDEN],
                             [r"$\beta=1/4$: repeats every 4 sites",
                              r"$\beta=(\sqrt{5}-1)/2$: never repeats"]):
        a.plot(x, np.cos(2 * np.pi * beta * x), color="0.6", lw=0.8)
        a.vlines(n, 0, np.cos(2 * np.pi * beta * n), color="black", lw=0.8)
        a.plot(n, np.cos(2 * np.pi * beta * n), "o", color="black", ms=3.5)
        a.axhline(0, color="0.8", lw=0.5)
        a.set(ylabel=r"$V_n/2\lambda$", title=name)
    ax[1].set_xlabel("site $n$")
    fig.tight_layout()
    plotting.save(fig, f"{out}/figures/schem_potential.pdf")


def golden(out):
    """Fibonacci ratios F_{k-1}/F_k approach beta; the error is about 1/q^2."""
    F = [1, 2]
    while len(F) < 14:
        F.append(F[-1] + F[-2])
    q = np.array(F[1:])
    p = np.array(F[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax[0].plot(np.arange(1, len(q) + 1), p / q, "o-", color="black", ms=3.5, lw=0.7)
    ax[0].axhline(GOLDEN, color="0.5", ls="--", lw=0.8)
    ax[0].set(xlabel="step $k$", ylabel=r"$p/q$", title=r"1/2, 2/3, 3/5, 5/8, ... $\to\beta$")
    ax[1].loglog(q, np.abs(p / q - GOLDEN), "s", color="black", ms=3.5, label=r"$|\beta-p/q|$")
    ax[1].loglog(q, 1 / (np.sqrt(5) * q**2), "--", color="0.5", lw=0.8, label=r"$1/(\sqrt{5}\,q^2)$")
    ax[1].set(xlabel="denominator $q$", ylabel="error", title="the best possible rate")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    plotting.save(fig, f"{out}/figures/schem_golden.pdf")


def pump(out):
    """Potential V_n = 2 cos(2 pi n/3 + phi) for several phi: the wells slide along."""
    n = np.arange(0, 10)
    x = np.linspace(0, 9, 400)
    phis = np.linspace(0, 2 * np.pi, 5)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, phi in enumerate(phis):
        off = -5.0 * i
        ax.plot(x, off + 2 * np.cos(2 * np.pi * x / 3 + phi), color="0.65", lw=0.8)
        ax.plot(n, off + 2 * np.cos(2 * np.pi * n / 3 + phi), "o", color="black", ms=3.5)
        xmin = (np.pi - phi) * 3 / (2 * np.pi) % 3          # a potential minimum
        ax.plot(xmin + 3, off - 2, "v", color="black", ms=6, mfc="white")
        ax.text(9.6, off, ["$\\phi=0$", r"$\phi=\pi/2$", r"$\phi=\pi$", r"$3\pi/2$", r"$2\pi$"][i],
                va="center", fontsize=8)
    ax.set(xlabel="site $n$", yticks=[], xlim=(-0.3, 11.2),
           title=r"$V_n=2\lambda\cos(2\pi n/3+\phi)$: a full turn of $\phi$ slides the pattern by one period (3 sites)")
    ax.title.set_fontsize(9)
    plotting.save(fig, f"{out}/figures/schem_pump.pdf")


def main():
    a = parse_args()
    plotting.set_style()
    bands(a.outdir)
    potential(a.outdir)
    golden(a.outdir)
    pump(a.outdir)
    print("wrote figures/schem_*.pdf")


if __name__ == "__main__":
    main()