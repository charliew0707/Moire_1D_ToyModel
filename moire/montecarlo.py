"""
montecarlo.py  --  Monte Carlo helpers (Stage 7)
Author: Charlie Wade, MS CCNY

Two uses of random sampling:
  * Anderson disorder: random on-site energies, averaged over many random
    realizations of the chain (an ensemble average estimated by sampling).
  * Monte Carlo integration: the average of a quantity over the phase phi,
    estimated from M random phases.  The error of such an estimate falls as
    1/sqrt(M) whatever the problem looks like (Newman ch. 10.2).

All random numbers come from a numpy Generator, so a seed makes a run repeatable.
"""
import numpy as np
from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain
from moire.observables import ipr, localization_length


def anderson_chain(N, W, rng, t=1.0):
    """Open chain with random on-site energies uniform in [-W/2, W/2].
    Returns (d, e) like `aah_chain`."""
    return rng.uniform(-W / 2, W / 2, N), np.full(N - 1, -t)


def standard_error(x):
    """Standard error of the mean of the samples x:  std / sqrt(n)."""
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(x.size)


def anderson_mean_ipr(M, N, W, rng, solver="scipy"):
    """Mean IPR (over all eigenstates) of M random chains: array of length M."""
    out = np.empty(M)
    for i in range(M):
        _, Z = eigh_tridiagonal(*anderson_chain(N, W, rng), vectors=True, method=solver)
        out[i] = ipr(Z).mean()
    return out


def anderson_xi(M, N, W, rng, window=0.5, solver="scipy", fit_method="own"):
    """Localization length xi of M random chains, from the eigenstates with
    |E| < window (band centre).  Returns an array of length M."""
    out = np.empty(M)
    for i in range(M):
        E, Z = eigh_tridiagonal(*anderson_chain(N, W, rng), vectors=True, method=solver)
        out[i], _ = localization_length(Z[:, np.abs(E) < window], fit_method=fit_method)
    return out


def aah_mean_ipr(N, lam, phis, solver="scipy"):
    """Mean IPR of the open AAH chain for each phase in `phis`."""
    out = np.empty(len(phis))
    for i, phi in enumerate(phis):
        _, Z = eigh_tridiagonal(*aah_chain(N, lam, phi=phi), vectors=True, method=solver)
        out[i] = ipr(Z).mean()
    return out


def block_rms_error(values, M, reference):
    """Cut the samples into blocks of M, average each block (one Monte Carlo
    estimate with M points each) and return the rms difference of those
    estimates from the reference value."""
    n_blocks = len(values) // M
    means = np.asarray(values[:n_blocks * M]).reshape(n_blocks, M).mean(axis=1)
    return np.sqrt(np.mean((means - reference) ** 2))