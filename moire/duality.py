"""
duality.py  --  Fourier (momentum-space) view of the eigenstates (Stage 8)
Author: Charlie Wade, MS CCNY

Aubry-Andre duality.  Write the eigenstate in momentum space,

    psi~(k) = sum_n psi_n e^{-i k n} / sqrt(N)           (an FFT)

The hopping term -t(c_n^dag c_{n+1} + h.c.) becomes the "potential" -2t cos k,
and the cosine potential 2 lambda cos(2 pi beta n + phi) becomes a hopping of
strength lambda that moves k by 2 pi beta.  So in momentum space the chain looks
like another AAH chain with the roles t <-> lambda swapped:

    lambda < t :  extended in x     <->  localized in k   (sharp peaks)
    lambda > t :  localized in x    <->  extended in k    (spread out)
    lambda = t :  critical on both sides (self-dual)

Functions here measure that:  the IPR of psi~, and where its peaks sit.
"""
import numpy as np
from scipy.signal import find_peaks
from moire.models import GOLDEN


def momentum_amplitudes(Z, nk=None):
    """Fourier transform of every eigenstate (columns of Z), unitary normalised.
    With nk = None we use nk = N, so sum_k |psi~|^2 = 1 exactly (Parseval).
    nk > N pads with zeros: finer k grid, same normalisation."""
    return np.fft.fft(Z, n=nk, axis=0, norm="ortho")


def momentum_ipr(Z):
    """IPR in momentum space, sum_k |psi~(k)|^4, for every eigenstate."""
    return np.sum(np.abs(momentum_amplitudes(Z)) ** 4, axis=0)


def dominant_momenta(psi, n_peaks=4, oversample=8):
    """The n_peaks strongest peaks of |psi~(k)|^2 for one eigenstate.
    Returns (k values in [0, 2pi), weights), strongest first."""
    N = len(psi)
    nk = oversample * N
    P = np.abs(momentum_amplitudes(psi, nk)) ** 2
    peaks, _ = find_peaks(P)
    top = peaks[np.argsort(P[peaks])[::-1][:n_peaks]]
    return 2 * np.pi * top / nk, P[top]


def distance_to_dual_lattice(k, k0, beta=GOLDEN, m_max=8):
    """Distance (mod 2 pi) from the momentum k to the nearest point of
    { +-k0 + 2 pi beta m : |m| <= m_max }.  Standing waves in an open chain
    contain both +k0 and -k0, hence the two signs."""
    m = np.arange(-m_max, m_max + 1)
    lattice = np.concatenate([k0 + 2 * np.pi * beta * m, -k0 + 2 * np.pi * beta * m])
    d = (k - lattice + np.pi) % (2 * np.pi) - np.pi
    return np.abs(d).min()