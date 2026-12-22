"""
topology.py  --  Zak phase and Chern numbers of the periodic approximants
Author: Charlie Wade, MS CCNY

Berry phase of a band along k (Zak phase), computed on a grid without any
derivative (King-Smith & Vanderbilt):

    gamma = - Im ln  prod_j <u_j | u_{j+1}>

The Bloch matrices are in the "bond gauge", where u_{k+G} = D u_k with
G = 2 pi / q and D = diag(exp(-i G j)).  The last link of the loop must
therefore be <u_{M-1} | D u_0>, not <u_{M-1} | u_0>.
"""
import numpy as np
from moire.models import bloch_batch


def zak_from_vectors(V, twist=True):
    """Zak phases from eigenvectors on the k grid.

    V[j, site, band] holds the eigenvectors at k_j = j G / M, j = 0..M-1.
    The overlap <u_j|u_{j+1}> is gauge invariant once multiplied around the
    closed loop, so the arbitrary phase of each eigenvector drops out."""
    M, q, _ = V.shape
    G = 2.0 * np.pi / q
    D = np.exp(-1j * G * np.arange(q)) if twist else np.ones(q)
    V_next = np.concatenate([V[1:], (D[:, None] * V[0])[None]])   # u_1, ..., u_{M-1}, D u_0
    overlaps = np.einsum("jsb,jsb->jb", V.conj(), V_next)         # <u_j | u_{j+1}> per band
    gamma = -np.sum(np.angle(overlaps), axis=0)
    return np.angle(np.exp(1j * gamma))                           # wrap into (-pi, pi]


def zak_phases(p, q, phi, lam=1.0, M=100, twist=True):
    """Zak phase of every band of the approximant p/q at phase phi.

    Returns an array of q phases in (-pi, pi].  Bands must be separated by
    gaps (true for odd q; for even q the two middle bands can touch)."""
    k = 2.0 * np.pi / q * np.arange(M) / M                 # k_0 ... k_{M-1}
    _, V = np.linalg.eigh(bloch_batch(k, phi, p, q, lam))  # eigenvalues ascending
    return zak_from_vectors(V, twist)


def zak_sweep(p, q, phis, lam=1.0, M=100):
    """Zak phases for a whole array of phis: shape (len(phis), q), wrapped."""
    return np.array([zak_phases(p, q, ph, lam, M) for ph in phis])


def chern_numbers(p, q, lam=1.0, M=100, n_phi=120):
    """Chern number of each band from the winding of its Zak phase.

    As phi goes once around 0 -> 2 pi the polarization gamma/2pi of a band
    advances by an integer, its Chern number (Thouless pump).  We unwrap the
    Zak phase along phi and read off the total change."""
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)
    gamma = np.unwrap(zak_sweep(p, q, phis, lam, M), axis=0)
    winding = (gamma[-1] - gamma[0]) / (2.0 * np.pi)
    return np.rint(winding).astype(int), winding


def distance_mod_2pi(a, b):
    """Distance between two angles on the circle (never compare with %)."""
    return np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b)))))