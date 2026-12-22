"""
edge.py  --  edge states of the open AAH chain and their flow through the gaps
Author: Charlie Wade, MS CCNY

As the phase phi of the cosine goes once around 0 -> 2 pi, states localized at
the ends of an open chain move through the bulk gaps.  Left-end states move up
and right-end states move down (or the reverse).  The net number of left-end
states crossing a gap per cycle is the Chern number of that gap, which by the
gap-labelling theorem equals the gap label m (the gap sits at IDS = frac(m beta)).
"""
import numpy as np
from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain
from moire.observables import band_edges


def edge_weight(Z, L=10):
    """Weight of each eigenstate (columns of Z) on the first L sites minus its
    weight on the last L sites:  +1 = all on the left end, -1 = all on the right."""
    return np.sum(Z[:L] ** 2, axis=0) - np.sum(Z[-L:] ** 2, axis=0)


def scan_open_chain(N, lam, phis, L=10, solver="own"):
    """Diagonalise the open chain for every phase in `phis`.
    Returns E and W, both of shape (len(phis), N): the levels (ascending) and
    the edge weight of each level."""
    E = np.empty((len(phis), N))
    W = np.empty((len(phis), N))
    for i, phi in enumerate(phis):
        d, e = aah_chain(N, lam, phi=phi)
        E[i], Z = eigh_tridiagonal(d, e, vectors=True, method=solver)
        W[i] = edge_weight(Z, L)
    return E, W


def gap_centre(m, lam=1.0, p=89, q=144):
    """Centre and size of the bulk gap with label m (IDS = frac(m beta)).

    Taken from the periodic approximant p/q of the golden mean: the gap has
    j = m p mod q bands below it, between the top of band j-1 and the bottom
    of band j."""
    lo, hi = band_edges(p, q, lam)
    j = (m * p) % q
    return 0.5 * (hi[j - 1] + lo[j]), lo[j] - hi[j - 1]


def count_crossings(E, W, Ec, threshold=0.5):
    """Count how often edge states cross the energy Ec as phi runs along the
    rows of E.

    The number of levels below Ec changes by +-1 when one level crosses it.
    Which level it was (index n or n-1 in the sorted list) tells us its edge
    weight: W > threshold is a left-end state, W < -threshold a right-end state.
    Anything else, or two levels crossing in one step, is counted as 'ambiguous'
    (use a finer phi grid if this is not zero).

    Returns a dict with L_up, L_down, R_up, R_down, ambiguous, and
    net_left = L_up - L_down, net_right = R_up - R_down."""
    n = np.sum(E < Ec, axis=1)                     # levels below Ec at each phi
    c = dict(L_up=0, L_down=0, R_up=0, R_down=0, ambiguous=0)
    for i in np.nonzero(np.diff(n))[0]:
        step = n[i + 1] - n[i]
        if step == 1:                              # a level moved down through Ec
            w, key = W[i + 1, n[i]], "down"
        elif step == -1:                           # a level moved up through Ec
            w, key = W[i, n[i] - 1], "up"
        else:
            c["ambiguous"] += 1
            continue
        if abs(w) < threshold:
            c["ambiguous"] += 1
        else:
            c[("L_" if w > 0 else "R_") + key] += 1
    c["net_left"] = c["L_up"] - c["L_down"]
    c["net_right"] = c["R_up"] - c["R_down"]
    return c