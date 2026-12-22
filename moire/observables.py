"""
observables.py  --  quantities computed from spectra and eigenstates
Author: Charlie Wade, MS CCNY

Stage 2: integrated density of states (IDS), density of states (DOS), gaps.
"""
import numpy as np
from moire.numerics import derivative, interp_linear
from moire.models import GOLDEN


def ids_on_grid(levels, e_grid):
    """Integrated density of states: IDS(E) = (number of levels <= E) / N.
    A staircase that climbs from 0 to 1.  Vectorised with searchsorted."""
    return np.searchsorted(np.sort(levels), e_grid, side="right") / levels.size


def moving_average(y, width):
    """Box-car smoothing with a cumulative-sum trick (no loop). width = odd integer."""
    pad = width // 2
    yp = np.concatenate([np.full(pad, y[0]), y, np.full(pad, y[-1])])
    c = np.concatenate([[0.0], np.cumsum(yp)])
    return (c[width:] - c[:-width]) / width


def dos_from_ids(levels, e_grid, width=31, deriv_method="own"):
    """DOS = d(IDS)/dE.  The raw staircase is a spike train, so first smooth it
    with a box of `width` grid points, then differentiate numerically."""
    h = e_grid[1] - e_grid[0]
    ids = moving_average(ids_on_grid(levels, e_grid), width)
    return derivative(ids, h, deriv_method)


def dos_gaussian(levels, e_grid, sigma):
    """Cross-check: replace every level by a normalised Gaussian of width sigma
    and add them up (broadcasting: grid x levels array)."""
    z = (e_grid[:, None] - levels[None, :]) / sigma
    return np.exp(-0.5 * z * z).sum(axis=1) / (levels.size * sigma * np.sqrt(2 * np.pi))


def energy_at_ids(levels, x, method="own"):
    """Energy at which the integrated density of states reaches the value x.

    The IDS is a staircase; we join the mid-points of its steps,
    ((j + 1/2)/N, E_j), by straight lines and read off E at x.  If x falls in a
    gap this returns a point inside the gap (its centre when x = j/N)."""
    levels = np.sort(levels)
    nodes = (np.arange(levels.size) + 0.5) / levels.size
    return interp_linear(x, nodes, levels, method)


def gap_label_table(levels, mmax=8, beta=GOLDEN, interp_method="own"):
    """Gap-labelling theorem: the gaps of the AAH spectrum sit at integrated
    density of states  IDS = frac(m * beta),  m = +-1, +-2, ...

    N*IDS is not an integer, so the gap is looked for among the spacings
    E[j]-E[j-1] with j within one of round(N*IDS), and the largest is taken.
    (On an open chain an edge state can sit inside a gap and split it in two;
    the table then reports the larger piece.)

    Returns a list of dicts: label m, IDS position, gap size, lower and upper
    edge, and the gap centre found by interpolating the IDS."""
    N = levels.size
    levels = np.sort(levels)
    spacing = np.diff(levels)                 # spacing[j-1] = E[j] - E[j-1]
    rows = []
    for m in [s * k for k in range(1, mmax + 1) for s in (1, -1)]:
        x = (m * beta) % 1.0
        j0 = int(round(N * x))
        window = np.arange(max(j0 - 1, 1), min(j0 + 1, N - 1) + 1)
        if window.size == 0:
            continue
        j = window[np.argmax(spacing[window - 1])]     # levels below the gap
        rows.append(dict(m=m, ids=x, gap=levels[j] - levels[j - 1],
                         lower=levels[j - 1], upper=levels[j],
                         centre=float(energy_at_ids(levels, j / N, interp_method))))
    return rows