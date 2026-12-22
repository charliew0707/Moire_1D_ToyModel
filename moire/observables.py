"""
observables.py  --  quantities computed from spectra and eigenstates
Author: Charlie Wade, MS CCNY

Stage 2: integrated density of states (IDS), density of states (DOS), gaps.
Stage 3: inverse participation ratio (IPR) and localization length.
Stage 4: band edges of the periodic approximants p/q (the butterfly).
"""
import numpy as np
from math import gcd
from moire.numerics import derivative, interp_linear, line_fit
from moire.models import GOLDEN, bloch_batch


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



# ----------------------------------------------------------------------------
#  Stage 3: localization
# ----------------------------------------------------------------------------
def ipr(Z):
    """Inverse participation ratio of every eigenstate: IPR = sum_n |psi_n|^4.
    Z has the eigenvectors as columns.  A state spread evenly over L sites has
    IPR = 1/L; a state on a single site has IPR = 1."""
    return np.sum(np.abs(Z) ** 4, axis=0)


def decay_rates(psi, floor=1e-24, min_points=8, fit_method="own"):
    """Decay rate r of |psi_n|^2 ~ exp(-r |n - n0|), measured separately on
    the right and on the left of the peak n0.

    On each side we fit a straight line to log|psi_n|^2 against the distance
    from the peak, using only points above `floor` (below that the numbers are
    round-off noise).  A side with fewer than `min_points` usable points (the
    peak is too close to the end of the chain) is skipped.
    Returns a list of 0, 1 or 2 rates."""
    p = np.abs(psi) ** 2
    n0 = int(np.argmax(p))
    rates = []
    for side in (p[n0 + 1:], p[:n0][::-1]):        # outward from the peak
        below = np.nonzero(side < floor)[0]
        k = below[0] if below.size else side.size   # stop at the noise floor
        if k < min_points:
            continue
        distance = np.arange(1, k + 1)
        slope, _ = line_fit(distance, np.log(side[:k]), fit_method)
        rates.append(-slope)
    return rates


def localization_length(Z, fit_method="own", **kw):
    """Localization length xi from the decay of all eigenstates (columns of Z).
    |psi_n| ~ exp(-|n-n0|/xi), so |psi_n|^2 decays at rate 2/xi.  The median of
    the measured rates is used, so a few odd states do not matter."""
    rates = []
    for j in range(Z.shape[1]):
        rates += decay_rates(Z[:, j], fit_method=fit_method, **kw)
    return 2.0 / np.median(rates), len(rates)





# ----------------------------------------------------------------------------
#  Stage 4: periodic approximants and the butterfly
# ----------------------------------------------------------------------------
def rational_approximants(qmax):
    """All fractions p/q in (0,1) with gcd(p,q) = 1 and 2 <= q <= qmax."""
    return [(p, q) for q in range(2, qmax + 1) for p in range(1, q) if gcd(p, q) == 1]


def fibonacci_approximants(qmax):
    """1/2, 2/3, 3/5, 5/8, ... : ratios of Fibonacci numbers, the rational
    approximants of the golden mean beta = 0.618..."""
    f = [1, 2]
    while f[-1] + f[-2] <= qmax:
        f.append(f[-1] + f[-2])
    return [(f[i - 1], f[i]) for i in range(1, len(f))]


def band_edges(p, q, lam=1.0, n=5):
    """Lowest and highest energy of each of the q bands of the approximant p/q.

    The spectrum is periodic in both k and phi with period 2 pi / q, so it is
    enough to scan one cell [0, 2 pi/q]^2.  The band edges sit at its
    high-symmetry points (corner and centre), so a small ODD grid, which
    contains both, already gives them exactly.  All n*n Bloch matrices are
    diagonalised in one call."""
    g = np.linspace(0.0, 2.0 * np.pi / q, n)
    h = bloch_batch(g[:, None], g[None, :], p, q, lam)
    E = np.linalg.eigvalsh(h).reshape(-1, q)
    return E.min(axis=0), E.max(axis=0)


def total_bandwidth(p, q, lam=1.0, n=5):
    """Sum of the widths of all q bands."""
    lo, hi = band_edges(p, q, lam, n)
    return float(np.sum(hi - lo))