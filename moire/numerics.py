"""
numerics.py  --  numerical integration, differentiation and interpolation
Author: Charlie Wade, MS CCNY

Written from scratch following Newman, "Computational Physics":
    ch. 5.1-5.2  trapezoidal rule and Simpson's rule
    ch. 5.10     derivatives by finite differences
    (interpolation: plain piecewise-linear)

Each routine takes method="own" (default) or a library alternative
("scipy" for integration, "numpy" for derivative and interpolation).
"""
import numpy as np
import scipy.integrate as sint


# ----------------------------------------------------------------------------
#  Integration
# ----------------------------------------------------------------------------
def trapezoid(y, x, method="own"):
    """Trapezoidal rule  integral y dx  on a (possibly non-uniform) grid.
    Each slice [x_i, x_i+1] is approximated by a straight line, so the area is
    (x_{i+1}-x_i) * (y_i + y_{i+1}) / 2.   Error ~ h^2."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    if method == "own":
        return np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    if method == "scipy":
        return sint.trapezoid(y, x)
    raise ValueError("method must be 'own' or 'scipy'")


def simpson(y, h, method="own"):
    """Simpson's rule on a UNIFORM grid of spacing h.  Parabolas through
    three points at a time:   (h/3) [y_0 + 4 y_1 + 2 y_2 + ... + 4 y_{N-1} + y_N].
    Error ~ h^4.  Needs an even number of slices; if there is an odd number the
    last slice is done with the trapezoidal rule."""
    y = np.asarray(y, float)
    if method == "scipy":
        return sint.simpson(y, dx=h)
    if method != "own":
        raise ValueError("method must be 'own' or 'scipy'")
    n_slices = y.size - 1
    extra = 0.0
    if n_slices % 2 == 1:                       # odd: peel off the last slice
        extra = 0.5 * h * (y[-1] + y[-2])
        y = y[:-1]
    return h / 3.0 * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2])) + extra


# ----------------------------------------------------------------------------
#  Differentiation
# ----------------------------------------------------------------------------
def derivative(y, h, method="own"):
    """dy/dx on a UNIFORM grid of spacing h, same length as y.
    Interior points: central difference (y_{i+1} - y_{i-1}) / 2h, error ~ h^2.
    End points: one-sided three-point formulas, also error ~ h^2."""
    y = np.asarray(y, float)
    if method == "numpy":
        return np.gradient(y, h, edge_order=2)
    if method != "own":
        raise ValueError("method must be 'own' or 'numpy'")
    dy = np.empty_like(y)
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * h)
    dy[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * h)
    dy[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * h)
    return dy


# ----------------------------------------------------------------------------
#  Interpolation
# ----------------------------------------------------------------------------
def interp_linear(xq, x, y, method="own"):
    """Piecewise-linear interpolation of the table (x, y) at the points xq.
    x must be increasing.  For each xq find the slice [x_i, x_{i+1}] that
    contains it (searchsorted, vectorised) and draw a straight line through it.
    Points outside the table are clamped to the end values."""
    xq, x, y = np.asarray(xq, float), np.asarray(x, float), np.asarray(y, float)
    if method == "numpy":
        return np.interp(xq, x, y)
    if method != "own":
        raise ValueError("method must be 'own' or 'numpy'")
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, x.size - 2)
    w = (xq - x[i]) / (x[i + 1] - x[i])
    w = np.clip(w, 0.0, 1.0)
    return (1.0 - w) * y[i] + w * y[i + 1]




# ----------------------------------------------------------------------------
#  Least-squares line fit
# ----------------------------------------------------------------------------
def line_fit(x, y, method="own"):
    """Least-squares straight line  y = slope * x + intercept.

    Minimising  sum (y_i - m x_i - c)^2  gives the "normal equations"
        m = (n sum xy - sum x sum y) / (n sum x^2 - (sum x)^2)
        c = (sum y - m sum x) / n
    (Newman sec. 6.1 / exercise on linear least squares).
    Returns (slope, intercept)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if method == "numpy":
        slope, intercept = np.polyfit(x, y, 1)
        return slope, intercept
    if method != "own":
        raise ValueError("method must be 'own' or 'numpy'")
    n = x.size
    sx, sy, sxx, sxy = x.sum(), y.sum(), (x * x).sum(), (x * y).sum()
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    intercept = (sy - slope * sx) / n
    return slope, intercept