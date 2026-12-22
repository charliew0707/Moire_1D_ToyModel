"""Stage 2 tests: integration, differentiation, interpolation, DOS and gaps."""
import numpy as np
from moire.numerics import trapezoid, simpson, derivative, interp_linear
from moire.observables import (ids_on_grid, moving_average, dos_from_ids,
                               dos_gaussian, gap_label_table, energy_at_ids)
from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain, GOLDEN


def _grid(n):
    x = np.linspace(0.0, np.pi, n + 1)
    return x, x[1] - x[0]


def test_integration_exact_and_order():
    """integral_0^pi sin x dx = 2.  Halving h cuts the error by 4 (trapezoid)
    and by 16 (Simpson)."""
    err_t, err_s = [], []
    for n in (20, 40, 80):
        x, h = _grid(n)
        err_t.append(abs(trapezoid(np.sin(x), x) - 2.0))
        err_s.append(abs(simpson(np.sin(x), h) - 2.0))
    assert 3.8 < err_t[0] / err_t[1] < 4.2 and 3.8 < err_t[1] / err_t[2] < 4.2
    assert 15 < err_s[0] / err_s[1] < 17 and 15 < err_s[1] / err_s[2] < 17


def test_integration_matches_library():
    x, h = _grid(100)
    y = np.exp(-x) * np.cos(3 * x)
    assert abs(trapezoid(y, x) - trapezoid(y, x, "scipy")) < 1e-13
    assert abs(simpson(y, h) - simpson(y, h, "scipy")) < 1e-12
    x, h = _grid(101)                                   # odd number of slices
    assert abs(simpson(np.sin(x), h) - 2.0) < 1e-4


def test_derivative():
    x, h = _grid(200)
    d = derivative(np.sin(x), h)
    assert np.max(np.abs(d - np.cos(x))) < 1e-4         # ends included
    assert np.max(np.abs(d - derivative(np.sin(x), h, "numpy"))) < 1e-12


def test_interpolation():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 10, 30))
    y = rng.normal(size=30)
    xq = rng.uniform(-1, 11, 200)                       # includes out-of-range
    assert np.max(np.abs(interp_linear(xq, x, y) - np.interp(xq, x, y))) < 1e-13
    assert abs(interp_linear([2.5], [0, 5], [0, 10])[0] - 5.0) < 1e-14


def test_ids_and_moving_average():
    E = np.array([-1.0, 0.0, 2.0])
    g = np.array([-2.0, -1.0, 0.5, 3.0])
    assert np.allclose(ids_on_grid(E, g), [0, 1 / 3, 2 / 3, 1])
    assert np.allclose(moving_average(np.ones(20), 5), 1.0)


def _levels(N, lam, phi=0.0):
    d, e = aah_chain(N, lam, phi=phi)
    return eigh_tridiagonal(d, e, vectors=False)


def test_dos_normalised():
    E = _levels(233, 1.0)
    g = np.linspace(-4.5, 4.5, 3001)
    h = g[1] - g[0]
    assert abs(trapezoid(dos_from_ids(E, g), g) - 1) < 1e-6
    assert abs(simpson(dos_from_ids(E, g), h) - 1) < 1e-6
    assert abs(trapezoid(dos_gaussian(E, g, 0.03), g) - 1) < 1e-6


def test_gap_labelling_lambda_1():
    """Primer: two dominant gaps of size 1.685 at IDS = 1-beta and beta,
    next gap 0.300 at 0.764."""
    t = {r["m"]: r for r in gap_label_table(_levels(610, 1.0), mmax=3)}
    assert abs(t[1]["gap"] - 1.685) < 2e-3 and abs(t[-1]["gap"] - 1.685) < 2e-3
    assert abs(t[-1]["ids"] - 0.382) < 1e-3 and abs(t[1]["ids"] - 0.618) < 1e-3
    assert abs(t[-2]["gap"] - 0.300) < 2e-3 and abs(t[-2]["ids"] - 0.764) < 1e-3
    for r in t.values():                                # centre lies inside the gap
        assert r["lower"] < r["centre"] < r["upper"]


def test_every_biggest_gap_is_labelled():
    """The 5 largest level spacings must all be at labelled IDS positions
    (to within one level: N*IDS is not an integer, and an edge state can split
    a gap into two neighbouring spacings)."""
    E = _levels(610, 1.0)
    pos = np.argsort(np.diff(E))[::-1][:5] + 1
    labelled = [int(round(610 * ((s * k * GOLDEN) % 1))) for k in range(1, 9) for s in (1, -1)]
    assert all(min(abs(int(p) - j) for j in labelled) <= 1 for p in pos)


def test_small_lambda_gap_is_2_lambda():
    """Weak modulation: Bragg gap = 2 lambda at IDS = 1 - beta (within 3%).
    (The other first-order gap can contain an edge state, which shrinks the
    measured gap; see Stage 6.)"""
    for lam in (0.05, 0.1, 0.2):
        g = gap_label_table(_levels(610, lam), mmax=1)
        g = {r["m"]: r["gap"] for r in g}
        assert abs(g[-1] / (2 * lam) - 1) < 0.03


def test_energy_at_ids_symmetry():
    E = np.array([-2.0, -1.0, 1.0, 2.0])
    assert abs(energy_at_ids(E, 0.5)) < 1e-14           # centre of the middle gap


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)