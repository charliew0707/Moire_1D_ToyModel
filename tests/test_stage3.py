"""Stage 3 tests: line fit, IPR, localization length."""
import numpy as np
from moire.numerics import line_fit
from moire.observables import ipr, decay_rates, localization_length
from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain


def _eigvecs(N, lam, phi=0.0):
    d, e = aah_chain(N, lam, phi=phi)
    return eigh_tridiagonal(d, e)


def test_line_fit():
    x = np.linspace(0, 5, 40)
    m, c = line_fit(x, 3.0 * x - 2.0)                    # exact line
    assert abs(m - 3.0) < 1e-12 and abs(c + 2.0) < 1e-12
    rng = np.random.default_rng(0)                       # noisy data vs numpy
    y = 1.5 * x + 0.7 + rng.normal(scale=0.3, size=x.size)
    assert np.allclose(line_fit(x, y), line_fit(x, y, "numpy"), atol=1e-10)


def test_ipr_simple_states():
    uniform = np.zeros((100, 1)); uniform[:25] = 1 / np.sqrt(25)
    assert abs(ipr(uniform)[0] - 1 / 25) < 1e-14         # IPR = 1/L
    delta = np.zeros((10, 1)); delta[3] = 1.0
    assert abs(ipr(delta)[0] - 1.0) < 1e-14


def test_free_chain_ipr():
    """lambda = 0: every standing wave has IPR = 3 / (2 (N+1)).
    (N = 232 so that N+1 is odd; for even N+1 the state at E = 0 is special.)"""
    N = 232
    E, Z = _eigvecs(N, 0.0)
    assert np.allclose(ipr(Z), 3.0 / (2 * (N + 1)), rtol=2e-3)


def test_decay_rate_on_synthetic_state():
    n = np.arange(200)
    xi = 4.0
    psi = np.exp(-np.abs(n - 100) / xi)
    r = decay_rates(psi)
    assert len(r) == 2 and np.allclose(r, 2 / xi, rtol=1e-6)
    assert len(decay_rates(np.exp(-np.abs(n - 3) / xi))) == 1    # peak at the edge: one side


def test_ipr_extended_phase_scales_as_one_over_N():
    """lambda = 0.5: N * mean IPR is the same (about 2.4-2.5) for all N."""
    vals = []
    for N in (144, 377):
        E, Z = _eigvecs(N, 0.5)
        vals.append(N * ipr(Z).mean())
    assert all(2.3 < v < 2.6 for v in vals)
    assert abs(vals[0] - vals[1]) < 0.1


def test_ipr_localized_phase_independent_of_N():
    """lambda = 2: mean IPR is about 0.68 for every N."""
    vals = [ipr(_eigvecs(N, 2.0)[1]).mean() for N in (144, 377)]
    assert all(abs(v - 0.684) < 0.01 for v in vals)
    assert abs(vals[0] - vals[1]) < 0.01


def test_ipr_matches_primer_table():
    """Mean IPR at N = 377 (primer): 0.0066, 0.0151, 0.0651, 0.277, 0.684."""
    ref = {0.5: 0.0066, 0.9: 0.0151, 1.0: 0.0651, 1.1: 0.277, 2.0: 0.684}
    for lam, r in ref.items():
        got = ipr(_eigvecs(377, lam)[1]).mean()
        assert abs(got / r - 1) < 0.02, (lam, got, r)


def test_localization_length():
    """Aubry-Andre: xi = 1/ln(lambda/t).  The fit comes out a few percent low
    (local decay rates fluctuate); require within 12 %."""
    for lam in (1.5, 2.0, 3.0):
        xi, count = localization_length(_eigvecs(377, lam)[1])
        theory = 1 / np.log(lam)
        assert 0.88 < xi / theory < 1.02, (lam, xi, theory)
        assert count > 300


def test_fit_methods_agree():
    Z = _eigvecs(144, 2.0)[1]
    a, _ = localization_length(Z, fit_method="own")
    b, _ = localization_length(Z, fit_method="numpy")
    assert abs(a - b) < 1e-8


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)