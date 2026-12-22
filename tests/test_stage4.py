"""Stage 4 tests: Bloch matrices, periodic approximants, butterfly."""
import numpy as np
from moire.models import bloch_hamiltonian, bloch_batch
from moire.observables import (band_edges, total_bandwidth, rational_approximants,
                               fibonacci_approximants)


def test_batch_matches_single_matrix():
    rng = np.random.default_rng(0)
    for p, q in ((1, 2), (1, 3), (2, 5), (5, 13)):
        k, phi = rng.uniform(0, 2 * np.pi, 2)
        h1 = bloch_hamiltonian(k, phi, p, q, 1.3)
        h2 = bloch_batch(k, phi, p, q, 1.3)
        assert np.max(np.abs(h1 - h2)) < 1e-14
    h = bloch_batch(np.zeros((3, 4)), np.zeros((3, 4)), 2, 5)
    assert h.shape == (3, 4, 5, 5)


def test_hermitian():
    h = bloch_batch(np.linspace(0, 1, 7)[:, None], 0.4, 3, 8)
    assert np.allclose(h, np.conj(np.swapaxes(h, -1, -2)))


def test_phi_period_is_2pi_over_q():
    """Shifting phi by 2 pi / q only relabels the sites: same spectrum."""
    p, q = 3, 8
    e1 = np.linalg.eigvalsh(bloch_batch(0.2, 0.3, p, q))
    e2 = np.linalg.eigvalsh(bloch_batch(0.2, 0.3 + 2 * np.pi / q, p, q))
    assert np.max(np.abs(e1 - e2)) < 1e-12


def test_bloch_union_equals_periodic_chain():
    """A ring of N = q m sites (potential with beta = p/q) has the same levels
    as the Bloch matrices at k = 2 pi s / N, s = 0..m-1."""
    p, q, m, lam, phi = 2, 5, 6, 1.0, 0.4
    N, n = q * m, np.arange(q * m)
    H = (np.diag(2 * lam * np.cos(2 * np.pi * p / q * n + phi))
         - np.eye(N, k=1) - np.eye(N, k=-1))
    H[0, -1] = H[-1, 0] = -1.0
    ks = 2 * np.pi * np.arange(m) / N
    Eb = np.sort(np.linalg.eigvalsh(bloch_batch(ks, phi, p, q, lam)).ravel())
    assert np.max(np.abs(np.sort(np.linalg.eigvalsh(H)) - Eb)) < 1e-12


def test_butterfly_reflection_symmetry():
    """beta -> 1 - beta gives the same potential, so p/q and (q-p)/q have the
    same bands."""
    for p, q in ((2, 5), (3, 7), (5, 13)):
        a = band_edges(p, q, 1.0)
        b = band_edges(q - p, q, 1.0)
        assert np.allclose(a[0], b[0], atol=1e-12) and np.allclose(a[1], b[1], atol=1e-12)


def test_q_bands_and_gaps_open_for_odd_q():
    for p, q in ((2, 5), (3, 7), (5, 13)):
        lo, hi = band_edges(p, q, 1.0)
        assert lo.size == q
        assert np.all(lo[1:] > hi[:-1])                  # every gap is open


def test_edges_do_not_depend_on_grid_size():
    lo3, hi3 = band_edges(21, 34, 1.0, n=3)
    lo9, hi9 = band_edges(21, 34, 1.0, n=9)
    assert np.allclose(lo3, lo9, atol=1e-12) and np.allclose(hi3, hi9, atol=1e-12)


def test_total_width_converges_to_4_abs_1_minus_lambda():
    """Away from lambda = t the total band width of the approximants converges
    (exponentially fast in q) to 4|1 - lambda|, the measure of the spectrum."""
    for lam in (0.0, 0.5, 2.0, 3.0):
        assert abs(total_bandwidth(55, 89, lam) - 4 * abs(1 - lam)) < 1e-6
    # and the convergence really is fast: q = 34 is already within 1e-4
    assert abs(total_bandwidth(21, 34, 0.5) - 2.0) < 1e-4


def test_total_width_at_lambda_1_goes_to_zero_like_1_over_q():
    """lambda = t: the spectrum is a Cantor set of zero measure.  The
    approximants' total width W(q) shrinks, with q * W(q) constant."""
    vals = [(q, total_bandwidth(p, q, 1.0)) for p, q in fibonacci_approximants(144)[-4:]]
    qw = [q * w for q, w in vals]
    assert vals[0][1] > vals[1][1] > vals[2][1] > vals[3][1]
    assert max(qw) / min(qw) < 1.01


def test_fraction_lists():
    assert rational_approximants(4) == [(1, 2), (1, 3), (2, 3), (1, 4), (3, 4)]
    assert fibonacci_approximants(13) == [(1, 2), (2, 3), (3, 5), (5, 8), (8, 13)]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)