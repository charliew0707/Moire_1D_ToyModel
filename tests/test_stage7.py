"""Stage 7 tests: Monte Carlo (Anderson ensemble, random-phase integration)."""
import numpy as np
from moire.montecarlo import (anderson_chain, standard_error, anderson_mean_ipr,
                              anderson_xi, aah_mean_ipr, block_rms_error)
from moire.numerics import line_fit


def test_anderson_chain():
    d, e = anderson_chain(100000, 3.0, np.random.default_rng(0))
    assert d.min() >= -1.5 and d.max() <= 1.5 and abs(d.mean()) < 0.02
    assert abs(d.var() - 3.0 ** 2 / 12) < 0.02            # uniform: variance W^2/12
    assert np.all(e == -1.0) and e.size == 99999
    d2, _ = anderson_chain(100000, 3.0, np.random.default_rng(0))
    assert np.array_equal(d, d2)                           # same seed, same chain


def test_standard_error():
    assert abs(standard_error([1.0, 2.0, 3.0, 4.0]) - np.std([1, 2, 3, 4], ddof=1) / 2) < 1e-14
    rng = np.random.default_rng(1)
    means = [rng.normal(size=400).mean() for _ in range(2000)]
    assert abs(np.std(means) / (1 / 20) - 1) < 0.1         # error of the mean = 1/sqrt(n)


def test_xi_times_W_squared_is_about_100():
    """Weak disorder: xi = 105 / W^2 at band centre; our decay fit reads about
    5 % low (Stage 3), so xi * W^2 is about 100."""
    rng = np.random.default_rng(2)
    for W in (2.0, 3.0):
        xi = anderson_xi(12, 377, W, rng)
        assert 88 < xi.mean() * W**2 < 112, (W, xi.mean() * W**2)


def test_xi_scales_as_W_to_minus_2():
    rng = np.random.default_rng(3)
    Ws = np.array([2.0, 3.0, 4.0])
    xis = [anderson_xi(10, 377, W, rng).mean() for W in Ws]
    slope, _ = line_fit(np.log(Ws), np.log(xis))
    assert abs(slope + 2) < 0.15


def test_anderson_localizes_but_aah_below_threshold_does_not():
    """N * IPR: grows with N for any disorder (IPR saturates: localized);
    stays constant for the AAH chain at lambda = 0.5 (extended)."""
    rng = np.random.default_rng(4)
    ratio_anderson = (800 * anderson_mean_ipr(6, 800, 2.0, rng).mean()
                      / (100 * anderson_mean_ipr(6, 100, 2.0, rng).mean()))
    aah = lambda N: N * aah_mean_ipr(N, 0.5, [0.0])[0]
    assert ratio_anderson > 5                              # IPR nearly N-independent
    assert abs(aah(800) / aah(100) - 1) < 0.15             # IPR ~ 1/N


def test_random_phase_average_error_falls_as_one_over_sqrt_M():
    rng = np.random.default_rng(5)
    N, lam = 89, 1.0
    pool = aah_mean_ipr(N, lam, rng.uniform(0, 2 * np.pi, 3200))
    reference = aah_mean_ipr(N, lam, 2 * np.pi * np.arange(256) / 256).mean()
    sigma = pool.std()
    for M in (10, 100):
        err = block_rms_error(pool, M, reference)
        assert abs(err / (sigma / np.sqrt(M)) - 1) < 0.25   # rms error = sigma / sqrt(M)
    assert 2.5 < block_rms_error(pool, 10, reference) / block_rms_error(pool, 160, reference) < 6


def test_own_and_library_solver_agree():
    rng1, rng2 = np.random.default_rng(6), np.random.default_rng(6)
    a = anderson_mean_ipr(3, 89, 2.0, rng1, solver="own")
    b = anderson_mean_ipr(3, 89, 2.0, rng2, solver="scipy")
    assert np.max(np.abs(a - b)) < 1e-10


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)