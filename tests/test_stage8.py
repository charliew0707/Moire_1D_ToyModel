"""Stage 8 tests: Fourier duality of the AAH chain."""
import numpy as np
from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain
from moire.observables import ipr
from moire.numerics import line_fit
from moire.duality import (momentum_amplitudes, momentum_ipr, dominant_momenta,
                           distance_to_dual_lattice)


def states(N, lam, phi=0.3):
    return eigh_tridiagonal(*aah_chain(N, lam, phi=phi), vectors=True, method="scipy")


def test_parseval():
    _, Z = states(89, 1.0)
    assert np.allclose(np.sum(np.abs(momentum_amplitudes(Z)) ** 2, axis=0), 1, atol=1e-12)
    assert np.allclose(np.sum(np.abs(momentum_amplitudes(Z, 8 * 89)) ** 2, axis=0), 1, atol=1e-12)


def test_free_chain_state_has_one_momentum_pair():
    """lambda = 0: eigenstate j is sin(k n) with k = pi j/(N+1): peaks at +-k."""
    N, j = 200, 30
    _, Z = states(N, 0.0)
    k, w = dominant_momenta(Z[:, j], n_peaks=2)
    k_exact = np.pi * (j + 1) / (N + 1)
    assert abs(min(k[0], 2 * np.pi - k[0]) - k_exact) < 2 * np.pi / (8 * N)
    assert abs(k[0] + k[1] - 2 * np.pi) < 2 * np.pi / (8 * N)   # the pair is +k and -k
    assert abs(w[0] - w[1]) < 0.02 * w[0]                        # with equal weight


def test_extended_in_x_means_localized_in_k():
    """lambda = 0.5: IPR_x ~ 1/N but IPR_k is independent of N."""
    ix, ik = {}, {}
    for N in (200, 1600):
        _, Z = states(N, 0.5)
        ix[N], ik[N] = ipr(Z).mean(), momentum_ipr(Z).mean()
    assert ix[200] / ix[1600] > 6                    # ~ 8
    assert abs(ik[1600] / ik[200] - 1) < 0.15


def test_localized_in_x_means_extended_in_k():
    """lambda = 2: IPR_x saturates, IPR_k ~ 1/N."""
    ix, ik = {}, {}
    for N in (200, 1600):
        _, Z = states(N, 2.0)
        ix[N], ik[N] = ipr(Z).mean(), momentum_ipr(Z).mean()
    assert 0.7 < ix[1600] / ix[200] < 1.3                  # IPR_x does not fall with N
    assert abs(ik[200] * 200 / (ik[1600] * 1600) - 1) < 0.05


def test_critical_point_scales_alike_in_x_and_k():
    """lambda = t: IPR_x and IPR_k fall with the same (fractal) exponent."""
    Ns = np.array([100, 200, 400, 800, 1600])
    sx, sk = [], []
    for N in Ns:
        _, Z = states(N, 1.0)
        sx.append(ipr(Z).mean())
        sk.append(momentum_ipr(Z).mean())
    ex, _ = line_fit(np.log(Ns), np.log(sx))
    ek, _ = line_fit(np.log(Ns), np.log(sk))
    assert -0.9 < ex < -0.3 and abs(ex - ek) < 0.1, (ex, ek)


def test_peaks_sit_on_the_dual_lattice():
    """lambda = 0.4: the strongest momenta are +-k0 + 2 pi beta m."""
    N = 987
    _, Z = states(N, 0.4)
    k, w = dominant_momenta(Z[:, N // 2 + 37], n_peaks=4)
    k0 = k[0]
    for kk in k[1:]:
        assert distance_to_dual_lattice(kk, k0) < 2 * 2 * np.pi / N


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)