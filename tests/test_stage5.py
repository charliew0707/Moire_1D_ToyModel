"""Stage 5 tests: Zak phase and Chern numbers."""
import numpy as np
from moire.models import bloch_batch
from moire.topology import (zak_phases, zak_from_vectors, chern_numbers,
                            distance_mod_2pi, zak_sweep)

PI = np.pi


def test_primer_values_q3():
    """beta = 1/3, lambda = t: (pi, pi, 0) at phi = 0, (0, pi, pi) at phi = pi."""
    assert np.all(distance_mod_2pi(zak_phases(1, 3, 0.0), [PI, PI, 0.0]) < 1e-8)
    assert np.all(distance_mod_2pi(zak_phases(1, 3, PI), [0.0, PI, PI]) < 1e-8)


def test_generic_phi_is_not_quantized():
    g = zak_phases(1, 3, 0.7)
    assert abs(g[0] - 2.22) < 5e-3                       # primer: 2.22
    assert np.min(distance_mod_2pi(g[0], [0.0, PI])) > 0.5


def test_quantized_at_inversion_points():
    """phi = 0 and phi = pi are inversion symmetric: every Zak phase is 0 or pi."""
    for p, q in ((1, 3), (2, 5), (3, 7), (5, 13)):
        for phi in (0.0, PI):
            g = zak_phases(p, q, phi)
            d = np.minimum(distance_mod_2pi(g, 0.0), distance_mod_2pi(g, PI))
            assert np.max(d) < 1e-6, (p, q, phi)


def test_twist_is_needed():
    """Closing the loop without the twist D gives 0 for the middle band at
    phi = 0 instead of pi."""
    right = zak_phases(1, 3, 0.0)[1]
    wrong = zak_phases(1, 3, 0.0, twist=False)[1]
    assert distance_mod_2pi(right, PI) < 1e-8 and distance_mod_2pi(wrong, 0.0) < 1e-8


def test_gauge_invariance():
    """Multiplying each eigenvector by an arbitrary phase changes nothing."""
    p, q, M = 2, 5, 60
    k = 2 * PI / q * np.arange(M) / M
    _, V = np.linalg.eigh(bloch_batch(k, 0.7, p, q))
    rng = np.random.default_rng(3)
    V2 = V * np.exp(1j * rng.uniform(0, 2 * PI, size=(M, 1, q)))
    assert np.max(distance_mod_2pi(zak_from_vectors(V), zak_from_vectors(V2))) < 1e-10


def test_converged_in_M():
    a, b = zak_phases(1, 3, 0.7, M=100), zak_phases(1, 3, 0.7, M=400)
    assert np.max(distance_mod_2pi(a, b)) < 1e-3


def test_sum_of_zak_phases():
    """For odd q the Zak phases of all bands add up to 0 mod 2 pi (exactly at
    phi = 0, pi; elsewhere up to the finite-grid error of the discrete sum)."""
    for p, q in ((1, 3), (2, 5), (3, 7)):
        for phi in (0.0, 0.7, 2.1):
            assert distance_mod_2pi(np.sum(zak_phases(p, q, phi)), 0.0) < 1e-4


def test_chern_numbers_are_integers_and_sum_to_zero():
    for p, q in ((1, 3), (2, 3), (1, 5), (2, 5), (3, 7)):
        C, w = chern_numbers(p, q)
        assert np.max(np.abs(w - C)) < 1e-3              # winding is an integer
        assert C.sum() == 0


def test_chern_numbers_known_values():
    assert list(chern_numbers(1, 3)[0]) == [-1, 2, -1]
    assert list(chern_numbers(3, 5)[0]) == [-2, 3, -2, 3, -2]


def test_chern_numbers_satisfy_tknn_diophantine_equation():
    """Gap Chern numbers t_r obey  r = q s + p t_r  with integer s and
    |t_r| < q/2 (TKNN).  With our sweep direction t_r = -(cumulative sum of
    the band Chern numbers)."""
    for p, q in ((1, 3), (2, 3), (1, 5), (2, 5), (3, 5), (1, 7), (2, 7), (3, 7), (5, 13)):
        C, _ = chern_numbers(p, q)
        t = -np.cumsum(C)[:-1]                           # one per gap, r = 1..q-1
        r = np.arange(1, q)
        assert np.all((r - p * t) % q == 0), (p, q, t)
        assert np.all(np.abs(t) < q / 2)


def test_reversing_phi_flips_chern_numbers():
    """p -> q - p is the same potential with phi -> -phi, so C flips sign."""
    for p, q in ((1, 3), (2, 5), (3, 7)):
        C1, _ = chern_numbers(p, q)
        C2, _ = chern_numbers(q - p, q)
        assert np.all(C1 == -C2)


def test_sweep_shape():
    assert zak_sweep(1, 3, np.linspace(0, 1, 7)).shape == (7, 3)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)