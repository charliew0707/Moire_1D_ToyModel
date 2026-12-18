"""Stage 1 tests: plain asserts, run with  python -m tests.test_stage1  (or pytest)."""
import numpy as np
from moire.linalg import (eigh_tridiagonal, eigh_hermitian)
from moire.models import aah_chain, tridiagonal_to_dense, bloch_hamiltonian

METHODS = ["own", "scipy"]


def test_free_chain_exact():
    """lambda = 0: E_j = -2 cos(j pi/(N+1)),  j = 1..N   (primer Eq. 3)."""
    for N in (10, 89, 233):
        d, e = aah_chain(N, lam=0.0)
        exact = np.sort(-2 * np.cos(np.arange(1, N + 1) * np.pi / (N + 1)))
        for m in METHODS:
            E = eigh_tridiagonal(d, e, vectors=False, method=m)
            assert np.max(np.abs(E - exact)) < 1e-12, (N, m)


def test_residual_and_orthogonality():
    for N, lam in ((89, 1.0), (233, 0.5), (233, 2.0)):
        d, e = aah_chain(N, lam)
        H = tridiagonal_to_dense(d, e)
        for m in METHODS:
            E, Z = eigh_tridiagonal(d, e, method=m)
            assert np.max(np.abs(H @ Z - Z * E)) < 1e-10          # H v = E v
            assert np.max(np.abs(Z.T @ Z - np.eye(N))) < 1e-10    # orthonormal
            assert np.all(np.diff(E) >= 0)                        # sorted


def test_own_matches_library():
    d, e = aah_chain(144, 1.3, phi=0.4)
    Eo = eigh_tridiagonal(d, e, vectors=False, method="own")
    Es = eigh_tridiagonal(d, e, vectors=False, method="scipy")
    assert np.max(np.abs(Eo - Es)) < 1e-12


def test_degenerate_and_diagonal_input():
    """Edge cases: zero off-diagonals (already diagonal) and a 1x1 matrix."""
    E = eigh_tridiagonal([3.0, 1.0, 2.0], [0.0, 0.0], vectors=False)
    assert np.allclose(E, [1, 2, 3])
    E = eigh_tridiagonal([5.0], [], vectors=False)
    assert np.allclose(E, [5.0])


def test_q2_bloch_formula():
    """q = 2:  E = +- 2 sqrt(lam^2 cos^2 phi + t^2 cos^2 k)."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        k, phi, lam = rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(0.1, 3)
        h = bloch_hamiltonian(k, phi, 1, 2, lam)
        w = 2 * np.sqrt(lam**2 * np.cos(phi)**2 + np.cos(k)**2)
        for m in METHODS:
            E, V = eigh_hermitian(h, method=m)
            assert np.allclose(E, [-w, w], atol=1e-12)


def test_jacobi_random_hermitian():
    rng = np.random.default_rng(2)
    for n in (3, 5, 7, 14):
        X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        A = X + X.conj().T
        E, V = eigh_hermitian(A, method="own")
        assert np.max(np.abs(A @ V - V * E)) < 1e-12
        assert np.max(np.abs(V.conj().T @ V - np.eye(n))) < 1e-12
        assert np.allclose(E, np.linalg.eigvalsh(A), atol=1e-12)


def test_jacobi_degenerate():
    """Identity and a matrix with exactly repeated eigenvalues must not hang."""
    E, V = eigh_hermitian(np.eye(4), method="own")
    assert np.allclose(E, 1.0)
    A = np.diag([1.0, 1.0, 2.0]).astype(complex)
    A[0, 1] = A[1, 0] = 0.0
    E, V = eigh_hermitian(A, method="own")
    assert np.allclose(E, [1, 1, 2])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)