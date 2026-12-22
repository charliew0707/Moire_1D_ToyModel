"""
models.py  --  Hamiltonians of the Aubry-Andre-Harper (AAH) chain
Author: Charlie Wade, MS CCNY

Units: hbar = 1, hopping t = 1 unless passed otherwise.
"""
import numpy as np

GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0        # beta = 0.6180339887...


def aah_chain(N, lam, beta=GOLDEN, phi=0.0, t=1.0):
    """Open AAH chain of N sites as a tridiagonal matrix.

        H_mn = -t (delta_{m,n+1} + delta_{m,n-1}) + 2 lam cos(2 pi beta n + phi) delta_mn

    Returns (d, e): d = on-site energies (length N), e = hoppings (length N-1)."""
    n = np.arange(N)
    d = 2.0 * lam * np.cos(2.0 * np.pi * beta * n + phi)
    e = np.full(N - 1, -t)
    return d, e


def tridiagonal_to_dense(d, e):
    """Full N x N matrix from (d, e); used only for residual checks."""
    return np.diag(d) + np.diag(e, 1) + np.diag(e, -1)


def bloch_hamiltonian(k, phi, p, q, lam=1.0, t=1.0):
    """q x q Bloch matrix of the rational approximant beta = p/q ("bond gauge").

        h_jj = 2 lam cos(2 pi p j / q + phi)
        h_{j,j+1} += -t e^{+ik},  h_{j+1,j} += -t e^{-ik}     (j+1 taken mod q)

    The '+=' matters: for q = 2 the two bonds land on the same matrix element."""
    j = np.arange(q)
    h = np.diag(2.0 * lam * np.cos(2.0 * np.pi * p * j / q + phi)).astype(complex)
    jn = (j + 1) % q
    np.add.at(h, (j, jn), -t * np.exp(1j * k))
    np.add.at(h, (jn, j), -t * np.exp(-1j * k))
    return h




def bloch_batch(k, phi, p, q, lam=1.0, t=1.0):
    """Many q x q Bloch matrices at once (same matrix as `bloch_hamiltonian`).

    k and phi may be numbers or arrays; they are broadcast against each other,
    and the result has shape (k.shape, q, q), ready for np.linalg.eigvalsh."""
    k, phi = np.broadcast_arrays(np.asarray(k, float), np.asarray(phi, float))
    j = np.arange(q)
    jn = (j + 1) % q
    h = np.zeros(k.shape + (q, q), dtype=complex)
    h[..., j, j] = 2.0 * lam * np.cos(2.0 * np.pi * p * j / q + phi[..., None])
    h[..., j, jn] += -t * np.exp(1j * k)[..., None]
    h[..., jn, j] += -t * np.exp(-1j * k)[..., None]
    return h