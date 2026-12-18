"""
linalg.py  --  eigensolvers written from scratch (Stage 1)
Author: Charlie Wade, MS CCNY

Two solvers, both following the ideas of Newman, "Computational Physics", ch. 6:

  1. eigh_tridiagonal_own : QR algorithm for a real symmetric TRIDIAGONAL matrix
                            (the open AAH chain).  Wilkinson shift + deflation,
                            each QR step done with Givens rotations.
  2. eigh_hermitian_own   : cyclic Jacobi method for a small complex HERMITIAN
                            matrix (the q x q Bloch matrices).

Every public function takes method="own" (default, our code) or method="scipy"
(library routine, used only as a fast option and as a cross-check).

Conventions: eigenvalues are returned in ascending order and the eigenvectors
are the COLUMNS of the returned matrix, i.e.  H @ v[:, j] = E[j] * v[:, j].
"""
import numpy as np
import scipy.linalg as sla

EPS = np.finfo(float).eps          # machine precision, about 2.2e-16


# ----------------------------------------------------------------------------
#  1.  QR algorithm for a symmetric tridiagonal matrix
# ----------------------------------------------------------------------------
def _wilkinson_shift(a, b, c):
    """Eigenvalue of the 2x2 block [[a, b], [b, c]] that is closer to c.

    Using this as the QR "shift" makes the bottom off-diagonal element shrink
    cubically fast (Newman sec. 6.5.2 discusses shifting)."""
    delta = 0.5 * (a - c)
    sign = 1.0 if delta >= 0 else -1.0
    return c - b * b / (delta + sign * np.hypot(delta, b))


def _qr_sweep(d, e, l, m, Zt):
    """One shifted QR step on the active block l..m of the tridiagonal matrix.

    d : diagonal (length n), e : off-diagonal (length n-1), both changed in place.
    Zt: transpose of the eigenvector matrix (rows are vectors) or None.

    The step is  T -> G^T T G  with G a product of Givens rotations
    G_k acting on the plane (k, k+1).  The first rotation is fixed by the shift;
    every later one chases the unwanted "bulge" element that the previous
    rotation creates down the matrix until it falls off the end."""
    mu = _wilkinson_shift(d[m - 1], e[m - 1], d[m])
    x = d[l] - mu            # first column of (T - mu I) is (x, z, 0, ...)
    z = e[l]
    for k in range(l, m):
        r = np.hypot(x, z)
        c, s = (1.0, 0.0) if r == 0.0 else (x / r, z / r)
        if k > l:
            e[k - 1] = r     # the bulge has been rotated away into e[k-1]
        # rotate the 2x2 block [[d_k, e_k],[e_k, d_{k+1}]]  ->  G^T block G
        a, b, f = d[k], e[k], d[k + 1]
        d[k]     = c * c * a + 2 * c * s * b + s * s * f
        d[k + 1] = s * s * a - 2 * c * s * b + c * c * f
        e[k]     = (c * c - s * s) * b + c * s * (f - a)
        if k < m - 1:        # rotation creates a new bulge one row further down
            z = s * e[k + 1]
            e[k + 1] = c * e[k + 1]
        x = e[k]
        if Zt is not None:   # accumulate eigenvectors: Z -> Z G (vectorised over n)
            zk = Zt[k].copy()
            Zt[k]     = c * zk + s * Zt[k + 1]
            Zt[k + 1] = -s * zk + c * Zt[k + 1]


def eigh_tridiagonal_own(d, e, vectors=True, max_iter_per_eig=60):
    """Eigenvalues (and eigenvectors) of the symmetric tridiagonal matrix with
    diagonal d (length n) and off-diagonal e (length n-1).  Our own QR algorithm."""
    d = np.array(d, dtype=float)             # copies: we overwrite them
    e = np.array(e, dtype=float)
    n = d.size
    Zt = np.eye(n) if vectors else None      # Zt = Z transposed, rows = eigenvectors

    m = n - 1                                # bottom of the active (undeflated) block
    iterations = 0
    while m > 0:
        # --- deflation: an off-diagonal element negligible next to its
        #     neighbouring diagonal entries is set exactly to zero ---
        small = np.abs(e[:m]) <= EPS * (np.abs(d[:m]) + np.abs(d[1:m + 1]))
        e[:m][small] = 0.0
        if e[m - 1] == 0.0:                  # eigenvalue d[m] has converged
            m -= 1
            iterations = 0
            continue
        l = m - 1                            # find the top of the active block
        while l > 0 and e[l - 1] != 0.0:
            l -= 1
        _qr_sweep(d, e, l, m, Zt)
        iterations += 1
        if iterations > max_iter_per_eig:
            raise RuntimeError("QR algorithm failed to converge")

    order = np.argsort(d)
    if vectors:
        return d[order], Zt[order].T         # columns = eigenvectors
    return d[order]


def eigh_tridiagonal(d, e, vectors=True, method="own"):
    """Dispatcher: method = 'own' (our QR) or 'scipy' (library, fast)."""
    if method == "own":
        return eigh_tridiagonal_own(d, e, vectors)
    if method == "scipy":
        if vectors:
            return sla.eigh_tridiagonal(d, e)
        return sla.eigh_tridiagonal(d, e, eigvals_only=True)
    raise ValueError("method must be 'own' or 'scipy'")


# ----------------------------------------------------------------------------
#  2.  Cyclic Jacobi method for a complex Hermitian matrix
# ----------------------------------------------------------------------------
def eigh_hermitian_own(A, tol=1e-14, max_sweeps=50):
    """Eigen-decomposition of a small Hermitian matrix by cyclic Jacobi rotations.

    Each rotation zeroes one off-diagonal pair A[p,q], A[q,p].  For a complex
    entry we first multiply index q by a phase so that A[p,q] becomes real and
    then apply an ordinary real Jacobi rotation (Newman sec. 6.5 uses the real
    symmetric version of the same idea).  The two steps are combined in a
    single 2x2 unitary block J:    A -> J^dagger A J,   V -> V J."""
    A = np.array(A, dtype=complex)
    n = A.shape[0]
    V = np.eye(n, dtype=complex)
    scale = np.linalg.norm(A)
    for _ in range(max_sweeps):
        off = np.sqrt(np.sum(np.abs(A - np.diag(np.diag(A))) ** 2))
        if off <= tol * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p, q]
                if abs(apq) < 1e-300:
                    continue
                phase = apq / abs(apq)                 # e^{i alpha}
                tau = (A[q, q].real - A[p, p].real) / (2.0 * abs(apq))
                sign = 1.0 if tau >= 0 else -1.0
                t = sign / (abs(tau) + np.sqrt(1.0 + tau * tau))   # tan(theta)
                c = 1.0 / np.sqrt(1.0 + t * t)
                s = t * c
                # J = diag(1, e^{-i alpha}) @ [[c, s], [-s, c]]
                J = np.array([[c, s],
                              [-s * np.conj(phase), c * np.conj(phase)]])
                idx = [p, q]
                A[:, idx] = A[:, idx] @ J              # columns p,q (vectorised)
                A[idx, :] = J.conj().T @ A[idx, :]     # rows p,q
                V[:, idx] = V[:, idx] @ J
    else:
        raise RuntimeError("Jacobi method failed to converge")
    E = np.diag(A).real
    order = np.argsort(E)
    return E[order], V[:, order]


def eigh_hermitian(A, method="own"):
    """Dispatcher for small Hermitian matrices: 'own' (Jacobi) or 'scipy'."""
    if method == "own":
        return eigh_hermitian_own(A)
    if method == "scipy":
        return sla.eigh(A)
    raise ValueError("method must be 'own' or 'scipy'")