"""
Stage 1 -- accuracy and speed of our eigensolvers.
Author: Charlie Wade, MS CCNY

Diagonalises the open AAH chain (lambda = t, golden-mean beta) for several N with
the chosen solver, and records
    * wall-clock time (eigenvalues only, and with eigenvectors)
    * max |E_own - E_scipy|          (agreement with the library)
    * max |H v - E v|                (residual)
    * max |Z^T Z - 1|                (orthogonality)
Writes data/stage1_timing_<solver>.csv and figures/stage1_timing_<solver>.pdf.

Usage:
    python -m scripts.stage1_eigensolver                      # our QR (default)
    python -m scripts.stage1_eigensolver --eigensolver scipy  # library, fast
    python -m scripts.stage1_eigensolver --sizes 89 233 --quick
"""
import argparse
import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from moire.linalg import eigh_tridiagonal
from moire.models import aah_chain, tridiagonal_to_dense
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eigensolver", choices=["own", "scipy"], default="own",
                    help="own = our QR algorithm (default); scipy = library routine")
    ap.add_argument("--sizes", type=int, nargs="+",
                    default=[89, 144, 233, 377, 610, 987], help="chain lengths N")
    ap.add_argument("--lam", type=float, default=1.0, help="modulation strength lambda/t")
    ap.add_argument("--quick", action="store_true",
                    help="skip the eigenvector run for N > 400 (saves time)")
    ap.add_argument("--outdir", default=".", help="repo root for data/ and figures/")
    return ap.parse_args()


def timed(f, *a, **k):
    t0 = time.perf_counter()
    out = f(*a, **k)
    return out, time.perf_counter() - t0


def main():
    args = parse_args()
    rows = []
    for N in args.sizes:
        d, e = aah_chain(N, args.lam)
        H = tridiagonal_to_dense(d, e)

        E_ref = eigh_tridiagonal(d, e, vectors=False, method="scipy")
        E, t_val = timed(eigh_tridiagonal, d, e, False, args.eigensolver)

        row = dict(N=N, solver=args.eigensolver, t_values=t_val,
                   err_vs_scipy=np.max(np.abs(E - E_ref)),
                   t_vectors=np.nan, residual=np.nan, orthog=np.nan)
        if not (args.quick and N > 400):
            (E2, Z), t_vec = timed(eigh_tridiagonal, d, e, True, args.eigensolver)
            row.update(t_vectors=t_vec,
                       residual=np.max(np.abs(H @ Z - Z * E2)),
                       orthog=np.max(np.abs(Z.T @ Z - np.eye(N))))
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows)
    df.to_csv(f"{args.outdir}/data/stage1_timing_{args.eigensolver}.csv", index=False)

    # fitted power law  t ~ N^alpha  (least squares in log-log; a hand-written
    # line fit replaces np.polyfit in Stage 3 -- here just a quick look)
    for col in ("t_values", "t_vectors"):
        ok = df[col].notna() & (df[col] > 0)
        if ok.sum() > 2 and df.solver[0] == "own":
            a = np.polyfit(np.log(df.N[ok]), np.log(df[col][ok]), 1)[0]
            print(f"{col}: t ~ N^{a:.2f}")

    plotting.set_style()
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.2))
    ax[0].loglog(df.N, df.t_values, "o-", color="black", label="eigenvalues only")
    ax[0].loglog(df.N, df.t_vectors, "s--", color="0.4", label="with eigenvectors")
    ax[0].set_xlabel("chain length $N$"); ax[0].set_ylabel("time (s)")
    ax[0].set_title(f"solver: {args.eigensolver}"); ax[0].legend()
    ax[1].semilogy(df.N, df.residual, "o-", color="black", label=r"$\max|Hv-Ev|$")
    ax[1].semilogy(df.N, df.orthog, "s--", color="0.4", label=r"$\max|Z^TZ-1|$")
    ax[1].semilogy(df.N, df.err_vs_scipy.clip(lower=1e-17), "^:", color="0.6",
                   label="vs library")
    ax[1].set_xlabel("chain length $N$"); ax[1].set_ylabel("error"); ax[1].legend()
    plotting.save(fig, f"{args.outdir}/figures/stage1_timing_{args.eigensolver}.pdf")


if __name__ == "__main__":
    main()