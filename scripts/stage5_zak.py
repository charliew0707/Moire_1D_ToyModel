"""
Stage 5 -- Zak phase and Chern numbers of the periodic approximants.
Author: Charlie Wade, MS CCNY

  1. Zak phase of each band of beta = p/q at phi = 0, pi and a generic phi.
     The AAH potential is inversion symmetric only at phi = 0 and pi, so only
     there is the Zak phase quantized to 0 or pi.
  2. Zak phase (polarization gamma / 2 pi) of each band as phi goes 0 -> 2 pi.
     It advances by an integer per cycle, the band's Chern number (Thouless pump).
  3. Chern numbers of all odd-q approximants, checked against the TKNN
     Diophantine equation  r = q s + p t_r  for the gap Chern numbers t_r.

Usage:
    python -m scripts.stage5_zak
    python -m scripts.stage5_zak --lam 1.0 --qmax 13 --M 200
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import gcd

from moire.topology import zak_phases, zak_sweep, chern_numbers, distance_mod_2pi
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lam", type=float, default=1.0, help="lambda/t")
    ap.add_argument("--M", type=int, default=100, help="number of k points in the Zak loop")
    ap.add_argument("--qmax", type=int, default=13, help="largest odd q for the Chern table")
    ap.add_argument("--outdir", default=".", help="repo root for data/ and figures/")
    return ap.parse_args()


def main():
    a = parse_args()
    out = a.outdir

    # ---- 1. Zak phases at special and generic phi ---------------------------
    print("Zak phases (in units of pi), lambda =", a.lam)
    rows = []
    for p, q in ((1, 3), (2, 5), (3, 5), (3, 7)):
        for phi in (0.0, np.pi, 0.7):
            g = zak_phases(p, q, phi, a.lam, a.M)
            dist = np.minimum(distance_mod_2pi(g, 0.0), distance_mod_2pi(g, np.pi))
            print(f"  p/q = {p}/{q}  phi = {phi:5.3f}  gamma/pi = {np.round(g / np.pi, 3)}"
                  f"   distance to {{0, pi}}: {dist.max():.1e}")
            rows += [dict(p=p, q=q, phi=phi, band=b, gamma=g[b]) for b in range(q)]
    pd.DataFrame(rows).to_csv(f"{out}/data/stage5_zak_special.csv", index=False)

    # ---- 2. Zak phase versus phi --------------------------------------------
    phis = np.linspace(0.0, 2.0 * np.pi, 241)
    sweeps = {}
    for p, q in ((1, 3), (3, 5)):
        gamma = np.unwrap(zak_sweep(p, q, phis, a.lam, a.M), axis=0)     # (n_phi, q)
        sweeps[(p, q)] = gamma
    pd.concat([pd.DataFrame({"p": p, "q": q, "phi": np.tile(phis, g.shape[1]),
                             "band": np.repeat(np.arange(g.shape[1]), phis.size),
                             "gamma_unwrapped": g.T.ravel()})
               for (p, q), g in sweeps.items()]
              ).to_csv(f"{out}/data/stage5_zak_vs_phi.csv", index=False)

    # ---- 3. Chern numbers ---------------------------------------------------
    rows, n_ok = [], 0
    for q in range(3, a.qmax + 1, 2):
        for p in range(1, q):
            if gcd(p, q) != 1:
                continue
            C, w = chern_numbers(p, q, a.lam, a.M)
            t = -np.cumsum(C)[:-1]                            # gap Chern numbers
            ok = (np.max(np.abs(w - C)) < 1e-2 and C.sum() == 0
                  and np.all((np.arange(1, q) - p * t) % q == 0) and np.all(np.abs(t) < q / 2))
            n_ok += ok
            rows.append(dict(p=p, q=q, chern=" ".join(map(str, C)), gaps=" ".join(map(str, t)),
                             tknn_ok=bool(ok)))
    table = pd.DataFrame(rows)
    table.to_csv(f"{out}/data/stage5_chern.csv", index=False)
    print(f"\nChern numbers, odd q <= {a.qmax}: {n_ok} of {len(table)} fractions pass "
          "(integer, sum 0, TKNN equation)")
    print(table[table.q <= 7].to_string(index=False))

    # ---- figure -------------------------------------------------------------
    plotting.set_style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for x, ((p, q), g) in zip(ax, sweeps.items()):
        C, _ = chern_numbers(p, q, a.lam, a.M)
        for b in range(q):
            x.plot(phis, g[:, b] / (2 * np.pi), color=plotting.GREYS[b % 3],
                   ls=plotting.LINES[b % 4], lw=1.2, label=f"band {b + 1}, $C={C[b]}$")
        x.set(xlabel=r"$\phi$", ylabel=r"Zak phase / $2\pi$",
              title=rf"$\beta={p}/{q}$, $\lambda/t={a.lam:g}$",
              xticks=[0, np.pi, 2 * np.pi], xticklabels=["0", r"$\pi$", r"$2\pi$"])
        x.legend(fontsize=7, loc="best")
    plotting.save(fig, f"{out}/figures/stage5_zak.pdf")
    print("\nwrote data/stage5_*.csv and figures/stage5_zak.pdf")


if __name__ == "__main__":
    main()