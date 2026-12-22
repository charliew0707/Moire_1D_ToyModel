"""
Stage 6 -- edge states of the open chain and their flow through the gaps.
Author: Charlie Wade, MS CCNY

Sweep the phase phi of the cosine over one full cycle on an open chain.  States
localized at the left end (edge weight > 0.5) or at the right end (< -0.5) move
through the bulk gaps.  For the gap with label m (IDS = frac(m beta)):
    net number of left-end states crossing it upward per cycle  =  m
    net number of right-end states crossing it upward per cycle = -m
m is the Chern number of the gap (bulk-boundary correspondence), the same
integer that the Zak-phase winding of Stage 5 gives for the bulk bands.
Reversing the sweep (phi -> -phi) reverses the flow.

Usage:
    python -m scripts.stage6_edge_states
    python -m scripts.stage6_edge_states --N 233 --eigensolver scipy
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from moire.edge import scan_open_chain, gap_centre, count_crossings
from moire import plotting


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=89, help="chain length")
    ap.add_argument("--lam", type=float, default=1.0, help="lambda/t")
    ap.add_argument("--n-phi", type=int, default=601, help="number of phi values per cycle")
    ap.add_argument("--L", type=int, default=10, help="end region (sites) for the edge weight")
    ap.add_argument("--m-max", type=int, default=4, help="largest |m| for the crossing table")
    ap.add_argument("--eigensolver", choices=["own", "scipy"], default="own")
    ap.add_argument("--outdir", default=".", help="repo root for data/ and figures/")
    return ap.parse_args()


def main():
    a = parse_args()
    out = a.outdir
    phis = np.linspace(0.0, 2.0 * np.pi, a.n_phi)

    E, W = scan_open_chain(a.N, a.lam, phis, a.L, a.eigensolver)
    E_rev, W_rev = scan_open_chain(a.N, a.lam, -phis, a.L, a.eigensolver)

    pd.DataFrame({"phi": np.repeat(phis, a.N), "level": np.tile(np.arange(a.N), a.n_phi),
                  "E": E.ravel().round(6), "edge_weight": W.ravel().round(4)}
                 ).to_csv(f"{out}/data/stage6_edge_scan.csv", index=False)

    # ---- count crossings gap by gap -----------------------------------------
    rows = []
    for m in [s * k for k in range(1, a.m_max + 1) for s in (1, -1)]:
        Ec, size = gap_centre(m, a.lam)
        c = count_crossings(E, W, Ec)
        r = count_crossings(E_rev, W_rev, Ec)
        rows.append(dict(m=m, E_centre=Ec, gap=size, **c,
                         net_left_reversed=r["net_left"]))
    table = pd.DataFrame(rows)
    table.to_csv(f"{out}/data/stage6_crossings.csv", index=False)
    print(f"open chain N = {a.N}, lambda = {a.lam}, {a.n_phi} phases per cycle\n")
    print(table.round(3).to_string(index=False))
    ok = (table.net_left == table.m).all() and (table.net_right == -table.m).all()
    print("\nnet left-end flow == m and net right-end flow == -m for every gap:", bool(ok))
    print("flow reverses when phi -> -phi:",
          bool((table.net_left_reversed == -table.net_left).all()))

    # ---- figure -------------------------------------------------------------
    plotting.set_style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    # an edge state is an end-localized state whose energy lies inside a bulk gap
    in_gap = np.zeros_like(E, dtype=bool)
    for _, r in table.iterrows():
        in_gap |= np.abs(E - r.E_centre) < r.gap / 2
    left, right = in_gap & (W > 0.5), in_gap & (W < -0.5)
    P = np.repeat(phis[:, None], a.N, axis=1)
    ax[0].plot(P[~(left | right)], E[~(left | right)], ".", color="0.85", ms=1.2,
               rasterized=True)
    ax[0].plot(P[right], E[right], "o", color="0.55", ms=3.4, label="right-end states")
    ax[0].plot(P[left], E[left], "o", color="black", ms=2.2, label="left-end states")
    ax[0].set(xlabel=r"$\phi$", ylabel=r"$E/t$", xlim=(0, 2 * np.pi),
              xticks=[0, np.pi, 2 * np.pi], xticklabels=["0", r"$\pi$", r"$2\pi$"],
              title=rf"open chain, $N={a.N}$, $\lambda/t={a.lam:g}$")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)

    ax[1].plot([-a.m_max - 0.5, a.m_max + 0.5], [-a.m_max - 0.5, a.m_max + 0.5],
               "--", color="0.6", lw=1, label="net flow $=m$")
    ax[1].plot(table.m, table.net_left, "o", color="black", ms=5, label="left-end")
    ax[1].plot(table.m, table.net_right, "s", color="0.55", ms=5, label="right-end")
    ax[1].set(xlabel="gap label $m$", ylabel="net crossings upward per cycle",
              title="edge-state flow = Chern number", xticks=range(-a.m_max, a.m_max + 1))
    ax[1].legend(fontsize=7)
    plotting.save(fig, f"{out}/figures/stage6_edge_states.pdf")
    print("\nwrote data/stage6_*.csv and figures/stage6_edge_states.pdf")


if __name__ == "__main__":
    main()