"""Stage 6 tests: edge states and their flow through the gaps."""
import numpy as np
from moire.edge import edge_weight, scan_open_chain, gap_centre, count_crossings
from moire.topology import chern_numbers

PHIS = np.linspace(0.0, 2.0 * np.pi, 601)
_cache = {}


def _scan(sign=+1):
    """Open chain N = 89, lambda = t, phi over one cycle (cached)."""
    if sign not in _cache:
        _cache[sign] = scan_open_chain(89, 1.0, sign * PHIS, solver="scipy")
    return _cache[sign]


def test_edge_weight_simple_states():
    Z = np.zeros((50, 3))
    Z[0, 0] = 1.0                        # all on the first site
    Z[-1, 1] = 1.0                       # all on the last site
    Z[25, 2] = 1.0                       # in the middle
    assert np.allclose(edge_weight(Z), [1.0, -1.0, 0.0])


def test_spectrum_is_periodic_in_phi():
    E, W = _scan()
    assert np.max(np.abs(E[0] - E[-1])) < 1e-10


def test_own_and_library_solvers_agree():
    """Levels and edge weights are the same from our QR solver and the library
    (weights are squares, so the arbitrary sign of an eigenvector drops out)."""
    for phi in (0.3, 2.0):
        Eo, Wo = scan_open_chain(89, 1.0, [phi], solver="own")
        Es, Ws = scan_open_chain(89, 1.0, [phi], solver="scipy")
        assert np.max(np.abs(Eo - Es)) < 1e-10
        assert np.max(np.abs(Wo - Ws)) < 1e-8


def test_gap_centres():
    """The m = +-1 gaps are the big ones (size 1.685, primer), mirror images
    of each other, and the smaller labelled gaps are still open."""
    assert abs(gap_centre(1)[1] - 1.685) < 2e-3
    assert abs(gap_centre(1)[0] + gap_centre(-1)[0]) < 1e-9
    for m in (2, -2, 3, -3, 4, -4):
        assert gap_centre(m)[1] > 0.1


def test_one_crossing_per_big_gap():
    """Primer: in each of the two big gaps one left-end and one right-end
    branch cross, in opposite directions, per cycle."""
    E, W = _scan()
    for m in (1, -1):
        c = count_crossings(E, W, gap_centre(m)[0])
        assert c["ambiguous"] == 0
        assert c["L_up"] + c["L_down"] == 1 and c["R_up"] + c["R_down"] == 1
        assert c["net_right"] == -c["net_left"]


def test_net_flow_equals_gap_label():
    """Net number of left-end states crossing the gap upward per cycle = m."""
    E, W = _scan()
    for m in (1, -1, 2, -2, 3, -3, 4, -4):
        c = count_crossings(E, W, gap_centre(m)[0])
        assert c["ambiguous"] == 0, m
        assert c["net_left"] == m and c["net_right"] == -m, (m, c)


def test_reversing_phi_reverses_the_flow():
    Ef, Wf = _scan(+1)
    Er, Wr = _scan(-1)
    for m in (1, -1, 2, -2):
        Ec = gap_centre(m)[0]
        cf, cr = count_crossings(Ef, Wf, Ec), count_crossings(Er, Wr, Ec)
        assert cr["net_left"] == -cf["net_left"] and cr["net_right"] == -cf["net_right"]


def test_bulk_edge_correspondence_with_zak_winding():
    """The Chern number of the gap labelled m, from the winding of the Zak
    phase of a periodic approximant (Stage 5), equals m: the same integer as
    the edge-state flow.  gap with r = (m p) mod q bands below it,
    t_r = -(sum of the band Chern numbers below)."""
    for p, q in ((3, 5), (2, 5), (3, 7), (5, 7)):
        C, _ = chern_numbers(p, q)
        t = -np.cumsum(C)[:-1]                            # t[r-1] for r = 1..q-1
        for m in range(-(q // 2), q // 2 + 1):
            if m == 0:
                continue
            r = (m * p) % q
            assert t[r - 1] == m, (p, q, m)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)