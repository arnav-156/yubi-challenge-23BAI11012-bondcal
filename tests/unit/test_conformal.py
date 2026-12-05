import math
import threading

import numpy as np
import pytest

from bondcal.conformal.aci import ALPHA_MAX, ALPHA_MIN, ACIState, aci_step
from bondcal.conformal.cqr import conformal_quantile, conformity_scores, quantile_index
from bondcal.conformal.mondrian import MondrianCalibrator, cell_index, merge_groups, merge_order


@pytest.mark.parametrize(
    "n,alpha,k",
    [(999, 0.2, 800), (9, 0.1, 9), (10, 0.05, 11), (99, 0.05, 95), (100, 0.1, 91), (19, 0.05, 19)],
)
def test_quantile_index_is_ceil_n_plus_1(n, alpha, k):
    # the classic agent bug is ceil(n * (1 - alpha)); (999+1)*0.8 also has float error
    assert quantile_index(n, alpha) == k


def test_conformal_quantile_known_values():
    s = np.arange(1.0, 11.0)  # 1..10
    assert conformal_quantile(s, 0.2) == 9.0  # k = ceil(11 * 0.8) = 9
    assert conformal_quantile(s, 0.05) == math.inf  # k = 11 > n
    assert conformal_quantile(np.array([]), 0.2) == math.inf
    assert conformal_quantile(s, 0.95) == 1.0  # k = 1


def test_conformity_scores_sign():
    s = conformity_scores(np.array([1.0, 1.0, 1.0]), np.array([3.0, 3.0, 3.0]), np.array([2.0, 0.5, 4.0]))
    np.testing.assert_allclose(s, [-1.0, 0.5, 1.0])


def test_finite_sample_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    n, alpha, hits = 200, 0.1, []
    for _ in range(400):
        cal, test = rng.normal(size=n), rng.normal(size=50)
        q = conformal_quantile(np.sort(np.abs(cal)), alpha)
        hits.append(np.mean(np.abs(test) <= q))
    assert np.mean(hits) >= 1 - alpha - 0.01


def test_merge_groups():
    assert merge_groups(np.array([500, 500, 500, 500]), 200) == [(1,), (2,), (3,), (0,)]
    # T0 (index 0) is small -> merged with its liquidity neighbour T3
    assert merge_groups(np.array([50, 500, 500, 500]), 200) == [(1,), (2,), (0, 3)]
    assert merge_groups(np.array([0, 10, 10, 10]), 200) == [(0, 1, 2, 3)]


def test_mondrian_fit_and_roundtrip():
    rng = np.random.default_rng(1)
    n = 2000
    tiers = rng.integers(0, 4, n)
    tiers[:1900][tiers[:1900] == 0] = 1  # make T0 tiny
    y = rng.normal(size=n) * (1 + tiers)
    pairs = {0.8: (np.full(n, -1.0), np.full(n, 1.0)), 0.95: (np.full(n, -2.0), np.full(n, 2.0))}
    cal = MondrianCalibrator.fit(pairs, y, tiers, min_n=200)
    assert cal.is_merged(0) and cal.is_merged(3) and not cal.is_merged(1)
    assert cal.q_hat(0.8, 3) > cal.q_hat(0.8, 1)  # illiquid tier gets the wider correction
    back = MondrianCalibrator.from_arrays(cal.to_arrays())
    for t in range(4):
        for lv in (0.8, 0.95):
            assert back.q_hat(lv, t) == cal.q_hat(lv, t)


def test_aci_step_direction_and_clamp():
    assert aci_step(0.05, 0.05, covered=False, gamma=0.01) < 0.05  # miss -> smaller alpha -> wider
    assert aci_step(0.05, 0.05, covered=True, gamma=0.01) > 0.05
    assert aci_step(ALPHA_MIN, 0.05, covered=False, gamma=0.5) == ALPHA_MIN
    assert aci_step(ALPHA_MAX, 0.05, covered=True, gamma=0.5) == ALPHA_MAX


def test_aci_state_threadsafe_counts():
    st = ACIState((0.8,), gamma=0.001)
    threads = [
        threading.Thread(target=lambda: [st.update("T1", 0.8, True) for _ in range(500)]) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert st.n_updates[("T1", 0.8)] == 2000


def test_coverage_band_widens_for_clustering_and_calibration_noise():
    from bondcal.evaluation.metrics import coverage_band

    plain = coverage_band(0.95, 37_000)
    clustered = coverage_band(0.95, 37_000, se_cluster=0.003)
    both = coverage_band(0.95, 37_000, se_cluster=0.003, n_cal=50_000)
    assert both[0] < clustered[0] < plain[0]  # lower edge only ever moves out
    assert coverage_band(0.95, 37_000, se_cluster=0.0001) == plain  # binomial is the floor


def test_normalized_scores_scale_with_raw_width_and_roundtrip():
    rng = np.random.default_rng(2)
    n = 4000
    width = rng.uniform(0.1, 3.0, n)  # heteroscedastic: noise proportional to the raw width
    y = rng.normal(size=n) * width
    pairs = {0.8: (-0.5 * width, 0.5 * width)}
    tiers = np.ones(n, dtype=int)
    cal = MondrianCalibrator.fit(pairs, y, tiers, min_n=10, normalized=True)
    sc = cal.scale(*pairs[0.8])
    lo, hi = pairs[0.8][0] - cal.q_hat(0.8, 1) * sc, pairs[0.8][1] + cal.q_hat(0.8, 1) * sc
    hit = (y >= lo) & (y <= hi)
    assert abs(hit.mean() - 0.8) < 0.02
    narrow, wide = width < 1.0, width > 2.0  # conditional coverage holds at both ends
    assert abs(hit[narrow].mean() - 0.8) < 0.04 and abs(hit[wide].mean() - 0.8) < 0.04
    back = MondrianCalibrator.from_arrays(cal.to_arrays())
    assert back.normalized and back.q_hat(0.8, 1) == cal.q_hat(0.8, 1)
    assert cal.scale(np.array([1.0]), np.array([1.0]))[0] > 0  # zero width floored, never 0


def test_ood_rows_get_their_own_cell():
    # five cells: T0..T3 plus OOD; a small OOD cell merges with its neighbour T0
    assert merge_groups(np.array([500, 500, 500, 500, 500]), 200) == [(1,), (2,), (3,), (0,), (4,)]
    assert merge_groups(np.array([500, 500, 500, 500, 50]), 200) == [(1,), (2,), (3,), (0, 4)]
    rng = np.random.default_rng(4)
    n = 3000
    cells = np.where(rng.random(n) < 0.2, 4, 1)
    y = rng.normal(size=n) * np.where(cells == 4, 3.0, 1.0)  # OOD rows are noisier
    cal = MondrianCalibrator.fit({0.8: (np.zeros(n), np.zeros(n))}, y, cells, min_n=100)
    assert cal.q_hat(0.8, 4) > 2 * cal.q_hat(0.8, 1)
    tiers, ood = np.array([1, 2]), np.array([True, False])
    assert cal.cells(tiers, ood).tolist() == [4, 2]
    legacy = MondrianCalibrator(cal.levels, cal.group_of_tier[:4], cal.scores, cal.tier_counts[:4])
    assert legacy.cells(tiers, ood).tolist() == [1, 2]  # pre-D41 artifacts: no OOD cell


def test_width_cells_split_each_tier_and_fix_narrow_quotes():
    # D42: miscalibrated widths (narrow quotes too narrow, wide too wide) are fixed per width cell
    rng = np.random.default_rng(5)
    n = 20000
    width = rng.uniform(0.1, 3.0, n)
    y = rng.normal(size=n) * np.sqrt(width)  # noise grows slower than the raw width
    pairs = {0.8: (-0.5 * width, 0.5 * width)}
    tiers, ood = np.ones(n, dtype=int), rng.random(n) < 0.05
    edges = np.quantile(width, np.linspace(0.1, 0.9, 9))
    cells = cell_index(tiers, ood, width, edges)
    assert cells[ood].tolist() == [40] * int(ood.sum()) and set(cells[~ood]) == set(range(10, 20))
    cal = MondrianCalibrator.fit(pairs, y, cells, min_n=100, normalized=True, width_edges=edges)
    back = MondrianCalibrator.from_arrays(cal.to_arrays())
    assert np.array_equal(back.width_edges, edges)
    c = back.cells(tiers, ood, width)
    q = np.array([back.q_hat(0.8, int(k)) for k in c]) * back.scale(*pairs[0.8])
    hit = (y >= pairs[0.8][0] - q) & (y <= pairs[0.8][1] + q)
    narrow = (width < edges[0]) & ~ood
    assert abs(hit[narrow].mean() - 0.8) < 0.03 and abs(hit.mean() - 0.8) < 0.015
    assert back.tier_rows(1) == int((~ood).sum())  # tier 1 spans its ten width cells
    assert back.is_merged(0)  # an empty T0 cell borrows its neighbour's rows: flagged
    assert not back.is_merged(40)  # the OOD cell only gains empty cells: not flagged
    assert merge_order(1) == (1, 2, 3, 0, 4)  # no edges: the D41 layout
