import numpy as np

from bondcal.pricing.postprocess import (
    ABSTAIN_CALIBRATION,
    ABSTAIN_INVALID,
    ABSTAIN_NONFINITE,
    contain_and_nest,
    guard,
    sort_quantiles,
)
from bondcal.registry.artifacts import _write_npz


def test_sort_quantiles_flags_crossing():
    qs, flag = sort_quantiles(np.array([[1, 2, 3, 4, 5], [1, 3, 2, 4, 5], [np.nan, 1, 2, 3, 4]], dtype=float))
    assert flag.tolist() == [False, True, False]  # a non-finite row abstains; it is not "crossing"
    assert (np.diff(qs[:2], axis=1) >= 0).all()


def test_contain_and_nest_only_widens():
    point = np.array([10.0])
    b = {0.8: (np.array([10.5]), np.array([11.0])), 0.95: (np.array([10.2]), np.array([10.8]))}
    out = contain_and_nest(point, b)
    assert out[0.8] == (np.array([10.0]), np.array([11.0]))
    assert out[0.95][0] <= out[0.8][0] and out[0.95][1] >= out[0.8][1]


def test_guard_reasons():
    point = np.array([10.0, np.nan, 10.0, 10.0])
    lo = np.array([9.0, 9.0, -np.inf, -1.0])
    hi = np.array([11.0, 11.0, np.inf, 11.0])
    r = guard(point, {0.8: (lo, hi)}, np.array([True, True, True, True]))
    assert r.tolist() == [None, ABSTAIN_NONFINITE, ABSTAIN_CALIBRATION, ABSTAIN_INVALID]


def test_npz_writer_is_byte_deterministic(tmp_path):
    arrays = {"a": np.arange(5.0), "b": np.array([1, 2])}
    _write_npz(tmp_path / "x.npz", arrays)
    _write_npz(tmp_path / "y.npz", arrays)
    assert (tmp_path / "x.npz").read_bytes() == (tmp_path / "y.npz").read_bytes()
    with np.load(tmp_path / "x.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["a"], arrays["a"])
