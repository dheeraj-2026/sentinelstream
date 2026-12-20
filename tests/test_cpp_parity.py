"""Parity tests: C++ OpenMP kernel (libsentinel) vs pure-Python reference.

Run: .venv\\Scripts\\python -m pytest tests/test_cpp_parity.py -v
"""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpp_engine"))
import wrapper as W  # noqa: E402

TOL = 1e-6
THREADS = (1, 2, 4, 8)

if not W.library_path().is_file():
    pytest.skip(f"{W.library_filename()} not built (run cpp_engine/build_*.sh)",
                allow_module_level=True)


@pytest.fixture(scope="module")
def lib():
    return W.load_library()


def arrays(step, orig, dest, amount):
    return (np.asarray(step, dtype=np.int64), np.asarray(orig, dtype=np.int64),
            np.asarray(dest, dtype=np.int64), np.asarray(amount, dtype=np.float64))


def assert_parity(got, want):
    for name in W.FEATURE_NAMES:
        g, w = got[name], want[name]
        assert g.dtype == w.dtype, name
        assert g.shape == w.shape, name
        if g.dtype == np.int64:
            np.testing.assert_array_equal(g, w, err_msg=name)
        else:
            assert np.isfinite(g).all(), f"{name} has NaN/Inf"
            np.testing.assert_allclose(g, w, rtol=TOL, atol=TOL, err_msg=name)


def run_both(step, orig, dest, amount, n_threads=0):
    a = arrays(step, orig, dest, amount)
    return W.extract_features_cpp(*a, n_threads=n_threads), W.extract_features_py(*a)


def synthetic(n, n_orig, n_dest, n_steps, seed, zipf=False):
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(0, n_steps, n)).astype(np.int64)
    if zipf:  # a few hot accounts -> long per-entity chains
        orig = np.minimum(rng.zipf(1.5, n) - 1, n_orig - 1).astype(np.int64)
        dest = np.minimum(rng.zipf(1.5, n) - 1, n_dest - 1).astype(np.int64)
    else:
        orig = rng.integers(0, n_orig, n).astype(np.int64)
        dest = rng.integers(0, n_dest, n).astype(np.int64)
    amount = rng.lognormal(6.0, 1.5, n)
    return step, orig, dest, amount


# --------------------------------------------------------------------------- edge cases
def test_abi_version(lib):
    assert lib.sf_abi_version() == 2


def test_single_row():
    got, want = run_both([5], [0], [0], [123.45])
    assert_parity(got, want)
    assert got["orig_tx_count"][0] == 0 and got["dest_tx_count"][0] == 0
    assert got["orig_rolling_mean_amt"][0] == 0.0 and got["dest_rolling_mean_amt"][0] == 0.0
    assert got["amount_zscore_dest"][0] == 0.0
    assert got["time_since_last_dest_tx"][0] == -1


def test_empty_input():
    got = W.extract_features_cpp(*arrays([], [], [], []), n_orig_ids=0, n_dest_ids=0)
    assert all(v.size == 0 for v in got.values())


def test_same_step_ties_do_not_see_each_other():
    # Same sender and receiver, all at step 3, then one at step 4.
    step, orig, dest, amt = [3, 3, 3, 4], [0, 0, 0, 0], [0, 0, 0, 0], [10.0, 20.0, 60.0, 5.0]
    got, want = run_both(step, orig, dest, amt)
    assert_parity(got, want)
    np.testing.assert_array_equal(got["orig_tx_count"], [0, 0, 0, 3])
    np.testing.assert_array_equal(got["dest_tx_count"], [0, 0, 0, 3])
    np.testing.assert_array_equal(got["time_since_last_dest_tx"], [-1, -1, -1, 1])
    assert got["orig_rolling_mean_amt"][3] == pytest.approx(30.0, abs=TOL)
    assert got["dest_rolling_mean_amt"][3] == pytest.approx(30.0, abs=TOL)
    np.testing.assert_array_equal(got["amount_zscore_dest"][:3], 0.0)


def test_row_order_within_step_is_irrelevant():
    base = synthetic(600, 20, 15, 12, seed=7)  # only 12 steps -> heavy ties
    perm_step = base[0]
    rng = np.random.default_rng(1)
    perm = np.arange(len(perm_step))
    for s in np.unique(perm_step):  # shuffle inside each step block only
        idx = np.flatnonzero(perm_step == s)
        perm[idx] = rng.permutation(idx)
    a = W.extract_features_cpp(*arrays(*base))
    b = W.extract_features_cpp(*arrays(*[x[perm] for x in base]))
    for name in W.FEATURE_NAMES:
        np.testing.assert_allclose(b[name], a[name][perm], rtol=TOL, atol=TOL, err_msg=name)


def test_zero_variance_zscore_is_zero_not_nan():
    n = 50
    got, want = run_both(np.arange(n), np.zeros(n), np.zeros(n), np.full(n, 100.0))
    assert_parity(got, want)
    assert np.isfinite(got["amount_zscore_dest"]).all()
    np.testing.assert_array_equal(got["amount_zscore_dest"], 0.0)
    assert got["dest_rolling_mean_amt"][-1] == pytest.approx(100.0)


def test_zscore_zero_until_two_prior_and_then_formula():
    amt = [10.0, 30.0, 50.0]
    got, want = run_both([0, 1, 2], [0, 1, 2], [0, 0, 0], amt)
    assert_parity(got, want)
    assert got["amount_zscore_dest"][0] == 0.0
    assert got["amount_zscore_dest"][1] == 0.0  # only 1 prior tx
    # priors 10, 30: mean 20, population std 10 -> (50-20)/10 = 3
    assert got["amount_zscore_dest"][2] == pytest.approx(3.0, abs=TOL)


def test_first_time_receiver_sentinel_and_recency():
    # dest 0 first seen at step 2; dest 1 at 2, 7, 7 (tie), 20
    step = [2, 2, 7, 7, 20]
    dest = [0, 1, 1, 1, 1]
    got, want = run_both(step, [0, 1, 2, 3, 4], dest, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert_parity(got, want)
    np.testing.assert_array_equal(got["time_since_last_dest_tx"], [-1, -1, 5, 5, 13])


def test_huge_offset_amounts_numerically_stable():
    rng = np.random.default_rng(3)
    n = 2000
    amt = 1e9 + rng.normal(0, 1.0, n)
    got, want = run_both(np.sort(rng.integers(0, 400, n)), rng.integers(0, 5, n),
                         rng.integers(0, 4, n), amt)
    assert_parity(got, want)


@pytest.mark.parametrize("zipf", [False, True])
@pytest.mark.parametrize("seed,n,n_orig,n_dest,n_steps",
                         [(0, 500, 40, 30, 50), (1, 5000, 300, 200, 100),
                          (2, 20000, 1500, 700, 743), (3, 3000, 8, 6, 5)])
def test_random_multi_account(seed, n, n_orig, n_dest, n_steps, zipf):
    data = synthetic(n, n_orig, n_dest, n_steps, seed, zipf)
    want = W.extract_features_py(*arrays(*data))
    for t in THREADS:
        got = W.extract_features_cpp(*arrays(*data), n_threads=t)
        assert_parity(got, want)


def test_threads_default_and_explicit_agree_bitwise():
    data = arrays(*synthetic(8000, 400, 250, 60, seed=11))
    ref = W.extract_features_cpp(*data, n_threads=1)
    for t in (0, 2, 4, 8):
        got = W.extract_features_cpp(*data, n_threads=t)
        for name in W.FEATURE_NAMES:
            np.testing.assert_array_equal(got[name], ref[name], err_msg=f"{name} t={t}")


def test_causality_future_edits_do_not_change_past():
    step, orig, dest, amt = synthetic(4000, 100, 80, 80, seed=21)
    base = W.extract_features_cpp(*arrays(step, orig, dest, amt))
    t = 40
    amt2 = amt.copy()
    step2 = step.copy()
    late = step >= t
    amt2[late] *= 17.0
    step2[late] = step2[late] + 3  # still sorted: shifts whole tail
    mod = W.extract_features_cpp(*arrays(step2, orig, dest, amt2))
    past = step < t
    for name in W.FEATURE_NAMES:
        np.testing.assert_array_equal(base[name][past], mod[name][past], err_msg=name)


# ------------------------------------------------------------------- ABI / error handling
def test_unsorted_step_returns_minus_3():
    with pytest.raises(W.SFError) as e:
        W.extract_features_cpp(*arrays([2, 1], [0, 0], [0, 0], [1.0, 1.0]))
    assert e.value.code == -3


def test_id_out_of_range_returns_minus_4():
    a = arrays([0, 1], [0, 5], [0, 0], [1.0, 1.0])
    with pytest.raises(W.SFError) as e:
        W.extract_features_cpp(*a, n_orig_ids=2, n_dest_ids=1)
    assert e.value.code == -4
    neg = arrays([0, 1], [0, -1], [0, 0], [1.0, 1.0])
    with pytest.raises(W.SFError) as e:
        W.extract_features_cpp(*neg, n_orig_ids=2, n_dest_ids=1)
    assert e.value.code == -4


def test_negative_sizes_return_minus_2_and_null_minus_1(lib):
    raw = C.CDLL(str(W.library_path()))  # separate handle with untyped pointer args
    P = C.c_void_p
    raw.sf_extract_features.argtypes = [P] * 4 + [C.c_int64] * 3 + [P] * 6 + [C.c_int32]
    raw.sf_extract_features.restype = C.c_int32
    a = arrays([0], [0], [0], [1.0])
    o = W.allocate_outputs(1)
    ptrs = [x.ctypes.data for x in a] + [o[k].ctypes.data for k in W.FEATURE_NAMES]
    assert raw.sf_extract_features(*ptrs[:4], 1, -1, 1, *ptrs[4:], 1) == -2
    assert raw.sf_extract_features(*ptrs[:4], -1, 1, 1, *ptrs[4:], 1) == -2
    null_in = [None] + ptrs[1:]
    assert raw.sf_extract_features(*null_in[:4], 1, 1, 1, *null_in[4:], 1) == -1
    null_out = ptrs[:-1] + [None]
    assert raw.sf_extract_features(*null_out[:4], 1, 1, 1, *null_out[4:], 1) == -1
    assert raw.sf_extract_features(*ptrs[:4], 1, 1, 1, *ptrs[4:], 1) == 0


def test_wrong_dtype_raises_typeerror_no_silent_copy():
    step, orig, dest, amt = arrays([0, 1], [0, 0], [0, 0], [1.0, 2.0])
    with pytest.raises(TypeError):
        W.extract_features_cpp(step.astype(np.int32), orig, dest, amt)
    with pytest.raises(TypeError):
        W.extract_features_cpp(step, orig, dest, amt.astype(np.float32))
    with pytest.raises(TypeError):  # non-contiguous view
        W.extract_features_cpp(np.arange(8, dtype=np.int64)[::2], orig.repeat(2)[:4],
                               dest.repeat(2)[:4], amt.repeat(2)[:4])


def test_zero_copy_outputs_written_in_place_and_readonly_inputs_ok():
    a = list(arrays(*synthetic(1000, 50, 40, 30, seed=5)))
    for x in a:
        x.flags.writeable = False  # inputs are read-only in the ABI
    out = W.allocate_outputs(1000)
    before = {k: v.ctypes.data for k, v in out.items()}
    res = W.extract_features_cpp(*a, out=out)
    assert res is out
    assert {k: v.ctypes.data for k, v in out.items()} == before
    assert_parity(out, W.extract_features_py(*a))
