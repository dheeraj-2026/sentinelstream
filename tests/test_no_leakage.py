"""Leakage, schema, and chronological-split tests for data/prepare_dataset.py.

Uses a fast synthetic PaySim-schema fixture so pytest runs in <3 seconds
without requiring the 6.36M-row data/paysim.csv file.

Run: .venv\\Scripts\\python -m pytest tests/test_no_leakage.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data import prepare_dataset as prep  # noqa: E402

EXPECTED_FEATURES = [
    "amount",
    "type_code",
    "hour_of_day",
    "is_merchant_dest",
    "oldbalanceOrg",
    "oldbalanceDest",
    "orig_tx_count",
    "dest_tx_count",
    "orig_rolling_mean_amt",
    "dest_rolling_mean_amt",
    "amount_zscore_dest",
    "time_since_last_dest_tx",
]

EXPECTED_FEATURE_DTYPES = {
    "amount": np.dtype("float64"),
    "type_code": np.dtype("int64"),
    "hour_of_day": np.dtype("int64"),
    "is_merchant_dest": np.dtype("int64"),
    "oldbalanceOrg": np.dtype("float64"),
    "oldbalanceDest": np.dtype("float64"),
    "orig_tx_count": np.dtype("int64"),
    "dest_tx_count": np.dtype("int64"),
    "orig_rolling_mean_amt": np.dtype("float64"),
    "dest_rolling_mean_amt": np.dtype("float64"),
    "amount_zscore_dest": np.dtype("float64"),
    "time_since_last_dest_tx": np.dtype("int64"),
}

FORBIDDEN_COLUMNS = {
    "newbalanceOrig",
    "newbalanceDest",
    "isFlaggedFraud",
    "errorBalanceOrig",
    "errorBalanceDest",
}

NON_FEATURE_COLUMNS = FORBIDDEN_COLUMNS | {"isFraud", "step", "nameOrig", "nameDest"}


def make_synthetic_paysim(
    n_rows: int = 2_000,
    n_steps: int = 100,
    seed: int = 42,
    fraud_rate: float = 0.04,
) -> pd.DataFrame:
    """Generate a fast synthetic DataFrame matching the raw 11-column PaySim schema."""
    rng = np.random.default_rng(seed)
    steps = rng.integers(1, n_steps + 1, size=n_rows, dtype=np.int64)
    tx_types = rng.choice(
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
        size=n_rows,
        p=[0.22, 0.35, 0.01, 0.34, 0.08],
    )
    amounts = np.round(rng.lognormal(mean=8.0, sigma=1.4, size=n_rows), 2)
    orig_ids = rng.integers(0, 120, size=n_rows)
    name_orig = np.array([f"C{i:06d}" for i in orig_ids], dtype=object)

    dest_ids = rng.integers(0, 90, size=n_rows)
    # Merchants for PAYMENT, customers otherwise (mirrors PaySim semantics).
    name_dest = np.array(
        [
            f"M{d:06d}" if t == "PAYMENT" else f"C{d:06d}"
            for t, d in zip(tx_types, dest_ids)
        ],
        dtype=object,
    )

    old_org = np.round(rng.uniform(0.0, 500_000.0, size=n_rows), 2)
    new_org = np.maximum(0.0, old_org - amounts)
    old_dest = np.where(
        tx_types == "PAYMENT",
        0.0,
        np.round(rng.uniform(0.0, 500_000.0, size=n_rows), 2),
    )
    new_dest = old_dest + amounts

    is_fraud = (rng.random(n_rows) < fraud_rate).astype(np.int64)
    # Guarantee at least one fraud row in early, middle, and late steps.
    for quantile_step in (10, int(n_steps * 0.78), n_steps - 2):
        hits = np.flatnonzero(steps == quantile_step)
        if hits.size > 0:
            is_fraud[hits[0]] = 1
    is_flagged = ((tx_types == "TRANSFER") & (amounts > 200_000.0)).astype(np.int64)

    return pd.DataFrame(
        {
            "step": steps,
            "type": tx_types,
            "amount": amounts,
            "nameOrig": name_orig,
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": name_dest,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": is_fraud,
            "isFlaggedFraud": is_flagged,
        }
    )


@pytest.fixture(scope="module")
def synthetic_raw_df() -> pd.DataFrame:
    return make_synthetic_paysim(n_rows=2_000, n_steps=100, seed=42)


@pytest.fixture(scope="module")
def featured_df(synthetic_raw_df: pd.DataFrame) -> pd.DataFrame:
    return prep.build_features(synthetic_raw_df)


def test_feature_columns_exact_match_and_no_forbidden():
    assert list(prep.FEATURE_COLUMNS) == EXPECTED_FEATURES
    assert len(prep.FEATURE_COLUMNS) == 12
    assert NON_FEATURE_COLUMNS.isdisjoint(prep.FEATURE_COLUMNS)


def test_output_schema_dtypes_and_zero_nans(featured_df: pd.DataFrame):
    assert list(featured_df.columns) == ["step", *EXPECTED_FEATURES, "isFraud"]
    assert featured_df["step"].dtype == np.dtype("int64")
    assert featured_df["isFraud"].dtype == np.dtype("int64")

    for col, expected_dtype in EXPECTED_FEATURE_DTYPES.items():
        assert featured_df[col].dtype == expected_dtype, f"{col} dtype mismatch"
        assert not featured_df[col].isna().any(), f"{col} has NaNs"
        if np.issubdtype(expected_dtype, np.floating):
            assert np.isfinite(featured_df[col].to_numpy()).all(), f"{col} has Inf"

    # Value-range sanity checks.
    assert featured_df["type_code"].between(0, 4).all()
    assert featured_df["hour_of_day"].between(0, 23).all()
    assert set(featured_df["is_merchant_dest"].unique()).issubset({0, 1})
    assert featured_df["step"].is_monotonic_increasing


def test_forbidden_columns_dropped_even_if_injected(synthetic_raw_df: pd.DataFrame):
    injected = synthetic_raw_df.copy()
    injected["errorBalanceOrig"] = (
        injected["newbalanceOrig"] + injected["amount"] - injected["oldbalanceOrg"]
    )
    injected["errorBalanceDest"] = (
        injected["oldbalanceDest"] + injected["amount"] - injected["newbalanceDest"]
    )
    out = prep.build_features(injected)

    for col in FORBIDDEN_COLUMNS | {"nameOrig", "nameDest"}:
        assert col not in out.columns, f"Forbidden/raw column {col!r} leaked into output"
    assert list(out.columns) == ["step", *EXPECTED_FEATURES, "isFraud"]


def test_chronological_split_strict_step_separation(featured_df: pd.DataFrame):
    train_df, val_df, test_df, cuts = prep.chronological_split(featured_df)

    assert len(train_df) + len(val_df) + len(test_df) == len(featured_df)
    assert int(train_df["step"].max()) < int(val_df["step"].min())
    assert int(val_df["step"].max()) < int(test_df["step"].min())

    train_steps = set(train_df["step"].unique())
    val_steps = set(val_df["step"].unique())
    test_steps = set(test_df["step"].unique())
    assert train_steps.isdisjoint(val_steps)
    assert val_steps.isdisjoint(test_steps)
    assert train_steps.isdisjoint(test_steps)

    # Cut steps match partition bounds.
    assert int(train_df["step"].max()) <= cuts["s1"]
    assert int(val_df["step"].min()) > cuts["s1"]
    assert int(val_df["step"].max()) <= cuts["s2"]
    assert int(test_df["step"].min()) > cuts["s2"]

    # Approximate ~70/15/15 proportions.
    n = len(featured_df)
    assert 0.65 <= len(train_df) / n <= 0.78
    assert 0.10 <= len(val_df) / n <= 0.22
    assert 0.10 <= len(test_df) / n <= 0.22


def test_split_aborts_if_any_partition_has_zero_fraud(featured_df: pd.DataFrame):
    no_late_fraud = featured_df.copy()
    # Wipe fraud from the last 25% of steps so test has zero fraud.
    max_step = int(no_late_fraud["step"].max())
    no_late_fraud.loc[no_late_fraud["step"] >= int(max_step * 0.75), "isFraud"] = 0
    with pytest.raises(ValueError, match="0 fraud rows"):
        prep.chronological_split(no_late_fraud)


def test_causality_future_mutations_do_not_affect_past(synthetic_raw_df: pd.DataFrame):
    base = prep.build_features(synthetic_raw_df)
    cutoff_step = 50

    # Mutate amount and shift step for all rows strictly after cutoff_step.
    mutated = synthetic_raw_df.copy()
    future_mask = mutated["step"] > cutoff_step
    mutated.loc[future_mask, "amount"] = mutated.loc[future_mask, "amount"] * 25.0 + 999.0
    mutated.loc[future_mask, "step"] = mutated.loc[future_mask, "step"] + 5
    mod = prep.build_features(mutated)

    past_base = base.loc[base["step"] <= cutoff_step, EXPECTED_FEATURES].reset_index(drop=True)
    past_mod = mod.loc[mod["step"] <= cutoff_step, EXPECTED_FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(past_base, past_mod, check_exact=True)


def test_end_to_end_prepare_dataset_and_parquet_invariants(
    synthetic_raw_df: pd.DataFrame, tmp_path: Path
):
    csv_path = tmp_path / "synthetic_paysim.csv"
    out_dir = tmp_path / "out"
    synthetic_raw_df.to_csv(csv_path, index=False)

    meta = prep.prepare_dataset(input_csv=csv_path, output_dir=out_dir)

    for fname in ("train.parquet", "val.parquet", "test.parquet", "demo_stream.parquet"):
        p = out_dir / fname
        assert p.is_file(), f"Missing {fname}"
        df = pd.read_parquet(p)
        assert list(df.columns) == ["step", *EXPECTED_FEATURES, "isFraud"]
        assert FORBIDDEN_COLUMNS.isdisjoint(df.columns)
        assert {"nameOrig", "nameDest"}.isdisjoint(df.columns)
        for col, expected_dtype in EXPECTED_FEATURE_DTYPES.items():
            assert df[col].dtype == expected_dtype
        assert not df.isna().any().any()

    train_df = pd.read_parquet(out_dir / "train.parquet")
    val_df = pd.read_parquet(out_dir / "val.parquet")
    test_df = pd.read_parquet(out_dir / "test.parquet")
    demo_df = pd.read_parquet(out_dir / "demo_stream.parquet")

    # Strict step separation on persisted Parquets.
    assert int(train_df["step"].max()) < int(val_df["step"].min())
    assert int(val_df["step"].max()) < int(test_df["step"].min())

    # demo_stream.parquet is a contiguous chronological window from test with fraud.
    assert demo_df["step"].is_monotonic_increasing
    assert int(demo_df["step"].min()) >= int(test_df["step"].min())
    assert int(demo_df["step"].max()) <= int(test_df["step"].max())
    assert int((demo_df["isFraud"] == 1).sum()) >= 1

    # Verify split_metadata.json matches persisted artifacts.
    meta_path = out_dir / "split_metadata.json"
    assert meta_path.is_file()
    disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert disk_meta == meta
    assert disk_meta["feature_columns"] == EXPECTED_FEATURES
    assert disk_meta["split"]["train"]["n_rows"] == len(train_df)
    assert disk_meta["split"]["val"]["n_rows"] == len(val_df)
    assert disk_meta["split"]["test"]["n_rows"] == len(test_df)
    assert disk_meta["demo_stream"]["n_rows"] == len(demo_df)


def test_load_raw_csv_rejects_missing_required_columns(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"step": [1], "amount": [10.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required raw PaySim columns"):
        prep.load_raw_csv(bad_csv)

def test_stream_simulator_batches_steps_and_schema_rejections(tmp_path: Path):
    from data.stream_simulator import StreamSimulator

    sim = StreamSimulator.from_parquet()
    stats = sim.stats
    assert stats.n_rows == 99_325
    assert stats.fraud_count == 38
    assert stats.step_min <= stats.step_max

    batches = list(sim.iter_batches(batch_size=500))
    assert sum(len(b) for b in batches) == stats.n_rows
    for batch in batches:
        assert list(batch.columns) == ["step", *EXPECTED_FEATURES, "isFraud"]
        assert FORBIDDEN_COLUMNS.isdisjoint(batch.columns)

    steps = [step_val for step_val, _ in sim.iter_steps()]
    assert steps == sorted(steps)

    # Reject non-monotonic step order.
    bad_df = batches[0].copy()
    bad_df["step"] = [2, 1] + list(bad_df["step"].iloc[2:]) if len(bad_df) >= 2 else bad_df["step"]
    if len(bad_df) >= 2:
        with pytest.raises(ValueError, match="sorted non-decreasing"):
            StreamSimulator(bad_df)

    # Reject invalid batch_size.
    with pytest.raises(ValueError, match="batch_size"):
        list(sim.iter_batches(0))

    # Reject missing parquet file.
    with pytest.raises(FileNotFoundError):
        StreamSimulator.from_parquet(tmp_path / "missing.parquet")


def test_same_step_tie_order_does_not_leak_features(synthetic_raw_df: pd.DataFrame):
    base = prep.build_features(synthetic_raw_df)
    reversed_raw = synthetic_raw_df.iloc[::-1].reset_index(drop=True)
    rev = prep.build_features(reversed_raw)

    base_sorted = base.sort_values(["step", "amount", "type_code", "oldbalanceOrg"], kind="mergesort").reset_index(drop=True)
    rev_sorted = rev.sort_values(["step", "amount", "type_code", "oldbalanceOrg"], kind="mergesort").reset_index(drop=True)

    pd.testing.assert_frame_equal(
        base_sorted[EXPECTED_FEATURES],
        rev_sorted[EXPECTED_FEATURES],
        rtol=1e-6,
        atol=1e-6,
    )


def test_stream_simulator_rejects_forbidden_column_and_normalizes_order(featured_df: pd.DataFrame):
    from data.stream_simulator import REQUIRED_STREAM_COLUMNS, StreamSimulator

    sample = featured_df.head(20).copy()

    # Reject forbidden post-authorization column with ValueError.
    with_forbidden = sample.copy()
    with_forbidden["newbalanceOrig"] = 0.0
    with pytest.raises(ValueError, match="Unexpected/forbidden"):
        StreamSimulator(with_forbidden)

    # Normalize reordered columns to canonical REQUIRED_STREAM_COLUMNS order.
    reversed_cols = list(reversed(REQUIRED_STREAM_COLUMNS))
    reordered = sample.loc[:, reversed_cols]
    sim = StreamSimulator(reordered)
    first_batch = next(sim.iter_batches(batch_size=10))
    assert list(first_batch.columns) == list(REQUIRED_STREAM_COLUMNS)
