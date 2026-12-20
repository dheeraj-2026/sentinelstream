"""PaySim data ingestion, causal feature extraction, and chronological splitting.

Strictly follows ARCHITECTURE.md sections 1, 2, 3, and 4:
- Validates required raw PaySim columns and explicitly drops post-authorization
  / simulator-artifact columns (`newbalanceOrig`, `newbalanceDest`,
  `isFlaggedFraud`, and any `errorBalanceOrig` / `errorBalanceDest`).
- Computes the exact 12 pre-authorization features (6 in Python, 6 via the
  zero-copy C++/OpenMP `libsentinel` kernel in `cpp_engine.wrapper`).
- Performs a step-snapped ~70/15/15 chronological split with zero step overlap
  and aborts if any partition contains zero fraud rows.
- Saves `train.parquet`, `val.parquet`, `test.parquet`, a contiguous
  chronological `demo_stream.parquet` (~2.5-3.5 MB from `test`), and
  `split_metadata.json`.

Usage:
    python data/prepare_dataset.py
    python data/prepare_dataset.py --input data/paysim.csv --output-dir data
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cpp_engine import wrapper as cpp_wrapper  # noqa: E402

SCHEMA_VERSION = "1.0.0"

# Exact 12 pre-authorization features in fixed order (ARCHITECTURE.md section 1).
FEATURE_COLUMNS: tuple[str, ...] = (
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
)

FEATURE_DTYPES: dict[str, np.dtype] = {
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

OUTPUT_COLUMNS: tuple[str, ...] = ("step", *FEATURE_COLUMNS, "isFraud")

OUTPUT_DTYPES: dict[str, np.dtype] = {
    "step": np.dtype("int64"),
    **FEATURE_DTYPES,
    "isFraud": np.dtype("int64"),
}

TYPE_MAP: dict[str, int] = {
    "CASH_IN": 0,
    "CASH_OUT": 1,
    "DEBIT": 2,
    "PAYMENT": 3,
    "TRANSFER": 4,
}

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)

FORBIDDEN_COLUMNS: tuple[str, ...] = (
    "newbalanceOrig",
    "newbalanceDest",
    "isFlaggedFraud",
    "errorBalanceOrig",
    "errorBalanceDest",
)

# Columns actually needed in RAM from raw PaySim after header validation.
_KEEP_RAW_COLUMNS: tuple[str, ...] = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "nameDest",
    "oldbalanceDest",
    "isFraud",
)


def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load PaySim CSV memory-efficiently after validating raw schema.

    Validates that all 11 required PaySim columns exist in the CSV header,
    then reads only the pre-authorization raw columns so forbidden post-tx
    columns (`newbalanceOrig`, `newbalanceDest`, `isFlaggedFraud`) are never
    materialized in memory.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw PaySim CSV not found at {path}. "
            "Place paysim.csv there or pass --input <path>."
        )

    header_cols = tuple(pd.read_csv(path, nrows=0).columns)
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in header_cols]
    if missing:
        raise ValueError(f"Missing required raw PaySim columns: {missing}")

    dtypes: dict[str, Any] = {
        "step": np.int64,
        "type": "category",
        "amount": np.float64,
        "nameOrig": object,
        "oldbalanceOrg": np.float64,
        "nameDest": object,
        "oldbalanceDest": np.float64,
        "isFraud": np.int64,
    }
    df = pd.read_csv(
        path,
        usecols=list(_KEEP_RAW_COLUMNS),
        dtype=dtypes,
        low_memory=False,
    )
    return df


def _ensure_contiguous_1d(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Return a 1-D C-contiguous aligned numpy array with the requested dtype."""
    out = np.ascontiguousarray(arr, dtype=dtype)
    if out.ndim != 1:
        raise ValueError(f"Expected 1-D array, got shape {out.shape}")
    return out


def build_features(
    raw_df: pd.DataFrame,
    *,
    n_threads: int = 0,
    drop_forbidden: bool = True,
) -> pd.DataFrame:
    """Transform a raw PaySim DataFrame into the 12 pre-authorization features.

    Parameters
    ----------
    raw_df:
        DataFrame containing the pre-authorization raw PaySim columns (and
        optionally forbidden columns, which are dropped immediately).
    n_threads:
        OpenMP thread count passed to `libsentinel` (0 = OpenMP default).
    drop_forbidden:
        Always True in normal operation; drops any forbidden columns if present.

    Returns
    -------
    pd.DataFrame
        Columns: `["step", *FEATURE_COLUMNS, "isFraud"]` with exact dtypes from
        ARCHITECTURE.md section 1, stably sorted by `step` ascending.
    """
    missing_keep = [c for c in _KEEP_RAW_COLUMNS if c not in raw_df.columns]
    if missing_keep:
        raise ValueError(f"Missing required input columns: {missing_keep}")

    # Explicitly exclude forbidden columns; only copy the needed slice if needed.
    cols_to_use = list(_KEEP_RAW_COLUMNS)
    if drop_forbidden:
        df = raw_df[cols_to_use].copy(deep=False)
    else:
        df = raw_df[cols_to_use].copy(deep=False)

    # Validate zero NaNs in required raw inputs.
    null_counts = df.isna().sum()
    bad_nulls = null_counts[null_counts > 0]
    if not bad_nulls.empty:
        raise ValueError(f"Input contains NaN values: {bad_nulls.to_dict()}")

    # Stable-sort by step only if not already non-decreasing (saves peak RAM on 6.36M rows).
    if not df["step"].is_monotonic_increasing:
        df = df.sort_values("step", kind="stable", ignore_index=True)
    else:
        df = df.reset_index(drop=True)

    # Encode transaction type -> type_code (int64).
    type_series = df.pop("type")
    if isinstance(type_series.dtype, pd.CategoricalDtype):
        unknown_types = set(type_series.cat.categories) - set(TYPE_MAP)
        if unknown_types:
            raise ValueError(f"Unknown transaction types: {sorted(unknown_types)}")
        type_code = _ensure_contiguous_1d(
            type_series.map(TYPE_MAP).to_numpy(), np.dtype("int64")
        )
    else:
        mapped = type_series.map(TYPE_MAP)
        if mapped.isna().any():
            unknown = sorted(set(type_series[mapped.isna()].astype(str)))
            raise ValueError(f"Unknown transaction types: {unknown}")
        type_code = _ensure_contiguous_1d(mapped.to_numpy(), np.dtype("int64"))
    del type_series

    # Extract numeric arrays cleanly before freeing string columns.
    step = _ensure_contiguous_1d(df.pop("step").to_numpy(), np.dtype("int64"))
    amount = _ensure_contiguous_1d(df.pop("amount").to_numpy(), np.dtype("float64"))
    oldbalance_org = _ensure_contiguous_1d(
        df.pop("oldbalanceOrg").to_numpy(), np.dtype("float64")
    )
    oldbalance_dest = _ensure_contiguous_1d(
        df.pop("oldbalanceDest").to_numpy(), np.dtype("float64")
    )
    is_fraud = _ensure_contiguous_1d(df.pop("isFraud").to_numpy(), np.dtype("int64"))

    hour_of_day = _ensure_contiguous_1d(step % 24, np.dtype("int64"))

    # Compute is_merchant_dest and factorize nameDest -> dense int64 dest_id, then free strings.
    name_dest = df.pop("nameDest")
    is_merchant_dest = _ensure_contiguous_1d(
        name_dest.astype(str).str.startswith("M").to_numpy(), np.dtype("int64")
    )
    dest_codes, dest_uniques = pd.factorize(name_dest, sort=False)
    n_dest_ids = int(len(dest_uniques))
    del name_dest, dest_uniques
    dest_id = _ensure_contiguous_1d(dest_codes, np.dtype("int64"))
    del dest_codes

    # Factorize nameOrig -> dense int64 orig_id, then free strings.
    name_orig = df.pop("nameOrig")
    orig_codes, orig_uniques = pd.factorize(name_orig, sort=False)
    n_orig_ids = int(len(orig_uniques))
    del name_orig, orig_uniques, df
    orig_id = _ensure_contiguous_1d(orig_codes, np.dtype("int64"))
    del orig_codes
    gc.collect()

    # Compute 6 causal behavioral features via C++/OpenMP engine (zero-copy ctypes).
    cpp_feats = cpp_wrapper.extract_features_cpp(
        step,
        orig_id,
        dest_id,
        amount,
        n_orig_ids=n_orig_ids,
        n_dest_ids=n_dest_ids,
        n_threads=n_threads,
    )
    del orig_id, dest_id

    # Assemble final DataFrame in exact ARCHITECTURE.md order and dtypes.
    data: dict[str, np.ndarray] = {
        "step": step,
        "amount": amount,
        "type_code": type_code,
        "hour_of_day": hour_of_day,
        "is_merchant_dest": is_merchant_dest,
        "oldbalanceOrg": oldbalance_org,
        "oldbalanceDest": oldbalance_dest,
        "orig_tx_count": cpp_feats["orig_tx_count"],
        "dest_tx_count": cpp_feats["dest_tx_count"],
        "orig_rolling_mean_amt": cpp_feats["orig_rolling_mean_amt"],
        "dest_rolling_mean_amt": cpp_feats["dest_rolling_mean_amt"],
        "amount_zscore_dest": cpp_feats["amount_zscore_dest"],
        "time_since_last_dest_tx": cpp_feats["time_since_last_dest_tx"],
        "isFraud": is_fraud,
    }
    out_df = pd.DataFrame(data, copy=False)

    # Strict post-conditions: exact columns, exact dtypes, zero NaNs/Infs, no forbidden columns.
    assert tuple(out_df.columns) == OUTPUT_COLUMNS, (
        f"Column mismatch: {tuple(out_df.columns)} != {OUTPUT_COLUMNS}"
    )
    forbidden_present = set(FORBIDDEN_COLUMNS).intersection(out_df.columns)
    assert not forbidden_present, f"Forbidden columns leaked into output: {forbidden_present}"

    for col, expected_dtype in OUTPUT_DTYPES.items():
        if out_df[col].dtype != expected_dtype:
            raise AssertionError(
                f"Column {col!r} has dtype {out_df[col].dtype}, expected {expected_dtype}"
            )
        arr = out_df[col].to_numpy()
        if np.issubdtype(expected_dtype, np.floating):
            if not np.isfinite(arr).all():
                raise ValueError(f"Column {col!r} contains NaN or Inf values")

    return out_df


def chronological_split(
    df: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_cum_frac: float = 0.85,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Perform the step-snapped ~70/15/15 chronological split (ARCHITECTURE.md section 2).

    No `step` straddles two partitions:
        train: step <= s1
        val:   s1 < step <= s2
        test:  step > s2

    Raises ValueError if any partition is empty or contains zero fraud rows.
    """
    n_rows = len(df)
    if n_rows == 0:
        raise ValueError("Cannot split an empty DataFrame")
    if not df["step"].is_monotonic_increasing:
        raise ValueError("DataFrame must be sorted by `step` ascending before splitting")

    step_vals = df["step"].to_numpy()
    unique_steps, counts = np.unique(step_vals, return_counts=True)
    cum_counts = np.cumsum(counts)

    idx1 = int(np.searchsorted(cum_counts, train_frac * n_rows, side="left"))
    idx2 = int(np.searchsorted(cum_counts, val_cum_frac * n_rows, side="left"))
    idx1 = min(idx1, len(unique_steps) - 1)
    idx2 = min(idx2, len(unique_steps) - 1)

    s1 = int(unique_steps[idx1])
    s2 = int(unique_steps[idx2])

    train_mask = step_vals <= s1
    val_mask = (step_vals > s1) & (step_vals <= s2)
    test_mask = step_vals > s2

    train_df = df.loc[train_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)

    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        if len(part) == 0:
            raise ValueError(
                f"Partition {name!r} is empty (cut steps s1={s1}, s2={s2}, n_rows={n_rows})"
            )
        n_fraud = int((part["isFraud"] == 1).sum())
        if n_fraud < 1:
            raise ValueError(
                f"Partition {name!r} has 0 fraud rows; aborting per ARCHITECTURE.md section 2.6"
            )

    # Strict temporal separation invariants.
    assert int(train_df["step"].max()) < int(val_df["step"].min()), (
        "Temporal overlap between train and val"
    )
    assert int(val_df["step"].max()) < int(test_df["step"].min()), (
        "Temporal overlap between val and test"
    )
    assert len(train_df) + len(val_df) + len(test_df) == n_rows

    return train_df, val_df, test_df, {"s1": s1, "s2": s2}


def _parquet_size_bytes(df: pd.DataFrame) -> int:
    """Measure compressed Parquet size in bytes using an in-memory buffer."""
    buf = io.BytesIO()
    df.to_parquet(buf, engine="pyarrow", index=False)
    return buf.tell()


def build_demo_stream(
    test_df: pd.DataFrame,
    output_path: str | Path,
    *,
    target_mb: float = 3.0,
    min_mb: float = 2.5,
    max_mb: float = 3.5,
) -> tuple[pd.DataFrame, int]:
    """Slice a contiguous chronological window from `test_df` sized to ~2.5-3.5 MB.

    Preserves real time order (no random shuffling) and guarantees at least one
    fraud row is present in the window. If the entire `test_df` is already
    <= `max_mb` (e.g., on synthetic test fixtures), writes all of `test_df`.
    """
    if len(test_df) == 0:
        raise ValueError("test_df is empty; cannot build demo_stream.parquet")
    if not test_df["step"].is_monotonic_increasing:
        raise ValueError("test_df must be sorted by `step` ascending")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    target_bytes = int(target_mb * 1024 * 1024)
    min_bytes = int(min_mb * 1024 * 1024)
    max_bytes = int(max_mb * 1024 * 1024)

    n_test = len(test_df)
    fraud_indices = np.flatnonzero(test_df["isFraud"].to_numpy() == 1)
    if len(fraud_indices) == 0:
        raise ValueError("test_df contains no fraud rows")

    def _slice_with_fraud(window_rows: int) -> pd.DataFrame:
        window_rows = max(1, min(window_rows, n_test))
        # Prefer starting at the beginning of test; shift if that slice has no fraud.
        start = 0
        if fraud_indices[0] >= window_rows:
            # Place the first fraud row near the start of the contiguous window.
            start = min(int(fraud_indices[0]), n_test - window_rows)
        return test_df.iloc[start : start + window_rows].reset_index(drop=True)

    # Probe bytes/row on a bounded sample to avoid serializing the entire test split if huge.
    probe_rows = min(n_test, 25_000)
    probe_df = _slice_with_fraud(probe_rows)
    probe_bytes = _parquet_size_bytes(probe_df)

    if probe_rows == n_test and probe_bytes <= max_bytes:
        demo_df = probe_df
    else:
        bytes_per_row = max(probe_bytes / probe_rows, 1.0)
        est_rows = int(target_bytes / bytes_per_row)
        est_rows = max(1, min(est_rows, n_test))

        # Refine window length in up to 4 iterations so size lands in [min_bytes, max_bytes].
        demo_df = _slice_with_fraud(est_rows)
        size = _parquet_size_bytes(demo_df)
        for _ in range(4):
            if min_bytes <= size <= max_bytes:
                break
            if est_rows == n_test and size <= max_bytes:
                break
            ratio = target_bytes / max(size, 1)
            new_rows = int(round(est_rows * ratio))
            new_rows = max(1, min(new_rows, n_test))
            if new_rows == est_rows:
                break
            est_rows = new_rows
            demo_df = _slice_with_fraud(est_rows)
            size = _parquet_size_bytes(demo_df)

        # Final safety trim if slightly above max_bytes.
        while size > max_bytes and len(demo_df) > 1:
            est_rows = max(1, int(len(demo_df) * (max_bytes / size) * 0.98))
            demo_df = _slice_with_fraud(est_rows)
            size = _parquet_size_bytes(demo_df)

    assert int((demo_df["isFraud"] == 1).sum()) >= 1, "demo_stream must contain fraud rows"
    assert demo_df["step"].is_monotonic_increasing, "demo_stream must remain chronological"
    assert tuple(demo_df.columns) == OUTPUT_COLUMNS

    demo_df.to_parquet(out_path, engine="pyarrow", index=False)
    size_bytes = out_path.stat().st_size
    return demo_df, size_bytes


def _partition_summary(df: pd.DataFrame) -> dict[str, int]:
    return {
        "n_rows": int(len(df)),
        "n_fraud": int((df["isFraud"] == 1).sum()),
        "step_min": int(df["step"].min()),
        "step_max": int(df["step"].max()),
    }


def prepare_dataset(
    input_csv: str | Path = Path("data/paysim.csv"),
    output_dir: str | Path = Path("data"),
    *,
    n_threads: int = 0,
    demo_target_mb: float = 3.0,
    demo_min_mb: float = 2.5,
    demo_max_mb: float = 3.5,
) -> dict[str, Any]:
    """Run the full ingestion, feature extraction, splitting, and export pipeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_csv(input_csv)
    featured_df = build_features(raw_df, n_threads=n_threads)
    del raw_df
    gc.collect()

    n_total = int(len(featured_df))
    n_fraud_total = int((featured_df["isFraud"] == 1).sum())

    train_df, val_df, test_df, cut_steps = chronological_split(featured_df)
    del featured_df
    gc.collect()

    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"
    test_path = out_dir / "test.parquet"
    demo_path = out_dir / "demo_stream.parquet"
    meta_path = out_dir / "split_metadata.json"

    train_df.to_parquet(train_path, engine="pyarrow", index=False)
    val_df.to_parquet(val_path, engine="pyarrow", index=False)
    test_df.to_parquet(test_path, engine="pyarrow", index=False)

    demo_df, demo_size_bytes = build_demo_stream(
        test_df,
        demo_path,
        target_mb=demo_target_mb,
        min_mb=demo_min_mb,
        max_mb=demo_max_mb,
    )

    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_csv": Path(input_csv).name,
        "dataset": {
            "name": "PaySim",
            "n_rows": n_total,
            "n_fraud": n_fraud_total,
            "fraud_rate": float(n_fraud_total / n_total),
        },
        "cut_steps": cut_steps,
        "split": {
            "train": _partition_summary(train_df),
            "val": _partition_summary(val_df),
            "test": _partition_summary(test_df),
        },
        "feature_columns": list(FEATURE_COLUMNS),
        "demo_stream": {
            **_partition_summary(demo_df),
            "size_bytes": int(demo_size_bytes),
        },
    }

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-free PaySim Parquet splits and demo_stream.parquet."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/paysim.csv"),
        help="Path to raw PaySim CSV (default: data/paysim.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory for output Parquet files and split_metadata.json (default: data).",
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=0,
        help="OpenMP threads for libsentinel (0 = default).",
    )
    parser.add_argument(
        "--demo-target-mb",
        type=float,
        default=3.0,
        help="Target size in MB for demo_stream.parquet (default: 3.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    meta = prepare_dataset(
        input_csv=args.input,
        output_dir=args.output_dir,
        n_threads=args.n_threads,
        demo_target_mb=args.demo_target_mb,
    )
    sp = meta["split"]
    ds = meta["demo_stream"]
    print(
        f"Prepared {meta['dataset']['n_rows']:,} rows "
        f"(fraud={meta['dataset']['n_fraud']:,}, rate={meta['dataset']['fraud_rate']:.4%})\n"
        f"  train: {sp['train']['n_rows']:,} rows, steps [{sp['train']['step_min']}, {sp['train']['step_max']}], fraud={sp['train']['n_fraud']:,}\n"
        f"  val:   {sp['val']['n_rows']:,} rows, steps [{sp['val']['step_min']}, {sp['val']['step_max']}], fraud={sp['val']['n_fraud']:,}\n"
        f"  test:  {sp['test']['n_rows']:,} rows, steps [{sp['test']['step_min']}, {sp['test']['step_max']}], fraud={sp['test']['n_fraud']:,}\n"
        f"  demo:  {ds['n_rows']:,} rows, steps [{ds['step_min']}, {ds['step_max']}], "
        f"fraud={ds['n_fraud']:,}, size={ds['size_bytes'] / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()
