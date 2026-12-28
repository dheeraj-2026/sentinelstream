"""Chronological transaction replay simulator for SentinelStream (Tab 1 / Live Feed)."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.prepare_dataset import FEATURE_COLUMNS, FEATURE_DTYPES  # noqa: E402

DEFAULT_STREAM_PATH = _REPO_ROOT / "data" / "demo_stream.parquet"
REQUIRED_STREAM_COLUMNS = ("step", *FEATURE_COLUMNS, "isFraud")


@dataclass(frozen=True)
class StreamStats:
    """Summary metadata for a loaded stream dataset."""

    n_rows: int
    n_steps: int
    step_min: int
    step_max: int
    fraud_count: int
    fraud_rate: float


def validate_stream_schema(df: pd.DataFrame) -> None:
    """Validate required columns, dtypes, finiteness, and chronological order."""
    missing = [col for col in REQUIRED_STREAM_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required stream columns: {missing}")
    extra = sorted(set(df.columns) - set(REQUIRED_STREAM_COLUMNS))
    if extra:
        raise ValueError(f"Unexpected/forbidden stream columns: {extra}")

    if not df.empty:
        if not pd.api.types.is_integer_dtype(df["step"]):
            raise TypeError(f"step must be integer dtype, got {df['step'].dtype}")
        if not pd.api.types.is_integer_dtype(df["isFraud"]):
            raise TypeError(f"isFraud must be integer dtype, got {df['isFraud'].dtype}")

        for col, expected_dtype in FEATURE_DTYPES.items():
            actual = df[col].dtype
            if actual != expected_dtype:
                raise TypeError(f"Column {col} dtype mismatch: expected {expected_dtype}, got {actual}")
            if df[col].isna().any():
                raise ValueError(f"Column {col} contains NaN values")
            if np.issubdtype(expected_dtype, np.floating) and not np.isfinite(df[col].to_numpy()).all():
                raise ValueError(f"Column {col} contains non-finite values")

        if not df["step"].is_monotonic_increasing:
            raise ValueError("Stream data must be sorted non-decreasing by step")


class StreamSimulator:
    """Replays precomputed test-partition transactions chronologically in batches or steps."""

    def __init__(self, df: pd.DataFrame, *, validate: bool = True) -> None:
        if validate:
            validate_stream_schema(df)
        ordered_cols = [c for c in REQUIRED_STREAM_COLUMNS if c in df.columns]
        self._df = df.loc[:, ordered_cols].reset_index(drop=True).copy()

    @classmethod
    def from_parquet(cls, path: str | Path = DEFAULT_STREAM_PATH, *, validate: bool = True) -> "StreamSimulator":
        parquet_path = Path(path)
        if not parquet_path.is_file():
            raise FileNotFoundError(f"Stream parquet file not found: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        return cls(df, validate=validate)

    @property
    def stats(self) -> StreamStats:
        if self._df.empty:
            return StreamStats(0, 0, 0, 0, 0, 0.0)
        fraud_count = int((self._df["isFraud"] == 1).sum())
        n_rows = int(len(self._df))
        return StreamStats(
            n_rows=n_rows,
            n_steps=int(self._df["step"].nunique()),
            step_min=int(self._df["step"].min()),
            step_max=int(self._df["step"].max()),
            fraud_count=fraud_count,
            fraud_rate=float(fraud_count / n_rows),
        )

    def iter_batches(self, batch_size: int = 50) -> Iterator[pd.DataFrame]:
        """Yield fixed-size chronological batches (empty iterator if dataset is empty)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if self._df.empty:
            return
        for start in range(0, len(self._df), batch_size):
            yield self._df.iloc[start : start + batch_size].copy()

    def iter_steps(self) -> Iterator[tuple[int, pd.DataFrame]]:
        """Yield `(step, step_df)` in strictly ascending step order."""
        if self._df.empty:
            return
        for step_val, group in self._df.groupby("step", sort=True):
            yield int(step_val), group.copy()
