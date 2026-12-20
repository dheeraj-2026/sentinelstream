"""ctypes loader for libsentinel + pure-Python reference of the 6 causal features.

Spec: ARCHITECTURE.md sections 1 and 4. "Earlier" means strictly smaller ``step``;
rows sharing a step never see each other.
"""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

SF_ABI_VERSION = 2

# Order matches the C ABI output arguments (and feature indices #6-#11).
FEATURE_NAMES = (
    "orig_tx_count",
    "dest_tx_count",
    "orig_rolling_mean_amt",
    "dest_rolling_mean_amt",
    "amount_zscore_dest",
    "time_since_last_dest_tx",
)
_OUT_DTYPES = {
    "orig_tx_count": np.int64,
    "dest_tx_count": np.int64,
    "orig_rolling_mean_amt": np.float64,
    "dest_rolling_mean_amt": np.float64,
    "amount_zscore_dest": np.float64,
    "time_since_last_dest_tx": np.int64,
}

ERROR_NAMES = {
    -1: "null pointer",
    -2: "n_rows < 0 or n_*_ids < 0",
    -3: "step not sorted non-decreasing",
    -4: "id out of range",
    -5: "allocation failure",
}

_HERE = Path(__file__).resolve().parent

I64 = ndpointer(np.int64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
F64 = ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
I64W = ndpointer(np.int64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
F64W = ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))


class SFError(RuntimeError):
    """Non-zero return code from sf_extract_features."""

    def __init__(self, code: int):
        self.code = code
        super().__init__(f"sf_extract_features failed with code {code}: "
                         f"{ERROR_NAMES.get(code, 'unknown error')}")


def library_filename() -> str:
    if sys.platform == "win32":
        return "libsentinel.dll"
    if sys.platform.startswith("linux"):
        return "libsentinel.so"
    raise OSError(f"Unsupported platform {sys.platform!r}: only Windows (.dll) and Linux (.so)")


def library_path() -> Path:
    return _HERE / library_filename()


_LIB: C.CDLL | None = None


def load_library(path: str | Path | None = None, *, cache: bool = True) -> C.CDLL:
    """Load libsentinel.{dll,so}, bind the ABI and check the ABI version."""
    global _LIB
    if cache and path is None and _LIB is not None:
        return _LIB
    p = Path(path) if path is not None else library_path()
    if not p.is_file():
        script = "build_win.sh" if sys.platform == "win32" else "build_linux.sh"
        raise FileNotFoundError(f"{p} not found. Build it first: bash cpp_engine/{script}")
    lib = C.CDLL(str(p))
    lib.sf_abi_version.argtypes = []
    lib.sf_abi_version.restype = C.c_int32
    version = lib.sf_abi_version()
    if version != SF_ABI_VERSION:
        raise RuntimeError(f"ABI mismatch: {p.name} reports {version}, expected {SF_ABI_VERSION}")
    lib.sf_extract_features.argtypes = [
        I64, I64, I64, F64,
        C.c_int64, C.c_int64, C.c_int64,
        I64W, I64W, F64W, F64W, F64W, I64W,
        C.c_int32,
    ]
    lib.sf_extract_features.restype = C.c_int32
    if cache and path is None:
        _LIB = lib
    return lib


def _n_ids(ids: np.ndarray) -> int:
    return int(ids.max()) + 1 if ids.size else 0


def allocate_outputs(n_rows: int) -> dict[str, np.ndarray]:
    return {name: np.empty(n_rows, dtype=_OUT_DTYPES[name]) for name in FEATURE_NAMES}


def extract_features_cpp(step, orig_id, dest_id, amount, n_orig_ids: int | None = None,
                         n_dest_ids: int | None = None, n_threads: int = 0,
                         out: dict[str, np.ndarray] | None = None,
                         lib: C.CDLL | None = None) -> dict[str, np.ndarray]:
    """Call the C++ kernel without copying inputs (wrong dtype/layout -> TypeError).

    Outputs are allocated with ``np.empty`` and filled in place, or written into the
    caller-supplied ``out`` dict.
    """
    lib = lib or load_library()
    n = len(step)
    if out is None:
        out = allocate_outputs(n)
    n_o = _n_ids(orig_id) if n_orig_ids is None else n_orig_ids
    n_d = _n_ids(dest_id) if n_dest_ids is None else n_dest_ids
    try:
        rc = lib.sf_extract_features(
            step, orig_id, dest_id, amount, n, n_o, n_d,
            out["orig_tx_count"], out["dest_tx_count"],
            out["orig_rolling_mean_amt"], out["dest_rolling_mean_amt"],
            out["amount_zscore_dest"], out["time_since_last_dest_tx"],
            int(n_threads),
        )
    except C.ArgumentError as exc:  # ndpointer rejected dtype/layout: never copy silently
        raise TypeError(str(exc)) from exc
    if rc != 0:
        raise SFError(rc)
    return out


def extract_features_py(step, orig_id, dest_id, amount) -> dict[str, np.ndarray]:
    """Pure-Python reference: same semantics as the C++ kernel, single-threaded.

    Straight row-by-row loop over per-entity dict state, deliberately structured
    differently from the C++ (row-major, not entity-major) so it is an independent check.
    """
    steps = np.asarray(step).tolist()
    oids = np.asarray(orig_id).tolist()
    dids = np.asarray(dest_id).tolist()
    amts = np.asarray(amount, dtype=np.float64).tolist()
    n = len(steps)

    o_cnt = [0] * n
    d_cnt = [0] * n
    o_mean = [0.0] * n
    d_mean = [0.0] * n
    zs = [0.0] * n
    tsl = [-1] * n

    # entity -> [count, mean, m2, last_step]
    orig_state: dict[int, list] = {}
    dest_state: dict[int, list] = {}

    i = 0
    while i < n:
        s = steps[i]
        j = i
        while j < n and steps[j] == s:
            j += 1
        # Block [i, j): read states as of the end of strictly earlier steps.
        for r in range(i, j):
            st = orig_state.get(oids[r])
            if st is not None:
                o_cnt[r] = st[0]
                o_mean[r] = st[1]
            st = dest_state.get(dids[r])
            if st is not None:
                cnt, mean, m2, last = st
                d_cnt[r] = cnt
                d_mean[r] = mean
                tsl[r] = s - last
                if cnt >= 2:
                    var = m2 / cnt
                    if var > 0.0:
                        z = (amts[r] - mean) / (var ** 0.5)
                        if z - z == 0.0:  # finite
                            zs[r] = z
        # Commit the block.
        for r in range(i, j):
            x = amts[r]
            st = orig_state.setdefault(oids[r], [0, 0.0, 0.0, 0])
            st[0] += 1
            st[1] += (x - st[1]) / st[0]
            st = dest_state.setdefault(dids[r], [0, 0.0, 0.0, 0])
            st[0] += 1
            delta = x - st[1]
            st[1] += delta / st[0]
            st[2] += delta * (x - st[1])
            st[3] = s
        i = j

    return {
        "orig_tx_count": np.array(o_cnt, dtype=np.int64),
        "dest_tx_count": np.array(d_cnt, dtype=np.int64),
        "orig_rolling_mean_amt": np.array(o_mean, dtype=np.float64),
        "dest_rolling_mean_amt": np.array(d_mean, dtype=np.float64),
        "amount_zscore_dest": np.array(zs, dtype=np.float64),
        "time_since_last_dest_tx": np.array(tsl, dtype=np.int64),
    }
