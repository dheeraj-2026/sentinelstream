"""Benchmark: pure-Python reference vs C++ OpenMP kernel (1/2/4/8 threads).

    .venv\\Scripts\\python cpp_engine/benchmark.py

Every configuration runs in a fresh subprocess so peak RSS is not polluted by earlier
configurations. Pure Python runs once; each C++ thread count does 1 warm-up plus 5 timed
runs (median reported). Results go to cpp_engine/benchmark_results.json (flat, so the
Streamlit "Model Comparison" tab can read it directly).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wrapper as W  # noqa: E402

N_ROWS = 200_000
N_ORIG = 20_000
N_DEST = 10_000
N_STEPS = 743  # PaySim horizon
SEED = 42
THREADS = (1, 2, 4, 8)
CPP_REPEATS = 5
MB = 1024 * 1024


def make_data(n: int, seed: int = SEED):
    rng = np.random.default_rng(seed)
    step = np.sort(rng.integers(0, N_STEPS, n)).astype(np.int64)
    orig = rng.integers(0, N_ORIG, n).astype(np.int64)
    dest = rng.integers(0, N_DEST, n).astype(np.int64)
    amount = rng.lognormal(mean=6.0, sigma=1.5, size=n).astype(np.float64)
    return step, orig, dest, amount


class RssSampler:
    """Polls RSS from a background thread; GIL is released during the C++ call."""

    def __init__(self, interval: float = 0.0005):
        self.proc = psutil.Process()
        self.interval = interval
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def lifetime_peak_rss() -> int:
    """Process-lifetime peak working set/RSS in bytes (psutil on Windows, rusage on Linux)."""
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return int(info.peak_wset)
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except ImportError:
        return int(info.rss)


def worker(args) -> None:
    data = make_data(args.rows)
    baseline = psutil.Process().memory_info().rss
    if args.engine == "python":
        fn = lambda: W.extract_features_py(*data)  # noqa: E731
        repeats, warmup = 1, 0
    else:
        W.load_library()
        out = W.allocate_outputs(args.rows)
        fn = lambda: W.extract_features_cpp(*data, n_threads=args.threads, out=out)  # noqa: E731
        repeats, warmup = CPP_REPEATS, 1
    for _ in range(warmup):
        fn()
    times = []
    result = None
    with RssSampler() as sampler:
        for _ in range(repeats):
            t0 = time.perf_counter()
            result = fn()
            times.append(time.perf_counter() - t0)
    life_peak = lifetime_peak_rss()
    np.savez(args.save, **result)
    print(json.dumps({
        "times": times,
        "baseline_rss": baseline,
        "sampled_peak_rss": sampler.peak,
        "lifetime_peak_rss": life_peak,
    }))


def run_worker(engine: str, threads: int, save: Path) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--engine", engine,
           "--threads", str(threads), "--rows", str(N_ROWS), "--save", str(save)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed ({engine}, {threads}):\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def max_err(a: dict, b: dict) -> float:
    err = 0.0
    for name in W.FEATURE_NAMES:
        x, y = np.asarray(a[name], dtype=np.float64), np.asarray(b[name], dtype=np.float64)
        err = max(err, float(np.max(np.abs(x - y))) if x.size else 0.0)
    return err


def entry(label: str, engine: str, threads: int | None, raw: dict, python_s: float | None,
          t1_s: float | None, parity: float) -> dict:
    med = statistics.median(raw["times"])
    peak = max(raw["lifetime_peak_rss"], raw["sampled_peak_rss"])
    return {
        "label": label,
        "engine": engine,
        "threads": threads,
        "n_rows": N_ROWS,
        "n_runs": len(raw["times"]),
        "wall_seconds": med,
        "wall_ms": med * 1000.0,
        "wall_seconds_runs": raw["times"],
        "rows_per_second": N_ROWS / med,
        "speedup_vs_python": (python_s / med) if python_s else 1.0,
        "scaling_vs_1_thread": (t1_s / med) if (t1_s and engine == "cpp") else None,
        "peak_rss_mb": peak / MB,
        "peak_rss_during_run_mb": raw["sampled_peak_rss"] / MB,
        "baseline_rss_mb": raw["baseline_rss"] / MB,
        "max_abs_diff_vs_python": parity,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--engine", choices=["python", "cpp"], default="cpp")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rows", type=int, default=N_ROWS)
    ap.add_argument("--save", type=str, default="")
    ap.add_argument("--out", type=str, default=str(HERE / "benchmark_results.json"))
    args = ap.parse_args()
    if args.worker:
        worker(args)
        return

    W.load_library()  # fail fast if not built
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print(f"[python] 1 run on {N_ROWS:,} rows ...", flush=True)
        py_raw = run_worker("python", 1, tmp / "py.npz")
        py_out = dict(np.load(tmp / "py.npz"))
        py_s = statistics.median(py_raw["times"])
        results.append(entry("Pure Python", "python", None, py_raw, py_s, None, 0.0))
        print(f"         {py_s:.3f}s  peak RSS {results[-1]['peak_rss_mb']:.1f} MB", flush=True)

        t1_s = None
        for t in THREADS:
            print(f"[cpp] {t} thread(s): 1 warm-up + {CPP_REPEATS} runs ...", flush=True)
            raw = run_worker("cpp", t, tmp / f"cpp{t}.npz")
            cpp_out = dict(np.load(tmp / f"cpp{t}.npz"))
            err = max_err(cpp_out, py_out)
            if err > 1e-6:
                raise RuntimeError(f"C++ ({t} threads) differs from Python reference: {err}")
            med = statistics.median(raw["times"])
            if t == 1:
                t1_s = med
            results.append(entry(f"C++ OpenMP ({t} thread{'s' if t > 1 else ''})", "cpp", t, raw,
                                 py_s, t1_s, err))
            r = results[-1]
            print(f"         {med * 1000:.2f} ms  speedup x{r['speedup_vs_python']:.1f}  "
                  f"peak RSS {r['peak_rss_mb']:.1f} MB  max|diff| {err:.2e}", flush=True)

    payload = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_rows": N_ROWS,
        "dataset": {"kind": "synthetic", "seed": SEED, "n_rows": N_ROWS, "n_orig_ids": N_ORIG,
                    "n_dest_ids": N_DEST, "n_steps": N_STEPS},
        "method": {
            "python_runs": 1,
            "cpp_warmup_runs": 1,
            "cpp_timed_runs": CPP_REPEATS,
            "statistic": "median",
            "isolation": "one subprocess per configuration",
            "peak_rss": "process peak (psutil peak_wset on Windows, ru_maxrss on Linux), "
                        "includes interpreter + numpy + input data",
        },
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "psutil": psutil.__version__,
        },
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:  # LF on every OS
        fh.write(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
