# SPDX-License-Identifier: Apache-2.0
"""
Tokenize-ONLY micro-benchmark: CPU vs GPU, nothing else.

This times *only* the tokenizer ``map_batches`` operator -- not the parquet read,
not the groupby / ``build_sequences`` sequence assembly, not the write. The input
split is read the natural way -- Ray decides the block count -- and ``materialize()``-d
into the object store (RAM) **before** the clock starts, so the read is excluded.
Once every block is in RAM the timed region is purely:

    materialized_batches -> map_batches(tokenizer) -> materialize()

What that operator does per engine (and therefore what is timed):

  * CPU  (pandas tasks, ``batch_format="pandas"``):  RAM -> tokenize -> RAM.
         The batch comes from the object store on the host and the token arrays go
         back to the host. No device transfers.
  * GPU  (cuDF actors, ``batch_format="cudf"``):      RAM -> H2D -> tokenize -> D2H -> RAM.
         Ray moves each Arrow block onto the GPU (host-to-device), the cuDF
         tokenizer runs on the device, and ``GPUTokenizer`` returns host numpy
         (device-to-host). So the GPU number *includes* the H2D and D2H transfers,
         which is the honest cost of GPU tokenization.

It is a single, natural pass: read + materialize, then time one tokenize run. (The
GPU engine's first run therefore also pays one-time actor / CUDA / ``runtime_env``
setup; run it once to warm the node if you want steady-state-only numbers.)

DATA: ``--dataset v1`` reads ``data/TabFormer/temporal_split`` (card_transaction.v1),
``--dataset v3`` reads ``data/TabFormer/temporal_split_v3`` (the larger augmented set).
Results (JSON only) are written per-version under
``benchmarks/benchmark_results/<dataset>/``.

ONLY THE CPU SIDE IS VALIDATED TODAY: the GPU tokenizer (``src/ray_tokenize.py``)
is still being changed. The ``gpu`` engine is fully wired and will run once a GPU is
registered with Ray and the cuDF env installs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# This script lives in <project>/benchmarks/. The project root (with src/ and data/)
# is its parent; benchmark results live alongside this script under benchmark_results/.
_BENCH_ROOT = Path(__file__).resolve().parent          # .../benchmarks
_PROJECT_DIR = _BENCH_ROOT.parent                       # .../transaction-foundation-model-with-ray
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

RESULTS_ROOT = _BENCH_ROOT / "benchmark_results"
RESULTS_ROOT.mkdir(exist_ok=True)
os.environ.setdefault("RAY_DISABLE_USAGE_STATS", "1")

import ray  # noqa: E402
import ray.data  # noqa: E402

from src import ray_common as C  # noqa: E402

# Dataset version -> the train/val/test split dir under <project>/data/TabFormer/.
DATASETS = {"v1": "temporal_split", "v3": "temporal_split_v3"}
SPLITS = ("train", "val", "test")


def _split_dir(dataset: str) -> Path:
    """Input split dir for a dataset version (override with TFM_SPLIT_DIR)."""
    override = os.environ.get("TFM_SPLIT_DIR")
    return Path(override) if override else _PROJECT_DIR / "data" / "TabFormer" / DATASETS[dataset]


def _results_dir(dataset: str) -> Path:
    """Per-version results dir, e.g. benchmark_results/v1/."""
    d = RESULTS_ROOT / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------------- #
# Per-engine tokenizer map_batches configuration (the ONLY thing that differs)
# --------------------------------------------------------------------------- #
def _cpu_tok_kwargs() -> dict:
    # Tasks, RAM->RAM. No compute/concurrency/batch_size -> Ray sizes it.
    from src.cpu_tokenize import cpu_tokenize_batch

    return dict(
        fn=cpu_tokenize_batch,
        fn_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        batch_format="pandas",
    )


def _gpu_tok_kwargs(n_gpus: int) -> dict:
    # cuDF actors (one per GPU). batch_format="cudf" moves each Arrow block onto the
    # device (H2D); GPUTokenizer returns host numpy (D2H) -- both are inside the
    # timed map operator.
    from src.ray_tokenize import GPUTokenizer

    return dict(
        fn=GPUTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        compute=ray.data.ActorPoolStrategy(size=max(1, n_gpus)),
        num_gpus=1,
        batch_format="cudf",
        runtime_env=C.GPU_RUNTIME_ENV,
    )


# --------------------------------------------------------------------------- #
# Timing core: ONLY the tokenizer map operator (read pre-materialized & excluded)
# --------------------------------------------------------------------------- #
def _time_tokenize(split: str, mb_kwargs: dict, split_dir: Path) -> dict:
    in_path = split_dir / f"{split}.parquet"

    # Read naturally (Ray decides the block count) and materialize every block into
    # the object store (RAM). All of this is EXCLUDED from the timing.
    ds_in = ray.data.read_parquet(str(in_path)).materialize()
    n_rows = ds_in.count()

    # Once all blocks are in RAM, time ONLY the tokenize map operator.
    t0 = time.time()
    out = ds_in.map_batches(**mb_kwargs).materialize()
    tokenize_s = time.time() - t0

    rec = {
        "split": split,
        "rows": n_rows,
        "tokenize_s": round(tokenize_s, 3),
        "rows_per_s": round(n_rows / tokenize_s) if tokenize_s > 0 else None,
        "stats": out.stats(),  # lineage cross-check; the timed op is MapBatches
    }
    print(
        f"[{split:5s}] rows={n_rows:>12,} | tokenize {tokenize_s:7.2f}s "
        f"({rec['rows_per_s']:>9,} rows/s)"
    )
    return rec


def run(engine: str, splits, split_dir: Path, dataset: str) -> dict:
    if engine == "cpu":
        mb_kwargs = _cpu_tok_kwargs()
        exec_desc = "tasks (RAM->RAM)"
    elif engine == "gpu":
        n_gpus = int(ray.cluster_resources().get("GPU", 0))
        if n_gpus < 1:
            raise SystemExit("No GPU registered with Ray; cannot run --engine gpu.")
        mb_kwargs = _gpu_tok_kwargs(n_gpus)
        exec_desc = f"actors (H2D+compute+D2H, {n_gpus} GPU)"
    else:
        raise ValueError(f"unknown engine: {engine}")

    print(f"\n=== {engine.upper()} tokenize-only benchmark [{dataset}] ({exec_desc}) ===")
    results = [_time_tokenize(s, mb_kwargs, split_dir) for s in splits]

    totals = {
        "rows": sum(r["rows"] for r in results),
        "tokenize_s": round(sum(r["tokenize_s"] for r in results), 3),
    }
    totals["rows_per_s"] = (
        round(totals["rows"] / totals["tokenize_s"]) if totals["tokenize_s"] > 0 else None
    )
    return {
        "engine": engine,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ray_version": ray.__version__,
        "ray_data_path": os.path.realpath(ray.data.__file__),
        "execution": exec_desc,
        "dataset": dataset,
        "split_dir": str(split_dir),
        "num_cpus": int(ray.cluster_resources().get("CPU", 0)),
        "num_gpus": int(ray.cluster_resources().get("GPU", 0)),
        "splits": results,
        "totals": totals,
    }


# --------------------------------------------------------------------------- #
# Reporting (JSON only)
# --------------------------------------------------------------------------- #
def write_report(report: dict, results_dir: Path) -> Path:
    engine = report["engine"]
    json_path = results_dir / f"tokenize_benchmark_{engine}.json"
    json_path.write_text(json.dumps(report, indent=2))
    t = report["totals"]
    print(
        f"  {engine.upper()}: {t['rows']:,} txns | tokenize {t['tokenize_s']:.2f}s "
        f"({t['rows_per_s']:,} rows/s)  [{report['execution']}]  -> {json_path}"
    )
    return json_path


def print_speedup(reports: dict) -> None:
    if not ({"cpu", "gpu"} <= reports.keys()):
        return
    cpu_t, gpu_t = reports["cpu"]["totals"], reports["gpu"]["totals"]
    if gpu_t["tokenize_s"] > 0:
        print(
            f"\n  >>> tokenize-only speedup (GPU vs CPU): "
            f"{cpu_t['tokenize_s'] / gpu_t['tokenize_s']:.1f}x "
            f"({cpu_t['tokenize_s']:.2f}s CPU vs {gpu_t['tokenize_s']:.2f}s GPU)"
        )


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Tokenize-only CPU-vs-GPU micro-benchmark.")
    p.add_argument("--engine", choices=["cpu", "gpu", "both"], default="both")
    p.add_argument("--dataset", choices=list(DATASETS), default="v1",
                   help="which split set to read and where to write results (v1 / v3).")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--num-cpus", type=int, default=None, help="cap Ray's CPUs (default: all).")
    args = p.parse_args()

    split_dir = _split_dir(args.dataset)
    results_dir = _results_dir(args.dataset)
    missing = [s for s in args.splits if not (split_dir / f"{s}.parquet").exists()]
    if missing:
        raise SystemExit(
            f"Missing {args.dataset} split parquet(s) under {split_dir}: "
            + ", ".join(f"{s}.parquet" for s in missing)
        )

    engines = ["cpu", "gpu"] if args.engine == "both" else [args.engine]

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    if not ray.is_initialized():
        ray.init(
            num_cpus=args.num_cpus,
            include_dashboard=False,
            logging_level="ERROR",
            _node_ip_address="127.0.0.1",
            runtime_env=C.JOB_RUNTIME_ENV,
        )

    reports: dict = {}
    try:
        for eng in engines:
            try:
                reports[eng] = run(eng, args.splits, split_dir, args.dataset)
            except SystemExit as e:
                # e.g. GPU requested in --engine both but none registered: note & skip.
                print(f"  [skip {eng}] {e}")
    finally:
        ray.shutdown()

    print("\n" + "=" * 78)
    print(f"TOKENIZE-ONLY BENCHMARK SUMMARY [{args.dataset}]")
    print("=" * 78)
    for eng in ("cpu", "gpu"):
        if eng in reports:
            write_report(reports[eng], results_dir)
    print_speedup(reports)


if __name__ == "__main__":
    main()
