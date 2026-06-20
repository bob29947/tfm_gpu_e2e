# SPDX-License-Identifier: Apache-2.0
"""
Preprocessing (tokenization) benchmark: CPU baseline for NB02.

WHAT THIS MEASURES
------------------
End-to-end wall-clock for the whole NB02 tokenization pipeline, run as a single
streaming Ray Data execution with no intermediate ``materialize()`` or per-stage
timers:

    read_parquet -> map_batches(tokenizer) -> groupby("uc_key").map_groups(build_sequences) -> write_parquet

The clock starts before the read and stops once ``write_parquet`` has written every
output file -- Ray pipelines the stages itself, nothing is broken up for
measurement. Only the tokenizer differs between engines (cuDF ``GPUTokenizer`` on
GPU vs the pandas CPU tokenizer on CPU); everything else is identical. Per-stage
breakdowns are intentionally out of scope here -- separate benchmarks cover those.

THE CPU BASELINE
----------------
``src/cpu_tokenizer/`` is the implementation a normal engineer would write on CPU
without a GPU. It is vectorized pandas everywhere it sensibly vectorizes (amount
binning, datetime parts, ZIP/state formatting, fixed-vocab / range / hash-bucket
mappings); Python is kept only where it is genuinely warranted -- the scalar
MurmurHash3 of merchant strings (deduplicated so each distinct merchant is hashed
once) and the ragged per-(user,card) sequence assembly (numpy-packed). There are
no artificial sleeps and no single-threading: the tokenizer runs as Ray Data
**tasks**, so Ray fans the work across all CPUs and sizes the read blocks /
parallelism / batch sizes itself. It is slower than the GPU pipeline only because
pandas-on-CPU is genuinely slower than cuDF-on-GPU.

DATA
----
Runs on the real IBM TabFormer splits produced by NB01 under ``data/TabFormer/``:
``--dataset v1`` -> ``temporal_split`` (card_transaction.v1), ``--dataset v3`` ->
``temporal_split_v3`` (the larger augmented set). Results are written per-version
under ``benchmarks/benchmark_results/<dataset>/``. The input is read exactly as
given -- no synthetic generation, no resharding, no schema/row changes.

RAY
---
Runs on the *cloned* Ray (ray==3.0.0.dev0) made importable via the dev-symlink
workflow; ``ray.data`` resolves into the local clone worktree.

ONLY THE CPU SIDE RUNS NOW. The ``gpu`` engine is wired but deferred (the GPU
version is being changed); when enabled it reuses the exact same per-stage timing
so only the tokenizer stage is compared.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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

# Dataset version -> the train/val/test split dir under <project>/data/TabFormer/
# (produced by NB01). v1 = real card_transaction.v1; v3 = the larger augmented set.
# Results and tokenized output are kept per-version so v1 and v3 never clobber.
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
# Per-engine map_batches configuration (the ONLY thing that differs GPU vs CPU)
# --------------------------------------------------------------------------- #
def _cpu_map_batches_kwargs() -> dict:
    # Tasks: no ``compute=ActorPoolStrategy``, no ``batch_size``/concurrency. Ray
    # Data fans the work across all CPUs and sizes the blocks/batches itself.
    from src.cpu_tokenize import cpu_tokenize_batch

    return dict(
        fn=cpu_tokenize_batch,
        fn_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        batch_format="pandas",
    )


def _gpu_map_batches_kwargs() -> dict:
    # Mirrors NB02. Deferred for now (the GPU version needs changes); kept here so
    # the head-to-head is a one-line switch using the SAME timing core. The GPU
    # tokenizer is a stateful cuDF actor, so it stays an actor pool (one per GPU).
    from src.ray_tokenize import GPUTokenizer

    n_gpus = max(1, int(ray.cluster_resources().get("GPU", 0)))
    return dict(
        fn=GPUTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        compute=ray.data.ActorPoolStrategy(size=n_gpus),
        num_gpus=1,
        batch_format="cudf",
        runtime_env=C.GPU_RUNTIME_ENV,
    )


# --------------------------------------------------------------------------- #
# Timing core (shared by both engines): one end-to-end wall-clock, no per-stage
# materialize() -- Ray streams read -> tokenize -> groupby -> build -> write.
# --------------------------------------------------------------------------- #
def _run_split(split: str, mb_kwargs: dict, out_root: Path, split_dir: Path) -> dict:
    from src.cpu_tokenize import build_sequences  # numpy-only; shared by both engines

    in_path = split_dir / f"{split}.parquet"
    out_dir = out_root / split
    shutil.rmtree(out_dir, ignore_errors=True)

    # End-to-end: build the lazy pipeline and let `write_parquet` run the whole
    # thing in one streaming execution. No intermediate materialize()/count(), so
    # the clock covers exactly read -> tokenize -> groupby -> build_sequences ->
    # write, from start to all output files on disk.
    t0 = time.time()
    (
        ray.data.read_parquet(str(in_path))
        .map_batches(**mb_kwargs)
        .groupby("uc_key")
        .map_groups(build_sequences, batch_format="numpy")
        .write_parquet(str(out_dir))
    )
    e2e_s = time.time() - t0

    # Counts for context only (outside the timed region; parquet count is cheap).
    n_rows = ray.data.read_parquet(str(in_path)).count()
    n_seqs = ray.data.read_parquet(str(out_dir)).count()
    rec = {
        "split": split,
        "rows": n_rows,
        "sequences": n_seqs,
        "e2e_s": round(e2e_s, 3),
        "rows_per_s": round(n_rows / e2e_s) if e2e_s > 0 else None,
    }
    print(
        f"[{split:5s}] rows={n_rows:>12,} seqs={n_seqs:>8,} | "
        f"end-to-end {e2e_s:7.1f}s ({rec['rows_per_s']:>9,} rows/s)"
    )
    return rec


def run(engine: str, splits, split_dir: Path, dataset: str) -> dict:
    # Tokenized output is kept per-version so v1 and v3 runs don't clobber each other.
    if engine == "cpu":
        mb_kwargs = _cpu_map_batches_kwargs()
        out_root = C.DATA_ROOT / "tokenized_cpu" / dataset
    elif engine == "gpu":
        if ray.cluster_resources().get("GPU", 0) < 1:
            raise SystemExit(
                "GPU engine is deferred and no GPU is registered with Ray.\n"
                "The GPU tokenizer (NB02 / src/ray_tokenize.py:GPUTokenizer) needs "
                "changes before benchmarking; rerun with --engine cpu for now."
            )
        mb_kwargs = _gpu_map_batches_kwargs()
        out_root = C.DATA_ROOT / "tokenized_gpu" / dataset
    else:
        raise ValueError(f"unknown engine: {engine}")

    exec_desc = "tasks (Ray-sized)" if engine == "cpu" else "actors (1 per GPU)"
    out_root.mkdir(parents=True, exist_ok=True)
    print(
        f"\n=== {engine.upper()} tokenization benchmark [{dataset}] ({exec_desc}) ===\n"
        f"SEQ_LENGTH={C.SEQ_LENGTH}, SEQ_CHUNK_SIZE={C.SEQ_CHUNK_SIZE}\n"
    )
    results = [_run_split(s, mb_kwargs, out_root, split_dir) for s in splits]

    totals = {
        "rows": sum(r["rows"] for r in results),
        "sequences": sum(r["sequences"] for r in results),
        "e2e_s": round(sum(r["e2e_s"] for r in results), 3),
    }
    totals["rows_per_s"] = (
        round(totals["rows"] / totals["e2e_s"]) if totals["e2e_s"] > 0 else None
    )
    return {
        "engine": engine,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ray_version": ray.__version__,
        "ray_commit": getattr(ray, "__commit__", "?"),
        "ray_data_path": os.path.realpath(ray.data.__file__),
        "execution": exec_desc,
        "dataset": dataset,
        "split_dir": str(split_dir),
        "num_cpus": int(ray.cluster_resources().get("CPU", 0)),
        "splits": results,
        "totals": totals,
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_report(report: dict, results_dir: Path) -> None:
    engine = report["engine"]
    json_path = results_dir / f"preproc_benchmark_{engine}.json"
    json_path.write_text(json.dumps(report, indent=2))

    t = report["totals"]
    print("\n" + "=" * 78)
    print(f"{engine.upper()} PREPROCESSING BENCHMARK SUMMARY")
    print("=" * 78)
    print(f"  Ray {report['ray_version']} ({report['ray_commit'][:10]})  cloned: {report['ray_data_path']}")
    print(f"  dataset={report['dataset']}  execution={report['execution']}  CPUs={report['num_cpus']}")
    print(f"  splits={report['split_dir']}")
    print(
        f"  TOTAL: {t['rows']:,} txns -> {t['sequences']:,} sequences | "
        f"end-to-end {t['e2e_s']:.1f}s ({t['rows_per_s']:,} rows/s)"
    )
    print(f"  JSON : {json_path}")


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="CPU (and future GPU) tokenization benchmark.")
    p.add_argument("--engine", choices=["cpu", "gpu"], default="cpu")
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
            + "\nThese are produced by NB01; set TFM_SPLIT_DIR to override the location."
        )

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    if not ray.is_initialized():
        # JOB_RUNTIME_ENV ships the `src` package to workers (py_modules), exactly
        # as NB02 does, so `import src.cpu_tokenize` works in the task processes.
        ray.init(
            num_cpus=args.num_cpus,
            include_dashboard=False,
            logging_level="ERROR",
            _node_ip_address="127.0.0.1",
            runtime_env=C.JOB_RUNTIME_ENV,
        )

    try:
        report = run(args.engine, args.splits, split_dir, args.dataset)
    finally:
        ray.shutdown()
    write_report(report, results_dir)


if __name__ == "__main__":
    main()
