# SPDX-License-Identifier: Apache-2.0
"""
Preprocessing (tokenization) benchmark: CPU baseline for NB02.

WHAT THIS MEASURES
------------------
This times the NB02 tokenization pipeline

    read_parquet -> map_batches(tokenizer) -> groupby("uc_key").map_groups(build_sequences) -> write_parquet

split into two stages, because only the *tokenizer* stage differs between GPU and
CPU:

  * tokenizer stage  (read + map_batches): cuDF ``GPUTokenizer`` on GPU  vs
                                           pandas ``CPUTokenizer`` on CPU.
  * sequence stage   (groupby + build_sequences + write): identical numpy CPU work
                     in both pipelines (``build_sequences`` is reused verbatim).

Reporting the stages separately means the GPU-vs-CPU speedup reflects the part that
actually changes (tokenization) instead of being diluted by the shared groupby /
sequence-assembly stage.

DEFENSIBILITY OF THE CPU BASELINE
---------------------------------
``src/cpu_tokenizer/`` is a faithful, component-by-component pandas/numpy
translation of the cuDF tokenizer in ``src/tokenizer/``:
  * identical pipeline (same 12 fields, same order/prefixes),
  * identical, data-independent vocabulary -> identical token IDs
    (verified: global_vocab_size == MODEL_CONFIG vocab_size == 6251),
  * identical ``preprocess`` logic (same string/date ops, same MurmurHash3 family
    for merchant hashing via sklearn.utils.murmurhash3_32),
  * no artificial sleeps, no redundant passes, no deliberate single-threading.
It is slower than the GPU pipeline only because pandas-on-CPU is genuinely slower
than cuDF-on-GPU. It is the implementation a normal engineer would write without a
GPU. Parallelism is a realistic single-node Ray Data actor pool (``--concurrency``),
not pinned to the GPU job's layout.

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

_PROJECT_DIR = Path(__file__).resolve().parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

BENCH_DIR = _PROJECT_DIR / "benchmark_results"
BENCH_DIR.mkdir(exist_ok=True)
# Keep matplotlib's cache inside the workspace (home may be read-only).
os.environ.setdefault("MPLCONFIGDIR", str(BENCH_DIR / ".mplconfig"))
os.environ.setdefault("RAY_DISABLE_USAGE_STATS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import ray  # noqa: E402
import ray.data  # noqa: E402

from src import cpu_data_prep  # noqa: E402
from src import ray_common as C  # noqa: E402

# CPU tokenized output goes to its own dir so it never clobbers a future GPU run.
CPU_TOKENIZED_DIR = C.DATA_ROOT / "tokenized_cpu"
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- #
# Per-engine map_batches configuration (the ONLY thing that differs GPU vs CPU)
# --------------------------------------------------------------------------- #
def _cpu_map_batches_kwargs(concurrency: int, batch_size: int) -> dict:
    from src.cpu_tokenize import CPUTokenizer

    return dict(
        fn=CPUTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        batch_size=batch_size,
        compute=ray.data.ActorPoolStrategy(size=concurrency),
        batch_format="pandas",
    )


def _gpu_map_batches_kwargs(concurrency: int, batch_size: int) -> dict:
    # Mirrors NB02 exactly. Deferred for now (the GPU version needs changes); kept
    # here so the head-to-head is a one-line switch using the SAME timing core.
    from src.ray_tokenize import GPUTokenizer

    return dict(
        fn=GPUTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        batch_size=batch_size,
        compute=ray.data.ActorPoolStrategy(size=concurrency),
        num_gpus=1,
        batch_format="cudf",
        runtime_env=C.GPU_RUNTIME_ENV,
    )


# --------------------------------------------------------------------------- #
# Timing core (shared by both engines)
# --------------------------------------------------------------------------- #
def _run_split(split: str, mb_kwargs: dict, out_root: Path) -> dict:
    from src.cpu_tokenize import build_sequences  # numpy-only; shared by both engines

    in_dir = C.SPLIT_DIR / split
    out_dir = out_root / split

    ds = ray.data.read_parquet(str(in_dir))

    # --- Stage 1: tokenizer (read + map_batches), isolated via materialize() ----
    t0 = time.time()
    toks = ds.map_batches(**mb_kwargs).materialize()
    n_rows = toks.count()
    t1 = time.time()

    # --- Stage 2: shared groupby + build_sequences + write ----------------------
    seqs = toks.groupby("uc_key").map_groups(build_sequences, batch_format="numpy")
    shutil.rmtree(out_dir, ignore_errors=True)
    seqs.write_parquet(str(out_dir))
    n_seqs = ray.data.read_parquet(str(out_dir)).count()
    t2 = time.time()

    tok_s, seq_s, tot_s = t1 - t0, t2 - t1, t2 - t0
    rec = {
        "split": split,
        "rows": n_rows,
        "sequences": n_seqs,
        "tokenizer_s": round(tok_s, 3),
        "sequence_s": round(seq_s, 3),
        "total_s": round(tot_s, 3),
        "tokenizer_rows_per_s": round(n_rows / tok_s) if tok_s > 0 else None,
        "total_rows_per_s": round(n_rows / tot_s) if tot_s > 0 else None,
        "stats": toks.stats(),  # per-operator cross-check
    }
    print(
        f"[{split:5s}] rows={n_rows:>9,} seqs={n_seqs:>7,} | "
        f"tokenizer={tok_s:7.1f}s ({rec['tokenizer_rows_per_s']:>8,} rows/s) | "
        f"sequence={seq_s:7.1f}s | total={tot_s:7.1f}s"
    )
    return rec


def run(engine: str, splits, concurrency: int, batch_size: int) -> dict:
    if engine == "cpu":
        mb_kwargs = _cpu_map_batches_kwargs(concurrency, batch_size)
        out_root = CPU_TOKENIZED_DIR
    elif engine == "gpu":
        if ray.cluster_resources().get("GPU", 0) < 1:
            raise SystemExit(
                "GPU engine is deferred and no GPU is registered with Ray.\n"
                "The GPU tokenizer (NB02 / src/ray_tokenize.py:GPUTokenizer) needs "
                "changes before benchmarking; rerun with --engine cpu for now."
            )
        mb_kwargs = _gpu_map_batches_kwargs(concurrency, batch_size)
        out_root = C.DATA_ROOT / "tokenized_gpu"
    else:
        raise ValueError(f"unknown engine: {engine}")

    out_root.mkdir(parents=True, exist_ok=True)
    print(
        f"\n=== {engine.upper()} tokenization benchmark "
        f"(concurrency={concurrency}, batch_size={batch_size}) ===\n"
        f"SEQ_LENGTH={C.SEQ_LENGTH}, SEQ_CHUNK_SIZE={C.SEQ_CHUNK_SIZE}\n"
    )
    results = [_run_split(s, mb_kwargs, out_root) for s in splits]

    totals = {
        "rows": sum(r["rows"] for r in results),
        "sequences": sum(r["sequences"] for r in results),
        "tokenizer_s": round(sum(r["tokenizer_s"] for r in results), 3),
        "sequence_s": round(sum(r["sequence_s"] for r in results), 3),
        "total_s": round(sum(r["total_s"] for r in results), 3),
    }
    totals["tokenizer_rows_per_s"] = (
        round(totals["rows"] / totals["tokenizer_s"]) if totals["tokenizer_s"] > 0 else None
    )
    return {
        "engine": engine,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "ray_version": ray.__version__,
        "ray_commit": getattr(ray, "__commit__", "?"),
        "ray_data_path": os.path.realpath(ray.data.__file__),
        "concurrency": concurrency,
        "batch_size": batch_size,
        "num_cpus": int(ray.cluster_resources().get("CPU", 0)),
        "splits": results,
        "totals": totals,
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_report(report: dict) -> None:
    engine = report["engine"]
    json_path = BENCH_DIR / f"preproc_benchmark_{engine}.json"
    json_path.write_text(json.dumps(report, indent=2))

    # Bar chart: per-split tokenizer vs sequence stage seconds.
    res = report["splits"]
    labels = [r["split"] for r in res]
    tok = [r["tokenizer_s"] for r in res]
    seq = [r["sequence_s"] for r in res]
    import numpy as np

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, tok, 0.55, label="tokenizer stage (GPU<->CPU differs)", color="#d62728")
    ax.bar(x, seq, 0.55, bottom=tok, label="sequence stage (shared CPU)", color="#1f77b4")
    for i, r in enumerate(res):
        ax.text(i, r["total_s"], f"{r['total_s']:.0f}s", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("seconds")
    ax.set_title(
        f"{engine.upper()} preprocessing time per split "
        f"(concurrency={report['concurrency']}, {report['num_cpus']} CPU)"
    )
    ax.legend()
    fig.tight_layout()
    png_path = BENCH_DIR / f"preproc_benchmark_{engine}.png"
    fig.savefig(png_path, dpi=120)
    plt.close(fig)

    t = report["totals"]
    print("\n" + "=" * 78)
    print(f"{engine.upper()} PREPROCESSING BENCHMARK SUMMARY")
    print("=" * 78)
    print(f"  Ray {report['ray_version']} ({report['ray_commit'][:10]})  cloned: {report['ray_data_path']}")
    print(f"  concurrency={report['concurrency']}  batch_size={report['batch_size']}  CPUs={report['num_cpus']}")
    print(
        f"  TOTAL: {t['rows']:,} txns -> {t['sequences']:,} sequences | "
        f"tokenizer {t['tokenizer_s']:.1f}s ({t['tokenizer_rows_per_s']:,} rows/s), "
        f"sequence {t['sequence_s']:.1f}s, total {t['total_s']:.1f}s"
    )
    print(f"  JSON : {json_path}")
    print(f"  Chart: {png_path}")


# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="CPU (and future GPU) tokenization benchmark.")
    p.add_argument("--engine", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--concurrency", type=int, default=8,
                   help="Ray Data actor-pool size for the tokenizer stage (realistic "
                        "single-node CPU parallelism; configurable, not pinned to the GPU job).")
    p.add_argument("--batch-size", type=int, default=16384, help="rows per tokenizer batch (NB02 uses 16384).")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--num-cpus", type=int, default=None, help="cap Ray's CPUs (default: all).")
    args = p.parse_args()

    cpu_data_prep.prepare_splits()

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    if not ray.is_initialized():
        # JOB_RUNTIME_ENV ships the `src` package to workers (py_modules), exactly
        # as NB02 does, so `import src.cpu_tokenize` works in the actor processes.
        ray.init(
            num_cpus=args.num_cpus,
            include_dashboard=False,
            logging_level="ERROR",
            _node_ip_address="127.0.0.1",
            runtime_env=C.JOB_RUNTIME_ENV,
        )

    try:
        report = run(args.engine, args.splits, args.concurrency, args.batch_size)
    finally:
        ray.shutdown()
    write_report(report)


if __name__ == "__main__":
    main()
