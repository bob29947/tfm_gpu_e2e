# SPDX-License-Identifier: Apache-2.0
"""END-TO-END TFM sequence-prep benchmark for the ORIGINAL NB02 pipeline.

WHAT THIS MEASURES
------------------
The WHOLE sequence-prep pipeline as ONE natural wall-clock, from the raw
TabFormer parquet on NVMe to the final sequences parquet on NVMe:

    read -> GPU tokenize -> groupby(uc_key) -> build_sequences -> write

This is the pipeline exactly as written in this project's NB02
(``02_seq_preproc_tokenization_ray.ipynb`` cell 16): a cuDF ``GPUTokenizer``
map over the raw transactions, then Ray's DEFAULT (CPU) hash-shuffle groupby +
``build_sequences`` map + ``write_parquet``. One streamed execution, Ray
defaults for the back half -- no tuning, no forced materialize.

The single change vs the notebook is the tokenizer actor-pool SIZE: the notebook
used ``ActorPoolStrategy(size=2)`` (the original 2-GPU dev box); here it scales to
one actor per GPU (``size=num_gpus``, ``num_gpus=1`` each) so the baseline uses
the whole same cluster (4x L4 on the AWS ``g6.4xlarge`` run). Everything else --
``batch_size=16384``, no column projection, ``map_groups(build_sequences)`` with
its defaults, Ray-default shuffle -- is kept verbatim. The per-op
``runtime_env=GPU_RUNTIME_ENV`` is dropped because the GPU deps are baked into the
cluster image (not pip-installed per op).

Optional tuning flags (all default OFF, so the above stays verbatim): the GPU
tokenize step can be re-shaped with ``--tokenize-gpu-fraction`` / ``--tokenize-
concurrency`` (e.g. ``0.5`` -> 2 actors/GPU = 8 on 4x L4, the tuned hybrid optimum)
and the read can be projected to the 13 tokenizer columns with ``--project-columns``
(apples-to-apples with the cpu/isolated/fused e2e rows). The back half stays the
natural Ray-default CPU groupby/build/write regardless.

TIMING MODEL (one clock, natural)
---------------------------------
A single wall-clock from the raw NVMe read to the sequences NVMe write;
``rows_per_s = input_rows / e2e_s``. The GPU tokenizer actors hold the GPUs only
during read+tokenize and are released for the CPU groupby/build/write, so the
whole thing pipelines as one streamed execution with no mid-pipeline materialize.

SCOPES (run both)
-----------------
  * combined : read train+val+test as one job -> one sequences parquet (~240M rows).
  * train    : train.parquet only (191.96M rows).

DATA / CLOUD
------------
Raw splits under ``data/TabFormer/temporal_split_v3/`` locally (or
``$TFM_SPLIT_DIR``), or staged S3 -> per-node NVMe with
``--data-uri/--cache-dir/--read-source cache`` on a cluster. Sequences are written
to NVMe only. Results (JSON) under ``benchmarks/benchmark_results/<dataset>/<subdir>/``.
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

_BENCH_ROOT = Path(__file__).resolve().parent
_PROJECT_DIR = _BENCH_ROOT.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

RESULTS_ROOT = _BENCH_ROOT / "benchmark_results"
RESULTS_ROOT.mkdir(exist_ok=True)
os.environ.setdefault("RAY_DISABLE_USAGE_STATS", "1")

DATASETS = {"v1": "temporal_split", "v3": "temporal_split_v3"}
SPLITS = ("train", "val", "test")
SCOPES = {"combined": list(SPLITS), "train": ["train"]}

# Columns the orig tokenizer's preprocess() consumes (+ derives the rest); used only
# when --project-columns is passed, to match the cpu/isolated/fused e2e read (drops
# unused Merchant City / Errors?). Same 13 columns as benchmark_read_tokenize.py.
TOKENIZER_COLUMNS = [
    "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
    "Merchant Name", "Merchant State", "Zip", "MCC", "Is Fraud?",
]


def _raw_split_dir(dataset: str) -> Path:
    override = os.environ.get("TFM_SPLIT_DIR")
    return Path(override) if override else _PROJECT_DIR / "data" / "TabFormer" / DATASETS[dataset]


def _results_dir(dataset: str, subdir: str = None) -> Path:
    d = RESULTS_ROOT / dataset
    if subdir:
        d = d / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _out_dir(out_base: Path, scope: str) -> str:
    return str(out_base / "_e2e_out_orig" / scope)


def _reset_out_dir(out_dir: str, on_cluster: bool) -> None:
    if on_cluster:
        from src.cloud_utils import reset_dir_all_nodes
        reset_dir_all_nodes(out_dir)
    else:
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir, exist_ok=True)


def _count_out_rows(out_dir: str, on_cluster: bool) -> int:
    if on_cluster:
        from src.cloud_utils import count_rows_all_nodes
        return count_rows_all_nodes(out_dir)
    import ray.data
    return ray.data.read_parquet(out_dir).count()


# --------------------------------------------------------------------------- #
# The ORIGINAL NB02 pipeline, timed as one NVMe->NVMe wall clock.
# --------------------------------------------------------------------------- #
def _time_orig(paths, out_dir, n_in, *, num_gpus, tok_batch, tok_conc=None,
               tok_frac=1.0, project_columns=False, limit_rows=None,
               on_cluster=False):
    import ray.data
    from ray.data import ActorPoolStrategy
    from src import ray_common as C
    from src.ray_tokenize import GPUTokenizer, build_sequences

    _reset_out_dir(out_dir, on_cluster)

    # Tokenizer actor pool: default (tok_frac=1.0, tok_conc=None) = one full-GPU
    # actor per GPU (verbatim NB02); tuned runs pass a fractional GPU + explicit pool
    # size (e.g. tok_frac=0.5 -> 2 actors/GPU = 8 on 4x L4). Read projection is opt-in.
    conc = tok_conc or max(1, int(round(num_gpus / tok_frac)))
    columns = TOKENIZER_COLUMNS if project_columns else None

    # One streamed execution (NB02 cell 16, verbatim except the actor-pool size):
    # read -> GPU tokenize -> groupby(uc_key) -> build_sequences -> write.
    t0 = time.time()
    ds = ray.data.read_parquet(paths, columns=columns)
    if limit_rows:
        ds = ds.limit(limit_rows)
    (
        ds.map_batches(
            GPUTokenizer,
            fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
            batch_size=tok_batch,
            compute=ActorPoolStrategy(size=conc),
            num_gpus=tok_frac,
            batch_format="cudf",
        )
        .groupby("uc_key")
        .map_groups(build_sequences, batch_format="numpy")
        .write_parquet(out_dir)
    )
    e2e = time.time() - t0
    n_out = _count_out_rows(out_dir, on_cluster)
    return {"in_rows": n_in, "out_seqs": n_out, "e2e_s": round(e2e, 3),
            "rows_per_s": round(n_in / e2e) if e2e > 0 else None,
            "num_gpus": num_gpus, "tokenize_batch_size": tok_batch,
            "tokenize_concurrency": conc, "tokenize_gpu_fraction": tok_frac,
            "project_columns": project_columns, "limit_rows": limit_rows,
            "timed": "read+tokenize+groupby+build+write (one streamed execution)"}


def write_report(results: list, results_dir: Path, dataset: str, meta: dict) -> Path:
    import ray
    import ray.data
    out = {"engine": "orig", "dataset": dataset,
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "ray_version": ray.__version__,
           "ray_data_path": os.path.realpath(ray.data.__file__),
           **meta, "results": results}
    path = results_dir / "e2e_benchmark_orig.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"  JSON -> {path}")
    return path


def main() -> None:
    p = argparse.ArgumentParser(
        description="End-to-end TFM sequence-prep benchmark (ORIGINAL NB02 pipeline).")
    p.add_argument("--dataset", choices=list(DATASETS), default="v3")
    p.add_argument("--scope", choices=["combined", "train", "both"], default="both")
    p.add_argument("--num-cpus", type=int, default=64,
                   help="local ray.init CPU cap (mirrors the cloud 64-vCPU budget).")
    p.add_argument("--num-gpus", type=int, default=4,
                   help="GPUs to use = #tokenizer actors (one full GPU each).")
    p.add_argument("--tokenize-batch-size", type=int, default=16384,
                   help="GPUTokenizer map_batches batch_size (NB02 default 16384).")
    p.add_argument("--tokenize-gpu-fraction", type=float, default=1.0,
                   help="GPU fraction per tokenizer actor (NB02 default 1.0 = full GPU; "
                        "tuned hybrid optimum 0.5 -> 2 actors/GPU).")
    p.add_argument("--tokenize-concurrency", type=int, default=None,
                   help="tokenizer actor-pool size (default num_gpus/tokenize_gpu_fraction; "
                        "verbatim NB02 = num_gpus full-GPU actors).")
    p.add_argument("--project-columns", action="store_true",
                   help="project the read to the 13 tokenizer columns (apples-to-apples with "
                        "the cpu/isolated/fused e2e rows); default off = verbatim NB02 (all cols).")
    p.add_argument("--limit-rows", type=int, default=None,
                   help="cap input rows (quick local correctness slice).")
    # cloud / IO (mirrors the modified project's half-benchmarks)
    p.add_argument("--ray-address", default=None)
    p.add_argument("--data-uri", default=None,
                   help="S3 prefix holding {split}.parquet (e.g. s3://bucket/temporal_split_v3).")
    p.add_argument("--cache-dir", default=None,
                   help="local NVMe dir; with --data-uri sync S3->NVMe on every node and read there.")
    p.add_argument("--read-source", choices=["cache", "local"], default=None)
    p.add_argument("--out-dir", default=None,
                   help="NVMe base dir for the written sequences (default: cache-dir or local scratch).")
    p.add_argument("--results-subdir", default=None)
    p.add_argument("--instance-type", default=None)
    args = p.parse_args()

    scopes = ["combined", "train"] if args.scope == "both" else [args.scope]
    read_source = args.read_source or ("cache" if args.cache_dir else "local")
    if read_source == "cache" and not (args.data_uri and args.cache_dir):
        raise SystemExit("--read-source cache requires --data-uri and --cache-dir")

    results_dir = _results_dir(args.dataset, args.results_subdir)

    import ray
    import ray.data
    from src import ray_common as C

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False

    on_cluster = bool(args.ray_address)
    if not ray.is_initialized():
        job_env = dict(C.JOB_RUNTIME_ENV)
        if on_cluster:
            ray.init(address=args.ray_address, runtime_env=job_env, logging_level="ERROR")
        else:
            ray.init(num_cpus=args.num_cpus, num_gpus=args.num_gpus,
                     include_dashboard=False, logging_level="ERROR",
                     _node_ip_address="127.0.0.1", runtime_env=job_env)

    total_cpus = int(ray.cluster_resources().get("CPU", 0))
    total_gpus = int(ray.cluster_resources().get("GPU", 0))
    num_gpus = total_gpus if on_cluster else args.num_gpus
    if num_gpus < 1:
        raise SystemExit(f"need >=1 GPU for the cuDF tokenizer; cluster has {total_gpus}")

    # --- resolve the raw input: S3 -> per-node NVMe cache, or local disk ---
    cache_meta = None
    needed_files = sorted({f"{s}.parquet" for sc in scopes for s in SCOPES[sc]})
    if read_source == "cache":
        from src.cloud_utils import cache_to_all_nodes
        print(f"\n=== S3 -> NVMe cache: {args.data_uri} -> {args.cache_dir} (all nodes) ===")
        cache_meta = cache_to_all_nodes(args.data_uri, args.cache_dir, needed_files)
        print(f"  cached on {cache_meta['num_nodes']} node(s) in {cache_meta['wall_seconds']}s")
        in_base = Path(args.cache_dir)

        def make_paths(splits):
            return [os.path.join(args.cache_dir, f"{s}.parquet") for s in splits]
        read_label = f"nvme-cache:{args.cache_dir}"
    else:
        in_base = _raw_split_dir(args.dataset)
        missing = [f for f in needed_files if not (in_base / f).exists()]
        if missing:
            raise SystemExit(f"Missing raw {args.dataset} parquet(s) under {in_base}: {missing}")

        def make_paths(splits):
            return [str(in_base / f"{s}.parquet") for s in splits]
        read_label = f"local-disk:{in_base}"

    # Output base on NVMe (sequences written here).
    out_base = Path(args.out_dir) if args.out_dir else (
        Path(args.cache_dir) / "tfm_e2e_orig_out" if (read_source == "cache" and args.cache_dir)
        else in_base / "_e2e_scratch")
    out_base.mkdir(parents=True, exist_ok=True)

    print("\n=== collecting cluster environment ===")
    from src.cloud_utils import collect_cluster_env
    environment = collect_cluster_env()
    if args.instance_type and not environment.get("instance_types"):
        environment["instance_types"] = [args.instance_type]
    print(f"  nodes={environment['num_nodes']} instance_types={environment['instance_types']} "
          f"gpu={environment['gpu_model']} cpus={total_cpus} gpus={total_gpus}")

    # Input row counts per scope (outside the clock).
    n_in_by_scope = {}
    for sc in scopes:
        n = ray.data.read_parquet(make_paths(SCOPES[sc])).count()
        if args.limit_rows:
            n = min(n, args.limit_rows)
        n_in_by_scope[sc] = n

    meta = {"num_cpus": total_cpus, "num_gpus": total_gpus, "num_gpus_used": num_gpus,
            "scopes": scopes, "tokenize_batch_size": args.tokenize_batch_size,
            "tokenize_gpu_fraction": args.tokenize_gpu_fraction,
            "tokenize_concurrency": args.tokenize_concurrency,
            "project_columns": args.project_columns,
            "limit_rows": args.limit_rows, "out_base": str(out_base),
            "read": {"source": read_label, "read_source": read_source,
                     "data_uri": args.data_uri, "cache_dir": args.cache_dir,
                     "cache_stats": cache_meta},
            "instance_type": (environment["instance_types"][0]
                              if environment.get("instance_types") else args.instance_type),
            "environment": environment}

    print("\n=== ORIG end-to-end ===")
    results = []
    try:
        for scope in scopes:
            paths = make_paths(SCOPES[scope])
            out_dir = _out_dir(out_base, scope)
            n_in = n_in_by_scope[scope]
            try:
                rec = _time_orig(paths, out_dir, n_in, num_gpus=num_gpus,
                                 tok_batch=args.tokenize_batch_size,
                                 tok_conc=args.tokenize_concurrency,
                                 tok_frac=args.tokenize_gpu_fraction,
                                 project_columns=args.project_columns,
                                 limit_rows=args.limit_rows, on_cluster=on_cluster)
            except Exception as e:
                rec = {"in_rows": n_in, "out_seqs": None, "e2e_s": None,
                       "rows_per_s": None, "error": f"{type(e).__name__}: {e}"[:600]}
                print(f"[{scope:8s}] FAILED: {rec['error']}")
                rec["scope"] = scope
                results.append(rec)
                continue
            print(f"[{scope:8s}] in={rec['in_rows']:>12,} seqs={rec['out_seqs'] or 0:>10,} | "
                  f"e2e {rec['e2e_s']:7.1f}s ({(rec['rows_per_s'] or 0):>10,} rows/s)")
            rec["scope"] = scope
            results.append(rec)
    finally:
        ray.shutdown()

    print("\n" + "=" * 78)
    print(f"END-TO-END SUMMARY [orig, {args.dataset}]  CPUs={total_cpus} GPUs={num_gpus}  "
          f"read={read_label}")
    print("=" * 78)
    write_report(results, results_dir, args.dataset, meta)
    for r in results:
        rps = r.get("rows_per_s")
        print(f"  [{r['scope']}] {rps:,} rows/s" if rps else f"  [{r['scope']}] FAILED")


if __name__ == "__main__":
    main()
