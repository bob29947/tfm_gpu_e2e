# SPDX-License-Identifier: Apache-2.0
"""
READ + TOKENIZE benchmark: CPU baseline vs GPU-direct pipeline.

WHAT THIS MEASURES
------------------
End-to-end wall-clock of the **read + tokenize** stage only -- the parquet read
*and* the tokenizer ``map``, fused into one timed streaming execution, with no
pre-read ``materialize()`` and no downstream groupby / ``build_sequences`` / write.
The clock starts before the read and stops once every output block is
materialized:

    CPU:  read_parquet(cols) -> map_batches(cpu_tokenize_batch, pandas) -> materialize
    GPU:  read_parquet_gpu(cols, GPUTokenizer)                          -> materialize

Both engines read the *same* projected columns and produce the *same* per-row
token output (``uc_key``, ``ts``, ``token_ids[12]``, ``label``), so the only
difference is the engine.

CPU vs GPU, what is timed
-------------------------
  * CPU (pandas tasks): disk -> host Arrow block (object store) -> pandas
    tokenize -> host. Ray fans tasks across all CPUs and sizes the read blocks.
  * GPU (``read_parquet_gpu``, cuDF actors): each fixed row-count chunk is decoded
    by ``cudf.read_parquet(skip_rows, nrows)`` **straight into VRAM** (KvikIO /
    GDS where available) inside a GPU actor, tokenized on the device, and only the
    compact token arrays return to host. The bulky raw data never becomes a host
    Arrow block. Actors are packed onto GPUs via fractional ``num_gpus``.

RESOURCES (fixed)
-----------------
  * CPU run: Ray capped at 64 CPUs            (``--num-cpus 64``).
  * GPU run: Ray capped at 4 GPUs + 64 CPUs   (``--num-gpus 4 --num-cpus 64``).

DATA
----
The real IBM TabFormer splits under ``data/TabFormer/`` (``--dataset v3`` ->
``temporal_split_v3``). By default the whole dataset (train+val+test) is read in a
single job so GPU actor start-up is amortized; ``--per-split`` reports each split
separately. Results (JSON) are written under ``benchmarks/benchmark_results/<dataset>/``.

GPU SWEEP
---------
``--engine gpu`` sweeps (block size x GPU fraction). Note the v3 parquet uses
1,048,576-row row groups, and ``cudf.read_parquet(skip_rows, nrows)`` decodes the
whole row group(s) overlapping a window -- so sub-row-group blocks (262144,
524288) pay a redundant decode while row-group-aligned blocks (1048576, 2097152,
...) do not. The sweep includes both so the trade-off is visible.
"""

from __future__ import annotations

import argparse
import json
import os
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

import ray  # noqa: E402
import ray.data  # noqa: E402

from src import ray_common as C  # noqa: E402

DATASETS = {"v1": "temporal_split", "v3": "temporal_split_v3"}
SPLITS = ("train", "val", "test")

# Columns the tokenizer needs (original TabFormer names). Both engines project to
# these so the read is apples-to-apples (drops unused Merchant City / Errors?).
TOKENIZER_COLUMNS = [
    "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
    "Merchant Name", "Merchant State", "Zip", "MCC", "Is Fraud?",
]

# Default GPU sweep: (rows_per_block, gpu_fraction_per_actor). Includes the
# requested sub-row-group sizes (524288 / 262144 at 0.25 / 0.125) plus
# row-group-aligned sizes that avoid redundant decode.
DEFAULT_GPU_SWEEP = [
    (262144, 0.25),                     # requested (sub-row-group: ~4x redundant decode)
    (524288, 0.25), (524288, 0.125),    # requested (sub-row-group: ~2x redundant decode)
    (1048576, 0.25),                    # row-group aligned (1 RG / block)
    (2097152, 0.3333),                  # aligned (2 RG), 12 actors
    (4194304, 0.3333),                  # aligned (4 RG), 12 actors
    (8388608, 0.5),                     # aligned (8 RG), 8 actors
    (8388608, 0.3333),                  # aligned (8 RG), 12 actors  (typically best)
    (8388608, 0.25),                    # aligned (8 RG), 16 actors
]


def _split_dir(dataset: str) -> Path:
    override = os.environ.get("TFM_SPLIT_DIR")
    return Path(override) if override else _PROJECT_DIR / "data" / "TabFormer" / DATASETS[dataset]


def _results_dir(dataset: str, subdir: str = None) -> Path:
    d = RESULTS_ROOT / dataset
    if subdir:
        d = d / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _paths(split_dir: Path, splits) -> list:
    return [str(split_dir / f"{s}.parquet") for s in splits]


# --------------------------------------------------------------------------- #
# Timed read+tokenize (one streaming execution; clock covers read -> tokenize)
# --------------------------------------------------------------------------- #
def _time_cpu(paths) -> dict:
    from src.cpu_tokenize import cpu_tokenize_batch

    t0 = time.time()
    ds = (
        ray.data.read_parquet(paths, columns=TOKENIZER_COLUMNS)
        .map_batches(
            cpu_tokenize_batch,
            fn_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
            batch_format="pandas",
        )
        .materialize()
    )
    dt = time.time() - t0
    n = ds.count()
    return {"rows": n, "read_tokenize_s": round(dt, 3),
            "rows_per_s": round(n / dt) if dt > 0 else None}


def _resolve_read_parquet_gpu():
    """Ray's native ``ray.data.read_parquet_gpu`` (the worktree Ray 3.0.0.dev0 dev
    wheel, dev-symlinked over the wheel on the cluster via ``setup-dev.py``)."""
    native = getattr(ray.data, "read_parquet_gpu", None)
    if native is None:
        raise RuntimeError(
            "ray.data.read_parquet_gpu is missing -- run on the worktree Ray "
            "3.0.0.dev0 (the cluster YAMLs install the dev wheel and dev-symlink "
            "ray/data)."
        )
    return native


def _time_hybrid(paths, num_rows_per_block: int, num_gpus: float, concurrency: int,
                 filesystem=None, cufile_policy=None, read_kwargs=None) -> dict:
    """CPU read into host RAM, then GPU tokenize.

    Standard ``read_parquet`` decodes parquet into host Arrow blocks in the object
    store (RAM); ``map_batches(batch_format="cudf")`` then copies each batch
    host->device (H2D) before the SAME on-device ``GPUTokenizer`` runs. This is the
    "through RAM" path -- the contrast to ``read_parquet_gpu`` (disk->VRAM).
    ``filesystem``/``cufile_policy`` are accepted for a uniform call signature with
    ``_time_gpu`` and are unused here (Ray reads ``s3://`` paths natively, and the
    GPUTokenizer does its own H2D for non-cudf batches).
    """
    from src.ray_tokenize import GPUTokenizer
    from ray.data import ActorPoolStrategy

    t0 = time.time()
    ds = (
        # Identical read to the CPU pipeline: read_parquet with the same column
        # projection and Ray-default block sizing -- only the tokenizer differs.
        ray.data.read_parquet(paths, columns=TOKENIZER_COLUMNS)
        .map_batches(
            GPUTokenizer,
            fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
            batch_format="cudf",
            batch_size=num_rows_per_block,
            compute=ActorPoolStrategy(size=concurrency),
            num_gpus=num_gpus,
        )
        .materialize()
    )
    dt = time.time() - t0
    n = ds.count()
    return {"rows": n, "read_tokenize_s": round(dt, 3),
            "rows_per_s": round(n / dt) if dt > 0 else None,
            "num_rows_per_block": num_rows_per_block, "num_gpus": num_gpus,
            "concurrency": concurrency,
            "actors_per_gpu": round(1.0 / num_gpus, 3) if num_gpus else None}


def _time_gpu(paths, num_rows_per_block: int, num_gpus: float, concurrency: int,
              filesystem=None, cufile_policy="KVIKIO", read_kwargs=None) -> dict:
    from src.ray_tokenize import GPUTokenizer

    read_gpu = _resolve_read_parquet_gpu()
    t0 = time.time()
    ds = read_gpu(
        paths,
        fn_constructor=GPUTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        columns=TOKENIZER_COLUMNS,
        num_rows_per_block=num_rows_per_block,
        align_to_row_groups=False,  # test the exact block size as labelled
        num_gpus=num_gpus,
        concurrency=concurrency,
        filesystem=filesystem,        # S3 listing/metadata for --read-source s3
        cufile_policy=cufile_policy,  # LIBCUDF_CUFILE_POLICY on the read actors
        read_kwargs=read_kwargs,      # e.g. cudf storage_options (signed S3 creds)
    ).materialize()
    dt = time.time() - t0
    n = ds.count()
    return {"rows": n, "read_tokenize_s": round(dt, 3),
            "rows_per_s": round(n / dt) if dt > 0 else None,
            "num_rows_per_block": num_rows_per_block, "num_gpus": num_gpus,
            "concurrency": concurrency,
            "actors_per_gpu": round(1.0 / num_gpus, 3) if num_gpus else None}


# --------------------------------------------------------------------------- #
def run_cpu(make_paths, splits, per_split: bool) -> dict:
    print("\n=== CPU read+tokenize (pandas tasks, RAM) ===")
    results = []
    if per_split:
        for s in splits:
            rec = _time_cpu(make_paths([s])); rec["split"] = s
            print(f"[{s:5s}] rows={rec['rows']:>12,} | read+tok {rec['read_tokenize_s']:7.2f}s "
                  f"({rec['rows_per_s']:>10,} rows/s)")
            results.append(rec)
    else:
        rec = _time_cpu(make_paths(splits)); rec["split"] = "+".join(splits)
        print(f"[{rec['split']}] rows={rec['rows']:>12,} | read+tok {rec['read_tokenize_s']:7.2f}s "
              f"({rec['rows_per_s']:>10,} rows/s)")
        results.append(rec)
    return {"engine": "cpu", "results": results}


def run_gpu_like(engine: str, make_paths, splits, sweep, num_gpus_total: int,
                 per_split: bool, filesystem=None, cufile_policy="KVIKIO",
                 read_kwargs=None) -> dict:
    timer = _time_gpu if engine == "gpu" else _time_hybrid
    desc = ("read_parquet_gpu, disk->VRAM" if engine == "gpu"
            else "read_parquet (RAM) -> H2D -> GPU tokenize")
    print(f"\n=== {engine.upper()} read+tokenize ({desc}, {num_gpus_total} GPUs) ===")
    configs = []
    for B, frac in sweep:
        concurrency = max(1, int(round(num_gpus_total / frac)))
        # Resilient per-config: an OOM (L4 24GB < V100 32GB) or other failure on
        # one (block, frac) is recorded and the sweep continues to the next config.
        try:
            if per_split:
                recs = []
                for s in splits:
                    rec = timer(make_paths([s]), B, frac, concurrency,
                                filesystem=filesystem, cufile_policy=cufile_policy,
                                read_kwargs=read_kwargs)
                    rec["split"] = s
                    recs.append(rec)
                cfg = {"block": B, "gpu_fraction": frac, "concurrency": concurrency, "splits": recs,
                       "rows": sum(r["rows"] for r in recs),
                       "read_tokenize_s": round(sum(r["read_tokenize_s"] for r in recs), 3)}
                cfg["rows_per_s"] = round(cfg["rows"] / cfg["read_tokenize_s"]) if cfg["read_tokenize_s"] else None
            else:
                rec = timer(make_paths(splits), B, frac, concurrency,
                            filesystem=filesystem, cufile_policy=cufile_policy,
                            read_kwargs=read_kwargs)
                cfg = {"block": B, "gpu_fraction": frac, "concurrency": concurrency, **rec}
            print(f"  B={B:>9,} frac={frac:<6} actors={concurrency:>2} | "
                  f"rows={cfg['rows']:>12,} read+tok {cfg['read_tokenize_s']:7.2f}s "
                  f"({cfg['rows_per_s']:>10,} rows/s)")
        except Exception as e:
            cfg = {"block": B, "gpu_fraction": frac, "concurrency": concurrency,
                   "rows": None, "read_tokenize_s": None, "rows_per_s": None,
                   "error": f"{type(e).__name__}: {e}"[:400]}
            print(f"  B={B:>9,} frac={frac:<6} actors={concurrency:>2} | FAILED: {cfg['error']}")
        configs.append(cfg)
    ok = [c for c in configs if c.get("rows_per_s")]
    best = max(ok, key=lambda c: c["rows_per_s"]) if ok else configs[0]
    if best.get("rows_per_s"):
        print(f"  >>> best {engine.upper()} config: B={best['block']:,} frac={best['gpu_fraction']} "
              f"-> {best['rows_per_s']:,} rows/s")
    return {"engine": engine, "num_gpus_total": num_gpus_total, "configs": configs, "best": best}


# --------------------------------------------------------------------------- #
def write_report(report: dict, results_dir: Path, dataset: str, meta: dict) -> Path:
    engine = report["engine"]
    out = {"engine": engine, "dataset": dataset,
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "ray_version": ray.__version__,
           "ray_data_path": os.path.realpath(ray.data.__file__), **meta, **report}
    path = results_dir / f"read_tokenize_benchmark_{engine}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"  JSON -> {path}")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="Read+tokenize CPU-vs-GPU benchmark.")
    p.add_argument("--engine", choices=["cpu", "gpu", "hybrid", "both"], default="both")
    p.add_argument("--dataset", choices=list(DATASETS), default="v3")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--per-split", action="store_true",
                   help="time each split separately (default: whole dataset in one job).")
    p.add_argument("--num-cpus", type=int, default=64)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--block-sizes", type=int, nargs="+", default=None,
                   help="override GPU sweep block sizes (paired with --gpu-fractions).")
    p.add_argument("--gpu-fractions", type=float, nargs="+", default=None)
    # --- cloud / multi-node cluster options ---
    p.add_argument("--ray-address", default=None,
                   help="connect to a running Ray cluster (e.g. 'auto'); use the full "
                        "cluster's CPUs/GPUs instead of the single-node --num-* caps.")
    p.add_argument("--data-uri", default=None,
                   help="dataset prefix holding {split}.parquet (e.g. "
                        "s3://bucket/temporal_split_v3). Enables S3 reads.")
    p.add_argument("--cache-dir", default=None,
                   help="local NVMe dir; with --data-uri, sync S3->NVMe on every node "
                        "once and read from there (the S3->NVMe->GPU path).")
    p.add_argument("--read-source", choices=["cache", "s3", "local"], default=None,
                   help="where to read from. Default: cache if --cache-dir, else s3 if "
                        "--data-uri, else local disk.")
    p.add_argument("--results-subdir", default=None,
                   help="write JSONs under benchmark_results/<dataset>/<subdir>/ "
                        "(e.g. 'cluster' for the AWS run).")
    p.add_argument("--cufile-policy", default="KVIKIO",
                   help="LIBCUDF_CUFILE_POLICY for the GPU-direct read actors.")
    p.add_argument("--instance-type", default=None,
                   help="record this EC2 instance type in metadata (also auto-detected).")
    args = p.parse_args()

    results_dir = _results_dir(args.dataset, args.results_subdir)

    if args.block_sizes and args.gpu_fractions:
        sweep = [(b, f) for b in args.block_sizes for f in args.gpu_fractions]
    elif args.block_sizes:
        sweep = [(b, 0.25) for b in args.block_sizes]
    else:
        sweep = DEFAULT_GPU_SWEEP

    engines = ["cpu", "gpu"] if args.engine == "both" else [args.engine]
    want_gpu = any(e in engines for e in ("gpu", "hybrid"))

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False

    on_cluster = bool(args.ray_address)
    if not ray.is_initialized():
        if on_cluster:
            # Connect to the cluster; use its full resources (no single-node caps,
            # no 127.0.0.1 pin). py_modules ships src/ to every worker node.
            ray.init(address=args.ray_address, runtime_env=C.JOB_RUNTIME_ENV,
                     logging_level="ERROR")
        else:
            ray.init(
                num_cpus=args.num_cpus,
                num_gpus=(args.num_gpus if want_gpu else 0),
                include_dashboard=False,
                logging_level="ERROR",
                _node_ip_address="127.0.0.1",
                runtime_env=C.JOB_RUNTIME_ENV,
            )

    total_cpus = int(ray.cluster_resources().get("CPU", 0))
    total_gpus = int(ray.cluster_resources().get("GPU", 0))
    num_gpus_total = total_gpus if on_cluster else args.num_gpus

    # --- resolve the read source (NVMe cache / direct S3 / local disk) ---
    read_source = args.read_source or (
        "cache" if args.cache_dir else ("s3" if args.data_uri else "local"))
    filesystem = None
    cache_meta = None
    gpu_storage_options = None  # cudf S3 creds (signed) for --engine gpu --read-source s3

    if read_source == "cache":
        if not (args.data_uri and args.cache_dir):
            raise SystemExit("--read-source cache requires --data-uri and --cache-dir")
        from src.cloud_utils import cache_to_all_nodes
        print(f"\n=== S3 -> NVMe cache: {args.data_uri} -> {args.cache_dir} (all nodes) ===")
        cache_meta = cache_to_all_nodes(
            args.data_uri, args.cache_dir, [f"{s}.parquet" for s in args.splits])
        print(f"  cached on {cache_meta['num_nodes']} node(s) in {cache_meta['wall_seconds']}s")
        cache_dir = args.cache_dir
        def make_paths(splits):
            return [os.path.join(cache_dir, f"{s}.parquet") for s in splits]
        read_label = f"nvme-cache:{args.cache_dir}"
    elif read_source == "s3":
        if not args.data_uri:
            raise SystemExit("--read-source s3 requires --data-uri")
        import pyarrow.fs as pafs
        region = os.environ.get("AWS_DEFAULT_REGION", "us-west-2")
        filesystem = pafs.S3FileSystem(region=region)
        # GPU-direct decodes each chunk with cudf.read_parquet(s3://...), which
        # routes through s3fs whose ASYNC IMDS credential fetch falls back to
        # unsigned (403) inside the container. Resolve the EC2 instance-role creds
        # synchronously (boto3) and hand them to cudf as storage_options so the
        # read is signed. read_parquet_gpu then plans chunks via pyarrow
        # (pq.read_metadata auto-resolves s3://), so no pyarrow filesystem is
        # passed to the GPU reader (a pyarrow fs rejects the s3:// scheme in paths).
        try:
            import boto3
            _fc = boto3.Session().get_credentials().get_frozen_credentials()
            gpu_storage_options = {"key": _fc.access_key, "secret": _fc.secret_key,
                                   "token": _fc.token,
                                   "client_kwargs": {"region_name": region}}
        except Exception as _e:
            print(f"  WARN could not resolve S3 creds for cudf storage_options: {_e}")
        uri = args.data_uri.rstrip("/")
        def make_paths(splits):
            return [f"{uri}/{s}.parquet" for s in splits]
        read_label = f"s3-direct:{args.data_uri}"
    else:  # local disk (the original single-node behavior)
        split_dir = _split_dir(args.dataset)
        missing = [s for s in args.splits if not (split_dir / f"{s}.parquet").exists()]
        if missing:
            raise SystemExit(f"Missing {args.dataset} split parquet(s) under {split_dir}: {missing}")
        def make_paths(splits):
            return [str(split_dir / f"{s}.parquet") for s in splits]
        read_label = f"local-disk:{split_dir}"

    # --- collect self-describing environment metadata ---
    print("\n=== collecting cluster environment ===")
    from src.cloud_utils import collect_cluster_env
    environment = collect_cluster_env()
    if args.instance_type and not environment.get("instance_types"):
        environment["instance_types"] = [args.instance_type]
    print(f"  nodes={environment['num_nodes']} instance_types={environment['instance_types']} "
          f"gpu={environment['gpu_model']} cpus={total_cpus} gpus={total_gpus}")

    meta = {"num_cpus": total_cpus, "num_gpus": total_gpus,
            "splits": args.splits, "per_split": args.per_split,
            "columns": TOKENIZER_COLUMNS,
            "ray_address": args.ray_address,
            "instance_type": (environment["instance_types"][0]
                              if environment.get("instance_types") else args.instance_type),
            "read": {"source": read_label, "read_source": read_source,
                     "data_uri": args.data_uri, "cache_dir": args.cache_dir,
                     "cufile_policy": args.cufile_policy if want_gpu else None,
                     "cache_stats": cache_meta},
            "environment": environment}

    reports = {}
    try:
        if "cpu" in engines:
            reports["cpu"] = run_cpu(make_paths, args.splits, args.per_split)
        if "gpu" in engines:
            # On S3, give cudf signed creds (storage_options) and let read_parquet_gpu
            # plan via pyarrow's native s3:// resolution (no pyarrow fs, which would
            # reject the s3:// scheme in get_file_info).
            gpu_fs = None if read_source == "s3" else filesystem
            gpu_read_kwargs = ({"storage_options": gpu_storage_options}
                               if (read_source == "s3" and gpu_storage_options) else None)
            reports["gpu"] = run_gpu_like("gpu", make_paths, args.splits, sweep,
                                          num_gpus_total, args.per_split,
                                          filesystem=gpu_fs,
                                          cufile_policy=args.cufile_policy,
                                          read_kwargs=gpu_read_kwargs)
        if "hybrid" in engines:
            reports["hybrid"] = run_gpu_like("hybrid", make_paths, args.splits, sweep,
                                             num_gpus_total, args.per_split)
    finally:
        ray.shutdown()

    print("\n" + "=" * 78)
    print(f"READ+TOKENIZE BENCHMARK SUMMARY [{args.dataset}]  CPUs={meta['num_cpus']} "
          f"GPUs={meta['num_gpus']}  read={read_label}")
    print("=" * 78)
    for eng in ("cpu", "gpu", "hybrid"):
        if eng in reports:
            write_report(reports[eng], results_dir, args.dataset, meta)

    # Speedup vs the CPU baseline (whole-dataset rows/s). Prefer the freshly-run
    # CPU baseline; fall back to the saved CPU JSON so a gpu/hybrid-only run can
    # still print the ratio.
    cpu_rps = None
    if "cpu" in reports:
        cpu_rps = (reports["cpu"]["results"][0]["rows_per_s"]
                   if not args.per_split else
                   round(sum(r["rows"] for r in reports["cpu"]["results"]) /
                         sum(r["read_tokenize_s"] for r in reports["cpu"]["results"])))
    else:
        cpu_json = results_dir / "read_tokenize_benchmark_cpu.json"
        if cpu_json.exists():
            cpu_rps = json.loads(cpu_json.read_text())["results"][0]["rows_per_s"]
    if cpu_rps:
        print(f"\n  CPU baseline: {cpu_rps:,} rows/s")
        for eng in ("gpu", "hybrid"):
            if eng in reports:
                best = reports[eng]["best"]
                print(f"  best {eng.upper():6s}: {best['rows_per_s']:,} rows/s "
                      f"(B={best['block']:,}, frac={best['gpu_fraction']}) "
                      f"-> {best['rows_per_s'] / cpu_rps:.2f}x vs CPU")


if __name__ == "__main__":
    main()
