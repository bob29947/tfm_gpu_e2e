# SPDX-License-Identifier: Apache-2.0
"""
READ + TOKENIZE benchmark for the ORIGINAL NB02 GPU tokenizer.

WHAT THIS MEASURES
------------------
End-to-end wall-clock of the **read + tokenize** stage only -- the parquet read
*and* the tokenizer ``map``, fused into one timed streaming execution, with no
pre-read ``materialize()`` and no downstream groupby / ``build_sequences`` / write.
The clock starts before the read and stops once every output block is
materialized. This is the SAME benchmark as the modified project's
``benchmarks/benchmark_read_tokenize.py``, but it drives the **original**
``GPUTokenizer`` (``orig_nb02_e2e/src/ray_tokenize.py``) -- the cuDF tokenizer that
sorts each batch, builds token *strings*, and maps every one of the 12 columns
back through a host Python ``vocab`` dict (``.to_pandas().map(vocab)``). So the
only difference vs the modified read+tokenize numbers is the tokenizer
implementation; the read path, column projection, sweep, resources, data, and
JSON schema are identical, so the two are directly comparable.

ENGINES (GPU-tokenize only)
---------------------------
  * hybrid : ``read_parquet`` -> host Arrow block (RAM) -> H2D -> GPU tokenize
    (``map_batches(GPUTokenizer, batch_format="cudf")``). The "through RAM" path.
  * gpu    : ``read_parquet_gpu`` -> each fixed row-count chunk decoded by
    ``cudf.read_parquet(skip_rows, nrows)`` straight into VRAM inside a GPU actor,
    tokenized on the device; only compact token arrays return to host.

There is intentionally NO ``cpu`` engine here: the CPU (pandas) tokenizer is
implementation-independent, so the comparison reuses the modified project's CPU
read+tokenize baseline (pass ``--cpu-baseline-json`` to print the speedup ratio).

RESOURCES (fixed)        : Ray capped at 4 GPUs + 64 CPUs (``--num-gpus 4 --num-cpus 64``).

DATA
----
The real IBM TabFormer v3 splits. Locally the orig folder has no ``data/`` dir, so
point ``$TFM_SPLIT_DIR`` at the modified repo's
``data/TabFormer/temporal_split_v3``; on a cluster, stage S3 -> per-node NVMe with
``--data-uri/--cache-dir/--read-source cache``. Results (JSON) are written under
``orig_nb02_e2e/benchmarks/benchmark_results/<dataset>/<subdir>/`` as
``read_tokenize_benchmark_{gpu,hybrid}.json``.

GPU SWEEP
---------
``--engine gpu``/``hybrid`` sweeps (block size x GPU fraction). The default grid is
centered on the modified optimum (``block=8,388,608``, ``gpu_fraction=0.25``) and
explores row-group-aligned blocks around it. v3 parquet uses 1,048,576-row row
groups, and ``cudf.read_parquet(skip_rows, nrows)`` decodes whole row group(s)
overlapping a window, so sub-row-group blocks pay a redundant decode -- the default
grid keeps every block row-group-aligned.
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
_PROJECT_DIR = _BENCH_ROOT.parent           # orig_nb02_e2e/ -> `from src ...` is the ORIG tokenizer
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
# these so the read is apples-to-apples with the modified benchmark (drops unused
# Merchant City / Errors?). The orig preprocess() consumes exactly these (+ derives
# the rest), and uses "Is Fraud?" for the label.
TOKENIZER_COLUMNS = [
    "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
    "Merchant Name", "Merchant State", "Zip", "MCC", "Is Fraud?",
]

# Default sweep: (rows_per_block, gpu_fraction_per_actor), row-group-aligned blocks
# centered on the modified optimum (8,388,608 / 0.25). The orig tokenizer is far
# heavier per batch (GPU sort + string transforms + host vocab map), so smaller
# blocks / fewer actors per GPU may win; the grid brackets that.
DEFAULT_GPU_SWEEP = [
    (2097152, 0.5), (2097152, 0.25),                    # aligned (2 RG), 8 / 16 actors
    (4194304, 0.5), (4194304, 0.3333), (4194304, 0.25),  # aligned (4 RG), 8 / 12 / 16 actors
    (8388608, 0.5), (8388608, 0.3333), (8388608, 0.25),  # aligned (8 RG), 8 / 12 / 16 actors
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


# --------------------------------------------------------------------------- #
# Timed read+tokenize (one streaming execution; clock covers read -> tokenize)
# --------------------------------------------------------------------------- #
def _resolve_read_parquet_gpu():
    """Ray's native ``ray.data.read_parquet_gpu`` (the worktree Ray 3.0.0.dev0 dev
    wheel, dev-symlinked over the wheel on the cluster via ``setup-dev.py``)."""
    native = getattr(ray.data, "read_parquet_gpu", None)
    if native is None:
        raise RuntimeError(
            "ray.data.read_parquet_gpu is missing -- run on the worktree Ray "
            "3.0.0.dev0 (the cluster YAML installs the dev wheel and dev-symlinks "
            "ray/data; locally use the project's .venv whose ray/data points at "
            "ray-worktree)."
        )
    return native


def _time_hybrid(paths, num_rows_per_block: int, num_gpus: float, concurrency: int,
                 filesystem=None, cufile_policy=None, read_kwargs=None) -> dict:
    """CPU read into host RAM, then GPU tokenize (original tokenizer).

    Standard ``read_parquet`` decodes parquet into host Arrow blocks in the object
    store (RAM); ``map_batches(batch_format="cudf")`` then copies each batch
    host->device (H2D) before the original on-device ``GPUTokenizer`` runs. This is
    the "through RAM" path -- the contrast to ``read_parquet_gpu`` (disk->VRAM).
    ``filesystem``/``cufile_policy`` are accepted for a uniform call signature with
    ``_time_gpu`` and are unused here.
    """
    from src.ray_tokenize import GPUTokenizer
    from ray.data import ActorPoolStrategy

    t0 = time.time()
    ds = (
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
def run_gpu_like(engine: str, make_paths, splits, sweep, num_gpus_total: int,
                 per_split: bool, filesystem=None, cufile_policy="KVIKIO",
                 read_kwargs=None) -> dict:
    timer = _time_gpu if engine == "gpu" else _time_hybrid
    desc = ("read_parquet_gpu, disk->VRAM" if engine == "gpu"
            else "read_parquet (RAM) -> H2D -> GPU tokenize")
    print(f"\n=== {engine.upper()} read+tokenize [ORIG tokenizer] ({desc}, {num_gpus_total} GPUs) ===")
    configs = []
    for B, frac in sweep:
        concurrency = max(1, int(round(num_gpus_total / frac)))
        # Resilient per-config: an OOM (L4 24GB, and the orig tokenizer is heavy)
        # or other failure on one (block, frac) is recorded and the sweep continues.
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
    out = {"engine": engine, "impl": "orig_nb02", "dataset": dataset,
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "ray_version": ray.__version__,
           "ray_data_path": os.path.realpath(ray.data.__file__), **meta, **report}
    path = results_dir / f"read_tokenize_benchmark_{engine}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"  JSON -> {path}")
    return path


def _load_cpu_rps(cpu_baseline_json: str):
    if not cpu_baseline_json:
        return None
    p = Path(cpu_baseline_json)
    if not p.exists():
        print(f"  WARN --cpu-baseline-json not found: {p}")
        return None
    try:
        return json.loads(p.read_text())["results"][0]["rows_per_s"]
    except Exception as e:
        print(f"  WARN could not parse CPU baseline {p}: {e}")
        return None


def main() -> None:
    p = argparse.ArgumentParser(
        description="Read+tokenize benchmark for the ORIGINAL NB02 GPU tokenizer (gpu/hybrid).")
    p.add_argument("--engine", choices=["gpu", "hybrid", "both"], default="both")
    p.add_argument("--dataset", choices=list(DATASETS), default="v3")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--per-split", action="store_true",
                   help="time each split separately (default: whole dataset in one job).")
    p.add_argument("--num-cpus", type=int, default=64)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--block-sizes", type=int, nargs="+", default=None,
                   help="override sweep block sizes (paired with --gpu-fractions).")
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
    p.add_argument("--cpu-baseline-json", default=None,
                   help="optional path to a read_tokenize_benchmark_cpu.json to print the "
                        "GPU/hybrid speedup vs that (implementation-independent) CPU baseline.")
    args = p.parse_args()

    results_dir = _results_dir(args.dataset, args.results_subdir)

    if args.block_sizes and args.gpu_fractions:
        sweep = [(b, f) for b in args.block_sizes for f in args.gpu_fractions]
    elif args.block_sizes:
        sweep = [(b, 0.25) for b in args.block_sizes]
    else:
        sweep = DEFAULT_GPU_SWEEP

    engines = ["gpu", "hybrid"] if args.engine == "both" else [args.engine]

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False

    on_cluster = bool(args.ray_address)
    if not ray.is_initialized():
        if on_cluster:
            ray.init(address=args.ray_address, runtime_env=C.JOB_RUNTIME_ENV,
                     logging_level="ERROR")
        else:
            ray.init(
                num_cpus=args.num_cpus,
                num_gpus=args.num_gpus,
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
    else:  # local disk
        split_dir = _split_dir(args.dataset)
        missing = [s for s in args.splits if not (split_dir / f"{s}.parquet").exists()]
        if missing:
            raise SystemExit(
                f"Missing {args.dataset} split parquet(s) under {split_dir}: {missing}. "
                f"The orig folder has no data/ dir -- set $TFM_SPLIT_DIR to the modified "
                f"repo's data/TabFormer/temporal_split_v3.")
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
                     "cufile_policy": args.cufile_policy,
                     "cache_stats": cache_meta},
            "environment": environment}

    reports = {}
    try:
        if "gpu" in engines:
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
    print(f"READ+TOKENIZE BENCHMARK SUMMARY [ORIG, {args.dataset}]  CPUs={meta['num_cpus']} "
          f"GPUs={meta['num_gpus']}  read={read_label}")
    print("=" * 78)
    for eng in ("gpu", "hybrid"):
        if eng in reports:
            write_report(reports[eng], results_dir, args.dataset, meta)

    cpu_rps = _load_cpu_rps(args.cpu_baseline_json)
    if cpu_rps:
        print(f"\n  CPU baseline (reused): {cpu_rps:,} rows/s")
    for eng in ("gpu", "hybrid"):
        if eng in reports and reports[eng]["best"].get("rows_per_s"):
            best = reports[eng]["best"]
            line = (f"  best {eng.upper():6s}: {best['rows_per_s']:,} rows/s "
                    f"(B={best['block']:,}, frac={best['gpu_fraction']})")
            if cpu_rps:
                line += f" -> {best['rows_per_s'] / cpu_rps:.2f}x vs CPU"
            print(line)


if __name__ == "__main__":
    main()
