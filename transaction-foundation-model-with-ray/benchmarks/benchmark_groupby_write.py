# SPDX-License-Identifier: Apache-2.0
"""GROUPBY + BUILD_SEQUENCES + WRITE benchmark: CPU baseline vs GPU.

WHAT THIS MEASURES
------------------
The *back half* of the TFM sequence-prep pipeline: group tokenized transactions by
(user, card), pack each group's ts-ordered transactions into fixed-length causal-LM
sequences (``build_sequences``), and write the sequences to Parquet. Input is the
pre-tokenized parquet staged by ``benchmarks/gen_tokenized_input.py`` (schema:
``uc_key, ts, tok_00..tok_11, label``) on local NVMe. NVMe only -- no S3.

TIMING BOUNDARY (read EXCLUDED)
-------------------------------
The clock starts only AFTER the first-half (tokenized) output is fully materialized
into Ray's object store, and stops at the final Parquet write-out. That is, every
engine first does ``read_parquet(in_dir).materialize()`` *un-timed* (the staged
first-half output stands in for the tokenizer's in-memory output), then ``t0`` is
taken and only ``groupby -> build_sequences -> write`` is timed. This mirrors the
real NB02 pipeline (the back half consumes the tokenizer output already in memory,
not via an intermediate Parquet read) and isolates the back-half compute/IO from the
14 GB input decode. The un-timed materialize cost is reported separately as
``materialize_s`` for context. ``rows_per_s`` is therefore back-half-only throughput.

ENGINES
-------
  * cpu      (baseline, as-is): ``read_parquet -> groupby(uc_key).map_groups(
             build_sequences) -> write_parquet`` on the CPU hash shuffle. The
             map_groups UDF is the unchanged numpy ``build_sequences`` (adapted to
             the 12-column schema). Capped at ``--num-cpus``.
  * isolated (GPU, staged): GPU shuffle (repartition keys+sort) -> [materialize] ->
             GPU ``build_sequences_gpu`` as a fractional-GPU ``map_batches`` ->
             [materialize] -> CPU ``write_parquet``. Each stage is timed separately
             so the shuffle / build / write costs are attributed. Here the build map
             is a *separate* operator whose actors CAN be packed (num_gpus<1).
  * fused    (GPU, headline): one VRAM-resident execution -- the rapidsmpf shuffle
             rank applies ``build_sequences_gpu`` on-device and ``cudf.to_parquet``s
             each partition straight to NVMe (``ray.data`` fused
             ``gpu_groupby_map_write``). One full-GPU rank per GPU; no separate map
             actor pool, no host Arrow block between stages.

We do NOT require CPU/GPU bit-exact parity: the GPU build is validated as
downstream-safe (same ts-ordered chunking + BOS/SEP/EOS/PAD structure), and the CPU
path is the original algorithm, run as-is.

SHUFFLE NETWORK (local-NVLink vs cloud)
--------------------------------------
The GPU shuffle moves data rank-to-rank over UCXX, which rides NVLink/NVSwitch on
this box but TCP/EFA across single-GPU cloud nodes (e.g. 4x g6.4xlarge). To tune
locally in a way that transfers to the cloud, ``--shuffle-net cloud-like`` disables
the NVLink peer transport (``UCX_TLS=^cuda_ipc``) so the local exchange bandwidth
approximates the cloud network path; ``--shuffle-net nvlink`` leaves NVSwitch as-is.
Only the all-to-all *exchange* is NVLink-sensitive; build + write are compute/IO
bound and transfer directly.

RESOURCES (fixed, mirroring the first half / AWS target)
--------------------------------------------------------
  * CPU run: capped at ``--num-cpus`` (default 64).
  * GPU run: ``--num-gpus`` (default 4) full-GPU shuffle ranks (mirrors 4x L4).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

_BENCH_ROOT = Path(__file__).resolve().parent
_PROJECT_DIR = _BENCH_ROOT.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

RESULTS_ROOT = _BENCH_ROOT / "benchmark_results"
RESULTS_ROOT.mkdir(exist_ok=True)
os.environ.setdefault("RAY_DISABLE_USAGE_STATS", "1")

DATASETS = {"v1": "tokenized_v1", "v3": "tokenized_v3"}
SPLITS = ("train", "val", "test")

# UCX transport selection for the rapidsmpf/UCXX shuffle.
SHUFFLE_NET = {
    # Leave NVSwitch/NVLink peer IPC enabled (local upper bound).
    "nvlink": None,
    # Disable the NVLink peer transport so the local exchange approximates a
    # cloud node-to-node network path (cudf still works via cuda_copy + tcp/sm).
    "cloud-like": "^cuda_ipc",
}


def _input_dir(dataset: str) -> Path:
    override = os.environ.get("TFM_TOKENIZED_DIR")
    return Path(override) if override else _PROJECT_DIR / "data" / "TabFormer" / DATASETS[dataset]


def _materialize_input(in_dir: str, input_blocks=None):
    """Read the staged first-half output and materialize it into Ray's object store
    (un-timed). ``input_blocks`` coalesces to that many (larger) blocks so the GPU
    shuffle insert pays far less per-task feeding overhead: the GPU rank drains
    blocks faster than the streaming executor feeds them, so with many small blocks
    the actor sits idle between inserts. ``repartition(shuffle=False)`` merges across
    the many staged Parquet files (``override_num_blocks`` alone floors at one block
    per file). Un-timed, so the coalesce cost does not count against rows/s."""
    import ray.data

    ds = ray.data.read_parquet(in_dir)
    if input_blocks:
        ds = ds.repartition(input_blocks, shuffle=False)
    return ds.materialize()


def _results_dir(dataset: str, subdir: str = None) -> Path:
    d = RESULTS_ROOT / dataset
    if subdir:
        d = d / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _out_dir(base: Path, engine: str, split: str) -> str:
    return str(base / f"_bench_out_{engine}" / split)


def _reset_out_dir(out_dir: str, on_cluster: bool) -> None:
    """Clear the output dir before a run. On a multi-node cluster the write
    scatters part files across each node's local NVMe and the fused operator only
    creates the dir on the driver, so reset (rmtree + makedirs) it on EVERY node;
    locally a driver-side rmtree is enough (the writers create the dir)."""
    if on_cluster:
        from src.cloud_utils import reset_dir_all_nodes
        reset_dir_all_nodes(out_dir)
    else:
        shutil.rmtree(out_dir, ignore_errors=True)


def _count_out_rows(out_dir: str, on_cluster: bool) -> int:
    """Count written rows. On a cluster the parts are scattered on per-node NVMe, so
    sum Parquet footers across all nodes; locally a single read is correct."""
    if on_cluster:
        from src.cloud_utils import count_rows_all_nodes
        return count_rows_all_nodes(out_dir)
    import ray.data
    return ray.data.read_parquet(out_dir).count()


# --------------------------------------------------------------------------- #
# Engines (each times one split; clock covers groupby -> build -> write)
# --------------------------------------------------------------------------- #
def _time_cpu(in_dir: str, out_dir: str, n_in: int, *, default_shuffle_strategy=None,
              input_blocks=None, on_cluster=False) -> dict:
    import ray
    import ray.data
    from ray.data.context import DataContext
    from src import ray_common as C
    from src.gpu_sequence import build_sequences_from_cols

    # CPU baseline runs AS-IS on Ray's default settings -- no tuning, no forced
    # shuffle strategy. (We restore the process default in case a prior GPU engine
    # set GPU_SHUFFLE.)
    if default_shuffle_strategy is not None:
        DataContext.get_current()._shuffle_strategy = default_shuffle_strategy
    _reset_out_dir(out_dir, on_cluster)

    # Materialize the first-half output into Ray's object store BEFORE the clock
    # (un-timed): the back half consumes already-in-memory data, not the Parquet read.
    t_mat = time.time()
    src_ds = _materialize_input(in_dir, input_blocks)
    materialize_s = time.time() - t_mat

    t0 = time.time()
    seqs = src_ds.groupby("uc_key").map_groups(
        partial(build_sequences_from_cols, seq_length=C.SEQ_LENGTH,
                chunk_size=C.SEQ_CHUNK_SIZE),
        batch_format="numpy",
    )
    seqs.write_parquet(out_dir)
    dt = time.time() - t0
    n_out = _count_out_rows(out_dir, on_cluster)
    return {"in_rows": n_in, "out_seqs": n_out, "total_s": round(dt, 3),
            "rows_per_s": round(n_in / dt) if dt > 0 else None,
            "materialize_s": round(materialize_s, 3),
            "timed": "groupby+build+write (read excluded)"}


def _time_isolated(in_dir: str, out_dir: str, n_in: int, *, num_partitions: int,
                   num_gpus: int, build_fraction: float, build_concurrency: int,
                   rmm_pool_size, spill_memory_limit, input_blocks=None,
                   on_cluster=False) -> dict:
    import ray
    import ray.data
    from ray.data import ActorPoolStrategy
    from ray.data.context import DataContext, ShuffleStrategy
    from src import ray_common as C
    from src.gpu_sequence import GPUSequenceBuilder

    ctx = DataContext.get_current()
    ctx._shuffle_strategy = ShuffleStrategy.GPU_SHUFFLE
    ctx.gpu_shuffle_num_actors = num_gpus
    ctx.gpu_shuffle_rmm_pool_size = rmm_pool_size
    ctx.gpu_shuffle_spill_memory_limit = spill_memory_limit
    _reset_out_dir(out_dir, on_cluster)

    # Materialize the first-half output into Ray's object store BEFORE the clock
    # (un-timed), so the timed shuffle starts from in-memory blocks, not the read.
    t_mat = time.time()
    src_ds = _materialize_input(in_dir, input_blocks)
    materialize_s = time.time() - t_mat

    # stage 1: GPU hash shuffle (repartition by key, sorted) -> co-located groups
    t0 = time.time()
    shuffled = (
        src_ds
        .repartition(num_partitions, keys="uc_key", sort=True)
        .materialize()
    )
    t_shuffle = time.time() - t0

    # stage 2: GPU build_sequences as a fractional-GPU actor pool over partitions.
    # Use the same internal entry point as map_groups so batch_size=None (whole block
    # = complete groups) is allowed with GPUs.
    t1 = time.time()
    built = shuffled._map_batches_without_batch_size_validation(
        GPUSequenceBuilder,
        batch_size=None,
        compute=ActorPoolStrategy(size=build_concurrency),
        batch_format="cudf",
        zero_copy_batch=True,
        fn_args=None,
        fn_kwargs=None,
        fn_constructor_args=None,
        fn_constructor_kwargs={"seq_length": C.SEQ_LENGTH, "chunk_size": C.SEQ_CHUNK_SIZE},
        num_cpus=None,
        num_gpus=build_fraction,
        memory=None,
        concurrency=None,
        udf_modifying_row_count=True,
        ray_remote_args_fn=None,
    ).materialize()
    t_build = time.time() - t1

    # stage 3: CPU write
    t2 = time.time()
    built.write_parquet(out_dir)
    t_write = time.time() - t2

    dt = t_shuffle + t_build + t_write
    # `built` is already materialized in the object store, so its row count is
    # exact cluster-wide (no per-node NVMe re-read needed).
    n_out = built.count()
    return {"in_rows": n_in, "out_seqs": n_out,
            "shuffle_s": round(t_shuffle, 3), "build_s": round(t_build, 3),
            "write_s": round(t_write, 3), "total_s": round(dt, 3),
            "rows_per_s": round(n_in / dt) if dt > 0 else None,
            "num_partitions": num_partitions, "build_fraction": build_fraction,
            "build_concurrency": build_concurrency,
            "materialize_s": round(materialize_s, 3),
            "timed": "groupby+build+write (read excluded)"}


def _time_fused(in_dir: str, out_dir: str, n_in: int, *, num_partitions: int,
                num_gpus: int, rmm_pool_size, spill_memory_limit,
                presort: bool = False, write_kwargs=None, out_dtype: str = "int64",
                input_blocks=None, on_cluster=False) -> dict:
    import ray
    import ray.data
    from ray.data.context import DataContext, ShuffleStrategy
    from ray.data._internal.gpu_shuffle.api import gpu_groupby_map_write
    from src import ray_common as C
    from src.gpu_sequence import build_sequences_gpu

    ctx = DataContext.get_current()
    ctx._shuffle_strategy = ShuffleStrategy.GPU_SHUFFLE
    ctx.gpu_shuffle_num_actors = num_gpus
    ctx.gpu_shuffle_rmm_pool_size = rmm_pool_size
    ctx.gpu_shuffle_spill_memory_limit = spill_memory_limit
    _reset_out_dir(out_dir, on_cluster)

    # Materialize the first-half output into Ray's object store BEFORE the clock
    # (un-timed); the timed region is shuffle -> build_sequences -> GPU write only.
    t_mat = time.time()
    src_ds = _materialize_input(in_dir, input_blocks)
    materialize_s = time.time() - t_mat

    t0 = time.time()
    res = gpu_groupby_map_write(
        src_ds,
        "uc_key",
        transform_fn=partial(build_sequences_gpu, seq_length=C.SEQ_LENGTH,
                             chunk_size=C.SEQ_CHUNK_SIZE, out_dtype=out_dtype),
        output_path=out_dir,
        num_partitions=num_partitions,
        # build_sequences_gpu re-sorts by [uc_key, ts] internally, so the operator's
        # key-only pre-sort is redundant; skipping it drops one full partition sort.
        should_sort=presort,
        write_kwargs=write_kwargs,
    ).materialize()
    dt = time.time() - t0
    n_out = int(sum(r["num_rows"] for r in res.take_all()))
    return {"in_rows": n_in, "out_seqs": n_out, "total_s": round(dt, 3),
            "rows_per_s": round(n_in / dt) if dt > 0 else None,
            "num_partitions": num_partitions, "presort": presort,
            "write_kwargs": write_kwargs, "out_dtype": out_dtype,
            "input_blocks": input_blocks,
            "materialize_s": round(materialize_s, 3),
            "timed": "groupby+build+write (read excluded)"}


# --------------------------------------------------------------------------- #
def _count_rows(in_dir: str) -> int:
    import ray.data
    return ray.data.read_parquet(in_dir).count()


def run_engine(engine: str, in_base: Path, splits, n_in_by_split, runner, **kw) -> dict:
    print(f"\n=== {engine.upper()} groupby+build+write ===")
    results = []
    for s in splits:
        in_dir = str(in_base / s)
        out_dir = _out_dir(in_base, engine, s)
        try:
            rec = runner(in_dir, out_dir, n_in_by_split[s], **kw)
            rec["split"] = s
            stage = ""
            if "shuffle_s" in rec:
                stage = (f"  [shuffle {rec['shuffle_s']:6.2f} | build {rec['build_s']:6.2f} "
                         f"| write {rec['write_s']:6.2f}]")
            mat = f"  (mat {rec['materialize_s']:.1f}s)" if rec.get("materialize_s") else ""
            print(f"[{s:5s}] in={rec['in_rows']:>12,} seqs={rec['out_seqs']:>10,} | "
                  f"{rec['total_s']:7.2f}s ({rec['rows_per_s']:>10,} rows/s){stage}{mat}")
            results.append(rec)
        except Exception as e:
            print(f"[{s:5s}] FAILED: {type(e).__name__}: {e}")
            results.append({"split": s, "error": f"{type(e).__name__}: {e}"[:400]})
    ok = [r for r in results if r.get("rows_per_s")]
    tot_in = sum(r["in_rows"] for r in ok)
    tot_s = sum(r["total_s"] for r in ok)
    agg = {"engine": engine, "results": results,
           "total_in_rows": tot_in, "total_s": round(tot_s, 3),
           "rows_per_s": round(tot_in / tot_s) if tot_s > 0 else None}
    return agg


def write_report(report: dict, results_dir: Path, dataset: str, meta: dict) -> Path:
    import ray
    import ray.data
    engine = report["engine"]
    out = {"engine": engine, "dataset": dataset,
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "ray_version": ray.__version__,
           "ray_data_path": os.path.realpath(ray.data.__file__), **meta, **report}
    path = results_dir / f"groupby_write_benchmark_{engine}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"  JSON -> {path}")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="Back-half groupby+build+write CPU-vs-GPU benchmark.")
    p.add_argument("--engine", choices=["cpu", "isolated", "fused", "all"], default="all")
    p.add_argument("--dataset", choices=list(DATASETS), default="v1")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--num-cpus", type=int, default=64)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--num-partitions", type=int, nargs="+", default=[200],
                   help="hash-partition count(s) to sweep for the GPU engines.")
    p.add_argument("--build-fraction", type=float, default=0.5,
                   help="isolated engine: GPU fraction per build_sequences actor.")
    p.add_argument("--build-concurrency", type=int, default=None,
                   help="isolated engine: #build actors (default num_gpus/build_fraction).")
    p.add_argument("--rmm-pool-size", default="auto",
                   help="rapidsmpf RMM pool per rank ('auto'|None|bytes).")
    p.add_argument("--spill-memory-limit", default="auto")
    p.add_argument("--write-compression", default="default",
                   choices=["default", "snappy", "zstd", "none"],
                   help="fused engine: cudf.to_parquet compression on the ~20GB output "
                        "('default' leaves cudf's default; 'none' disables).")
    p.add_argument("--row-group-size-rows", type=int, default=None,
                   help="fused engine: cudf.to_parquet row_group_size_rows.")
    p.add_argument("--fused-presort", action="store_true",
                   help="fused engine: keep the operator's redundant key-only pre-sort "
                        "(default off; build_sequences_gpu sorts by [uc_key, ts] anyway).")
    p.add_argument("--out-dtype", choices=["int64", "int32"], default="int64",
                   help="fused engine: dtype of the emitted input_ids list (int32 halves "
                        "the scatter+write; int64 preserves the downstream contract).")
    p.add_argument("--input-blocks", type=int, default=None,
                   help="GPU engines: coalesce the materialized input into this many "
                        "blocks (override_num_blocks) to cut per-insert-task overhead. "
                        "Default None = natural read block count.")
    p.add_argument("--shuffle-net", choices=list(SHUFFLE_NET), default="nvlink",
                   help="nvlink (NVSwitch) or cloud-like (UCX_TLS=^cuda_ipc).")
    p.add_argument("--ray-address", default=None)
    p.add_argument("--results-subdir", default=None)
    p.add_argument("--instance-type", default=None)
    # --- cloud / multi-node cluster options (mirror benchmark_read_tokenize) ---
    p.add_argument("--data-uri", default=None,
                   help="S3 prefix holding the tokenized input tree {split}/*.parquet "
                        "(e.g. s3://bucket/tokenized_v3). With --read-source cache it is "
                        "synced to --cache-dir on every node once (un-timed).")
    p.add_argument("--cache-dir", default=None,
                   help="local NVMe dir; with --data-uri, sync S3->NVMe on every node "
                        "and read the tokenized input (and write the sequences) there.")
    p.add_argument("--read-source", choices=["cache", "local"], default=None,
                   help="where to read the tokenized input from. Default: cache if "
                        "--cache-dir is given, else local disk. (S3-direct is out of "
                        "scope for the back half -- the GPU shuffle needs local NVMe.)")
    args = p.parse_args()

    def _parse_mem(v):
        if v in (None, "None", "none"):
            return None
        if v == "auto":
            return "auto"
        return int(v)

    rmm_pool_size = _parse_mem(args.rmm_pool_size)
    spill_memory_limit = _parse_mem(args.spill_memory_limit)
    build_concurrency = args.build_concurrency or max(1, int(round(args.num_gpus / args.build_fraction)))

    # Assemble cudf.to_parquet kwargs for the fused engine's GPU write.
    fused_write_kwargs = {}
    if args.write_compression != "default":
        fused_write_kwargs["compression"] = (
            None if args.write_compression == "none" else args.write_compression)
    if args.row_group_size_rows is not None:
        fused_write_kwargs["row_group_size_rows"] = args.row_group_size_rows
    fused_write_kwargs = fused_write_kwargs or None

    read_source = args.read_source or ("cache" if args.cache_dir else "local")
    if read_source == "cache" and not (args.data_uri and args.cache_dir):
        raise SystemExit("--read-source cache requires --data-uri and --cache-dir")

    results_dir = _results_dir(args.dataset, args.results_subdir)
    engines = ["cpu", "isolated", "fused"] if args.engine == "all" else [args.engine]
    want_gpu = any(e in engines for e in ("isolated", "fused"))

    # UCX transport for the shuffle: set before Ray starts the actors.
    ucx_tls = SHUFFLE_NET[args.shuffle_net]
    env_vars = {"RAY_DISABLE_USAGE_STATS": "1", "UCX_WARN_UNUSED_ENV_VARS": "n"}
    os.environ["UCX_WARN_UNUSED_ENV_VARS"] = "n"
    if ucx_tls is not None:
        env_vars["UCX_TLS"] = ucx_tls
        os.environ["UCX_TLS"] = ucx_tls

    import ray
    import ray.data
    from src import ray_common as C

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    # Ray's default shuffle strategy -- the CPU baseline runs on this, untuned.
    default_shuffle_strategy = ctx.shuffle_strategy

    on_cluster = bool(args.ray_address)
    if not ray.is_initialized():
        job_env = dict(C.JOB_RUNTIME_ENV)
        job_env["env_vars"] = {**job_env.get("env_vars", {}), **env_vars}
        if on_cluster:
            ray.init(address=args.ray_address, runtime_env=job_env, logging_level="ERROR")
        else:
            ray.init(num_cpus=args.num_cpus, num_gpus=(args.num_gpus if want_gpu else 0),
                     include_dashboard=False, logging_level="ERROR",
                     _node_ip_address="127.0.0.1", runtime_env=job_env)

    total_cpus = int(ray.cluster_resources().get("CPU", 0))
    total_gpus = int(ray.cluster_resources().get("GPU", 0))
    num_gpus = total_gpus if on_cluster else args.num_gpus

    # --- resolve the tokenized input: S3 -> per-node NVMe cache, or local disk ---
    cache_meta = None
    if read_source == "cache":
        from src.cloud_utils import cache_prefix_to_all_nodes
        print(f"\n=== S3 -> NVMe cache: {args.data_uri} -> {args.cache_dir} (all nodes) ===")
        cache_meta = cache_prefix_to_all_nodes(args.data_uri, args.cache_dir)
        print(f"  cached on {cache_meta['num_nodes']} node(s) in {cache_meta['wall_seconds']}s "
              f"(per-node: {[ (n['downloaded'], n['skipped']) for n in cache_meta['per_node'] ]} "
              f"new/skipped)")
        in_base = Path(args.cache_dir)
    else:
        in_base = _input_dir(args.dataset)
    missing = [s for s in args.splits if not (in_base / s).exists()]
    if missing:
        raise SystemExit(
            f"Missing tokenized input for {args.dataset} splits {missing} under {in_base}. "
            f"Local: python benchmarks/gen_tokenized_input.py --dataset {args.dataset}; "
            f"cloud: pass --data-uri/--cache-dir.")

    print("\n=== collecting cluster environment ===")
    from src.cloud_utils import collect_cluster_env
    environment = collect_cluster_env()
    if args.instance_type and not environment.get("instance_types"):
        environment["instance_types"] = [args.instance_type]
    print(f"  nodes={environment['num_nodes']} gpu={environment['gpu_model']} "
          f"cpus={total_cpus} gpus={total_gpus} shuffle_net={args.shuffle_net}")

    # Row counts per split (not timed).
    n_in_by_split = {s: _count_rows(str(in_base / s)) for s in args.splits}

    meta = {"num_cpus": total_cpus, "num_gpus": total_gpus, "num_gpus_shuffle": num_gpus,
            "splits": args.splits, "shuffle_net": args.shuffle_net, "ucx_tls": ucx_tls,
            "cpu_default_shuffle_strategy": str(default_shuffle_strategy),
            "input": str(in_base), "rmm_pool_size": args.rmm_pool_size,
            "spill_memory_limit": args.spill_memory_limit,
            "read": {"read_source": read_source, "data_uri": args.data_uri,
                     "cache_dir": args.cache_dir, "cache_stats": cache_meta},
            "instance_type": (environment["instance_types"][0]
                              if environment.get("instance_types") else args.instance_type),
            "environment": environment}

    reports = {}
    try:
        if "cpu" in engines:
            reports["cpu"] = run_engine("cpu", in_base, args.splits, n_in_by_split, _time_cpu,
                                        default_shuffle_strategy=default_shuffle_strategy,
                                        on_cluster=on_cluster)
        for npart in args.num_partitions:
            tag = "" if len(args.num_partitions) == 1 else f" [num_partitions={npart}]"
            if "isolated" in engines:
                print(tag)
                rep = run_engine("isolated", in_base, args.splits, n_in_by_split, _time_isolated,
                                 num_partitions=npart, num_gpus=num_gpus,
                                 build_fraction=args.build_fraction,
                                 build_concurrency=build_concurrency,
                                 rmm_pool_size=rmm_pool_size, spill_memory_limit=spill_memory_limit,
                                 input_blocks=args.input_blocks, on_cluster=on_cluster)
                reports.setdefault("isolated", []).append({"num_partitions": npart, **rep})
            if "fused" in engines:
                print(tag)
                rep = run_engine("fused", in_base, args.splits, n_in_by_split, _time_fused,
                                 num_partitions=npart, num_gpus=num_gpus,
                                 rmm_pool_size=rmm_pool_size, spill_memory_limit=spill_memory_limit,
                                 presort=args.fused_presort, write_kwargs=fused_write_kwargs,
                                 out_dtype=args.out_dtype, input_blocks=args.input_blocks,
                                 on_cluster=on_cluster)
                reports.setdefault("fused", []).append({"num_partitions": npart, **rep})
    finally:
        ray.shutdown()

    # Pick best (by rows_per_s) across the partition sweep for the GPU engines.
    def _best(lst):
        ok = [r for r in lst if r.get("rows_per_s")]
        return max(ok, key=lambda r: r["rows_per_s"]) if ok else lst[0]

    final = {}
    if "cpu" in reports:
        final["cpu"] = reports["cpu"]
    for eng in ("isolated", "fused"):
        if eng in reports:
            best = dict(_best(reports[eng]))  # copy so embedding the sweep isn't circular
            best["sweep"] = reports[eng]
            final[eng] = best

    print("\n" + "=" * 78)
    print(f"GROUPBY+BUILD+WRITE SUMMARY [{args.dataset}]  CPUs={total_cpus} GPUs={num_gpus} "
          f"net={args.shuffle_net}")
    print("=" * 78)
    for eng in ("cpu", "isolated", "fused"):
        if eng in final:
            write_report(final[eng], results_dir, args.dataset, meta)

    cpu_rps = final.get("cpu", {}).get("rows_per_s")
    if cpu_rps:
        print(f"\n  CPU baseline: {cpu_rps:,} rows/s")
        for eng in ("isolated", "fused"):
            if eng in final and final[eng].get("rows_per_s"):
                rps = final[eng]["rows_per_s"]
                extra = (f" (num_partitions={final[eng].get('num_partitions')})"
                         if final[eng].get("num_partitions") else "")
                print(f"  best {eng.upper():8s}: {rps:,} rows/s{extra} -> {rps / cpu_rps:.2f}x vs CPU")


if __name__ == "__main__":
    main()
