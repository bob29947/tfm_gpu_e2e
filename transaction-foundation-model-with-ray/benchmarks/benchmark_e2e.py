# SPDX-License-Identifier: Apache-2.0
"""END-TO-END TFM sequence-prep benchmark: CPU vs isolated-GPU vs fused-GPU.

WHAT THIS MEASURES
------------------
The WHOLE sequence-prep pipeline as ONE natural wall-clock, from the raw
TabFormer parquet on NVMe to the final sequences parquet on NVMe:

    read -> tokenize -> groupby(uc_key) -> build_sequences -> write

This stitches the two half-benchmarks (``benchmark_read_tokenize.py`` +
``benchmark_groupby_write.py``) into a single timed pipeline. Unlike the back-half
benchmark, the read is **included** in the clock (this is a true end-to-end run).

ENGINES
-------
  * cpu      (natural, Ray defaults): one streamed execution
             ``read_parquet -> map_batches(cpu_tokenize_batch, pandas)
             -> groupby(uc_key).map_groups(build_sequences) -> write_parquet``.
             No tuning, no forced materialize -- Ray pipelines all stages.
  * isolated (GPU steps, non-fused): hybrid read+tokenize
             ``read_parquet -> map_batches(GPUTokenizer, cudf)`` then the isolated
             back half (GPU hash-shuffle -> GPU build_sequences map -> CPU write),
             each stage a separate operator with host Arrow blocks between them.
  * fused    (the two fused operators together): ``read_parquet_gpu`` (disk->VRAM
             read+tokenize) feeding the fused ``gpu_groupby_map_write`` (VRAM-
             resident shuffle + on-device build_sequences + GPU parquet write).

TIMING MODEL (one clock, natural)
---------------------------------
A single wall-clock from the raw NVMe read to the sequences NVMe write;
``rows_per_s = input_rows / e2e_s``. The fused/hybrid read uses fractional-GPU
actors (16 @ num_gpus=0.25 = all 4 GPUs) while the back half uses full-GPU shuffle
ranks (1/GPU = all 4 GPUs); they cannot hold the GPUs at once, so the front half
must finish and release the GPUs before the back half starts. That handoff is a
``materialize()`` -- the natural NB02 boundary (tokenizer output held in memory,
then consumed) -- and it stays INSIDE the timed region. Per-phase sub-times are
reported only where they fall out cleanly (fused: read_tokenize / backhalf;
isolated: read_tokenize / shuffle / build / write; cpu: total only, since it is
one fused streamed execution).

SCOPES (run both, report better)
--------------------------------
  * combined : read train+val+test as one job -> one sequences parquet.
  * train    : train.parquet only (the scope the partition counts were tuned on).
The tuned partition counts (esp. fused on a 24 GB L4) may OOM on the larger
combined input; run both and keep whichever rows/s is better.

TUNED KNOBS (reused, not re-tuned)
----------------------------------
  * read+tokenize (isolated-hybrid & fused): block=8388608, gpu_fraction=0.25
    (16 actors on 4 GPUs).
  * fused back half: --input-blocks 4 (=nranks), --num-partitions (4 local
    NVLink / 8 cloud L4), snappy default, int64.
  * isolated back half: --build-fraction 0.5, --num-partitions (8 local / 32
    cloud), --input-blocks 4.

DATA / CLOUD
------------
Raw splits under ``data/TabFormer/temporal_split_v3/`` (``--dataset v3``) locally,
or staged S3 -> per-node NVMe with ``--data-uri/--cache-dir/--read-source cache``
on a cluster (mirrors the half-benchmarks). Sequences are written to NVMe only.
Results (JSON) under ``benchmarks/benchmark_results/<dataset>/<subdir>/``.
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

DATASETS = {"v1": "temporal_split", "v3": "temporal_split_v3"}
SPLITS = ("train", "val", "test")
SCOPES = {
    "combined": list(SPLITS),
    "train": ["train"],
    "val": ["val"],
    "test": ["test"],
}

# Columns the tokenizer needs (original TabFormer names); every engine projects to
# these so the read is apples-to-apples.
TOKENIZER_COLUMNS = [
    "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
    "Merchant Name", "Merchant State", "Zip", "MCC", "Is Fraud?",
]

# The sequence corpus does not consume the fraud label; the user-range fused path
# keeps data on device and skips this column entirely.
SEQUENCE_TOKENIZER_COLUMNS = [c for c in TOKENIZER_COLUMNS if c != "Is Fraud?"]

# UCX transport selection for the rapidsmpf/UCXX shuffle (back half).
SHUFFLE_NET = {"nvlink": None, "cloud-like": "^cuda_ipc"}


def _raw_split_dir(dataset: str) -> Path:
    override = os.environ.get("TFM_SPLIT_DIR")
    return Path(override) if override else _PROJECT_DIR / "data" / "TabFormer" / DATASETS[dataset]


def _results_dir(dataset: str, subdir: str = None) -> Path:
    d = RESULTS_ROOT / dataset
    if subdir:
        d = d / subdir
    d.mkdir(parents=True, exist_ok=True)
    return d


def _out_dir(out_base: Path, engine: str, scope: str, output_layout: str = "benchmark") -> str:
    if output_layout == "notebook":
        return str(out_base / scope)
    return str(out_base / f"_e2e_out_{engine}" / scope)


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


def _resolve_read_parquet_gpu():
    import ray.data
    native = getattr(ray.data, "read_parquet_gpu", None)
    if native is None:
        raise RuntimeError(
            "ray.data.read_parquet_gpu is missing -- run on the worktree Ray "
            "3.0.0.dev0 (dev-symlinked ray/data).")
    return native


# --------------------------------------------------------------------------- #
# Front half (lazy): produce the flat tokenized dataset uc_key/ts/tok_00..11/label
# --------------------------------------------------------------------------- #
def _front_hybrid(paths, tok_batch, frac, conc):
    """read_parquet (host RAM) -> H2D -> GPU tokenize -> split to flat columns.

    ``tok_batch`` is the per-tokenize-call row count (the Arrow->cuDF conversion
    size), decoupled from the fused read block: the through-RAM hybrid path goes
    Arrow host block -> ``cudf.from_arrow_host``, which trips a CUDA invalid-arg
    error on very large batches (e.g. 8.4M rows) on smaller-VRAM GPUs (L4 24GB).
    A row-group-sized batch (1,048,576) is the safe, natural default; the fused
    ``read_parquet_gpu`` path is unaffected (it decodes straight into VRAM)."""
    import ray.data
    from ray.data import ActorPoolStrategy
    from src import ray_common as C
    from src.gpu_sequence import split_token_matrix
    from src.ray_tokenize import GPUTokenizer

    return (
        ray.data.read_parquet(paths, columns=TOKENIZER_COLUMNS)
        .map_batches(
            GPUTokenizer,
            fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
            batch_format="cudf",
            batch_size=tok_batch,
            compute=ActorPoolStrategy(size=conc),
            num_gpus=frac,
        )
        .map_batches(split_token_matrix, batch_format="numpy")
    )


def _front_fused(paths, block, frac, conc, cufile_policy, align_row_groups):
    """read_parquet_gpu (disk->VRAM read+tokenize) -> split to flat columns."""
    import ray.data
    from src import ray_common as C
    from src.gpu_sequence import split_token_matrix
    from src.ray_tokenize import GPUTokenizer

    read_gpu = _resolve_read_parquet_gpu()
    return read_gpu(
        paths,
        fn_constructor=GPUTokenizer,
        fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
        columns=TOKENIZER_COLUMNS,
        num_rows_per_block=block,
        align_to_row_groups=align_row_groups,
        num_gpus=frac,
        concurrency=conc,
        cufile_policy=cufile_policy,
    ).map_batches(split_token_matrix, batch_format="numpy")


def _handoff(ds_tok, input_blocks):
    """Materialize the front-half output into the object store (frees the GPU read
    actors so the back half can claim the GPUs) and -- for the GPU engines --
    coalesce to ``input_blocks`` (=nranks) large blocks to kill the shuffle rank's
    insert-feed idle. This handoff is the natural NB02 boundary and stays in-clock."""
    if input_blocks:
        ds_tok = ds_tok.repartition(input_blocks, shuffle=False)
    return ds_tok.materialize()


def _metadata_user_bounds(paths) -> tuple[int, int]:
    """Read Parquet footer stats to find the inclusive min/max User id."""
    import pyarrow.parquet as pq

    mins = []
    maxs = []
    for path in paths:
        pf = pq.ParquetFile(path)
        try:
            user_idx = pf.schema.names.index("User")
        except ValueError as exc:
            raise RuntimeError(f"{path} has no User column") from exc
        for rg_idx in range(pf.metadata.num_row_groups):
            stats = pf.metadata.row_group(rg_idx).column(user_idx).statistics
            if stats is None or stats.min is None or stats.max is None:
                raise RuntimeError(
                    f"{path} row group {rg_idx} is missing User min/max stats"
                )
            mins.append(int(stats.min))
            maxs.append(int(stats.max))
    if not mins:
        raise RuntimeError("No parquet row groups found while deriving User ranges")
    return min(mins), max(maxs)


def _user_partition_ranges(paths, num_partitions: int):
    """Split the observed User id span into near-even half-open ranges."""
    import math

    if num_partitions <= 0:
        raise ValueError(f"num_partitions must be > 0, got {num_partitions}")
    user_min, user_max = _metadata_user_bounds(paths)
    total_users = user_max - user_min + 1
    step = max(1, math.ceil(total_users / num_partitions))
    ranges = []
    part_id = 0
    lo = user_min
    while lo <= user_max:
        hi = min(user_max + 1, lo + step)
        ranges.append((int(lo), int(hi), int(part_id)))
        lo = hi
        part_id += 1
    return ranges


def _assign_ranges_to_workers(ranges, num_workers: int):
    """Chunk contiguous user ranges across full-GPU workers."""
    num_workers = max(1, num_workers)
    groups = []
    for worker_idx in range(num_workers):
        start = worker_idx * len(ranges) // num_workers
        end = (worker_idx + 1) * len(ranges) // num_workers
        if start < end:
            groups.append(ranges[start:end])
    return groups


# --------------------------------------------------------------------------- #
# Engines (each times one scope; clock = raw read -> sequences write)
# --------------------------------------------------------------------------- #
def _time_cpu(paths, out_dir, n_in, *, default_shuffle_strategy=None, on_cluster=False, **_):
    import ray.data
    from ray.data.context import DataContext
    from src import ray_common as C
    from src.cpu_tokenize import cpu_tokenize_batch, build_sequences

    if default_shuffle_strategy is not None:
        DataContext.get_current()._shuffle_strategy = default_shuffle_strategy
    _reset_out_dir(out_dir, on_cluster)

    # One streamed execution: read -> tokenize -> groupby -> build -> write.
    t0 = time.time()
    (
        ray.data.read_parquet(paths, columns=TOKENIZER_COLUMNS)
        .map_batches(cpu_tokenize_batch,
                     fn_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
                     batch_format="pandas")
        .groupby("uc_key")
        .map_groups(partial(build_sequences, seq_length=C.SEQ_LENGTH,
                            chunk_size=C.SEQ_CHUNK_SIZE),
                    batch_format="numpy")
        .write_parquet(out_dir)
    )
    e2e = time.time() - t0
    n_out = _count_out_rows(out_dir, on_cluster)
    return {"in_rows": n_in, "out_seqs": n_out, "e2e_s": round(e2e, 3),
            "rows_per_s": round(n_in / e2e) if e2e > 0 else None,
            "timed": "read+tokenize+groupby+build+write (one streamed execution)"}


def _time_isolated(paths, out_dir, n_in, *, hybrid_batch, frac, conc, num_partitions,
                   num_gpus, build_fraction, build_concurrency, rmm_pool_size,
                   spill_memory_limit, input_blocks, on_cluster=False, **_):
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

    t0 = time.time()
    # Front half: hybrid read+tokenize, then materialize handoff (frees GPU actors).
    src = _handoff(_front_hybrid(paths, hybrid_batch, frac, conc), input_blocks)
    t_mid = time.time()

    # Back half (staged): GPU hash-shuffle -> GPU build map -> CPU write.
    shuffled = src.repartition(num_partitions, keys="uc_key", sort=True).materialize()
    t_shuf = time.time()
    built = shuffled._map_batches_without_batch_size_validation(
        GPUSequenceBuilder, batch_size=None,
        compute=ActorPoolStrategy(size=build_concurrency), batch_format="cudf",
        zero_copy_batch=True, fn_args=None, fn_kwargs=None, fn_constructor_args=None,
        fn_constructor_kwargs={"seq_length": C.SEQ_LENGTH, "chunk_size": C.SEQ_CHUNK_SIZE},
        num_cpus=None, num_gpus=build_fraction, memory=None, concurrency=None,
        udf_modifying_row_count=True, ray_remote_args_fn=None,
    ).materialize()
    t_build = time.time()
    built.write_parquet(out_dir)
    t_write = time.time()

    e2e = t_write - t0
    return {"in_rows": n_in, "out_seqs": built.count(), "e2e_s": round(e2e, 3),
            "rows_per_s": round(n_in / e2e) if e2e > 0 else None,
            "read_tokenize_s": round(t_mid - t0, 3),
            "shuffle_s": round(t_shuf - t_mid, 3),
            "build_s": round(t_build - t_shuf, 3),
            "write_s": round(t_write - t_build, 3),
            "num_partitions": num_partitions, "build_fraction": build_fraction,
            "build_concurrency": build_concurrency, "input_blocks": input_blocks,
            "hybrid_batch": hybrid_batch,
            "timed": "read+tokenize -> shuffle -> build -> write (one clock)"}


def _time_fused(paths, out_dir, n_in, *, block, frac, conc, cufile_policy,
                align_row_groups, num_partitions, num_gpus, rmm_pool_size,
                spill_memory_limit, input_blocks, presort, write_kwargs,
                out_dtype, on_cluster=False, **_):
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

    t0 = time.time()
    # Front half: fused disk->VRAM read+tokenize, then materialize handoff.
    src = _handoff(_front_fused(paths, block, frac, conc, cufile_policy,
                                align_row_groups), input_blocks)
    t_mid = time.time()

    # Back half: fused VRAM-resident shuffle + on-device build + GPU parquet write.
    res = gpu_groupby_map_write(
        src, "uc_key",
        transform_fn=partial(build_sequences_gpu, seq_length=C.SEQ_LENGTH,
                             chunk_size=C.SEQ_CHUNK_SIZE, out_dtype=out_dtype),
        output_path=out_dir, num_partitions=num_partitions, should_sort=presort,
        write_kwargs=write_kwargs,
    ).materialize()
    e2e = time.time() - t0
    n_out = int(sum(r["num_rows"] for r in res.take_all()))
    return {"in_rows": n_in, "out_seqs": n_out, "e2e_s": round(e2e, 3),
            "rows_per_s": round(n_in / e2e) if e2e > 0 else None,
            "read_tokenize_s": round(t_mid - t0, 3),
            "backhalf_s": round(e2e - (t_mid - t0), 3),
            "num_partitions": num_partitions, "input_blocks": input_blocks,
            "presort": presort, "write_kwargs": write_kwargs, "out_dtype": out_dtype,
            "timed": "read+tokenize -> fused shuffle+build+write (one clock)"}


def _resolve_user_range_plan(paths, num_partitions: int) -> dict:
    paths = list(paths)
    columns = SEQUENCE_TOKENIZER_COLUMNS
    ranges = _user_partition_ranges(paths, num_partitions)
    return {
        "paths": list(paths),
        "ranges": ranges,
        "columns": columns,
    }


def _start_user_range_workers(plan: dict, *, num_gpus, cufile_policy,
                              write_kwargs, out_dtype,
                              prepare_original_in_worker=False,
                              tensor_output=False):
    import ray

    from src.gpu_user_range_e2e import GPUUserRangeE2EWorker

    ranges = plan["ranges"]
    worker_ranges = _assign_ranges_to_workers(ranges, num_gpus)

    t_setup0 = time.time()
    workers = [
        GPUUserRangeE2EWorker.options(scheduling_strategy="SPREAD").remote(
            cufile_policy=cufile_policy,
            out_dtype=out_dtype,
            write_kwargs=write_kwargs,
            prepare_original_in_worker=prepare_original_in_worker,
            tensor_output=tensor_output,
        )
        for _ in worker_ranges
    ]
    ray.get([w.ready.remote() for w in workers])
    setup_s = time.time() - t_setup0
    return workers, worker_ranges, setup_s


def _record_user_range_result(actor_stats, e2e, n_in, plan, worker_ranges, *,
                              setup_s, write_kwargs, out_dtype,
                              prepare_original_in_worker=False,
                              tensor_output=False):
    ranges = plan["ranges"]

    n_seen = sum(s["in_rows"] for s in actor_stats)
    if n_seen != n_in:
        raise RuntimeError(
            f"user-range fused path read {n_seen:,} rows, expected {n_in:,}"
        )
    n_out = sum(s["out_seqs"] for s in actor_stats)
    read_tokenize_s = max((s["read_tokenize_s"] for s in actor_stats), default=0)
    build_s = max((s["build_s"] for s in actor_stats), default=0)
    write_s = max((s["write_s"] for s in actor_stats), default=0)
    prepare_s = max((s.get("prepare_s", 0) for s in actor_stats), default=0)
    max_actor_s = max((s["actor_s"] for s in actor_stats), default=0)

    return {"in_rows": n_in, "out_seqs": n_out, "e2e_s": round(e2e, 3),
            "rows_per_s": round(n_in / e2e) if e2e > 0 else None,
            "read_tokenize_s": read_tokenize_s,
            "prepare_s": prepare_s,
            "build_s": build_s,
            "write_s": write_s,
            "max_actor_s": max_actor_s,
            "setup_s": round(setup_s, 3),
            "num_partitions": len(ranges), "num_workers": len(worker_ranges),
            "prepare_original_in_worker": prepare_original_in_worker,
            "tensor_output": tensor_output,
            "user_ranges": [{"lo": lo, "hi": hi, "partition": pid}
                            for lo, hi, pid in ranges],
            "actor_stats": actor_stats,
            "write_kwargs": write_kwargs, "out_dtype": out_dtype,
            "strategy": "user-range",
            "timed": "read+tokenize+build+write in full-GPU user-range actors"}


def _run_user_range_plan(workers, worker_ranges, plan, out_dir, n_in, *,
                         setup_s, write_kwargs, out_dtype,
                         prepare_original_in_worker=False,
                         tensor_output=False, on_cluster=False):
    import ray

    if len(worker_ranges) != len(workers):
        raise RuntimeError(
            f"user-range plan needs {len(worker_ranges)} workers, "
            f"but {len(workers)} actors are available"
        )

    _reset_out_dir(out_dir, on_cluster)
    t0 = time.time()
    refs = [
        w.run.remote(
            paths=plan["paths"],
            user_ranges=rs,
            out_dir=out_dir,
            columns=plan["columns"],
        )
        for w, rs in zip(workers, worker_ranges)
    ]
    actor_stats = ray.get(refs)
    e2e = time.time() - t0
    return _record_user_range_result(
        actor_stats, e2e, n_in, plan, worker_ranges, setup_s=setup_s,
        write_kwargs=write_kwargs, out_dtype=out_dtype,
        prepare_original_in_worker=prepare_original_in_worker,
        tensor_output=tensor_output,
    )


def _time_fused_user_range(paths, out_dir, n_in, *, cufile_policy,
                           num_partitions, num_gpus, write_kwargs, out_dtype,
                           prepare_original_in_worker=False,
                           tensor_output=False,
                           on_cluster=False, **_):
    plan = _resolve_user_range_plan(paths, num_partitions)
    workers, worker_ranges, setup_s = _start_user_range_workers(
        plan, num_gpus=num_gpus, cufile_policy=cufile_policy,
        write_kwargs=write_kwargs, out_dtype=out_dtype,
        prepare_original_in_worker=prepare_original_in_worker,
        tensor_output=tensor_output,
    )
    return _run_user_range_plan(
        workers, worker_ranges, plan, out_dir, n_in, setup_s=setup_s,
        write_kwargs=write_kwargs, out_dtype=out_dtype,
        prepare_original_in_worker=prepare_original_in_worker,
        tensor_output=tensor_output, on_cluster=on_cluster,
    )


# --------------------------------------------------------------------------- #
def run_engine(engine: str, runner, scopes, make_paths, out_base, n_in_by_scope,
               sweep_partitions, output_layout="benchmark", **kw) -> dict:
    """Run ``engine`` over each scope. For the GPU engines, sweep num_partitions and
    keep the best (rows/s) per scope; cpu ignores partitions."""
    print(f"\n=== {engine.upper()} end-to-end ===")
    results = []
    for scope in scopes:
        paths = make_paths(SCOPES[scope])
        out_dir = _out_dir(out_base, engine, scope, output_layout)
        n_in = n_in_by_scope[scope]
        partitions = sweep_partitions if engine in ("isolated", "fused") else [None]
        cfgs = []
        for npart in partitions:
            try:
                rec = runner(paths, out_dir, n_in, num_partitions=npart, **kw)
            except Exception as e:
                rec = {"num_partitions": npart, "in_rows": n_in, "out_seqs": None,
                       "e2e_s": None, "rows_per_s": None,
                       "error": f"{type(e).__name__}: {e}"[:400]}
                print(f"[{scope:8s} p={npart}] FAILED: {rec['error']}")
                cfgs.append(rec)
                continue
            stage = ""
            if "shuffle_s" in rec:
                stage = (f"  [rt {rec['read_tokenize_s']:.1f} | shuf {rec['shuffle_s']:.1f} "
                         f"| build {rec['build_s']:.1f} | write {rec['write_s']:.1f}]")
            elif "backhalf_s" in rec:
                stage = f"  [rt {rec['read_tokenize_s']:.1f} | back {rec['backhalf_s']:.1f}]"
            elif "max_actor_s" in rec:
                setup = (
                    f"setup {rec['setup_s']:.1f} | "
                    if "setup_s" in rec else ""
                )
                prep = (
                    f"prep {rec['prepare_s']:.1f} | "
                    if rec.get("prepare_s") else ""
                )
                stage = (f"  [{setup}rt {rec['read_tokenize_s']:.1f} | {prep}build {rec['build_s']:.1f} "
                         f"| write {rec['write_s']:.1f} | actor {rec['max_actor_s']:.1f}]")
            ptag = f" p={npart}" if npart is not None else ""
            print(f"[{scope:8s}{ptag}] in={rec['in_rows']:>12,} seqs={rec['out_seqs'] or 0:>10,} | "
                  f"e2e {rec['e2e_s']:7.1f}s ({(rec['rows_per_s'] or 0):>10,} rows/s){stage}")
            cfgs.append(rec)
        ok = [c for c in cfgs if c.get("rows_per_s")]
        best = max(ok, key=lambda c: c["rows_per_s"]) if ok else cfgs[0]
        entry = dict(best)
        entry["scope"] = scope
        if len(cfgs) > 1:
            entry["partition_sweep"] = cfgs
        results.append(entry)
    return {"engine": engine, "results": results}


def run_fused_user_range_reused(scopes, make_paths, out_base, n_in_by_scope,
                                sweep_partitions, output_layout="benchmark",
                                **kw) -> dict:
    """Run split scopes through one warm user-range actor pool."""
    if len(sweep_partitions) != 1:
        raise ValueError("--reuse-user-range-actors requires one --num-partitions value")
    num_partitions = sweep_partitions[0]

    print("\n=== FUSED end-to-end (reused user-range actors) ===")
    first_scope = scopes[0]
    first_plan = _resolve_user_range_plan(
        make_paths(SCOPES[first_scope]),
        num_partitions,
    )
    workers, first_worker_ranges, setup_s = _start_user_range_workers(
        first_plan,
        num_gpus=kw["num_gpus"],
        cufile_policy=kw["cufile_policy"],
        write_kwargs=kw["write_kwargs"],
        out_dtype=kw["out_dtype"],
        prepare_original_in_worker=kw.get("prepare_original_in_worker", False),
        tensor_output=kw.get("tensor_output", False),
    )
    print(f"  shared actor setup: {setup_s:.3f}s ({len(workers)} workers)")

    results = []
    for scope in scopes:
        if scope == first_scope:
            plan = first_plan
            worker_ranges = first_worker_ranges
        else:
            plan = _resolve_user_range_plan(
                make_paths(SCOPES[scope]),
                num_partitions,
            )
            worker_ranges = _assign_ranges_to_workers(plan["ranges"], len(workers))
        out_dir = _out_dir(out_base, "fused", scope, output_layout)
        rec = _run_user_range_plan(
            workers, worker_ranges, plan, out_dir, n_in_by_scope[scope],
            setup_s=0.0,
            write_kwargs=kw["write_kwargs"],
            out_dtype=kw["out_dtype"],
            prepare_original_in_worker=kw.get("prepare_original_in_worker", False),
            tensor_output=kw.get("tensor_output", False),
            on_cluster=kw.get("on_cluster", False),
        )
        rec["scope"] = scope
        rec["actor_reuse"] = True
        rec["shared_setup_s"] = round(setup_s, 3)
        prep = f"prep {rec['prepare_s']:.1f} | " if rec.get("prepare_s") else ""
        stage = (f"  [rt {rec['read_tokenize_s']:.1f} | {prep}build {rec['build_s']:.1f} "
                 f"| write {rec['write_s']:.1f} | actor {rec['max_actor_s']:.1f}]")
        print(f"[{scope:8s} p={num_partitions}] in={rec['in_rows']:>12,} "
              f"seqs={rec['out_seqs']:>10,} | e2e {rec['e2e_s']:7.1f}s "
              f"({rec['rows_per_s']:>10,} rows/s){stage}")
        results.append(rec)

    total_rows = sum(r["in_rows"] for r in results)
    total_seqs = sum(r["out_seqs"] for r in results)
    total_e2e_s = sum(r["e2e_s"] for r in results)
    setup_plus_e2e_s = setup_s + total_e2e_s
    rows_per_s_including_setup = (
        round(total_rows / setup_plus_e2e_s)
        if setup_plus_e2e_s > 0 else None
    )
    print(f"[splits total] in={total_rows:>12,} seqs={total_seqs:>10,} | "
          f"shared setup {setup_s:.1f}s + e2e {total_e2e_s:.1f}s = "
          f"{setup_plus_e2e_s:.1f}s "
          f"({rows_per_s_including_setup or 0:>10,} rows/s incl setup)")
    return {
        "engine": "fused",
        "actor_reuse": True,
        "shared_setup_s": round(setup_s, 3),
        "total_rows": total_rows,
        "total_out_seqs": total_seqs,
        "total_e2e_s": round(total_e2e_s, 3),
        "setup_plus_e2e_s": round(setup_plus_e2e_s, 3),
        "rows_per_s_including_shared_setup": rows_per_s_including_setup,
        "results": results,
    }


def write_report(report: dict, results_dir: Path, dataset: str, meta: dict) -> Path:
    import ray
    import ray.data
    engine = report["engine"]
    out = {"engine": engine, "dataset": dataset,
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "ray_version": ray.__version__,
           "ray_data_path": os.path.realpath(ray.data.__file__), **meta, **report}
    path = results_dir / f"e2e_benchmark_{engine}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"  JSON -> {path}")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end TFM sequence-prep CPU/isolated/fused benchmark.")
    p.add_argument("--engine", choices=["cpu", "isolated", "fused", "all"], default="all")
    p.add_argument("--dataset", choices=list(DATASETS), default="v3")
    p.add_argument("--scope", choices=["combined", "train", "val", "test", "both", "splits"],
                   default="both")
    p.add_argument("--num-cpus", type=int, default=64)
    p.add_argument("--num-gpus", type=int, default=4)
    # read+tokenize tuned knobs (isolated-hybrid & fused)
    p.add_argument("--read-block", type=int, default=8388608)
    p.add_argument("--read-gpu-fraction", type=float, default=0.25)
    p.add_argument("--read-concurrency", type=int, default=None,
                   help="#read/tokenize actors (default num_gpus/read_gpu_fraction).")
    p.add_argument("--hybrid-batch", type=int, default=1048576,
                   help="isolated/hybrid: per-tokenize Arrow->cuDF batch rows (row-group "
                        "sized; decoupled from --read-block, which is the fused VRAM read).")
    p.add_argument("--cufile-policy", default="KVIKIO")
    p.add_argument("--no-align-row-groups", action="store_true",
                   help="fused read: do NOT snap blocks to whole parquet row groups.")
    # back-half tuned knobs
    p.add_argument("--num-partitions", type=int, nargs="+", default=[8],
                   help="hash-partition count(s) for the GPU engines (sweep; best kept).")
    p.add_argument("--build-fraction", type=float, default=0.5,
                   help="isolated: GPU fraction per build_sequences actor.")
    p.add_argument("--build-concurrency", type=int, default=None)
    p.add_argument("--input-blocks", type=int, default=4,
                   help="GPU engines: coalesce the tokenized handoff into N blocks (=nranks).")
    p.add_argument("--rmm-pool-size", default="auto")
    p.add_argument("--spill-memory-limit", default="auto")
    p.add_argument("--write-compression", default="default",
                   choices=["default", "snappy", "zstd", "none"])
    p.add_argument("--row-group-size-rows", type=int, default=None)
    p.add_argument("--fused-presort", action="store_true")
    p.add_argument("--fused-groupby-strategy", choices=["shuffle", "user-range"],
                   default="shuffle",
                   help="fused engine strategy: global GPU hash shuffle, or a "
                        "TabFormer user-range fast path that avoids the shuffle.")
    p.add_argument("--prepare-original-in-worker", action="store_true",
                   help="user-range fused only: read original split parquet and do "
                        "the prepared-code projection/sort inside the timed GPU "
                        "worker before sequence assembly.")
    p.add_argument("--reuse-user-range-actors", action="store_true",
                   help="user-range fused only: start the GPU actor pool once and "
                        "reuse it across all requested scopes, reporting shared "
                        "setup separately from each split clock.")
    p.add_argument("--out-dtype", choices=["int64", "int32", "int16"], default="int64")
    p.add_argument("--shuffle-net", choices=list(SHUFFLE_NET), default="nvlink")
    # cloud / IO
    p.add_argument("--ray-address", default=None)
    p.add_argument("--data-uri", default=None,
                   help="S3 prefix holding {split}.parquet (e.g. s3://bucket/temporal_split_v3).")
    p.add_argument("--cache-dir", default=None,
                   help="local NVMe dir; with --data-uri sync S3->NVMe on every node and read there.")
    p.add_argument("--read-source", choices=["cache", "local"], default=None)
    p.add_argument("--out-dir", default=None,
                   help="NVMe base dir for the written sequences (default: cache-dir or local scratch).")
    p.add_argument("--output-layout", choices=["benchmark", "notebook"], default="benchmark",
                   help="benchmark -> <out>/_e2e_out_<engine>/<scope>; notebook -> "
                        "<out>/{train,val,test}, matching NB02/NB03 handoff.")
    p.add_argument("--results-subdir", default=None)
    p.add_argument("--instance-type", default=None)
    args = p.parse_args()

    def _parse_mem(v):
        if v in (None, "None", "none"):
            return None
        return "auto" if v == "auto" else int(v)

    rmm_pool_size = _parse_mem(args.rmm_pool_size)
    spill_memory_limit = _parse_mem(args.spill_memory_limit)
    read_conc = args.read_concurrency or max(1, int(round(args.num_gpus / args.read_gpu_fraction)))
    build_conc = args.build_concurrency or max(1, int(round(args.num_gpus / args.build_fraction)))

    fused_write_kwargs = {}
    if args.write_compression != "default":
        fused_write_kwargs["compression"] = None if args.write_compression == "none" else args.write_compression
    if args.row_group_size_rows is not None:
        fused_write_kwargs["row_group_size_rows"] = args.row_group_size_rows
    fused_write_kwargs = fused_write_kwargs or None

    if args.scope == "both":
        scopes = ["combined", "train"]
    elif args.scope == "splits":
        scopes = ["train", "val", "test"]
    else:
        scopes = [args.scope]
    engines = ["cpu", "isolated", "fused"] if args.engine == "all" else [args.engine]
    want_gpu = any(e in engines for e in ("isolated", "fused"))
    if args.fused_groupby_strategy == "user-range" and engines != ["fused"]:
        raise SystemExit(
            "--fused-groupby-strategy user-range requires --engine fused"
        )
    if args.prepare_original_in_worker and (
        engines != ["fused"] or args.fused_groupby_strategy != "user-range"
    ):
        raise SystemExit(
            "--prepare-original-in-worker requires "
            "--engine fused --fused-groupby-strategy user-range"
        )
    if args.fused_groupby_strategy == "user-range" and not args.prepare_original_in_worker:
        raise SystemExit(
            "--fused-groupby-strategy user-range requires "
            "--prepare-original-in-worker so the original parquet conversion is timed"
        )
    if args.reuse_user_range_actors:
        if engines != ["fused"] or args.fused_groupby_strategy != "user-range":
            raise SystemExit(
                "--reuse-user-range-actors requires "
                "--engine fused --fused-groupby-strategy user-range"
            )
        if len(args.num_partitions) != 1:
            raise SystemExit(
                "--reuse-user-range-actors requires exactly one "
                "--num-partitions value"
            )
    if args.output_layout == "notebook" and engines != ["fused"]:
        raise SystemExit("--output-layout notebook is only supported with --engine fused")
    read_source = args.read_source or ("cache" if args.cache_dir else "local")
    if read_source == "cache" and not (args.data_uri and args.cache_dir):
        raise SystemExit("--read-source cache requires --data-uri and --cache-dir")

    results_dir = _results_dir(args.dataset, args.results_subdir)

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
        Path(args.cache_dir) / "tfm_e2e_out" if (read_source == "cache" and args.cache_dir)
        else in_base / "_e2e_scratch")
    out_base.mkdir(parents=True, exist_ok=True)

    print("\n=== collecting cluster environment ===")
    from src.cloud_utils import collect_cluster_env
    environment = collect_cluster_env()
    if args.instance_type and not environment.get("instance_types"):
        environment["instance_types"] = [args.instance_type]
    print(f"  nodes={environment['num_nodes']} instance_types={environment['instance_types']} "
          f"gpu={environment['gpu_model']} cpus={total_cpus} gpus={total_gpus} "
          f"shuffle_net={args.shuffle_net}")

    # Input row counts per scope (outside the clock).
    n_in_by_scope = {sc: ray.data.read_parquet(make_paths(SCOPES[sc])).count() for sc in scopes}

    active_columns = (
        SEQUENCE_TOKENIZER_COLUMNS
        if args.fused_groupby_strategy == "user-range"
        else TOKENIZER_COLUMNS
    )
    meta = {"num_cpus": total_cpus, "num_gpus": total_gpus, "num_gpus_shuffle": num_gpus,
            "scopes": scopes, "shuffle_net": args.shuffle_net, "ucx_tls": ucx_tls,
            "columns": active_columns,
            "read_block": args.read_block, "read_gpu_fraction": args.read_gpu_fraction,
            "read_concurrency": read_conc, "input_blocks": args.input_blocks,
            "fused_groupby_strategy": args.fused_groupby_strategy,
            "prepare_original_in_worker": args.prepare_original_in_worker,
            "reuse_user_range_actors": args.reuse_user_range_actors,
            "output_layout": args.output_layout,
            "hybrid_batch": args.hybrid_batch,
            "build_fraction": args.build_fraction, "build_concurrency": build_conc,
            "rmm_pool_size": args.rmm_pool_size, "spill_memory_limit": args.spill_memory_limit,
            "out_base": str(out_base),
            "read": {"source": read_label, "read_source": read_source,
                     "data_uri": args.data_uri, "cache_dir": args.cache_dir,
                     "cache_stats": cache_meta},
            "instance_type": (environment["instance_types"][0]
                              if environment.get("instance_types") else args.instance_type),
            "environment": environment}

    common = dict(on_cluster=on_cluster)
    gpu_common = dict(block=args.read_block, frac=args.read_gpu_fraction, conc=read_conc,
                      num_gpus=num_gpus, input_blocks=args.input_blocks,
                      rmm_pool_size=rmm_pool_size, spill_memory_limit=spill_memory_limit, **common)

    reports = {}
    try:
        if "cpu" in engines:
            reports["cpu"] = run_engine(
                "cpu", _time_cpu, scopes, make_paths, out_base, n_in_by_scope, [None],
                output_layout=args.output_layout,
                default_shuffle_strategy=default_shuffle_strategy, **common)
        if "isolated" in engines:
            reports["isolated"] = run_engine(
                "isolated", _time_isolated, scopes, make_paths, out_base, n_in_by_scope,
                args.num_partitions, hybrid_batch=args.hybrid_batch,
                output_layout=args.output_layout,
                build_fraction=args.build_fraction,
                build_concurrency=build_conc, **gpu_common)
        if "fused" in engines:
            fused_runner = (
                _time_fused_user_range
                if args.fused_groupby_strategy == "user-range"
                else _time_fused
            )
            if args.reuse_user_range_actors:
                reports["fused"] = run_fused_user_range_reused(
                    scopes, make_paths, out_base, n_in_by_scope,
                    args.num_partitions, cufile_policy=args.cufile_policy,
                    write_kwargs=fused_write_kwargs, out_dtype=args.out_dtype,
                    prepare_original_in_worker=args.prepare_original_in_worker,
                    tensor_output=(args.output_layout == "notebook"),
                    output_layout=args.output_layout, **gpu_common)
            else:
                reports["fused"] = run_engine(
                    "fused", fused_runner, scopes, make_paths, out_base, n_in_by_scope,
                    args.num_partitions, cufile_policy=args.cufile_policy,
                    align_row_groups=not args.no_align_row_groups,
                    presort=args.fused_presort,
                    write_kwargs=fused_write_kwargs, out_dtype=args.out_dtype,
                    prepare_original_in_worker=args.prepare_original_in_worker,
                    tensor_output=(args.output_layout == "notebook"),
                    output_layout=args.output_layout, **gpu_common)
    finally:
        ray.shutdown()

    print("\n" + "=" * 78)
    print(f"END-TO-END SUMMARY [{args.dataset}]  CPUs={total_cpus} GPUs={num_gpus} "
          f"net={args.shuffle_net}  read={read_label}")
    print("=" * 78)
    for eng in ("cpu", "isolated", "fused"):
        if eng in reports:
            write_report(reports[eng], results_dir, args.dataset, meta)

    # Speedup vs CPU per scope (prefer fresh CPU report, else saved JSON).
    def _scope_rps(rep, scope):
        for r in rep.get("results", []):
            if r.get("scope") == scope:
                return r.get("rows_per_s")
        return None

    cpu_rep = reports.get("cpu")
    if not cpu_rep:
        cpu_json = results_dir / "e2e_benchmark_cpu.json"
        if cpu_json.exists():
            cpu_rep = json.loads(cpu_json.read_text())
    for scope in scopes:
        cpu_rps = _scope_rps(cpu_rep, scope) if cpu_rep else None
        print(f"\n  [{scope}] CPU baseline: {cpu_rps:,} rows/s" if cpu_rps else f"\n  [{scope}]")
        for eng in ("isolated", "fused"):
            if eng in reports:
                rps = _scope_rps(reports[eng], scope)
                if rps:
                    vs = f" -> {rps / cpu_rps:.2f}x vs CPU" if cpu_rps else ""
                    print(f"    {eng:8s}: {rps:,} rows/s{vs}")


if __name__ == "__main__":
    main()
