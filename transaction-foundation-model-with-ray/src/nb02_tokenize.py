# SPDX-License-Identifier: Apache-2.0
"""Fast NB02 train/val/test tokenized-corpus writer.

This module exposes the production-shaped wrapper around the GPU user-range
pipeline used by the e2e benchmark. The contract is intentionally the notebook
contract: read the raw train/val/test parquet splits and write
``tokenized/{train,val,test}`` parquet directories containing only ``input_ids``.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import ray_common as C

SPLITS: Tuple[str, ...] = ("train", "val", "test")

# Original TabFormer columns required to build the sequence corpus. The fraud
# label is not consumed by NB03 pretraining, so the fast path does not read it.
SEQUENCE_TOKENIZER_COLUMNS: Tuple[str, ...] = (
    "User",
    "Card",
    "Year",
    "Month",
    "Day",
    "Time",
    "Amount",
    "Use Chip",
    "Merchant Name",
    "Merchant State",
    "Zip",
    "MCC",
)

UserRange = Tuple[int, int, int]


def _split_paths(split_dir: Path, split: str) -> List[str]:
    """Resolve a split to one or more parquet paths.

    Newer local benchmark data uses ``train.parquet`` files. Older notebook runs
    may have split directories (``train/`` with parquet part files). Supporting
    both keeps the NB02 interface stable.
    """
    file_path = split_dir / f"{split}.parquet"
    if file_path.exists():
        return [str(file_path)]

    dir_path = split_dir / split
    if dir_path.is_file():
        return [str(dir_path)]
    if dir_path.is_dir():
        paths = sorted(str(p) for p in dir_path.rglob("*.parquet"))
        if paths:
            return paths

    raise FileNotFoundError(
        f"Could not find parquet for split {split!r} under {split_dir}. "
        f"Expected {file_path} or parquet files below {dir_path}."
    )


def _parquet_rows(paths: Sequence[str]) -> int:
    import pyarrow.parquet as pq

    return int(sum(pq.ParquetFile(path).metadata.num_rows for path in paths))


def _metadata_user_bounds(paths: Sequence[str]) -> Tuple[int, int]:
    """Read Parquet footer stats to find inclusive min/max User id."""
    import pyarrow.parquet as pq

    mins: List[int] = []
    maxs: List[int] = []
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


def _user_partition_ranges(
    paths: Sequence[str],
    num_partitions: int,
) -> List[UserRange]:
    if num_partitions <= 0:
        raise ValueError(f"num_partitions must be > 0, got {num_partitions}")

    user_min, user_max = _metadata_user_bounds(paths)
    total_users = user_max - user_min + 1
    step = max(1, math.ceil(total_users / num_partitions))
    ranges: List[UserRange] = []
    part_id = 0
    lo = user_min
    while lo <= user_max:
        hi = min(user_max + 1, lo + step)
        ranges.append((int(lo), int(hi), int(part_id)))
        lo = hi
        part_id += 1
    return ranges


def _assign_ranges_to_workers(
    ranges: Sequence[UserRange],
    num_workers: int,
) -> List[List[UserRange]]:
    num_workers = max(1, num_workers)
    groups: List[List[UserRange]] = []
    for worker_idx in range(num_workers):
        start = worker_idx * len(ranges) // num_workers
        end = (worker_idx + 1) * len(ranges) // num_workers
        if start < end:
            groups.append(list(ranges[start:end]))
    return groups


def _count_output_rows(path: Path) -> int:
    import ray.data

    return int(ray.data.read_parquet(str(path)).count())


def _has_parquet_output(path: Path) -> bool:
    return path.exists() and any(path.rglob("*.parquet"))


def _reset_output_dir(path: Path, *, reset_all_nodes: bool = False) -> None:
    if reset_all_nodes:
        from .cloud_utils import reset_dir_all_nodes

        reset_dir_all_nodes(str(path))
        return
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _make_plan(paths: Sequence[str], num_partitions: int) -> Dict[str, Any]:
    return {
        "paths": list(paths),
        "ranges": _user_partition_ranges(paths, num_partitions),
        "columns": list(SEQUENCE_TOKENIZER_COLUMNS),
    }


def _start_workers(
    *,
    num_gpus: int,
    cufile_policy: Optional[str],
    write_kwargs: Optional[Mapping[str, Any]],
    out_dtype: str,
    tensor_output: bool,
    runtime_env: Optional[Mapping[str, Any]],
):
    import ray

    from .gpu_user_range_e2e import GPUUserRangeE2EWorker

    t0 = time.time()
    opts: Dict[str, Any] = {"scheduling_strategy": "SPREAD"}
    if runtime_env is not None:
        opts["runtime_env"] = dict(runtime_env)
    workers = [
        GPUUserRangeE2EWorker.options(**opts).remote(
            cufile_policy=cufile_policy,
            out_dtype=out_dtype,
            write_kwargs=dict(write_kwargs or {}),
            prepare_original_in_worker=True,
            tensor_output=tensor_output,
        )
        for _ in range(num_gpus)
    ]
    ray.get([w.ready.remote() for w in workers])
    return workers, time.time() - t0


def _run_split_plan(
    *,
    workers,
    plan: Mapping[str, Any],
    out_dir: Path,
    n_in: int,
    num_workers: int,
    write_kwargs: Optional[Mapping[str, Any]],
    out_dtype: str,
    setup_s: float,
    tensor_output: bool,
    reset_all_nodes: bool,
) -> Dict[str, Any]:
    import ray

    worker_ranges = _assign_ranges_to_workers(plan["ranges"], num_workers)
    active_workers = list(workers[: len(worker_ranges)])
    if len(worker_ranges) != len(active_workers):
        raise RuntimeError(
            f"user-range plan needs {len(worker_ranges)} workers, "
            f"but {len(active_workers)} actors are available"
        )

    _reset_output_dir(out_dir, reset_all_nodes=reset_all_nodes)
    t0 = time.time()
    refs = [
        worker.run.remote(
            paths=plan["paths"],
            user_ranges=ranges,
            out_dir=str(out_dir),
            columns=plan["columns"],
        )
        for worker, ranges in zip(active_workers, worker_ranges)
    ]
    actor_stats = ray.get(refs)
    e2e_s = time.time() - t0

    n_seen = sum(s["in_rows"] for s in actor_stats)
    if n_seen != n_in:
        raise RuntimeError(
            f"user-range fast path read {n_seen:,} rows, expected {n_in:,}"
        )
    n_out = sum(s["out_seqs"] for s in actor_stats)
    return {
        "rows": int(n_in),
        "sequences": int(n_out),
        "e2e_s": round(e2e_s, 3),
        "rows_per_s": round(n_in / e2e_s) if e2e_s > 0 else None,
        "read_tokenize_s": max((s["read_tokenize_s"] for s in actor_stats), default=0),
        "prepare_s": max((s.get("prepare_s", 0) for s in actor_stats), default=0),
        "build_s": max((s["build_s"] for s in actor_stats), default=0),
        "write_s": max((s["write_s"] for s in actor_stats), default=0),
        "max_actor_s": max((s["actor_s"] for s in actor_stats), default=0),
        "setup_s": round(setup_s, 3),
        "num_workers": len(active_workers),
        "num_partitions": len(plan["ranges"]),
        "tensor_output": bool(tensor_output),
        "out_dtype": out_dtype,
        "write_kwargs": dict(write_kwargs or {}),
        "actor_stats": actor_stats,
    }


def write_tokenized_splits(
    *,
    split_dir: Path | str = C.SPLIT_DIR,
    out_root: Path | str = C.TOKENIZED_DIR,
    splits: Sequence[str] = SPLITS,
    skip_existing: bool = True,
    num_gpus: Optional[int] = None,
    num_partitions: Optional[int] = None,
    cufile_policy: Optional[str] = "KVIKIO",
    write_kwargs: Optional[Mapping[str, Any]] = None,
    out_dtype: str = "int64",
    tensor_output: bool = True,
    runtime_env: Optional[Mapping[str, Any]] = C.GPU_RUNTIME_ENV,
    reset_all_nodes: bool = False,
) -> Dict[str, Any]:
    """Write NB02 tokenized split parquet with the fused user-range GPU path.

    Parameters default to the notebook locations. Existing non-empty split output
    directories are skipped by default, matching the original idempotent NB02
    cell. ``num_gpus`` defaults to all GPUs Ray has registered, and
    ``num_partitions`` defaults to two user ranges per GPU.
    """
    import ray

    split_dir = Path(split_dir)
    out_root = Path(out_root)
    splits = tuple(splits)

    if num_gpus is None:
        num_gpus = int(ray.cluster_resources().get("GPU", 0))
    if num_gpus < 1:
        raise RuntimeError("write_tokenized_splits requires at least one Ray GPU")
    if num_partitions is None:
        num_partitions = max(num_gpus, num_gpus * 2)

    split_inputs = {split: _split_paths(split_dir, split) for split in splits}
    row_counts = {split: _parquet_rows(paths) for split, paths in split_inputs.items()}

    results: List[Dict[str, Any]] = []
    todo = []
    for split in splits:
        out_dir = out_root / split
        if skip_existing and _has_parquet_output(out_dir):
            n = _count_output_rows(out_dir)
            rec = {
                "split": split,
                "rows": row_counts[split],
                "sequences": n,
                "output": str(out_dir),
                "skipped": True,
            }
            print(f"[{split:5s}] already tokenized: {n:,} sequences at {out_dir}")
            results.append(rec)
        else:
            todo.append(split)

    workers = []
    setup_s = 0.0
    try:
        if todo:
            workers, setup_s = _start_workers(
                num_gpus=num_gpus,
                cufile_policy=cufile_policy,
                write_kwargs=write_kwargs,
                out_dtype=out_dtype,
                tensor_output=tensor_output,
                runtime_env=runtime_env,
            )
        for split in todo:
            paths = split_inputs[split]
            out_dir = out_root / split
            plan = _make_plan(paths, num_partitions)
            rec = _run_split_plan(
                workers=workers,
                plan=plan,
                out_dir=out_dir,
                n_in=row_counts[split],
                num_workers=len(workers),
                write_kwargs=write_kwargs,
                out_dtype=out_dtype,
                setup_s=setup_s,
                tensor_output=tensor_output,
                reset_all_nodes=reset_all_nodes,
            )
            rec["split"] = split
            rec["output"] = str(out_dir)
            rec["skipped"] = False
            n_check = _count_output_rows(out_dir)
            if n_check != rec["sequences"]:
                raise RuntimeError(
                    f"{split} output count mismatch: metadata={rec['sequences']:,}, "
                    f"read_back={n_check:,}"
                )
            results.append(rec)
            print(
                f"[{split:5s}] {rec['sequences']:,} sequences written to {out_dir}  "
                f"({rec['e2e_s']:.1f}s, {rec['rows_per_s']:,} rows/s)"
            )
            setup_s = 0.0
    finally:
        for worker in workers:
            try:
                ray.kill(worker)
            except Exception:
                pass

    results.sort(key=lambda r: splits.index(r["split"]))
    total_rows = sum(int(r["rows"]) for r in results)
    total_sequences = sum(int(r["sequences"]) for r in results)
    total_e2e_s = round(sum(float(r.get("e2e_s", 0.0)) for r in results), 3)
    return {
        "split_dir": str(split_dir),
        "out_root": str(out_root),
        "splits": results,
        "total_rows": total_rows,
        "total_sequences": total_sequences,
        "total_e2e_s": total_e2e_s,
        "num_gpus": num_gpus,
        "num_partitions": num_partitions,
        "strategy": "fused-user-range",
        "contract": "train/val/test parquet -> tokenized train/val/test input_ids parquet",
    }


__all__ = ["SPLITS", "SEQUENCE_TOKENIZER_COLUMNS", "write_tokenized_splits"]
