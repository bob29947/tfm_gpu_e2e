# SPDX-License-Identifier: Apache-2.0
"""Standalone, stock-Ray ``read_parquet_gpu`` (GPU-direct Parquet -> VRAM).

This is a self-contained copy of the Ray Data feature added in
``ray_changes/`` (``ray.data.read_parquet_gpu``) so the read+tokenize benchmark
can run the GPU-direct engine on a **stock** ``ray[default]==2.55.1`` cluster
(the cloud clusters in ``cluster/``) without vendoring a custom Ray build. The
function is expressed purely with public Ray Data primitives
(``ray.data.from_items`` + an actor-pool ``map_batches``), identical in behavior
to the patched ``ray.data.read_parquet_gpu``.

On the local custom-Ray box the benchmark prefers the native
``ray.data.read_parquet_gpu``; on the cloud it falls back to this module
(see ``benchmarks/benchmark_read_tokenize.py``).

Each chunk is a tiny spec ``(path, skip_rows, nrows)`` -- only specs (not data)
live in the object store between stages. A fractional-GPU actor pool decodes
each chunk with ``cudf.read_parquet`` straight into device memory and applies a
transform on the GPU; only the compact transform output returns to host.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Union

# Default rows per GPU chunk. With 1,048,576-row Parquet row groups this is
# exactly half a row group; tune via read_parquet_gpu(num_rows_per_block=...).
DEFAULT_GPU_ROWS_PER_BLOCK = 524288


def _list_parquet_files(
    paths: Union[str, List[str]],
    filesystem: Optional[Any] = None,
) -> List[str]:
    """Resolve ``paths`` (a file, a directory, or a list of either) to a flat,
    sorted list of Parquet file paths. With a ``filesystem`` (e.g. S3) listing
    goes through it; otherwise local ``glob`` is used.
    """
    import glob

    if isinstance(paths, str):
        paths = [paths]

    files: List[str] = []
    for p in paths:
        if filesystem is not None:
            # pyarrow filesystem APIs take a scheme-less bucket/key, but the
            # transform (cudf.read_parquet) needs the ORIGINAL ``s3://`` path, so
            # keep the scheme on what we return and only strip it for the FS call.
            key = _strip_scheme(p)
            scheme = p[: len(p) - len(key)]  # e.g. "s3://" ("" for local)
            info = filesystem.get_file_info(key)
            from pyarrow.fs import FileType, FileSelector

            if info.type == FileType.Directory:
                sel = FileSelector(key, recursive=True)
                files.extend(
                    scheme + f.path
                    for f in filesystem.get_file_info(sel)
                    if f.type == FileType.File and f.path.endswith(".parquet")
                )
            else:
                files.append(p)
        elif os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "**", "*.parquet"), recursive=True)))
        else:
            files.append(p)
    if not files:
        raise ValueError(f"No Parquet files found under: {paths}")
    return sorted(files)


def _strip_scheme(path: str) -> str:
    """``s3://bucket/key`` -> ``bucket/key`` (pyarrow.fs filesystems take keys)."""
    for scheme in ("s3://", "s3a://", "gs://", "gcs://", "abfs://"):
        if path.startswith(scheme):
            return path[len(scheme):]
    return path


def plan_parquet_row_chunks(
    paths: Union[str, List[str]],
    num_rows_per_block: int = DEFAULT_GPU_ROWS_PER_BLOCK,
    filesystem: Optional[Any] = None,
    align_to_row_groups: bool = True,
) -> List[Dict[str, Any]]:
    """Split Parquet inputs into row-count chunks.

    Returns one spec per output block: ``{"path", "skip_rows", "nrows",
    "block_index"}``. ``align_to_row_groups`` snaps every chunk to whole row-group
    boundaries (a ``cudf.read_parquet(skip_rows, nrows)`` window decodes the whole
    overlapping row group, so sub-row-group blocks re-decode a row group); with it
    ``False`` chunks are exact ``num_rows_per_block`` windows (to measure that
    penalty, as the benchmark sweep does).
    """
    import pyarrow.parquet as pq

    if num_rows_per_block <= 0:
        raise ValueError(f"num_rows_per_block must be > 0, got {num_rows_per_block}")

    files = _list_parquet_files(paths, filesystem=filesystem)
    specs: List[Dict[str, Any]] = []
    block_index = 0
    for path in files:
        if filesystem is not None:
            # `path` carries the scheme (for cudf); strip it for the pyarrow FS read.
            with filesystem.open_input_file(_strip_scheme(path)) as f:
                md = pq.read_metadata(f)
        else:
            md = pq.read_metadata(path)

        if align_to_row_groups:
            rg_rows = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
            offset = 0
            i = 0
            while i < len(rg_rows):
                acc = 0
                while i < len(rg_rows) and acc < num_rows_per_block:
                    acc += rg_rows[i]
                    i += 1
                specs.append({"path": path, "skip_rows": int(offset),
                              "nrows": int(acc), "block_index": block_index})
                offset += acc
                block_index += 1
        else:
            num_rows = md.num_rows
            offset = 0
            while offset < num_rows:
                nrows = min(num_rows_per_block, num_rows - offset)
                specs.append({"path": path, "skip_rows": int(offset),
                              "nrows": int(nrows), "block_index": block_index})
                offset += nrows
                block_index += 1
    return specs


class GPUParquetReadFn:
    """Actor-pool ``map_batches`` UDF: read a Parquet row-chunk straight into VRAM
    and apply a user transform on the device.

    ``storage_options`` are forwarded to ``cudf.read_parquet`` so S3 paths
    (``s3://``) decode directly on the GPU via cuDF's fsspec integration.
    """

    def __init__(
        self,
        fn: Optional[Callable] = None,
        fn_constructor: Optional[Callable] = None,
        fn_constructor_kwargs: Optional[Dict[str, Any]] = None,
        columns: Optional[List[str]] = None,
        read_kwargs: Optional[Dict[str, Any]] = None,
    ):
        import cudf  # lazy: GPU worker only

        self._cudf = cudf
        self.columns = list(columns) if columns else None
        self.read_kwargs = dict(read_kwargs or {})

        if fn is not None and fn_constructor is not None:
            raise ValueError("Pass only one of `fn` or `fn_constructor`.")
        if fn_constructor is not None:
            self._udf = fn_constructor(**(fn_constructor_kwargs or {}))
        else:
            self._udf = fn  # may be None -> pure GPU-decoded read (-> host Arrow)

    @staticmethod
    def _merge(outputs: List[Any]) -> Any:
        if len(outputs) == 1:
            return outputs[0]
        first = outputs[0]
        if isinstance(first, dict):
            import numpy as np

            keys = first.keys()
            return {k: np.concatenate([o[k] for o in outputs], axis=0) for k in keys}
        import pyarrow as pa

        if isinstance(first, pa.Table):
            return pa.concat_tables(outputs)
        import pandas as pd

        return pd.concat(outputs, ignore_index=True)

    def __call__(self, batch: "Any") -> Any:
        cudf = self._cudf
        paths = batch["path"].tolist()
        skips = batch["skip_rows"].tolist()
        nrows = batch["nrows"].tolist()

        outputs = []
        for path, skip, n in zip(paths, skips, nrows):
            # Disk -> VRAM. cuDF decodes only the pages overlapping this row window.
            gdf = cudf.read_parquet(
                path,
                skip_rows=int(skip),
                nrows=int(n),
                columns=self.columns,
                **self.read_kwargs,
            )
            if self._udf is not None:
                outputs.append(self._udf(gdf))
            else:
                outputs.append(gdf.to_arrow())
        return self._merge(outputs)


def read_parquet_gpu(
    paths: Union[str, List[str]],
    *,
    fn: Optional[Callable] = None,
    fn_constructor: Optional[Callable] = None,
    fn_constructor_kwargs: Optional[Dict[str, Any]] = None,
    columns: Optional[List[str]] = None,
    num_rows_per_block: int = 1048576,
    align_to_row_groups: bool = True,
    num_gpus: float = 0.25,
    concurrency: Optional[int] = None,
    blocks_per_task: int = 1,
    filesystem: Optional[Any] = None,
    read_kwargs: Optional[Dict[str, Any]] = None,
    cufile_policy: Optional[str] = "KVIKIO",
    ray_remote_args: Optional[Dict[str, Any]] = None,
):
    """Stock-Ray reimplementation of ``ray.data.read_parquet_gpu``.

    Identical behavior to the patched native function: split Parquet into
    row-count chunks (row-group-aligned by default) and decode each chunk into
    VRAM inside a fractional-GPU actor pool, applying ``fn`` / ``fn_constructor``
    on the device. See ``ray_changes/`` for the upstream version.
    """
    import ray
    from ray.data import ActorPoolStrategy, from_items

    specs = plan_parquet_row_chunks(
        paths,
        num_rows_per_block=num_rows_per_block,
        filesystem=filesystem,
        align_to_row_groups=align_to_row_groups,
    )

    if concurrency is None:
        n_gpu = int(ray.cluster_resources().get("GPU", 0)) if ray.is_initialized() else 0
        concurrency = max(1, int(n_gpu / num_gpus)) if (n_gpu and num_gpus) else 1

    # Per-actor runtime_env so libcudf sees the cuFile policy BEFORE cuDF import.
    remote_args = dict(ray_remote_args or {})
    runtime_env = dict(remote_args.pop("runtime_env", {}) or {})
    if cufile_policy:
        env_vars = dict(runtime_env.get("env_vars", {}))
        env_vars.setdefault("LIBCUDF_CUFILE_POLICY", cufile_policy)
        runtime_env["env_vars"] = env_vars
    if runtime_env:
        remote_args["runtime_env"] = runtime_env

    specs_ds = from_items(specs, override_num_blocks=len(specs))
    return specs_ds.map_batches(
        GPUParquetReadFn,
        fn_constructor_kwargs=dict(
            fn=fn,
            fn_constructor=fn_constructor,
            fn_constructor_kwargs=fn_constructor_kwargs,
            columns=columns,
            read_kwargs=read_kwargs,
        ),
        batch_size=blocks_per_task,
        batch_format="pandas",
        compute=ActorPoolStrategy(size=concurrency),
        num_gpus=num_gpus,
        **remote_args,
    )
