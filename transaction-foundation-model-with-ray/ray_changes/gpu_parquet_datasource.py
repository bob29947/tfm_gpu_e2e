# Copyright The Ray Authors.
# SPDX-License-Identifier: Apache-2.0
"""GPU-direct Parquet ingest for Ray Data (read straight into VRAM).

This module backs :func:`ray.data.read_parquet_gpu`, a GPU analogue of
``read_parquet(...).map_batches(fn, num_gpus=...)``. Instead of decoding Parquet
into host (Arrow) blocks in the object store and then copying each block onto the
GPU (host -> device) inside the map UDF, it does the opposite:

  1. The input is split into fixed **row-count** chunks (``num_rows_per_block``),
     mirroring how the CPU read path lets the user control the number / size of
     output blocks. Each chunk is just a tiny *spec* ``(path, skip_rows, nrows)``
     -- only specs (not data) live in the object store between stages.
  2. A GPU actor pool reads each chunk with ``cudf.read_parquet(skip_rows=...,
     nrows=...)`` **directly into device memory** (via KvikIO / GPUDirect Storage
     where the platform supports it, otherwise a GPU-decoded host read), applies a
     user transform on the device, and returns only the (typically small)
     transform output to host.

Because the actors are scheduled with a fractional ``num_gpus`` (e.g. ``0.25``),
several actors pack onto one physical GPU ("actor packing"). The bulky columnar
data is therefore decoded disk -> VRAM and never staged as a host Arrow block.

Design notes for a potential upstream PR
----------------------------------------
* The feature is expressed purely with existing public Ray Data primitives
  (``from_items`` + an actor-pool ``map_batches``); it adds no new physical
  operator or block type, so it is additive and low-risk.
* cuDF / CuPy / KvikIO are imported lazily inside the actor so importing
  ``ray.data`` on a CPU-only head stays cheap and dependency-free.
* The transform contract matches ``map_batches``: pass either a stateless ``fn``
  ``(cudf.DataFrame) -> batch`` or a ``fn_constructor`` callable class whose
  instances are ``(cudf.DataFrame) -> batch`` (so per-actor GPU state -- a fitted
  tokenizer, a model -- is built once).
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Union

# Default rows per GPU chunk. 524288 == 2**19; with 1,048,576-row Parquet row
# groups this is exactly half a row group. Tunable via read_parquet_gpu().
DEFAULT_GPU_ROWS_PER_BLOCK = 524288


def _list_parquet_files(
    paths: Union[str, List[str]],
    filesystem: Optional[Any] = None,
) -> List[str]:
    """Resolve ``paths`` (a file, a directory, or a list of either) to a flat,
    sorted list of Parquet file paths. Local paths use ``glob``; anything with a
    filesystem is listed via that filesystem.
    """
    import glob

    if isinstance(paths, str):
        paths = [paths]

    files: List[str] = []
    for p in paths:
        if filesystem is not None:
            info = filesystem.get_file_info(p)
            from pyarrow.fs import FileType, FileSelector

            if info.type == FileType.Directory:
                sel = FileSelector(p, recursive=True)
                files.extend(
                    f.path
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


def plan_parquet_row_chunks(
    paths: Union[str, List[str]],
    num_rows_per_block: int = DEFAULT_GPU_ROWS_PER_BLOCK,
    filesystem: Optional[Any] = None,
    align_to_row_groups: bool = True,
) -> List[Dict[str, Any]]:
    """Split Parquet inputs into row-count chunks.

    Returns one spec per output block: ``{"path", "skip_rows", "nrows",
    "block_index"}``.

    ``align_to_row_groups`` (default) snaps every chunk to whole Parquet row-group
    boundaries: it accumulates consecutive row groups until reaching
    ``num_rows_per_block`` rows. This matters a lot for GPU reads -- a
    ``cudf.read_parquet(skip_rows, nrows)`` window that starts or ends inside a row
    group still decodes the entire overlapping row group, so a *sub-row-group*
    block decodes the same row group twice (4x for quarter-row-group blocks). Whole
    row-group chunks decode each row group exactly once. With it ``False``, chunks
    are exact ``num_rows_per_block`` row windows (useful to measure that penalty).
    """
    import pyarrow.parquet as pq

    if num_rows_per_block <= 0:
        raise ValueError(f"num_rows_per_block must be > 0, got {num_rows_per_block}")

    files = _list_parquet_files(paths, filesystem=filesystem)
    specs: List[Dict[str, Any]] = []
    block_index = 0
    for path in files:
        if filesystem is not None:
            with filesystem.open_input_file(path) as f:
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
    """Actor-pool ``map_batches`` UDF that reads a Parquet row-chunk straight into
    VRAM and applies a user transform on the device.

    Parameters
    ----------
    fn :
        Stateless transform ``(cudf.DataFrame) -> batch`` (dict of arrays /
        pandas / pyarrow / cudf). Mutually exclusive with ``fn_constructor``.
    fn_constructor :
        Callable class; one instance is built per actor and called as
        ``instance(cudf.DataFrame) -> batch``. Use this for per-actor GPU state.
    fn_constructor_kwargs :
        Keyword args for ``fn_constructor``.
    columns :
        Optional column projection pushed into ``cudf.read_parquet`` so unused
        columns are never decoded onto the GPU.
    read_kwargs :
        Extra keyword args forwarded to ``cudf.read_parquet``.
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
        """Concatenate per-chunk transform outputs into one batch."""
        if len(outputs) == 1:
            return outputs[0]
        first = outputs[0]
        if isinstance(first, dict):
            import numpy as np

            keys = first.keys()
            return {
                k: np.concatenate([o[k] for o in outputs], axis=0) for k in keys
            }
        import pyarrow as pa

        if isinstance(first, pa.Table):
            return pa.concat_tables(outputs)
        import pandas as pd

        return pd.concat(outputs, ignore_index=True)

    def __call__(self, batch: "Any") -> Any:
        cudf = self._cudf
        # `batch` is a pandas DataFrame of chunk specs (batch_format="pandas").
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
                # Pure read mode: hand back a host Arrow block (device -> host).
                outputs.append(gdf.to_arrow())
        return self._merge(outputs)
