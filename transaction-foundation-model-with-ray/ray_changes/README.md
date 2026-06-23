# Ray Data changes: `ray.data.read_parquet_gpu`

These are the modifications made to **Ray Data** for the GPU-direct read+tokenize
pipeline (see `../writeups/gpu_read_tokenize_vram.md`). The Ray checkout itself is
external and gitignored in this repo (multi-GB), so the changes are vendored here
as an applyable patch plus a copy of the new module.

## What it adds

`ray.data.read_parquet_gpu(...)` -- a GPU analogue of
`read_parquet(...).map_batches(fn, num_gpus=...)`. It splits Parquet into
row-count chunks (snapped to whole row groups by default) and a fractional-GPU
actor pool decodes each chunk **straight into VRAM** with `cudf.read_parquet`
(KvikIO/GDS where available), then applies a transform on the device. The raw
columnar data is never staged as a host (Arrow) block in the object store; only
the compact transform output returns to host.

## Files

| File | Role |
|---|---|
| `0001-data-read_parquet_gpu.patch` | git-format patch of all 3 changed files (applyable to a Ray checkout) |
| `gpu_parquet_datasource.py` | copy of the new module `python/ray/data/_internal/datasource/gpu_parquet_datasource.py` (for easy reading) |

Touched in Ray:
- `python/ray/data/_internal/datasource/gpu_parquet_datasource.py` (new)
- `python/ray/data/read_api.py` (`read_parquet_gpu`)
- `python/ray/data/__init__.py` (export)

## Base / provenance

- Base Ray commit: `73f6edeb9b` (Ray `3.0.0.dev0`).
- Change commit: `d812e2242d` on branch `data-gpu-direct-parquet-read` in the Ray worktree.

## Apply to a Ray checkout

```bash
cd /path/to/ray            # a clone at (or near) commit 73f6edeb9b
git checkout -b data-gpu-direct-parquet-read
git am /path/to/ray_changes/0001-data-read_parquet_gpu.patch
#   ...or, if not using mailbox format:
# git apply /path/to/ray_changes/0001-data-read_parquet_gpu.patch
```

Then make Ray editable (dev-symlink) so `import ray.data` resolves to the
checkout, and install the GPU deps from `../requirements-gpu.txt`
(`cudf-cu12`, `cupy-cuda12x[ctk]`, `kvikio-cu12`, `pyarrow<20`).

## Usage

```python
import ray.data
from src.ray_tokenize import GPUTokenizer

ds = ray.data.read_parquet_gpu(
    paths,
    fn_constructor=GPUTokenizer,
    fn_constructor_kwargs={"merchant_hash_size": 2000},
    columns=[...],                # projection pushed into cudf.read_parquet
    num_rows_per_block=8388608,   # row-group-aligned by default
    num_gpus=0.25,                # 4 actors per GPU (actor packing)
).materialize()
```

---

# Back-half: fused GPU groupby (`gpu_groupby_map_write`)

The second change (`0002-data-gpu-fused-groupby.patch`) is the back-half analogue:
a **fused GPU groupby** that hash-shuffles by key (rapidsmpf + UCXX, one full-GPU
rank per GPU) and, *inside the same shuffle rank while each output partition is
still in VRAM*, applies an on-device transform (e.g. `build_sequences_gpu`) and
GPU-writes each partition to Parquet (`cudf.to_parquet`). The bulky output never
crosses back to a host Arrow block; the dataset yields a tiny per-partition
manifest (`path`, `num_rows`).

It is built **additively on Ray's existing `GPUShuffleOperator`**
(`ShuffleStrategy.GPU_SHUFFLE`, upstream), leaving the plain shuffle path
unchanged:

- `python/ray/data/_internal/gpu_shuffle/hash_shuffle.py` -- `GPUShuffleActor` /
  `GPURankPool` / `GPUShuffleOperator` gain optional `transform_fn` /
  `output_path` / `write_kwargs`, applied in `finish_and_extract`. This round also
  adds, all behind the same fused path:
  - an **overlapped background writer** (`ThreadPoolExecutor`,
    `RAY_GPU_SHUFFLE_WRITE_WORKERS`, default 2) so a partition's `cudf.to_parquet`
    host I/O overlaps the next partition's extract+build; writes are joined before
    the generator returns;
  - **removal of the per-partition `.copy(deep=True)`** (rapidsmpf `extract()`
    already returns an owned table) to halve peak per-partition VRAM;
  - an **opt-in per-phase profiler** (`RAY_GPU_SHUFFLE_PROFILE=1`) that logs each
    rank's `insert wall (compute + idle) -> extract | assemble | sort | build | write`
    breakdown (off by default, zero overhead).
- `python/ray/data/_internal/gpu_shuffle/logical_ops.py` (new) -- `GPUShuffleMapWrite`
  logical op (not schema-preserving, since the transform changes columns).
- `python/ray/data/_internal/gpu_shuffle/api.py` (new) -- `gpu_groupby_map_write(...)`.
  Pass `should_sort=False` when the transform sorts internally (e.g.
  `build_sequences_gpu` sorts by `[uc_key, ts]`) to skip the operator's redundant
  key-only pre-sort.
- `python/ray/data/_internal/planner/plan_all_to_all_op.py` -- planner branch.

Requires RAPIDS **25.10** (`rapidsmpf-cu12==25.10.*`, `ucxx-cu12==0.46.*`): the
backend imports `rapidsmpf.integrations.cudf.partition.unspill_partitions`, which
first appears in 25.10.

## Usage

```python
import ray.data
from functools import partial
from ray.data._internal.gpu_shuffle.api import gpu_groupby_map_write
from ray.data.context import DataContext
from src.gpu_sequence import build_sequences_gpu

DataContext.get_current().gpu_shuffle_num_actors = 4   # one full-GPU rank per GPU

# Feed the shuffle a few large blocks (~one per rank): the GPU rank drains blocks
# faster than the streaming executor feeds them, so many small blocks leave it idle.
ds = ray.data.read_parquet("nvme://tokenized/train").repartition(4, shuffle=False)
manifest = gpu_groupby_map_write(
    ds, "uc_key",
    transform_fn=partial(build_sequences_gpu, seq_length=4096, chunk_size=315),
    output_path="nvme://sequences/train",
    num_partitions=8,             # tuning knob: few for NVLink, more for a slow exchange
    should_sort=False,            # build_sequences_gpu re-sorts by [uc_key, ts] itself
).materialize()
```
