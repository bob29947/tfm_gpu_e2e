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
