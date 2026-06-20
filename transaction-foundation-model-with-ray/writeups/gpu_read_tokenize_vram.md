# GPU-direct Read + Tokenize: bringing the TFM ingest stage into VRAM

## TL;DR

We built a GPU read+tokenize pipeline for the TabFormer transaction data and a
benchmark to measure it against the CPU baseline on the **v3** dataset
(240M rows: train 191.96M, val 24.03M, test 24.01M).

On **4x Tesla V100-32GB + 64 CPUs** for the GPU run and **64 CPUs** for the CPU run:

| Pipeline | Read path | Time (240M rows) | rows/s | vs CPU |
|---|---|---|---|---|
| CPU baseline | `read_parquet` -> CPU tokenize (pandas tasks) | 107.5s | 2.23M | 1.00x |
| Hybrid | `read_parquet` -> host RAM -> H2D -> GPU tokenize | 41.7s | 5.75M | **2.58x** |
| GPU-direct | `read_parquet_gpu` -> VRAM -> GPU tokenize | 19.4s | 12.37M | **5.54x** |

Peak GPU-direct observed across repeats: ~13.1M rows/s (~5.9x). The 5.54x
decomposes cleanly into **2.58x** from the on-device GPU tokenizer and an extra
**~2.15x** from reading straight into VRAM instead of through host RAM.

Three deliverables:
1. An **on-device cuDF tokenizer** (no token strings, no host vocab map), token
   IDs bit-exact vs the original string path.
2. A new Ray Data feature **`ray.data.read_parquet_gpu`** that decodes Parquet
   chunks directly into VRAM in a fractional-GPU actor pool and applies a
   transform on the device (raw data never staged as a host Arrow block).
3. A **read+tokenize benchmark** (`benchmarks/benchmark_read_tokenize.py`) with
   CPU / hybrid / GPU-direct engines and v3 results.

---

## 1. Problem and goal

The TFM tokenization stage turns raw transaction rows into 12 domain token IDs
per row. We wanted the best **read + tokenize** throughput ratio of a GPU
pipeline vs the CPU baseline, and specifically to read Parquet *directly into
VRAM* rather than staging it in host RAM first.

Scope of the timed stage: **read + tokenize only** -- no groupby, no
`build_sequences`, no write. The clock covers `read -> tokenize -> materialize`
in a single streaming execution (no pre-read `materialize()`).

## 2. Environment

| Component | Value |
|---|---|
| GPUs | 16x Tesla V100-SXM3-32GB (benchmark capped at 4) |
| CPUs | 96 (benchmark capped at 64) |
| Ray | 3.0.0.dev0, editable dev-symlink into `ray-worktree/python/ray` |
| cuDF / CuPy / KvikIO | `cudf-cu12==25.06`, `cupy-cuda12x[ctk]`, `kvikio-cu12==25.06` |
| pyarrow | pinned `>=17,<20` (19.0.1) -- satisfies both Ray (`>=17`) and cuDF (`<20`) |
| CUDA driver | 535.54.03 (CUDA 12.x) |

Install notes (captured in `requirements-gpu.txt`):
- CuPy needs the CUDA toolkit headers to JIT its elementwise kernels -> install
  the `cupy-cuda12x[ctk]` extra (pulls `nvidia-cuda-*` header wheels), otherwise
  ops like `cp.full`/`cp.where` fail with "Failed to find CUDA headers".
- Installing cuDF downgraded `pyarrow` 24 -> 19 and `pandas` 2.3 -> 2.2; both fine
  for Ray and the CPU tokenizer (CPU baseline re-verified).

## 3. Why a *fused* read+tokenize (architecture)

Ray's object store holds **host (Arrow) blocks only** -- there is no device/GPU
block type, and only the Python layer of Ray Data is editable here (the
`_raylet`/C++ core comes from the installed wheel). So a literal "device block
passed between two operators through the object store" is not achievable without
core C++ changes.

The standard `map_batches(batch_format="cudf")` path therefore goes
**disk -> host Arrow block (object store) -> H2D -> cuDF**, i.e. through RAM.

To read *directly into VRAM*, we **fuse** the read and the tokenize into one GPU
operator: each chunk is decoded with `cudf.read_parquet` **inside the actor**,
straight to the device, and only the compact token output returns to host. The
"block" handed between stages is a tiny **chunk spec** (`path`, `skip_rows`,
`nrows`), so the bulky columnar data never becomes a host Arrow block.

```mermaid
flowchart LR
  subgraph cpu [CPU baseline]
    A1[read_parquet -> Arrow blocks in object store RAM] --> A2["map_batches(cpu_tokenize) pandas"]
  end
  subgraph hybrid [Hybrid]
    H1[read_parquet -> Arrow blocks RAM] --> H2[H2D copy] --> H3["GPU tokenize (cudf batch)"]
  end
  subgraph direct [GPU-direct read_parquet_gpu]
    B1[chunk spec: path + skip_rows + nrows] --> B2["GPU actor: cudf.read_parquet -> VRAM"]
    B2 --> B3[on-device tokenize -> int32 ids] --> B4[compact token ids -> host]
  end
```

This is exposed as `ray.data.read_parquet_gpu(...)`, implemented purely with
existing Ray primitives (`from_items` of chunk specs + an actor-pool
`map_batches`), so it is additive and PR-friendly.

## 4. What was built

### 4.1 On-device cuDF tokenizer (`src/tokenizer/*`, `src/ray_tokenize.py`)

The original GPU tokenizer was "GPU" in name only: it produced token **strings**
and then mapped every one of the 12 columns back through a **host Python `vocab`
dict** (`.to_pandas().map(vocab)`), plus an unused GPU sort and a groupby-diff.

The rewrite keeps everything on the device and emits int32 IDs directly via
`global_offset + local_key`:

| Field type | Old (string) | New (on-device int) |
|---|---|---|
| FixedVocab (HOUR, DOW, MONTH, CARD, ZIP3, CUST) | build string, host map | `offset + clip(v, min, max)` |
| CategoricalHash (MERCH) | string map | `offset + (hash_values() % limit)` |
| Mapping range (CAT from MCC) | per-range object array | `searchsorted` on sorted bounds -> gather |
| Mapping integer keys (MCC) | string categorical | dense `value -> code` gather |
| Mapping string keys (CHIP, STATE) | host `.to_pandas().map` | cuDF `.map(lookup_series)` (order-preserving) |
| Dates (hour/dow/month/ts) | string build + `to_datetime` | slice hour/min, month from column, Zeller dow, civil-days epoch |

`pipeline.transform_ids()` stacks the per-step int32 columns into one
`(n_rows, 12)` CuPy matrix on device; `GPUTokenizer` does a single D2H copy.

**Correctness:** token IDs are **bit-exact** vs the original string-vocab path
(0 / 3.6M mismatched cells), and the integer `ts`/`dow`/`hour` are bit-exact vs
`cudf.to_datetime` (validated on 0.5M rows). The string path is kept intact for
the notebooks (changes are additive; `preprocess` gained
`sort=`, `compute_time_delta=`, `fast_dates=` flags defaulting to old behavior).

### 4.2 Ray Data `read_parquet_gpu` (committed in `ray-worktree`)

Branch `data-gpu-direct-parquet-read`, files:
- `python/ray/data/_internal/datasource/gpu_parquet_datasource.py` -- chunk
  planner (`plan_parquet_row_chunks`) + fused read+transform UDF
  (`GPUParquetReadFn`). cuDF imported lazily inside the actor (CPU-head safe).
- `python/ray/data/read_api.py` -- public `read_parquet_gpu(...)`.
- `python/ray/data/__init__.py` -- export.

Signature highlights:

```python
ray.data.read_parquet_gpu(
    paths, *,
    fn=None, fn_constructor=None, fn_constructor_kwargs=None,  # transform on cudf.DataFrame
    columns=None,                 # projection pushed into cudf.read_parquet
    num_rows_per_block=1048576,   # target rows decoded into VRAM per chunk
    align_to_row_groups=True,     # snap chunks to whole Parquet row groups
    num_gpus=0.25,                # fractional GPUs per actor (actor packing)
    concurrency=None,             # #actors; default floor(cluster GPUs / num_gpus)
    cufile_policy="KVIKIO",       # set on actors before cuDF import (KvikIO/cuFile)
)
```

### 4.3 Benchmark (`benchmarks/benchmark_read_tokenize.py`)

Times the read+tokenize stage for `--engine cpu | gpu | hybrid | both`, reads
the whole v3 (all splits in one job, amortizing actor start-up), and writes
`benchmark_results/v3/read_tokenize_benchmark_{cpu,gpu,hybrid}.json`. All engines
use the same 13-column projection so the read is apples-to-apples.

## 5. Optimization journey (what moved the numbers)

Starting point on 4 GPUs at the originally-requested config (524288 rows,
`num_gpus=0.25`): **3.04M rows/s**. Ending point: **12.37M rows/s**.

### 5.1 Row-group alignment was the single biggest read win

v3 Parquet uses **1,048,576-row row groups**. `cudf.read_parquet(skip_rows,
nrows)` decodes the *entire* row group(s) overlapping the requested window, so a
sub-row-group block re-decodes the same row group:

| Block size | redundancy | rows/s (4 GPUs) |
|---|---|---|
| 262,144 | ~4x | 2.14M |
| 524,288 | ~2x | 3.04M |
| 1,048,576 (1 row group) | 1x | 5.28M |
| 2,097,152 (2 RG) | 1x | 8.50M |
| 4,194,304 (4 RG) | 1x | 11.27M |
| 8,388,608 (8 RG) | 1x | 12.37M |

This is now baked into `read_parquet_gpu` as `align_to_row_groups=True` (default):
a sub-row-group request like 524288 is automatically snapped up to one whole row
group, lifting it from 3.04M to 5.31M rows/s with zero user effort.

### 5.2 The bottleneck was tokenize compute, not output serialization

A "summary-only" probe (full GPU work, tiny output) ran at the **same** speed as
full output (1.92M vs 1.84M rows/s on a 24M-row split) -> output serialization is
cheap; the cuDF tokenize compute dominated. Profiling `transform_ids`
(162ms / 1.05M rows) showed the `MappingTokenizer` steps were ~80% of it:

| Step | before | after | technique |
|---|---|---|---|
| mcc_int (CAT range) | 25.5ms | ~1.5ms | `searchsorted` on sorted bounds |
| mcc_str (MCC) | 32.9ms | ~3ms | dense integer gather |
| chip_upper | 35.9ms | ~20ms | cuDF `.map` (vs categorical) |
| state_clean | 34.4ms | ~20ms | cuDF `.map` |
| dates (`to_datetime`) | 46ms | ~14ms | integer Zeller + civil-days |

`transform_ids` 162ms -> 95ms; single-GPU fused read+tokenize 1.46M -> 2.86M rows/s.
(Merge-based string lookup was faster still, ~9ms, but does **not** preserve row
order, so `.map` was chosen.)

### 5.3 Actor packing and the start-up ceiling

Best packing was `num_gpus=0.25` (4 actors/GPU = 16 actors) at B=8M. Beyond ~16
actors throughput plateaus (~12-13M rows/s). GPU utilization peaks at only
~40-60%, because with big blocks there are few blocks per actor and the one-time
actor start-up (cuDF import + CuPy JIT + pipeline fit, ~10s) is a large fraction
of the ~18s run. The pipeline is now **start-up bound, not compute bound**, so
larger datasets would push the ratio higher than 5.54x.

### 5.4 Isolating the value of "read into VRAM"

The hybrid engine (identical CPU read to the baseline, then GPU tokenize via
`batch_format="cudf"`) hit **5.75M rows/s (2.58x)**. GPU-direct hit
**12.37M rows/s (5.54x)**. So:

```
5.54x (total) ~= 2.58x (GPU tokenize) x 2.15x (disk->VRAM vs through-RAM)
```

Reading straight into VRAM more than doubled throughput over the conventional
CPU-read-then-H2D approach.

## 6. Key learnings

- **Ray's object store is host-only.** "Read into VRAM without going through RAM"
  is achievable only by fusing read+tokenize so the device frame is consumed
  in-process; the inter-stage block must stay a tiny host spec.
- **Match block size to Parquet row groups.** Sub-row-group GPU reads silently
  pay 2-4x redundant decode; align to row-group multiples.
- **Keep tokenization fully on-device.** The big regression in the original code
  was per-column host round-trips (`.to_pandas().map(vocab)`); replacing strings
  with `offset + local_key` integer math (clip / searchsorted / dense gather) and
  integer date math removed all of it while staying bit-exact.
- **Order-preserving GPU ops only.** cuDF `merge` is fastest for string->code but
  reorders rows; `searchsorted`, dense gather, and `.map` preserve order.
- **Output serialization was a red herring; compute and start-up dominate.**
- **CuPy wheels need the CTK extra** to JIT kernels.

## 7. Results files and reproduction

Results: `benchmarks/benchmark_results/v3/read_tokenize_benchmark_{cpu,gpu,hybrid}.json`.

```bash
# CPU baseline (64 CPUs)
python benchmarks/benchmark_read_tokenize.py --engine cpu --dataset v3 --num-cpus 64

# GPU-direct sweep (4 GPUs + 64 CPUs)
python benchmarks/benchmark_read_tokenize.py --engine gpu --dataset v3 --num-cpus 64 --num-gpus 4

# Hybrid (CPU read -> H2D -> GPU tokenize) at the headline config
python benchmarks/benchmark_read_tokenize.py --engine hybrid --dataset v3 \
    --num-cpus 64 --num-gpus 4 --block-sizes 8388608 --gpu-fractions 0.25
```

Best GPU config: `num_rows_per_block=8388608`, `num_gpus=0.25` (16 actors on 4 GPUs).

## 8. Caveats and future work

- **GDS was not active.** KvikIO ran in compat mode (no GPUDirect Storage on this
  filesystem), so "into VRAM" is cuDF GPU decode (disk -> pinned host -> VRAM);
  the win is skipping the Ray host Arrow block + the host vocab map, not peer DMA.
  On a GDS-capable filesystem `LIBCUDF_CUFILE_POLICY=KVIKIO` would enable true
  disk->VRAM DMA.
- **Start-up bound.** Reducing actor start-up (pre-warm, cached `runtime_env`,
  fewer/cheaper CuPy kernels) would raise the ratio further; larger datasets
  already amortize it.
- **Merchant hashing differs CPU vs GPU** (sklearn MurmurHash3 vs cuDF
  `hash_values`), so the MERCH token is not cross-engine identical -- each engine
  is internally consistent. The other 11 fields match.
- Run-to-run variance on the shared node is ~10-15%.
- Possible follow-up: wire `read_parquet_gpu` into NB02 directly; auto-tune
  `num_rows_per_block`/`num_gpus` from device memory and row-group size.

## 9. Commits

- Ray Data (`ray-worktree`, branch `data-gpu-direct-parquet-read`, `d812e2242d`):
  `read_parquet_gpu` + `gpu_parquet_datasource.py` (+ exports).
- TFM project (main repo, branch `main`, `b1f344e`): on-device tokenizer,
  `benchmark_read_tokenize.py`, v3 result JSONs, `requirements-gpu.txt`.
