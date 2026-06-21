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

We then reproduced this on **AWS** (two 4-node clusters: 4x `m5dn.4xlarge` CPU,
4x `g6.4xlarge` = 4x NVIDIA L4-24GB) reading the dataset from S3 through a
per-node **local-NVMe cache**. Cloud GPU-direct hit **19.1M rows/s** -- faster
than the local V100 run -- at the same `block=8388608 / num_gpus=0.25` knee
(see Section 9).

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
  disk->VRAM DMA. The cloud run (Section 9) uses the same `LIBCUDF_CUFILE_POLICY=
  KVIKIO` reading from local NVMe; GDS was likewise not active on the EC2
  instance-store, so this is again cuDF GPU decode disk -> pinned host -> VRAM.
- **S3 -> local NVMe cache -> GPU (DONE on cloud, Section 9).** Reading Parquet
  straight from S3 into cuDF is impractical (cuDF routes remote reads through
  `fsspec`/`s3fs`, which is unreliable in-container); staging S3 -> local NVMe
  once per node, then `cudf.read_parquet` from NVMe into VRAM, is the fast path.
- **Start-up bound.** Reducing actor start-up (pre-warm, cached `runtime_env`,
  fewer/cheaper CuPy kernels) would raise the ratio further; larger datasets
  already amortize it.
- **Merchant hashing differs CPU vs GPU** (sklearn MurmurHash3 vs cuDF
  `hash_values`), so the MERCH token is not cross-engine identical -- each engine
  is internally consistent. The other 11 fields match.
- Run-to-run variance on the shared node is ~10-15%.
- Possible follow-up: wire `read_parquet_gpu` into NB02 directly; auto-tune
  `num_rows_per_block`/`num_gpus` from device memory and row-group size.

## 9. AWS cloud run (4x L4, S3 -> local NVMe -> VRAM)

We reproduced the v3 read+tokenize benchmark on AWS across two **4-node** Ray
clusters in `us-west-2`, matching the local resource budget but spreading it over
real multi-node clusters:

| Cluster | Instances | Total | Mirrors local |
|---|---|---|---|
| CPU | 4x `m5dn.4xlarge` | 64 vCPU | the 64-CPU baseline cap |
| GPU | 4x `g6.4xlarge` | 4x NVIDIA L4-24GB + 64 vCPU | the 4-GPU / 64-CPU cap |

Key differences from the local run:
- **Stock `ray[default]==2.55.1`** (no custom Ray wheel). `read_parquet_gpu` is
  provided by a standalone, public-API shim `src/gpu_read.py` (the benchmark uses
  Ray's native `read_parquet_gpu` if present, else the shim), so the GPU-direct
  path runs unchanged on a stock cluster.
- **Read path = S3 -> local NVMe -> VRAM.** The dataset lives at
  `s3://bobbwang-tfm-gpu-e2e/temporal_split_v3/` (the same single-file v3, row
  groups preserved). Before timing, each node syncs the splits to its local
  instance-store NVMe (the DLAMI auto-mounts the ephemeral disks as a striped LVM
  at `/opt/dlami/nvme`, ~549 GB, bound into the container as `/mnt/nvme`); all
  engines then read from NVMe, so CPU vs GPU stays apples-to-apples (the cloud
  analogue of the local on-disk runs). Caching all 240M rows took ~8 s cold
  (~410 MB/s/node, boto3) and ~1 s warm.
- Same RAPIDS stack as local: `cudf-cu12 25.06`, `cupy-cuda12x[ctk] 14.1`,
  `kvikio-cu12 25.06`, `pyarrow 19`; `LIBCUDF_CUFILE_POLICY=KVIKIO`.

### 9.1 Results (v3, 240M rows)

| Pipeline | Local (4x V100-32GB) | Cloud (4x L4-24GB) |
|---|---|---|
| CPU baseline | 2.23M rows/s (1.00x) | 1.70M rows/s (1.00x) |
| Hybrid (read -> RAM -> H2D -> GPU) | 5.75M rows/s (2.58x) | 6.34M rows/s (3.73x) |
| GPU-direct (read -> VRAM) | 12.37M rows/s (5.54x) | **19.12M rows/s (11.3x)** |

The fused GPU sweep landed on the **same** knee as local --
`num_rows_per_block=8388608`, `num_gpus=0.25` (16 actors on 4 GPUs) -- with no
OOM on the smaller 24 GB L4s:

| block | actors | cloud rows/s |
|---|---|---|
| 262,144 | 16 | 6.10M |
| 524,288 | 16 | 10.19M |
| 524,288 | 32 | 11.26M |
| 1,048,576 | 16 | 13.88M |
| 2,097,152 | 12 | 15.50M |
| 4,194,304 | 12 | 16.63M |
| 8,388,608 | 8 | 13.64M |
| 8,388,608 | 12 | 16.05M |
| **8,388,608** | **16** | **19.12M (best)** |

### 9.2 What the cloud numbers say

- **GPU-direct beat the local run in absolute throughput** (19.12M vs 12.37M
  rows/s, ~1.55x): 4 dedicated L4s + a 2-disk NVMe stripe feed the fused read
  faster than 4 (contended) V100s on the shared local box.
- **disk->VRAM benefit (GPU-direct vs hybrid) = 3.02x** on cloud (19.12 / 6.34)
  vs 2.15x locally -- reading straight into VRAM matters even more when the host
  read path spills.
- The headline **11.3x** GPU/CPU ratio exceeds the local 5.54x, but partly
  because the cloud **CPU baseline is slower** (1.70M vs 2.23M): on `m5dn` the
  10 GiB/node object store spills ~20 GiB to disk during the host-Arrow read.
  The clean, config-independent comparisons are the **3.02x** disk->VRAM benefit
  and the **19.12M rows/s** absolute GPU-direct throughput.
- **S3 -> NVMe -> VRAM is the fastest practical path.** Reading straight from S3
  into cuDF was tested and is impractical here: `cudf.read_parquet("s3://...")`
  routes through `fsspec`/`s3fs`/`aiobotocore`, which in the Docker container
  returns unsigned / `403 Forbidden` errors, whereas the boto3-based NVMe cache
  (sync botocore resolves the EC2 instance-role creds reliably) is both correct
  and fast. This confirms the "never going to be direct" intuition: stage to
  local NVMe once, then decode NVMe -> VRAM.

### 9.3 Cloud infra gotchas (baked into the cluster YAMLs)

- **NVMe location.** The Deep Learning AMI already mounts the instance-store
  NVMe (LVM stripe) at `/opt/dlami/nvme`; the YAML binds that into the container
  as `/mnt/nvme` (a naive "find an unmounted disk and format it" step finds
  nothing, because the DLAMI already mounted them).
- **IMDSv2 hop limit.** The Docker container is one network hop from the host, so
  the default metadata hop limit of 1 blocks it from fetching the instance-role
  S3 creds (in-container s3fs/boto then fall back to unsigned requests). The node
  config sets `MetadataOptions.HttpPutResponseHopLimit: 2`.
- **SSH ingress.** The account's security groups are CloudOS-restricted to a
  fixed allow-list, so the launcher's egress IP must be authorized on port 22;
  the GPU cluster reuses the CPU cluster's already-authorized SG.

### 9.4 Reproduction

```bash
# CPU cluster (4x m5dn.4xlarge)
ray up cluster/ray-cpu-tfm.yaml -y
ray exec cluster/ray-cpu-tfm.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/benchmark_read_tokenize.py \
     --engine cpu --ray-address auto --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
     --cache-dir /mnt/nvme/tfm_data --results-subdir cluster --instance-type m5dn.4xlarge'
ray rsync-down cluster/ray-cpu-tfm.yaml \
  /home/ray/tfm/benchmarks/benchmark_results/v3/cluster/read_tokenize_benchmark_cpu.json \
  benchmarks/benchmark_results/v3/cluster/read_tokenize_benchmark_cpu.json
ray down cluster/ray-cpu-tfm.yaml -y

# GPU cluster (4x g6.4xlarge): fused sweep, then hybrid at the fused best config
ray up cluster/ray-gpu-tfm.yaml -y
ray exec cluster/ray-gpu-tfm.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/benchmark_read_tokenize.py \
     --engine gpu --ray-address auto --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
     --cache-dir /mnt/nvme/tfm_data --results-subdir cluster --instance-type g6.4xlarge'
ray exec cluster/ray-gpu-tfm.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/benchmark_read_tokenize.py \
     --engine hybrid --ray-address auto --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
     --cache-dir /mnt/nvme/tfm_data --results-subdir cluster \
     --block-sizes 8388608 --gpu-fractions 0.25 --instance-type g6.4xlarge'
ray down cluster/ray-gpu-tfm.yaml -y
```

Cloud results (self-describing -- instance type, GPU model + VRAM, cuDF/cuPy/
kvikio/pyarrow/Ray versions, per-node cache MB/s, read path, full sweep):
`benchmarks/benchmark_results/v3/cluster/read_tokenize_benchmark_{cpu,gpu,hybrid}.json`.

### 9.5 Full-parity re-run on worktree Ray 3.0.0.dev0 (default object store; cold; + S3-direct)

We re-ran the v3 benchmark end-to-end on the **worktree Ray `3.0.0.dev0`** -- the
ABI-matched dev wheel (built at `73f6edeb9b`) installed *verbatim* from a file-mount
(no source build), with the worktree's `ray/data` (commit `d812e2242d` = `73f6edeb9b`
+ the pure-Python `read_parquet_gpu` patch) dev-symlinked over the wheel via
`setup-dev.py --allow data`. So the GPU-direct read is Ray's **native**
`ray.data.read_parquet_gpu`, not the `src/gpu_read.py` shim. We also dropped the
`--object-store-memory=10g` cap, so Ray uses its **DEFAULT object store** (~18 GiB/node,
~72-74 GiB cluster-wide), and captured **both** read paths (S3 -> local NVMe cache, and
straight-from-S3). Every result JSON records `ray_version=3.0.0.dev0` and a
`ray_data_path` under `/home/ray/ray_dev`.

This is about **provenance/conditions, not a speedup.** Unlike the §9.1 sweep (whose
"best" was *warm* -- the last of nine configs), here every config is a single **cold**
run. The CPU pipeline has no GPU JIT, so to keep the comparison apples-to-apples each
GPU/hybrid run is preceded by a cluster-wide wipe of the CuPy/CUDA kernel caches -- the
GPU number therefore *includes* its own one-time kernel-compile cost (no warm-up
advantage). That is why GPU-direct lands at ~17.2M here vs the warm 19.12M in §9.1:
same engine, colder (more conservative) conditions.

| Pipeline | Local 4xV100 (§9.1) | Cloud 4xL4, NVMe cache (dev Ray, cold) | Cloud 4xL4, S3-direct (dev Ray, cold) |
|---|---|---|---|
| CPU baseline | 2.23M (1.00x) | 1.69M (1.00x) | 1.69M (1.00x) |
| Hybrid (read -> RAM -> H2D -> GPU) | 5.75M (2.58x) | 6.74M (3.98x) | 6.13M (3.62x) |
| GPU-direct (read -> VRAM) | 12.37M (5.54x) | **17.17M (10.15x)** | 5.77M (3.41x) |

(rows/s; x = vs that column's cold CPU baseline. 240M rows, one fused job over
train+val+test, `B=8,388,608`, `num_gpus=0.25` => 16 actors on 4 L4s.)

- **GPU-direct from NVMe = 17.17M rows/s (10.15x the cold CPU)** -- same ballpark as the
  prior warm 19.12M; the gap is the cold one-time CuPy kernel JIT, not Ray 3.0 vs 2.55.
  disk->VRAM benefit (GPU-direct / hybrid) = **2.55x** from NVMe.
- **S3-direct is much slower for GPU-direct (5.77M -- even below hybrid-S3's 6.13M).**
  Reading each row-chunk with `cudf.read_parquet("s3://...")` is a per-chunk network read
  through s3fs, so the disk->VRAM advantage evaporates; it only pays off from fast local
  NVMe. Hybrid/CPU read S3 through Ray/pyarrow's parallel C++ reader, so they barely move
  between cache and S3.
- **`cudf.read_parquet("s3://...")` now works in-container.** The earlier "S3-direct into
  cuDF is impractical (403/unsigned)" caveat was s3fs' *async* IMDS credential fetch
  falling back to unsigned. Passing the EC2 instance-role creds *synchronously* (boto3
  frozen creds) to cudf as `storage_options` makes the read signed and correct -- so the
  GPU-direct S3 path is now obtainable (just slow). Planning (`pq.read_metadata`) uses
  pyarrow's native `s3://` resolution.
- **The default object store did NOT lift the CPU baseline** (1.69M, ~identical to the
  §9.1 10 GiB-cap 1.70M). The host-Arrow read still spills (~21 GiB even with the ~72 GiB
  aggregate store -- the decoded 240M-row intermediate exceeds RAM), but spilling was
  never the CPU bottleneck; the 64-core pandas-tokenize throughput is. Removing the cap
  cleaned up the config without moving the number.

S3-direct result JSONs live alongside the cache ones under
`benchmark_results/v3/cluster_s3/read_tokenize_benchmark_{cpu,gpu,hybrid}.json`.

## 10. Commits

- Ray Data (`ray-worktree`, branch `data-gpu-direct-parquet-read`, `d812e2242d`):
  `read_parquet_gpu` + `gpu_parquet_datasource.py` (+ exports).
- TFM project (main repo, branch `main`, `b1f344e`): on-device tokenizer,
  `benchmark_read_tokenize.py`, v3 result JSONs, `requirements-gpu.txt`.
- Cloud run (main repo): `cluster/ray-{cpu,gpu}-tfm.yaml`, `src/gpu_read.py`
  (stock-Ray `read_parquet_gpu` shim), `src/cloud_utils.py` (S3->NVMe cache +
  cluster-metadata collector), `benchmark_read_tokenize.py` cluster/S3/cache
  flags, and `benchmark_results/v3/cluster/` JSONs.
- Parity re-run (main repo, §9.5): `cluster/ray-{cpu,gpu}-tfm.yaml` now install the
  worktree Ray `3.0.0.dev0` dev wheel (file-mounted) + dev-symlink `ray/data`, use
  the default object store, and anchor the dataset rsync excludes so the worktree's
  `ray/data` package ships; `benchmark_read_tokenize.py` gains signed-creds cudf
  `storage_options` so GPU-direct reads `s3://` in-container; results in
  `benchmark_results/v3/cluster/` (NVMe, dev Ray) and `.../cluster_s3/` (S3-direct).
