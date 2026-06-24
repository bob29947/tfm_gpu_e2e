# Fused GPU groupby -> build_sequences -> write: the TFM back half on GPU

## TL;DR

The TFM sequence-prep pipeline has two halves. The first
(`writeups/gpu_read_tokenize_vram.md`) is **read + tokenize**. This writeup is the
**back half**: group the tokenized transactions by `(user, card)`, pack each
group's time-ordered transactions into fixed-length causal-LM sequences
(`build_sequences`), and write the sequences to Parquet.

We built a **fully on-GPU fused** back half -- one VRAM-resident execution that
hash-shuffles on the GPU (rapidsmpf + UCXX), runs `build_sequences` on-device, and
GPU-writes each partition straight to NVMe -- then **profiled it, found the real
bottleneck, and tuned it**.

**Timing boundary (this is the key change).** The clock starts only **after the
first-half tokenized output is fully materialized into Ray's object store**, and
stops at the final Parquet write-out. So the timed region is purely
`groupby -> build_sequences -> write`; the 14 GB input Parquet decode is **excluded**
(it stands in for the tokenizer's in-memory output -- the real NB02 back half
consumes its input from memory, not via an intermediate Parquet read). The previous
version of this writeup timed the input read *inside* the clock, which hid the true
back-half cost behind the decode.

On **4x Tesla V100-32GB + 64 CPUs**, **v3 train (191.96M rows)**, back-half-only
(read excluded), writing to local NVMe:

| Engine | rows/s (NVLink) | vs CPU | rows/s (cloud-like) | vs CPU |
|---|---|---|---|---|
| CPU baseline (Ray defaults) | 6.40M | 1.00x | 6.11M | 1.00x |
| Isolated GPU (shuffle / build / write staged) | 7.49M | 1.17x | 6.13M | 1.00x |
| **Fused GPU (shuffle+build+write in VRAM, tuned)** | **13.69M** | **2.14x** | **10.62M** | **1.74x** |

We then reproduced this on **AWS** -- two real 4-node clusters (4x `m5dn.4xlarge` =
64 vCPU for CPU; 4x `g6.4xlarge` = 4x NVIDIA L4-24GB for GPU), NVMe-only and
**all-cold** (CuPy/CUDA caches wiped before each single-shot run, matching the
read+tokenize cloud run). The fused back half hit **10.82M rows/s (2.09x the cold
CPU baseline)** at `num_partitions=8`, closely matching the local cloud-like proxy
(10.62M) -- so the disk->VRAM fusion win holds on real multi-node hardware. See
Section 11.

Four findings:
1. **Fusion still wins, by more.** With the read excluded, the host round trips of
   the *isolated* path (GPU shuffle -> host Arrow -> GPU build -> host -> CPU write)
   cost it dearly: isolated is **1.17x** (NVLink) / **1.00x** (cloud-like), while the
   fused VRAM-resident path is **2.14x / 1.74x**. (Under the old read-included clock
   these were 0.96x and 1.67x -- the decode was masking the gap.)
2. **The real bottleneck was insert-feed idle, not the build or the write.**
   Per-rank profiling (new `RAY_GPU_SHUFFLE_PROFILE`) showed the GPU rank drained
   input blocks *faster than Ray's streaming executor fed them*: with the natural
   ~228 small input blocks the rank sat **idle ~8.2s** between inserts (insert wall
   10.6s for only 2.4s of insert compute). **Coalescing the materialized input into
   a few large blocks** (one per rank) erased the idle and lifted fused from
   ~11.8M to **13.7M rows/s**.
3. **The optimum partition count now diverges by network.** NVLink (fast exchange)
   prefers **few** partitions (4: less per-partition overhead); cloud-like (NVLink
   peer transport off) prefers **more** (16: smaller partitions pipeline the slower
   exchange). The old read-included clock made the exchange look negligible and the
   optimum identical -- excluding the read exposes a real ~22% NVLink->cloud delta.
4. **The build and the write are cheap and well-hidden.** On-device `build_sequences`
   is ~0.6s/rank; the GPU Parquet write is ~1.9s/rank and we overlap it with the next
   partition's extract+build via a background writer pool. snappy (cudf default) is
   the right codec (zstd is encode-bound and slower); int32 output is a ~3-5% extra
   lever (kept off by default to preserve the int64 downstream contract).

Deliverables:
1. An **on-device `build_sequences_gpu`** (`src/gpu_sequence.py`): vectorized
   cuDF/CuPy scatter, validated as an exact sequence-multiset match vs the numpy
   `build_sequences` (downstream-safe). Gains an `out_dtype` knob (int64 default /
   int32 lever).
2. A **fused, profiled, latency-hiding GPU groupby operator** in Ray Data
   (`ray.data ... gpu_groupby_map_write`): the `GPUShuffleOperator` gains an optional
   on-device transform + GPU Parquet writer applied per output partition inside the
   shuffle rank, plus (new) an **overlapped background writer**, **removal of a
   redundant deep copy and a redundant pre-sort**, and an **opt-in per-phase
   profiler** (`RAY_GPU_SHUFFLE_PROFILE`).
3. A **back-half benchmark** (`benchmarks/benchmark_groupby_write.py`) that times the
   back half with the **read excluded** (materialize-then-clock), with cpu / isolated
   / fused engines, a partition sweep, the `--shuffle-net` transfer mode, and tuning
   knobs (`--input-blocks`, `--write-compression`, `--out-dtype`, `--fused-presort`).

---

## 1. Scope, inputs, and the timing boundary

Timed stage: **groupby + build_sequences + write only**, the complement of the
first half's read+tokenize. Input is the pre-tokenized Parquet staged once by
`benchmarks/gen_tokenized_input.py` on local NVMe, in a flat GPU-native schema:

```
uc_key (int64), ts (int64), tok_00..tok_11 (int32), label (int64)
```

**The clock excludes the input read.** Every engine first runs
`ray.data.read_parquet(in_dir).materialize()` **un-timed** (the first-half output
lands in Ray's host object store), then `t0` is taken and only the back half is
timed:

```mermaid
flowchart LR
  R["read_parquet(tokenized).materialize()"] -->|"NOT timed"| T0((t0))
  T0 --> SH["GPU hash shuffle (insert + UCXX exchange)"]
  SH --> BLD["on-device build_sequences"]
  BLD --> W["cudf.to_parquet -> NVMe"]
  W --> T1((t1))
  T0 -. "timed = back half only" .- T1
```

This mirrors the real NB02 pipeline (the back half consumes the tokenizer output in
memory) and stops the 14 GB Parquet decode from dominating -- and therefore hiding --
the back-half cost. The un-timed materialize is reported separately as
`materialize_s`. `build_sequences` packs each `(user, card)` group's ts-ordered
transactions into `<bos> txn1 <sep> txn2 ... <eos> <pad>...` sequences of
`SEQ_LENGTH=4096` tokens, `SEQ_CHUNK_SIZE=315` transactions per sequence
(`1 + 315*(12+1) = 4096`).

## 2. Architecture: isolated vs fused

Ray's object store holds **host (Arrow) blocks only** -- there is no device block
type. So composing the back half from stock operators forces a device->host->device
round trip between the shuffle and the build, and again before the write:

```mermaid
flowchart LR
  subgraph isolated [Isolated GPU - host round trips]
    S1["GPU shuffle rank (num_gpus=1)"] -->|"to_arrow D2H"| OS1[host Arrow block]
    OS1 -->|"H2D cudf"| M1["build_sequences map (fractional GPU)"] -->|D2H| OS2[host block]
    OS2 --> W1[CPU write]
  end
  subgraph fused [Fused GPU - stays in VRAM]
    S2["GPU shuffle rank (num_gpus=1)"] --> T2["on-device build_sequences"] --> W2["cudf.to_parquet -> NVMe (overlapped)"] --> MAN[tiny manifest to host]
  end
```

The fused operator runs the build and the Parquet encode **inside the rapidsmpf
shuffle rank**, on each output partition while it is still resident in VRAM, and
returns only a per-partition manifest (`path`, `num_rows`). The bulky output never
becomes a host Arrow block. This is the exact analogue of the first half's
`read_parquet_gpu`.

## 3. The "pinned to one GPU" question, answered

The rapidsmpf GPU shuffle rank is structurally `@ray.remote(num_gpus=1)` -- one
rank per GPU. Unlike the read half (which packs fractional actors), you **cannot
pack actors per GPU** here. The throughput knobs that replace fractional packing are
the **input-block count** (Section 6.1) and the **output partition count**
(Section 6.2); the build runs inside the full-GPU rank so the pin is not wasted.

## 4. On-device `build_sequences_gpu`

`src/gpu_sequence.py` processes a whole shuffled partition (many `uc_key` groups) in
one vectorized pass: sort by `[uc_key, ts]`; per-row `r = groupby(uc_key).cumcount()`;
`chunk = r // 315`, `j = r % 315`; one CuPy scatter of the `(N, 12)` token matrix
into the `(n_seq, 4096)` output (token field `f` of txn `j` -> column `1 + j*13 + f`;
slot `1 + j*13 + 12` = `<sep>`/`<eos>`; col 0 = `<bos>`; rest `<pad>`); emit
`input_ids` as a cuDF `list[seq_length]` column built from the device buffer (no host
copy), written by `cudf.to_parquet`.

New `out_dtype` arg: `int64` (default, preserves the NB03 contract) or `int32`
(halves the scatter buffer and the Parquet write; ids fit in int32 for the ~6251
vocab). **Correctness bar (downstream-safe):** the output is the *exact same multiset
of sequences* as the numpy `build_sequences` (validated; `out_seqs=614,874` matches
the CPU baseline in every run here). Ties on `ts` may order differently than the
numpy stable sort -- accepted, does not affect pretraining.

## 5. The fused Ray Data operator (mergeable design)

Built additively on Ray's upstream `ShuffleStrategy.GPU_SHUFFLE` (`GPUShuffleOperator`,
rapidsmpf + UCXX), leaving the plain shuffle path unchanged:

- `gpu_shuffle/hash_shuffle.py`: `GPUShuffleActor` / `GPURankPool` /
  `GPUShuffleOperator` gain optional `transform_fn`, `output_path`, `write_kwargs`.
  In `finish_and_extract`, each assembled (key-sorted) partition gets
  `transform_fn(cdf)` on-device and is `cudf.to_parquet`'d straight to NVMe, yielding
  a `(path, num_rows)` manifest row. New in this round, all behind the same path:
  - **Overlapped writer.** A small `ThreadPoolExecutor` (default 2,
    `RAY_GPU_SHUFFLE_WRITE_WORKERS`) runs each partition's `to_parquet` while the rank
    extracts+builds the next; the host I/O (which releases the GIL) overlaps the next
    partition's GPU work. All writes are joined before the generator returns, so
    nothing reads a half-written file.
  - **No defensive deep copy.** rapidsmpf's `extract()` already returns an owned,
    freshly unpacked+concat table, so the per-partition `.copy(deep=True)` was dropped
    (it transiently doubled the partition's VRAM).
  - **Opt-in per-phase profiler** (`RAY_GPU_SHUFFLE_PROFILE=1`): each rank logs
    `insert wall (compute + idle) -> extract | assemble | sort | build | write` with
    `deviceSynchronize` attribution. Off by default (zero overhead).
- `gpu_shuffle/logical_ops.py`: `GPUShuffleMapWrite` logical op (not schema-preserving).
- `gpu_shuffle/api.py`: `gpu_groupby_map_write(ds, key, transform_fn=..., output_path=...,
  num_partitions=..., should_sort=..., write_kwargs=...)`. The fused benchmark passes
  `should_sort=False` because `build_sequences_gpu` re-sorts by `[uc_key, ts]`
  internally -- the operator's key-only pre-sort was redundant.
- `planner/plan_all_to_all_op.py`: planner branch routing the logical op to
  `GPUShuffleOperator`.

Vendored as `ray_changes/0002-data-gpu-fused-groupby.patch`. Requires RAPIDS **25.10**.

## 6. Tuning journey (what moved the numbers)

Starting point (corrected read-excluded clock, untuned: natural input blocks,
operator pre-sort on, no write overlap): **~11.8M rows/s** on v3 train / NVLink.
Ending point: **13.69M rows/s** (2.14x CPU). The per-rank profiler decomposed the
16.2s untuned back half (NVLink, 4 partitions):

| Phase | time/rank | note |
|---|---|---|
| UCXX setup | ~3.0s (once) | actor + communicator init |
| insert **compute** | 2.4s | H2D + hash partition_and_pack of the input |
| insert **idle** | **8.2s** | rank waiting for the executor to feed the next block |
| extract-loop | 2.7s | extract/exchange 0.8 + sort 0.05 + build 0.6 + write 1.9 |

### 6.1 Input-block coalescing erased the insert idle (the big win)

The natural materialized input is ~228 small blocks (~one per staged Parquet file,
plus splits); the GPU rank inserts them serially and drains each far faster than
Ray's streaming executor hands over the next, so it sits **idle ~8.2s** (insert wall
10.6s vs 2.4s of compute). `--input-blocks N` coalesces the materialized input
(`repartition(N, shuffle=False)`, un-timed) into `N` large blocks. At `N = nranks`
(one block per rank) the idle goes to **0.0s** (insert wall == compute == ~1.4s):

| input blocks | blocks/rank | insert wall | idle | back-half rows/s |
|---|---|---|---|---|
| ~228 (natural) | ~57 | 10.6s | 8.2s | 11.8M |
| 16 | 4 | 7.1s | 5.3s | 12.6M |
| 8 | 2 | 5.3s | 3.5s | 13.2M |
| **4 (= nranks)** | **1** | **1.4s** | **0.0s** | **13.4M** |

(rows/s here is the coalescing-only effect at a fixed config; combined with the
no-pre-sort + deep-copy + overlap micro-opts the tuned headline reaches 13.69M. The
coalesce cost is paid in the un-timed `materialize_s`, ~6-10s; in the real NB02
pipeline the tokenizer simply emits few large blocks.)

### 6.2 Output partition count -- and it now diverges by network

With the idle gone, the partition sweep (input-blocks=4):

| num_partitions | rows/s NVLink | rows/s cloud-like |
|---|---|---|
| 4 | **13.69M** | 9.45M |
| 8 | 13.41M | 10.36M |
| 16 | 12.80M | **10.62M** |

NVLink prefers **few** partitions (less per-partition kernel/UCXX/Parquet overhead);
cloud-like prefers **more** (smaller partitions pipeline the slower host-staged
exchange). The old read-included clock plateaued at 16 for both because the decode
dwarfed the exchange. (rapidsmpf requires `total_nparts >= nranks = 4`.)

### 6.3 Write codec and dtype (the extract-loop write, ~1.9s/rank)

At the NVLink optimum, write levers move only ~3-5% (within the ~5-10% run-to-run
variance on the shared box), so they are secondary to 6.1:

- **snappy** (cudf default) is best -- the output is mostly `<pad>`=0 and compresses
  ~10-100x, so the disk I/O is tiny and the cost is the GPU encode.
- **zstd** is clearly worse (encode-bound): avoid.
- **none** writes the full ~20 GB and is I/O-heavier; roughly ties snappy on fast NVMe.
- **int32** output (`--out-dtype int32`) trims ~3-5% (half the scatter+write) but
  changes the downstream contract; kept **off** by default.
- **Overlapped writer** (Section 5) hides the write's host I/O under the next
  partition's GPU work; it helps most at >1 partition/rank (e.g. the cloud optimum,
  or smaller-VRAM GPUs that need more partitions), and is harmless at 1/rank.

## 7. Local-NVLink vs cloud transfer

The GPU shuffle moves data rank-to-rank over **UCXX**, which on this box rides
NVLink/NVSwitch but on the AWS target (4x single-GPU `g6.4xlarge`) rides the node
network. `--shuffle-net cloud-like` sets `UCX_TLS=^cuda_ipc`, disabling the NVLink
peer transport so the exchange falls back to host-staged copy (a PCIe/network-like
path).

| | NVLink | cloud-like | delta |
|---|---|---|---|
| Fused rows/s (best) | 13.69M | 10.62M | **-22%** |
| best num_partitions | 4 | 16 | shifts up |
| Fused vs CPU | 2.14x | 1.74x | still a clear win |

Because the read is no longer in the clock, the exchange is now a **meaningful**
fraction of the (smaller) back half, so cloud-like costs ~22% and wants more
partitions -- the opposite of the old writeup's "~2%, same optimum" (which was an
artifact of the decode dominating). Practical guidance: tune `--input-blocks` (host
feed) on any box, but **re-tune `num_partitions` for the target network** (more
partitions when the exchange is host-staged). Caveat: `^cuda_ipc` on one node still
uses single-node shared memory, an optimistic proxy for real cross-node EFA/TCP.

## 8. Why isolated only ties/slightly-beats CPU but fused wins big

The isolated breakdown (v3 train, NVLink, best=8 partitions): **shuffle 13.5s |
build 8.0s | write 4.1s = 25.6s** (7.49M, 1.17x). The GPU shuffle `to_arrow`s to a
host block; the build `H2D`s it back, builds, then `D2H`s the output for the CPU
write -- two device<->host round trips plus a second actor pool's start-up. The
fused engine does all three in one VRAM-resident streaming execution in **14.0s**
(13.69M, 2.14x), beating the *sum* of the isolated stages. On cloud-like the isolated
host round trips wipe out the GPU advantage entirely (1.00x) while fused holds 1.74x.

## 9. Caveats and future work

- **Start-up + executor overhead now dominate the remainder.** After the idle fix,
  the ~14s NVLink back half is ~3s UCXX setup + ~1.4s insert + ~2.7s extract-loop +
  ~6s Ray streaming-executor / exchange / finalize overhead. The setup amortizes for
  larger data or multi-split jobs; the executor overhead is the next target (e.g. a
  warm rank pool reused across splits).
- **Input coalescing shifts cost to the un-timed materialize** (`repartition`); in
  NB02 the tokenizer would emit few large blocks directly, so this is a property of
  the standalone benchmark, not the fused pipeline.
- **cloud-like was a proxy; the live AWS run is now done (Section 11)** and validated
  it: real 4x `g6.4xlarge` (L4) fused hit 10.82M rows/s vs the proxy's 10.62M. The
  one real-hardware difference is the partition optimum (the 24 GB L4 OOMs at
  `num_partitions=4`, so the sweet spot is 8, not the proxy's 16 -- see Section 11).
- **int32 output** is left off to preserve the int64 NB03 contract; flip
  `--out-dtype int32` if downstream is happy with int32 ids.
- Run-to-run variance on the shared box is ~5-10%.

## 10. Reproduction

```bash
# Stage the tokenized input on NVMe (once; not timed)
python benchmarks/gen_tokenized_input.py --dataset v3 --num-gpus 4

# Tuned fused vs CPU (Ray defaults) vs isolated, NVLink, read-excluded clock.
# --input-blocks 4 (= num GPUs) coalesces the materialized input to kill insert idle.
python benchmarks/benchmark_groupby_write.py --engine all --dataset v3 \
    --splits train --num-cpus 64 --num-gpus 4 --num-partitions 4 8 16 \
    --input-blocks 4 --shuffle-net nvlink --results-subdir local_nvlink

# Same, NVLink peer transport disabled (cloud-like transfer; re-tune partitions)
python benchmarks/benchmark_groupby_write.py --engine all --dataset v3 \
    --splits train --num-gpus 4 --num-partitions 4 8 16 \
    --input-blocks 4 --shuffle-net cloud-like --results-subdir local_cloudlike

# Per-phase rank profiling (insert idle / build / write attribution)
RAY_GPU_SHUFFLE_PROFILE=1 python benchmarks/benchmark_groupby_write.py --engine fused \
    --dataset v3 --splits train --num-gpus 4 --num-partitions 4 --input-blocks 4

# Lever sweeps: write codec / dtype
python benchmarks/benchmark_groupby_write.py --engine fused --dataset v3 \
    --splits train --num-gpus 4 --num-partitions 8 --input-blocks 4 \
    --write-compression snappy --out-dtype int32
```

Results: `benchmarks/benchmark_results/v3/local_{nvlink,cloudlike}/groupby_write_benchmark_{cpu,isolated,fused}.json`
(each fused/isolated JSON embeds the partition `sweep`; every record carries
`"timed": "groupby+build+write (read excluded)"` and `materialize_s`).

## 11. AWS cloud run (4x L4 `g6.4xlarge`, real 4-node, NVMe only, all cold)

We ran the back half on AWS the same way as the read+tokenize cloud run
(`writeups/gpu_read_tokenize_vram.md` Section 9): two real 4-node clusters in
`us-west-2` on the worktree Ray `3.0.0.dev0` + RAPIDS 25.10 (cudf / rapidsmpf /
ucxx).

| Cluster | Instances | Total | Mirrors local |
|---|---|---|---|
| CPU | 4x `m5dn.4xlarge` | 64 vCPU | the 64-CPU baseline |
| GPU | 4x `g6.4xlarge` | 4x NVIDIA L4-24GB + 64 vCPU | the 4-GPU / 64-CPU cap |

Setup, matching the read+tokenize cloud path:
- **Input staged S3 -> per-node NVMe (un-timed).** The tokenized parquet tree
  (`s3://bobbwang-tfm-gpu-e2e/tokenized_v3/{train,val,test}/`, 142 part files) is
  recursively synced to each node's instance-store NVMe (`/mnt/nvme/tfm_tok`,
  `src.cloud_utils.cache_prefix_to_all_nodes`) before the clock -- ~36 s cold,
  ~1 s warm, every node gets the full tree so any read task can land anywhere.
  Sequences are GPU/CPU-written to **NVMe only** (no S3 read or write-back).
- **All runs cold.** `benchmarks/clear_gpu_caches.py` wipes the CuPy/CUDA JIT caches
  cluster-wide before each single-shot config, so each GPU number includes its own
  one-time kernel compile (the CPU pipeline has no GPU JIT -> inherently cold).
  `benchmarks/run_groupby_write_cold.py` runs each `num_partitions` as a **fresh
  process** (a cold CUDA context per config) and assembles the per-engine JSON with
  the embedded sweep.
- **Tuned around the local DGX optima:** `--input-blocks 4` (= nranks, kills the
  insert idle) on the GPU engines; CPU natural (no coalescing); partitions swept
  `4 8 16 32` (centered on NVLink=4 / cloud-like=16). UCXX rides the real node
  network (no `UCX_TLS` override).

### 11.1 Results (v3 train, 191.96M rows; read-excluded clock; NVMe; cold)

| Engine | rows/s (AWS, cold) | best `num_partitions` | vs CPU |
|---|---|---|---|
| CPU baseline (natural) | 5.18M | -- | 1.00x |
| Isolated (shuffle -> host -> build -> host -> CPU write) | 6.69M | 32 | 1.29x |
| **Fused (shuffle+build+write in VRAM)** | **10.82M** | **8** | **2.09x** |

Every engine emits **614,874 sequences** -- identical to the local back half -- and
the count is taken cluster-wide (per-node Parquet footers for CPU, the fused
manifest for fused), confirming correctness across scattered per-node NVMe output.

Cold partition sweeps (rows/s):
- isolated: `4` 3.73M, `8` 6.12M, `16` 6.68M, `32` **6.69M**
- fused: `4` **OOM**, `8` **10.82M**, `16` 9.82M, `32` 10.06M

### 11.2 Local vs AWS

| | local NVLink (V100-32GB) | local cloud-like (V100) | AWS 4-node (L4-24GB) |
|---|---|---|---|
| CPU baseline | 6.40M | 6.11M | 5.18M |
| isolated best | 7.49M | 6.13M | 6.69M |
| fused best | 13.69M (p4) | 10.62M (p16) | 10.82M (p8) |
| fused vs CPU | 2.14x | 1.74x | **2.09x** |

### 11.3 What the cloud numbers say

- **Fused on real 4-node L4 = 10.82M rows/s, 2.09x the cold CPU** -- and it matches
  the local cloud-like proxy (10.62M) almost exactly, so the single-box
  `UCX_TLS=^cuda_ipc` proxy was a faithful stand-in for the real node network. The
  in-VRAM fusion advantage over the host-round-tripping isolated path is
  10.82 / 6.69 = **1.62x** on cloud.
- **The partition optimum is hardware-specific.** NVLink V100 (32 GB) prefers 4; the
  cloud-like proxy preferred 16; the real L4 (24 GB) prefers **8**. The L4 simply
  **OOMs at 4** (48M rows/partition -> the rapidsmpf concat/build needs ~6.7 GiB
  beyond the RMM pool), so 8 is the smallest feasible and, with less per-partition
  overhead than 16/32, the fastest. Guidance: on smaller-VRAM GPUs raise
  `num_partitions` until it fits, then take the smallest feasible count.
- **Isolated only reaches 1.29x.** Its GPU shuffle is ~17.2 s (network-bound
  exchange, flat across partitions); then a host round trip to the build actor pool
  and another to the CPU writer. More partitions help the build/write (p32 best) but
  the two device<->host hops cap it -- fused does all three in VRAM in one ~17.7 s
  streaming execution.
- **Cold needs a VRAM settle.** A naive back-to-back cold sweep made fused OOM at p8
  because the prior config's GPU rank had not released VRAM when the next sized its
  RMM pool; a ~25 s inter-config settle (`--settle-seconds`) fixes it. (Warm, p8 had
  already validated at 10.29M; clean-cold p8 is 10.82M.)

### 11.4 Cloud gotchas (additional to read+tokenize Section 9.4)

- **Head/worker `ray.data` skew.** The worktree (with the fused `GPUShuffleOperator`)
  is dev-symlinked over the wheel on all nodes, but the autoscaler delivered a
  **stale** `/home/ray/ray_dev` to the workers -- the `GPUShuffleActor` failed to
  unpickle (`Can't get attribute '_profile_enabled'` from the worker's older
  `hash_shuffle.py`). Fix after `ray up`:
  `ray rsync-up cluster/ray-gpu-tfm.yaml <worktree>/python/ray/data/ /home/ray/ray_dev/data/ --all-nodes`,
  then verify with a per-node probe that `hash_shuffle._profile_enabled` and
  `api.gpu_groupby_map_write` exist everywhere.
- **Multi-node NVMe output.** `write_parquet`/`cudf.to_parquet` scatter part files
  onto each node's local NVMe, and the fused operator only makes the output dir on
  the driver. The benchmark therefore resets the output dir on every node
  (`reset_dir_all_nodes`) and counts rows cluster-wide (`count_rows_all_nodes` /
  fused manifest) instead of a single-driver `read_parquet(out).count()`.
- **L4 24 GB OOM floor:** `num_partitions >= 8` for v3 train on `g6.4xlarge`.

### 11.5 Reproduction

The cluster YAML headers carry the exact commands. In brief (launcher venv = Ray
`3.0.0.dev0`, must match the cluster):

```bash
# CPU cluster (natural): 5.18M rows/s
ray up cluster/ray-cpu-tfm.yaml -y --no-config-cache
ray exec cluster/ray-cpu-tfm.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/benchmark_groupby_write.py \
     --engine cpu --ray-address auto --dataset v3 --splits train \
     --data-uri s3://bobbwang-tfm-gpu-e2e/tokenized_v3 --cache-dir /mnt/nvme/tfm_tok \
     --read-source cache --results-subdir cluster --instance-type m5dn.4xlarge'
ray down cluster/ray-cpu-tfm.yaml -y

# GPU cluster (cold partition sweep: isolated + fused)
ray up cluster/ray-gpu-tfm.yaml -y --no-config-cache
ray rsync-up cluster/ray-gpu-tfm.yaml \
  ../ray-worktree/python/ray/data/ /home/ray/ray_dev/data/ --all-nodes   # head/worker parity
ray exec cluster/ray-gpu-tfm.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/run_groupby_write_cold.py \
     --engine both --num-partitions 4 8 16 32 --input-blocks 4 --settle-seconds 25 \
     --ray-address auto --dataset v3 --splits train \
     --data-uri s3://bobbwang-tfm-gpu-e2e/tokenized_v3 --cache-dir /mnt/nvme/tfm_tok \
     --read-source cache --results-subdir cluster --instance-type g6.4xlarge'
ray down cluster/ray-gpu-tfm.yaml -y
```

Results: `benchmark_results/v3/cluster/groupby_write_benchmark_{cpu,isolated,fused}.json`
(each GPU JSON is `"cold": true` with the embedded partition `sweep`; CPU is natural,
no sweep). Self-describing: instance type, GPU model + VRAM, library versions,
per-node cache stats, `materialize_s`, and `"timed": "groupby+build+write (read excluded)"`.

## 12. Commits

- Ray Data (`ray-worktree`, branch `data-gpu-fused-shuffle-write`): fused GPU
  groupby -- `GPUShuffleOperator` transform/write extension + **overlapped writer**,
  **deep-copy removal**, **redundant-pre-sort skip**, **`RAY_GPU_SHUFFLE_PROFILE`
  per-phase profiler**; `GPUShuffleMapWrite` logical op; `gpu_groupby_map_write` API;
  planner branch. Vendored as `ray_changes/0002-data-gpu-fused-groupby.patch`.
- TFM project (branch `gpu-fused-groupby-build-write`): `src/gpu_sequence.py`
  (on-device `build_sequences_gpu` + `out_dtype`), `benchmarks/gen_tokenized_input.py`,
  `benchmarks/benchmark_groupby_write.py` (**read-excluded timing**, `--input-blocks`,
  `--write-compression`, `--out-dtype`, `--fused-presort`), RAPIDS 25.10 bump, v3
  result JSONs (`local_nvlink`, `local_cloudlike`).
- Cloud run (Section 11): `benchmark_groupby_write.py` cloud flags
  (`--data-uri`/`--cache-dir`/`--read-source cache`, NVMe output, cluster-wide row
  count); `src/cloud_utils.py` (`cache_prefix_to_all_nodes` recursive S3->NVMe sync,
  `reset_dir_all_nodes`, `count_rows_all_nodes`); `benchmarks/run_groupby_write_cold.py`
  (cold per-config partition sweep driver + inter-config VRAM settle); back-half
  reproduction blocks in `cluster/ray-{cpu,gpu}-tfm.yaml`; cloud result JSONs in
  `benchmark_results/v3/cluster/groupby_write_benchmark_{cpu,isolated,fused}.json`.
