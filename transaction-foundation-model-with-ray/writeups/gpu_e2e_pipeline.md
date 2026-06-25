# End-to-end TFM sequence-prep on GPU: read+tokenize -> groupby+build+write

## TL;DR

The two halves of the TFM sequence-prep pipeline -- **read+tokenize**
(`writeups/gpu_read_tokenize_vram.md`) and **groupby+build_sequences+write**
(`writeups/gpu_groupby_build_write.md`) -- are stitched into one **end-to-end**
benchmark timed as a single NVMe -> NVMe wall-clock:

```
read -> tokenize -> groupby(uc_key) -> build_sequences -> write
```

Three engines, run on the **same hardware and cloud as the half-benchmarks**:

- **cpu** (natural, Ray defaults): one streamed execution, `read_parquet ->
  map_batches(cpu_tokenize_batch) -> groupby.map_groups(build_sequences) ->
  write_parquet`.
- **isolated** (GPU steps, non-fused): hybrid read+tokenize (`read_parquet -> H2D
  -> GPU tokenize`) + the isolated back half (GPU shuffle -> GPU build -> CPU
  write), with host Arrow blocks between every stage.
- **fused** (the two fused operators together): `read_parquet_gpu` (disk->VRAM
  read+tokenize) feeding `gpu_groupby_map_write` (VRAM-resident shuffle +
  on-device build + GPU parquet write).

Two **scopes** are run and the better kept: **combined** = train+val+test as one
job (240.00M rows -> 768,102 sequences), and **train** only (191.96M rows ->
614,874 sequences). All three engines emit identical sequence counts per scope
(and train matches the standalone back-half's 614,874), confirming correctness.

**Cloud headline (4-node, NVMe -> NVMe, all cold), combined scope:**

| Engine | rows/s (combined) | vs CPU | rows/s (train) | vs CPU |
|---|---|---|---|---|
| CPU baseline (4x `m5dn.4xlarge`, 64 vCPU) | 1.19M | 1.00x | 1.22M | 1.00x |
| Isolated GPU (4x `g6.4xlarge` L4) | 3.20M | 2.69x | 2.57M | 2.12x |
| **Fused GPU (4x `g6.4xlarge` L4)** | **4.83M** | **4.06x** | **4.55M** | **3.74x** |

**Local DGX (4x V100-32GB, 4 GPU / 64 CPU cap, NVLink), combined scope:**

| Engine | rows/s (combined) | vs CPU | rows/s (train) | vs CPU |
|---|---|---|---|---|
| CPU baseline | 1.40M | 1.00x | 1.39M | 1.00x |
| Isolated GPU | 2.96M | 2.11x | 2.68M | 1.93x |
| **Fused GPU** | **5.15M** | **3.67x** | **5.00M** | **3.60x** |

The fused end-to-end pipeline is **~4x the CPU baseline** on the real 4-node L4
cloud and **~3.7x** on the local V100 box, and **combined beats train** for every
engine (more rows amortize the one-time GPU/actor start-up).

---

## 1. Scope and the one-clock timing model

The clock is a single wall-clock from the **raw parquet read on NVMe** to the
**sequences parquet write on NVMe**; `rows_per_s = input_rows / e2e_s`. Unlike the
back-half benchmark (which excluded the read), the read is **in** the clock -- this
is a true end-to-end run.

**The natural materialize handoff.** The fused/hybrid read uses fractional-GPU
actors (16 @ `num_gpus=0.25` = all 4 GPUs) while the back half uses full-GPU
shuffle ranks (1 per GPU = all 4 GPUs). They cannot hold the GPUs simultaneously,
so the front half must finish and release the GPUs before the back half starts.
That boundary is a `materialize()` -- exactly the NB02 structure (the tokenizer
output is held in memory, then consumed by the back half) -- and it stays **inside**
the clock:

```mermaid
flowchart LR
  R["read_parquet_gpu / read_parquet"] --> T["tokenize"]
  T --> H["materialize + coalesce to nranks blocks<br/>(frees GPU read actors)"]
  H --> SH["GPU shuffle (rapidsmpf + UCXX)"]
  SH --> B["build_sequences (on device)"]
  B --> W["write parquet -> NVMe"]
  R -. "one clock: raw NVMe read -> sequences NVMe write" .- W
```

Per-phase sub-times are reported only where they fall out cleanly: fused
(`read_tokenize_s` / `backhalf_s`), isolated (`read_tokenize_s` / `shuffle_s` /
`build_s` / `write_s`); the CPU engine is one fused streamed execution, so it
reports the total only.

## 2. Tuned knobs (reused, not re-tuned)

The engines reuse the per-half tuned configs:

- read+tokenize (fused and hybrid front halves): `block=8,388,608`,
  `gpu_fraction=0.25` (16 actors on 4 GPUs).
- fused back half: `--input-blocks 4` (= nranks, kills the shuffle insert idle),
  snappy (cudf default), `int64`; `num_partitions` = 8 local V100 / 16 cloud L4
  (see Section 5.1 on the L4 OOM that lifts the optimum).
- isolated back half: `--build-fraction 0.5` (8 build actors), `num_partitions` =
  8 local / 32 cloud; `--input-blocks 4`.
- isolated **hybrid tokenize batch** = `--hybrid-batch 1,048,576` (row-group sized).
  This is **decoupled from the 8.4M fused read block**: the through-RAM hybrid path
  goes Arrow host block -> `cudf.from_arrow_host`, which trips a CUDA
  `invalid argument` on an 8.4M-row batch on the 24 GB L4. The fused
  `read_parquet_gpu` path is unaffected (it decodes straight into VRAM).

## 3. Local DGX results (4x V100-32GB, NVLink)

Capped at 4 GPUs / 64 CPUs to mirror the cloud budget; read from local NVMe,
sequences written to local NVMe.

| Scope | Engine | rows/s | e2e (s) | best `num_partitions` | sequences |
|---|---|---|---|---|---|
| combined (240.00M) | cpu | 1,404,258 | 170.9 | -- | 768,102 |
| combined | isolated | 2,958,943 | 81.1 | 8 | 768,102 |
| combined | **fused** | **5,150,793** | **46.6** | **8** | 768,102 |
| train (191.96M) | cpu | 1,386,886 | 138.4 | -- | 614,874 |
| train | isolated | 2,683,706 | 71.5 | 8 | 614,874 |
| train | **fused** | **4,998,636** | **38.4** | **4** | 614,874 |

Fused per-phase (combined): read+tokenize 32.1s, back half 14.5s -- the
read+tokenize front half dominates the e2e (the back half is well-hidden), exactly
as the two half-benchmarks predict (read+tokenize ~12M rows/s, back half ~13M
rows/s -> serialized ~5M rows/s end-to-end).

## 4. Cloud results (4-node AWS, NVMe -> NVMe, all cold)

Same two clusters as the half-benchmarks: CPU = 4x `m5dn.4xlarge` (64 vCPU); GPU =
4x `g6.4xlarge` (4x NVIDIA L4-24GB + 64 vCPU), `us-west-2`, worktree Ray
`3.0.0.dev0` + RAPIDS 25.10. The raw v3 parquet is staged S3 -> per-node NVMe
(un-timed); sequences are GPU/CPU-written to NVMe. Every GPU number is **cold**
(CuPy/CUDA caches wiped + fresh process per config), so isolated vs fused are
order-independent and directly comparable.

| Scope | Engine | rows/s | e2e (s) | best `num_partitions` | sequences |
|---|---|---|---|---|---|
| combined (240.00M) | cpu | 1,188,868 | 201.9 | -- | 768,102 |
| combined | isolated | 3,195,460 | 75.1 | 32 | 768,102 |
| combined | **fused** | **4,829,864** | **49.7** | **16** | 768,102 |
| train (191.96M) | cpu | 1,215,019 | 158.0 | -- | 614,874 |
| train | isolated | 2,574,999 | 74.5 | 32 | 614,874 |
| train | **fused** | **4,547,583** | **42.2** | **16** | 614,874 |

Fused vs CPU: **4.06x** (combined) / **3.74x** (train). Fused per-phase (combined):
read+tokenize 28.8s, back half 20.8s.

### 4.1 Findings

- **Fusion wins big end-to-end: ~4x the CPU baseline on the real 4-node L4
  cloud.** The disk->VRAM read (`read_parquet_gpu`) plus the VRAM-resident
  shuffle+build+write (`gpu_groupby_map_write`) keep the bulky data off the host
  Arrow path the whole way; the only host round trip is the in-memory tokenized
  handoff between halves.
- **Combined beats train for every engine** (more rows amortize the ~one-time
  GPU/actor/UCXX start-up), so the larger, more complete train+val+test dataset is
  also the faster-throughput one.
- **The fused L4 partition optimum is 16 for the e2e** (not 8 as in the back-half-
  only run): with the read now in the clock and the 240M-row combined input, the
  24 GB L4 **OOMs the fused shuffle at `num_partitions=8`** (`GPUShuffleActor.
  finish_and_extract` MemoryError); `16` is the smallest feasible and fastest. The
  32 GB V100 has headroom and prefers fewer (8 / 4).
- **Isolated needed the decoupled hybrid batch.** At the tuned 8.4M read block the
  hybrid Arrow->cuDF conversion hit a CUDA `invalid argument` on the L4; a
  row-group-sized (1.05M) tokenize batch fixes it with no effect on the fused path.
  Isolated reaches **2.69x** (combined) / **2.12x** (train) the CPU baseline -- well
  below fused. Two reasons show in the per-phase split: its front half is the
  through-RAM hybrid read+tokenize (`read_tokenize_s` ~43s vs fused's ~29s
  disk->VRAM -- the same ~1.5x read win the first-half writeup found), and its back
  half pays host round trips between every GPU stage (shuffle -> host -> build ->
  host -> CPU write: shuffle ~20s + build ~7s + write ~5s).
- **Head/worker `ray/data` parity must follow worker registration.** The fused
  `GPUShuffleActor` only unpickles if every node has the worktree `ray/data`; the
  `ray rsync-up ... --all-nodes` parity sync must run **after** all 4 workers
  register (a sync done right after `ray up`, before the autoscaler brings up the
  workers, leaves the late workers on the stale image and the actor dies in
  `__init__`). See `writeups/gpu_groupby_build_write.md` Section 11.4.

## 5. Reproduction

```bash
# --- Local DGX (4 GPU / 64 CPU), read+write local NVMe ---
python benchmarks/benchmark_e2e.py --engine all --scope both --dataset v3 \
    --num-gpus 4 --num-cpus 64 --input-blocks 4 \
    --num-partitions 4 8 --out-dir /local/nvme/tfm_e2e_out \
    --results-subdir local_nvlink
# (isolated/fused sweep num_partitions; cpu ignores it.)

# --- Cloud CPU (4x m5dn.4xlarge), raw S3 -> NVMe, sequences -> NVMe ---
ray up cluster/ray-cpu-tfm.yaml -y --no-config-cache
ray exec cluster/ray-cpu-tfm.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/benchmark_e2e.py \
     --engine cpu --scope both --ray-address auto --dataset v3 \
     --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
     --cache-dir /mnt/nvme/tfm_data --out-dir /mnt/nvme/tfm_e2e_out \
     --read-source cache --results-subdir cluster --instance-type m5dn.4xlarge'
ray down cluster/ray-cpu-tfm.yaml -y

# --- Cloud GPU (4x g6.4xlarge L4): cold isolated + fused, both scopes ---
ray up cluster/ray-gpu-tfm.yaml -y --no-config-cache
ray rsync-up cluster/ray-gpu-tfm.yaml \
  ../ray-worktree/python/ray/data/ /home/ray/ray_dev/data/ --all-nodes   # head/worker parity
ray exec cluster/ray-gpu-tfm.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/run_e2e_cold.py \
     --engine both --scope both --ray-address auto --dataset v3 \
     --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
     --cache-dir /mnt/nvme/tfm_data --out-dir /mnt/nvme/tfm_e2e_out \
     --read-source cache --results-subdir cluster --instance-type g6.4xlarge'
ray down cluster/ray-gpu-tfm.yaml -y
```

Results: `benchmark_results/v3/local_nvlink/e2e_benchmark_{cpu,isolated,fused}.json`
(local) and `benchmark_results/v3/cluster/e2e_benchmark_{cpu,isolated,fused}.json`
(cloud). Each GPU JSON is `"cold": true` with an embedded partition sweep per scope;
every record is self-describing (instance type, GPU model + VRAM, library versions,
per-node cache stats) and carries the per-phase breakdown.

## 6. Deliverables

- `benchmarks/benchmark_e2e.py` -- the end-to-end benchmark (cpu/isolated/fused,
  combined+train scopes, one NVMe->NVMe clock with the natural materialize handoff,
  cloud S3->NVMe cache + NVMe output + cluster-wide row count, self-describing JSON).
- `benchmarks/run_e2e_cold.py` -- cold per-(scope, num_partitions) driver (cache
  wipe + fresh process + VRAM settle) so the GPU engines are order-independent.
- e2e reproduction blocks in `cluster/ray-{cpu,gpu}-tfm.yaml`; result JSONs in
  `benchmark_results/v3/{local_nvlink,cluster}/`.
