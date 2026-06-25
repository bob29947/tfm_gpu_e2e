# orig_nb02_e2e — original TFM NB02 pipeline, runnable on this project's Ray

This is a **self-contained copy of the original `tfm_orig` NB02 sequence-prep
pipeline**, dropped in here so it can run on this project's Ray 3.0.0.dev0
dev-wheel + RAPIDS 25.10 stack and AWS cluster tooling. It produces the
end-to-end NVMe→NVMe number for the *un-optimized* baseline pipeline
(cuDF GPU tokenize + Ray-default CPU groupby/build/write).

## The algorithm is unchanged

The tokenizer and sequence builder are copied **verbatim** from `tfm_orig`:
- `src/ray_tokenize.py` — `GPUTokenizer` (cuDF) + `build_sequences`
- `src/tokenizer/` — the original cuDF financial tokenizer
- `src/ray_common.py` — `SEQ_LENGTH=4096`, `SEQ_CHUNK_SIZE=315`, `MERCHANT_HASH_SIZE=2000`

The timed pipeline in `benchmarks/benchmark_e2e.py` is exactly NB02 cell 16:

```
read_parquet
  -> map_batches(GPUTokenizer, batch_format="cudf", batch_size=16384, num_gpus=1)
  -> groupby("uc_key").map_groups(build_sequences)
  -> write_parquet
```

The **only** deviation from the notebook is the tokenizer actor-pool size:
`ActorPoolStrategy(size=num_gpus)` (one actor per GPU) instead of the notebook's
hard-coded `size=2`, so the baseline uses all 4 L4s. No other algorithm change.

## The only change made to run it "over here"

`cluster/ray-gpu-orig.yaml`'s `/home/ray/tfm` file-mount points at the **absolute
path of this folder** (instead of `"."`), so `ray up` mounts only this folder and
works from any CWD — it does **not** mount the surrounding
`transaction-foundation-model-with-ray` repo. Everything else (Ray 3.0.0.dev0 dev
wheel + cudf/cupy/kvikio 25.10, the same `s3://bobbwang-tfm-gpu-e2e/temporal_split_v3`
data, the same g6.4xlarge hardware) is identical to this project's GPU runs. The
cluster name is `ray-gpu-orig-bobbwang` — a **separate** cluster that never touches
`ray-gpu-tfm-bobbwang`.

## Run on AWS (NVMe → NVMe, both scopes)

```bash
cd /raid/spark-team/bobbwang/projects/tfm_gpu_e2e/transaction-foundation-model-with-ray/orig_nb02_e2e
RAY=/raid/spark-team/bobbwang/projects/tfm_gpu_e2e/.venv-ray-launcher-dev/bin/ray

$RAY up cluster/ray-gpu-orig.yaml -y                       # ~15 min (4x g6.4xlarge + RAPIDS)

$RAY exec cluster/ray-gpu-orig.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/benchmark_e2e.py \
     --scope both --ray-address auto --dataset v3 \
     --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
     --cache-dir /mnt/nvme/tfm_data --read-source cache \
     --out-dir /mnt/nvme/tfm_e2e_orig_out \
     --results-subdir cluster --instance-type g6.4xlarge'

$RAY rsync-down cluster/ray-gpu-orig.yaml \
  /home/ray/tfm/benchmarks/benchmark_results/v3/cluster/e2e_benchmark_orig.json \
  benchmarks/benchmark_results/v3/cluster/e2e_benchmark_orig.json

$RAY down cluster/ray-gpu-orig.yaml -y                     # tear down when done
```

`--scope both` runs combined (train+val+test, 240M) then train (191.96M), each a
single NVMe→NVMe wall clock. Use `--scope combined` or `--scope train` for one.

## Read + tokenize benchmark (orig GPU tokenizer)

`benchmarks/benchmark_read_tokenize.py` times the **read + tokenize** stage only
(read → tokenize → materialize, no groupby/build/write) for the **original**
`GPUTokenizer`, through the same two GPU paths as the modified project's
`benchmark_read_tokenize.py`, so the numbers are directly comparable:

- `--engine hybrid` — `read_parquet` → host RAM → H2D → GPU tokenize.
- `--engine gpu` — `read_parquet_gpu` → each chunk decoded straight into VRAM → GPU tokenize.

There is no `cpu` engine here (the orig folder ships only the GPU tokenizer); the
CPU baseline is implementation-independent, so reuse the modified project's
`read_tokenize_benchmark_cpu.json` via `--cpu-baseline-json` to print the ratio.

**Local tune (4 GPUs + 64 CPUs).** The orig folder has no `data/` dir, so point
`$TFM_SPLIT_DIR` at the modified repo's v3 splits and sweep around the modified
optimum (`block=8,388,608`, `gpu_fraction=0.25`):

```bash
cd /raid/spark-team/bobbwang/projects/tfm_gpu_e2e/transaction-foundation-model-with-ray
TFM_SPLIT_DIR="$PWD/data/TabFormer/temporal_split_v3" \
.venv/bin/python orig_nb02_e2e/benchmarks/benchmark_read_tokenize.py \
  --engine both --dataset v3 --num-cpus 64 --num-gpus 4 \
  --block-sizes 2097152 4194304 8388608 --gpu-fractions 0.5 0.3333 0.25 0.125 \
  --cpu-baseline-json benchmarks/benchmark_results/v3/read_tokenize_benchmark_cpu.json
```

**Cloud (4× g6.4xlarge L4, NVMe cache, COLD).** Same cluster as the e2e run (the
`ray/data` dev-symlink in `cluster/ray-gpu-orig.yaml` gives the fused engine
`read_parquet_gpu`). Pass the local-tuned optimum first, then smaller blocks as
L4-OOM fallbacks:

```bash
cd /raid/spark-team/bobbwang/projects/tfm_gpu_e2e/transaction-foundation-model-with-ray/orig_nb02_e2e
RAY=/raid/spark-team/bobbwang/projects/tfm_gpu_e2e/.venv-ray-launcher-dev/bin/ray

$RAY up cluster/ray-gpu-orig.yaml -y --no-config-cache

$RAY exec cluster/ray-gpu-orig.yaml \
  'cd /home/ray/tfm && AWS_DEFAULT_REGION=us-west-2 python -u benchmarks/run_read_tokenize_cold.py \
     --engine both --ray-address auto --dataset v3 \
     --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
     --cache-dir /mnt/nvme/tfm_data --read-source cache \
     --block-sizes 8388608 4194304 2097152 --gpu-fractions 0.25 \
     --results-subdir cluster --instance-type g6.4xlarge'

for e in gpu hybrid; do $RAY rsync-down cluster/ray-gpu-orig.yaml \
  /home/ray/tfm/benchmarks/benchmark_results/v3/cluster/read_tokenize_benchmark_$e.json \
  benchmarks/benchmark_results/v3/cluster/read_tokenize_benchmark_$e.json; done

$RAY down cluster/ray-gpu-orig.yaml -y
```

## Optional: local correctness check (any GPU box, no AWS)

`src/data_gen.py` makes a synthetic TabFormer dataset with the real schema:

```bash
cd .../orig_nb02_e2e
python -c "import sys; sys.path.insert(0,'.'); from src.data_gen import generate; import os; \
  d='_scratch/synth_v3'; os.makedirs(d,exist_ok=True); df=generate(n_users=1000,avg_txns_per_user=600,seed=42); \
  n=len(df); a=int(n*.8); b=int(n*.9); df.iloc[:a].to_parquet(f'{d}/train.parquet'); \
  df.iloc[a:b].to_parquet(f'{d}/val.parquet'); df.iloc[b:].to_parquet(f'{d}/test.parquet')"

TFM_SPLIT_DIR=$PWD/_scratch/synth_v3 python -u benchmarks/benchmark_e2e.py \
  --scope train --num-gpus 4 --read-source local --out-dir $PWD/_scratch/e2e_out --limit-rows 2000000
```

Expect a valid `input_ids` `list[4096]` parquet under `_scratch/e2e_out`.

## Requirements to run

- This project's launcher venv (`../../.venv-ray-launcher-dev`) for the `ray` CLI +
  boto3, and AWS creds for the `503960270539` account (same as the other clusters).
- The Ray 3.0.0.dev0 wheel at
  `/bobbwang/projects/vectorized_vs_naive_step3_dedup/wheels/ray-3.0.0.dev0-cp310-cp310-manylinux2014_x86_64.whl`
  (file-mounted by the cluster YAML; also in `s3://bobbwang-tfm-gpu-e2e/wheels/`).
- The raw v3 parquet at `s3://bobbwang-tfm-gpu-e2e/temporal_split_v3` (already there).
