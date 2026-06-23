# SPDX-License-Identifier: Apache-2.0
"""Generate the tokenized parquet INPUT for the back-half (groupby/build/write)
benchmark, on local NVMe.

This runs the first-half GPU read+tokenize (``ray.data.read_parquet_gpu`` +
``GPUTokenizer``) over the raw TabFormer splits and persists a flat, GPU-native
columnar schema:

    uc_key (int64), ts (int64), tok_00..tok_11 (int32), label (int64)

(The 2-D ``token_ids`` tensor is split into 12 columns by
``src.gpu_sequence.split_token_matrix`` so the data is shuffle-native for the GPU
hash shuffle and trivially stacked back for the CPU baseline.) This generation is
*not* part of any timed benchmark; it just stages the input once.

Output: ``<out-root>/<dataset>/<split>/`` (one Parquet dir per split).

Example:
    python benchmarks/gen_tokenized_input.py --dataset v1 --num-gpus 4
    python benchmarks/gen_tokenized_input.py --dataset v3 --num-gpus 8
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

_BENCH_ROOT = Path(__file__).resolve().parent
_PROJECT_DIR = _BENCH_ROOT.parent
if str(_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIR))

os.environ.setdefault("RAY_DISABLE_USAGE_STATS", "1")

import ray  # noqa: E402
import ray.data  # noqa: E402

from src import ray_common as C  # noqa: E402
from src.gpu_sequence import split_token_matrix  # noqa: E402

DATASETS = {"v1": "temporal_split", "v3": "temporal_split_v3"}
SPLITS = ("train", "val", "test")

TOKENIZER_COLUMNS = [
    "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
    "Merchant Name", "Merchant State", "Zip", "MCC", "Is Fraud?",
]


def _raw_split_dir(dataset: str) -> Path:
    override = os.environ.get("TFM_SPLIT_DIR")
    return Path(override) if override else _PROJECT_DIR / "data" / "TabFormer" / DATASETS[dataset]


def main() -> None:
    p = argparse.ArgumentParser(description="Stage tokenized parquet input for the back-half benchmark.")
    p.add_argument("--dataset", choices=list(DATASETS), default="v1")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    p.add_argument("--out-root", default=None,
                   help="output root (default: data/TabFormer/tokenized_<dataset> under the repo).")
    p.add_argument("--num-cpus", type=int, default=64)
    p.add_argument("--num-gpus", type=int, default=4)
    p.add_argument("--num-rows-per-block", type=int, default=2097152)
    p.add_argument("--gpu-fraction", type=float, default=0.25)
    p.add_argument("--cufile-policy", default="KVIKIO")
    args = p.parse_args()

    raw_dir = _raw_split_dir(args.dataset)
    missing = [s for s in args.splits if not (raw_dir / f"{s}.parquet").exists()]
    if missing:
        raise SystemExit(f"Missing raw {args.dataset} split parquet(s) under {raw_dir}: {missing}")

    out_root = Path(args.out_root) if args.out_root else (
        _PROJECT_DIR / "data" / "TabFormer" / f"tokenized_{args.dataset}")
    out_root.mkdir(parents=True, exist_ok=True)

    ctx = ray.data.DataContext.get_current()
    ctx.enable_progress_bars = False
    ray.init(num_cpus=args.num_cpus, num_gpus=args.num_gpus, include_dashboard=False,
             logging_level="ERROR", _node_ip_address="127.0.0.1",
             runtime_env=C.JOB_RUNTIME_ENV)

    read_gpu = getattr(ray.data, "read_parquet_gpu", None)
    if read_gpu is None:
        raise SystemExit("ray.data.read_parquet_gpu missing -- run on the worktree dev Ray.")

    from src.ray_tokenize import GPUTokenizer
    concurrency = max(1, int(round(args.num_gpus / args.gpu_fraction)))

    try:
        for split in args.splits:
            out_dir = out_root / split
            t0 = time.time()
            ds = read_gpu(
                [str(raw_dir / f"{split}.parquet")],
                fn_constructor=GPUTokenizer,
                fn_constructor_kwargs={"merchant_hash_size": C.MERCHANT_HASH_SIZE},
                columns=TOKENIZER_COLUMNS,
                num_rows_per_block=args.num_rows_per_block,
                align_to_row_groups=True,
                num_gpus=args.gpu_fraction,
                concurrency=concurrency,
                cufile_policy=args.cufile_policy,
            ).map_batches(split_token_matrix, batch_format="numpy")
            import shutil
            shutil.rmtree(out_dir, ignore_errors=True)
            ds.write_parquet(str(out_dir))
            n = ray.data.read_parquet(str(out_dir)).count()
            print(f"[{split:5s}] {n:,} rows -> {out_dir}  ({time.time() - t0:.1f}s)")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
