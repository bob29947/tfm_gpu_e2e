# SPDX-License-Identifier: Apache-2.0
"""COLD partition sweep driver for the back-half GPU engines on a Ray cluster.

WHY A DRIVER (cold per config)
------------------------------
The first AWS read+tokenize run made every GPU number *cold*: the CuPy/CUDA JIT
caches were wiped cluster-wide before each single-shot run so the GPU timing
includes its own one-time kernel-compile cost (see
``writeups/gpu_read_tokenize_vram.md`` Section 9). For the back half we also want
to *tune* the hash-partition count around the local DGX optima, which means a
sweep -- and a sweep run in ONE process is warm after the first config (clearing
the on-disk cache mid-process does not un-JIT kernels already loaded into the live
CUDA context). So each ``num_partitions`` is run as a FRESH subprocess preceded by
a cluster-wide cache wipe (``clear_gpu_caches.py``); the per-config JSONs are then
assembled into the standard ``groupby_write_benchmark_<engine>.json`` (best pick +
embedded ``sweep`` + ``"cold": true``), matching the local artifact format.

The CPU baseline needs no cold driver (no GPU JIT); run it once directly:

    python benchmarks/benchmark_groupby_write.py --engine cpu --ray-address auto \
        --data-uri s3://bucket/tokenized_v3 --cache-dir /mnt/nvme/tfm_tok \
        --read-source cache --splits train --results-subdir cluster \
        --instance-type m5dn.4xlarge

Example (GPU cluster, isolated + fused, tuned around the DGX optima, NVMe only):

    python benchmarks/run_groupby_write_cold.py --engine both \
        --num-partitions 4 8 16 32 --input-blocks 4 --ray-address auto \
        --data-uri s3://bucket/tokenized_v3 --cache-dir /mnt/nvme/tfm_tok \
        --splits train --results-subdir cluster --instance-type g6.4xlarge
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

_BENCH_ROOT = Path(__file__).resolve().parent
_PROJECT_DIR = _BENCH_ROOT.parent
RESULTS_ROOT = _BENCH_ROOT / "benchmark_results"


def _cfg_rep(cfg_json: dict) -> dict:
    """The per-partition sweep element from a single-config benchmark JSON.

    The benchmark embeds a one-element ``sweep`` for a single ``--num-partitions``;
    fall back to reconstructing it from the flattened top-level fields."""
    sweep = cfg_json.get("sweep")
    if sweep:
        return sweep[0]
    return {k: cfg_json.get(k) for k in
            ("num_partitions", "engine", "results", "total_in_rows", "total_s", "rows_per_s")}


def run_engine_cold(engine: str, args, results_dir: Path):
    reps = []
    best_json = None
    last_json = None
    best_rps = -1.0
    for npart in args.num_partitions:
        # 1. COLD: wipe the CuPy/CUDA JIT caches on every node before this config.
        if not args.skip_cache_clear:
            print(f"\n### [cold] clear GPU caches before {engine} num_partitions={npart}")
            subprocess.run([args.python, str(_BENCH_ROOT / "clear_gpu_caches.py")], check=False)

        # 2. Single-config run in a FRESH process (cold CUDA context) -> tmp subdir.
        sub = f"{args.results_subdir}/_cold_tmp/{engine}_p{npart}"
        cmd = [args.python, "-u", str(_BENCH_ROOT / "benchmark_groupby_write.py"),
               "--engine", engine, "--dataset", args.dataset,
               "--splits", *args.splits,
               "--num-partitions", str(npart),
               "--input-blocks", str(args.input_blocks),
               "--ray-address", args.ray_address,
               "--read-source", args.read_source,
               "--results-subdir", sub,
               "--shuffle-net", args.shuffle_net,
               "--out-dtype", args.out_dtype,
               "--write-compression", args.write_compression,
               "--rmm-pool-size", args.rmm_pool_size,
               "--spill-memory-limit", args.spill_memory_limit,
               "--build-fraction", str(args.build_fraction)]
        if args.data_uri:
            cmd += ["--data-uri", args.data_uri]
        if args.cache_dir:
            cmd += ["--cache-dir", args.cache_dir]
        if args.instance_type:
            cmd += ["--instance-type", args.instance_type]
        print(f"### [cold] {engine} num_partitions={npart}\n  {' '.join(cmd)}")
        subprocess.run(cmd, check=False)

        # Let the just-finished config's GPU actors fully die so the NEXT config's
        # actors size their RMM pool against freed VRAM. Without this, a config that
        # starts before the prior rank's VRAM is released sizes a too-small pool and
        # OOMs ("Maximum pool size exceeded") even at partition counts that fit clean.
        if npart != args.num_partitions[-1] and args.settle_seconds > 0:
            print(f"  [settle] waiting {args.settle_seconds}s for GPU memory to free")
            time.sleep(args.settle_seconds)

        cfg_path = RESULTS_ROOT / args.dataset / sub / f"groupby_write_benchmark_{engine}.json"
        if not cfg_path.exists():
            print(f"  WARN no result JSON for {engine} num_partitions={npart} (run failed?)")
            reps.append({"num_partitions": npart, "engine": engine, "rows_per_s": None,
                         "error": "no result json (subprocess failed before writing)"})
            continue
        cfg_json = json.loads(cfg_path.read_text())
        last_json = cfg_json
        rep = _cfg_rep(cfg_json)
        rep["num_partitions"] = npart
        reps.append(rep)
        rps = rep.get("rows_per_s") or -1.0
        print(f"  -> {engine} num_partitions={npart}: "
              f"{('%d rows/s' % rps) if rps and rps > 0 else 'FAILED'}")
        if rps and rps > best_rps:
            best_rps, best_json = rps, cfg_json

    # If every config failed, still emit the last parsed JSON so the errors are
    # captured in the results dir (with the full sweep of error reps).
    if best_json is None:
        best_json = last_json
        if best_json is None:
            print(f"  all {engine} configs failed and produced no JSON.")
            return None

    # Assemble: best config at top level (carries full meta), all reps as the sweep.
    best_json["sweep"] = sorted(reps, key=lambda r: r.get("num_partitions", 0))
    best_json["cold"] = True
    best_json["cold_method"] = "clear_gpu_caches.py + fresh process per num_partitions"
    out_path = results_dir / f"groupby_write_benchmark_{engine}.json"
    out_path.write_text(json.dumps(best_json, indent=2))
    rps = best_json.get("rows_per_s")
    print(f"  COLD {engine.upper()} best: num_partitions={best_json.get('num_partitions')} "
          f"-> {(f'{rps:,} rows/s' if rps else 'all configs FAILED')}  JSON -> {out_path}")
    return best_json


def main() -> None:
    p = argparse.ArgumentParser(description="Cold per-config partition sweep for the GPU back-half engines.")
    p.add_argument("--engine", choices=["isolated", "fused", "both"], default="both")
    p.add_argument("--dataset", default="v3")
    p.add_argument("--splits", nargs="+", default=["train"])
    p.add_argument("--num-partitions", type=int, nargs="+", default=[4, 8, 16, 32],
                   help="partition counts to sweep cold (centered on the local DGX optima).")
    p.add_argument("--input-blocks", type=int, default=4,
                   help="coalesce the materialized input to this many blocks (= nranks kills insert idle).")
    p.add_argument("--ray-address", default="auto")
    p.add_argument("--data-uri", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--read-source", choices=["cache", "local"], default="cache")
    p.add_argument("--results-subdir", default="cluster")
    p.add_argument("--instance-type", default=None)
    p.add_argument("--shuffle-net", default="nvlink",
                   help="nvlink = use the real node network as-is (cloud); cloud-like = UCX_TLS=^cuda_ipc.")
    p.add_argument("--out-dtype", choices=["int64", "int32"], default="int64")
    p.add_argument("--write-compression", default="default",
                   choices=["default", "snappy", "zstd", "none"])
    p.add_argument("--rmm-pool-size", default="auto")
    p.add_argument("--spill-memory-limit", default="auto")
    p.add_argument("--build-fraction", type=float, default=0.5)
    p.add_argument("--settle-seconds", type=int, default=20,
                   help="pause between cold configs so the prior config's GPU actors release "
                        "VRAM before the next sizes its RMM pool (avoids spurious OOM).")
    p.add_argument("--keep-tmp", action="store_true", help="keep the per-config _cold_tmp JSONs.")
    p.add_argument("--skip-cache-clear", action="store_true",
                   help="do NOT wipe GPU caches between configs (debug only; runs become warm).")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    engines = ["isolated", "fused"] if args.engine == "both" else [args.engine]
    results_dir = RESULTS_ROOT / args.dataset / args.results_subdir
    results_dir.mkdir(parents=True, exist_ok=True)

    finals = {}
    for engine in engines:
        print(f"\n{'=' * 78}\nCOLD SWEEP: {engine}  partitions={args.num_partitions}\n{'=' * 78}")
        finals[engine] = run_engine_cold(engine, args, results_dir)

    if not args.keep_tmp:
        shutil.rmtree(results_dir / "_cold_tmp", ignore_errors=True)

    # Summary vs the CPU baseline (if its JSON is already in the results dir).
    cpu_path = results_dir / "groupby_write_benchmark_cpu.json"
    cpu_rps = json.loads(cpu_path.read_text()).get("rows_per_s") if cpu_path.exists() else None
    print(f"\n{'=' * 78}\nCOLD SWEEP SUMMARY [{args.dataset}]  results -> {results_dir}\n{'=' * 78}")
    if cpu_rps:
        print(f"  CPU baseline: {cpu_rps:,} rows/s")
    for engine in engines:
        fj = finals.get(engine)
        if fj and fj.get("rows_per_s"):
            rps = fj["rows_per_s"]
            extra = f" (num_partitions={fj.get('num_partitions')})"
            vs = f" -> {rps / cpu_rps:.2f}x vs CPU" if cpu_rps else ""
            print(f"  best {engine.upper():8s}: {rps:,} rows/s{extra}{vs}")
        else:
            print(f"  best {engine.upper():8s}: FAILED (all configs)")


if __name__ == "__main__":
    main()
