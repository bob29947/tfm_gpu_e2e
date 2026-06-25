# SPDX-License-Identifier: Apache-2.0
"""COLD driver for the ORIG read+tokenize GPU engines (gpu/fused + hybrid) on a Ray cluster.

WHY A DRIVER (cold per config)
------------------------------
Like the modified project's read+tokenize / e2e cloud runs, we want every GPU
number COLD: the CuPy/CUDA JIT caches are wiped cluster-wide before each single-shot
run so the GPU timing includes its own one-time kernel-compile cost (no warm-up
advantage, and -- the point -- hybrid vs fused are directly comparable regardless of
order). A sweep run in ONE process is warm after the first config, so each
(engine, block, gpu_fraction) is a FRESH subprocess preceded by a cluster-wide cache
wipe (``clear_gpu_caches.py``). The per-config JSONs are assembled into the standard
``read_tokenize_benchmark_<engine>.json`` (best feasible + embedded sweep + ``"cold": true``).

Pass the local-tuned optimum as ``--block-sizes <BEST> [fallbacks] --gpu-fractions
<BESTFRAC>``; the smaller fallbacks cover an OOM on the 24 GB L4 (the orig tokenizer
is heavy: per-batch GPU sort + string transforms + host vocab map).

Example (orig GPU cluster, NVMe -> VRAM, cold, both engines):

    python benchmarks/run_read_tokenize_cold.py --engine both \
        --ray-address auto --dataset v3 \
        --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
        --cache-dir /mnt/nvme/tfm_data --read-source cache \
        --block-sizes 8388608 4194304 2097152 --gpu-fractions 0.25 \
        --results-subdir cluster --instance-type g6.4xlarge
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
RESULTS_ROOT = _BENCH_ROOT / "benchmark_results"


def run_engine_cold(engine: str, args, results_dir: Path):
    configs = [(b, f) for b in args.block_sizes for f in args.gpu_fractions]
    reps = []
    best_rps = -1.0
    best_rec = None
    meta_json = None
    for (block, frac) in configs:
        if not args.skip_cache_clear:
            print(f"\n### [cold] clear GPU caches before {engine} B={block} frac={frac}")
            subprocess.run([args.python, str(_BENCH_ROOT / "clear_gpu_caches.py")], check=False)

        sub = f"{args.results_subdir}/_cold_tmp/{engine}_B{block}_f{frac}"
        cmd = [args.python, "-u", str(_BENCH_ROOT / "benchmark_read_tokenize.py"),
               "--engine", engine, "--dataset", args.dataset,
               "--block-sizes", str(block), "--gpu-fractions", str(frac),
               "--ray-address", args.ray_address,
               "--read-source", args.read_source,
               "--results-subdir", sub,
               "--cufile-policy", args.cufile_policy]
        if args.splits:
            cmd += ["--splits", *args.splits]
        if args.data_uri:
            cmd += ["--data-uri", args.data_uri]
        if args.cache_dir:
            cmd += ["--cache-dir", args.cache_dir]
        if args.instance_type:
            cmd += ["--instance-type", args.instance_type]
        print(f"### [cold] {engine} B={block} frac={frac}\n  {' '.join(cmd)}")
        subprocess.run(cmd, check=False)

        if (block, frac) != configs[-1] and args.settle_seconds > 0:
            print(f"  [settle] waiting {args.settle_seconds}s for GPU memory to free")
            time.sleep(args.settle_seconds)

        cfg_path = RESULTS_ROOT / args.dataset / sub / f"read_tokenize_benchmark_{engine}.json"
        if not cfg_path.exists():
            print(f"  WARN no result JSON for {engine} B={block} frac={frac} (run failed?)")
            reps.append({"block": block, "gpu_fraction": frac, "rows_per_s": None,
                         "error": "no result json (subprocess failed before writing)"})
            continue
        cfg_json = json.loads(cfg_path.read_text())
        meta_json = cfg_json
        rec = dict((cfg_json.get("configs") or [{}])[0])
        reps.append(rec)
        rps = rec.get("rows_per_s") or -1.0
        print(f"  -> {engine} B={block} frac={frac}: "
              f"{('%d rows/s' % rps) if rps and rps > 0 else 'FAILED'}")
        if rps and rps > best_rps:
            best_rps, best_rec = rps, dict(rec)

    if meta_json is None:
        print(f"  all {engine} configs failed and produced no JSON.")
        return None

    final = dict(meta_json)
    final["engine"] = engine
    final["configs"] = sorted(reps, key=lambda r: (r.get("block") or 0, r.get("gpu_fraction") or 0))
    final["best"] = best_rec or {"rows_per_s": None, "error": "all configs failed"}
    final["cold"] = True
    final["cold_method"] = "clear_gpu_caches.py + fresh process per (block, gpu_fraction)"
    out_path = results_dir / f"read_tokenize_benchmark_{engine}.json"
    out_path.write_text(json.dumps(final, indent=2))
    print(f"  COLD {engine.upper()} -> {out_path}")
    b = final["best"]
    if b.get("rows_per_s"):
        print(f"    best B={b.get('block'):,} frac={b.get('gpu_fraction')}: {b['rows_per_s']:,} rows/s")
    return final


def main() -> None:
    p = argparse.ArgumentParser(description="Cold per-config driver for the orig read+tokenize engines.")
    p.add_argument("--engine", choices=["gpu", "hybrid", "both"], default="both")
    p.add_argument("--dataset", default="v3")
    p.add_argument("--splits", nargs="+", default=None)
    p.add_argument("--block-sizes", type=int, nargs="+", default=[8388608, 4194304, 2097152],
                   help="cold block sizes to try (best first + smaller OOM fallbacks).")
    p.add_argument("--gpu-fractions", type=float, nargs="+", default=[0.25])
    p.add_argument("--ray-address", default="auto")
    p.add_argument("--data-uri", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--read-source", choices=["cache", "s3", "local"], default="cache")
    p.add_argument("--results-subdir", default="cluster")
    p.add_argument("--instance-type", default=None)
    p.add_argument("--cufile-policy", default="KVIKIO")
    p.add_argument("--settle-seconds", type=int, default=25,
                   help="pause between cold configs so the prior config's GPU actors free VRAM.")
    p.add_argument("--keep-tmp", action="store_true")
    p.add_argument("--skip-cache-clear", action="store_true")
    p.add_argument("--cpu-baseline-json", default=None,
                   help="optional CPU baseline json to print the speedup ratio in the summary.")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    engines = ["gpu", "hybrid"] if args.engine == "both" else [args.engine]
    results_dir = RESULTS_ROOT / args.dataset / args.results_subdir
    results_dir.mkdir(parents=True, exist_ok=True)

    finals = {}
    for engine in engines:
        print(f"\n{'=' * 78}\nCOLD READ+TOKENIZE [ORIG]: {engine}  "
              f"blocks={args.block_sizes} fractions={args.gpu_fractions}\n{'=' * 78}")
        finals[engine] = run_engine_cold(engine, args, results_dir)

    if not args.keep_tmp:
        shutil.rmtree(results_dir / "_cold_tmp", ignore_errors=True)

    cpu_rps = None
    if args.cpu_baseline_json and Path(args.cpu_baseline_json).exists():
        try:
            cpu_rps = json.loads(Path(args.cpu_baseline_json).read_text())["results"][0]["rows_per_s"]
        except Exception:
            cpu_rps = None

    print(f"\n{'=' * 78}\nCOLD READ+TOKENIZE SUMMARY [ORIG, {args.dataset}]  results -> {results_dir}\n{'=' * 78}")
    if cpu_rps:
        print(f"  CPU baseline (reused): {cpu_rps:,} rows/s")
    for engine in engines:
        fj = finals.get(engine)
        if not fj:
            print(f"  {engine:8s}: FAILED (no JSON)")
            continue
        b = fj.get("best", {})
        rps = b.get("rows_per_s")
        if rps:
            vs = f" -> {rps / cpu_rps:.2f}x vs CPU" if cpu_rps else ""
            print(f"  {engine:8s}: {rps:,} rows/s (B={b.get('block'):,}, frac={b.get('gpu_fraction')}){vs}")
        else:
            print(f"  {engine:8s}: FAILED")


if __name__ == "__main__":
    main()
