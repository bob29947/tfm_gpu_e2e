# SPDX-License-Identifier: Apache-2.0
"""COLD driver for the end-to-end GPU engines (isolated + fused) on a Ray cluster.

WHY A DRIVER (cold per config)
------------------------------
Like the read+tokenize and back-half cloud runs, we want every GPU number COLD:
the CuPy/CUDA JIT caches are wiped cluster-wide before each single-shot run so the
GPU timing includes its own one-time kernel-compile cost (no warm-up advantage,
and -- the point here -- no benefit to running before or after the other GPU
engine, so isolated vs fused are directly comparable regardless of order). A sweep
run in ONE process is warm after the first config, so each (engine, scope,
num_partitions) is a FRESH subprocess preceded by a cluster-wide cache wipe
(``clear_gpu_caches.py``). The per-config JSONs are assembled into the standard
``e2e_benchmark_<engine>.json`` (best per scope + embedded partition sweep +
``"cold": true``).

The CPU baseline has no GPU JIT, so it is run once directly (both scopes in one
process); pass ``--engine all`` to include it.

Example (GPU cluster, isolated + fused, both scopes, NVMe -> NVMe, tuned around
the cloud-L4 optima):

    python benchmarks/run_e2e_cold.py --engine both --scope both \
        --ray-address auto --dataset v3 \
        --data-uri s3://bobbwang-tfm-gpu-e2e/temporal_split_v3 \
        --cache-dir /mnt/nvme/tfm_data --read-source cache \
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

# Tuned partition counts (cloud L4 optima from the back-half run): fused prefers 8
# (24 GB L4 OOMs lower) with 16 as the combined-scope fallback; isolated prefers 32.
TUNED_PARTITIONS = {"fused": [8, 16], "isolated": [32]}


def _scope_result(cfg_json: dict, scope: str) -> dict:
    for r in cfg_json.get("results", []):
        if r.get("scope") == scope:
            return r
    # single-scope run: fall back to the only result.
    res = cfg_json.get("results") or []
    return res[0] if res else {}


def run_gpu_engine_cold(engine: str, args, results_dir: Path):
    partitions = args.num_partitions or TUNED_PARTITIONS[engine]
    scope_entries = []
    meta_json = None
    for scope in args.scopes:
        reps = []
        best_rps = -1.0
        best_rec = None
        for npart in partitions:
            if not args.skip_cache_clear:
                print(f"\n### [cold] clear GPU caches before {engine} {scope} p={npart}")
                subprocess.run([args.python, str(_BENCH_ROOT / "clear_gpu_caches.py")], check=False)

            sub = f"{args.results_subdir}/_cold_tmp/{engine}_{scope}_p{npart}"
            cmd = [args.python, "-u", str(_BENCH_ROOT / "benchmark_e2e.py"),
                   "--engine", engine, "--dataset", args.dataset, "--scope", scope,
                   "--num-partitions", str(npart),
                   "--input-blocks", str(args.input_blocks),
                   "--read-block", str(args.read_block),
                   "--read-gpu-fraction", str(args.read_gpu_fraction),
                   "--build-fraction", str(args.build_fraction),
                   "--ray-address", args.ray_address,
                   "--read-source", args.read_source,
                   "--results-subdir", sub,
                   "--shuffle-net", args.shuffle_net,
                   "--out-dtype", args.out_dtype,
                   "--write-compression", args.write_compression,
                   "--rmm-pool-size", args.rmm_pool_size,
                   "--spill-memory-limit", args.spill_memory_limit]
            if args.data_uri:
                cmd += ["--data-uri", args.data_uri]
            if args.cache_dir:
                cmd += ["--cache-dir", args.cache_dir]
            if args.out_dir:
                cmd += ["--out-dir", args.out_dir]
            if args.instance_type:
                cmd += ["--instance-type", args.instance_type]
            print(f"### [cold] {engine} {scope} p={npart}\n  {' '.join(cmd)}")
            subprocess.run(cmd, check=False)

            if npart != partitions[-1] and args.settle_seconds > 0:
                print(f"  [settle] waiting {args.settle_seconds}s for GPU memory to free")
                time.sleep(args.settle_seconds)

            cfg_path = RESULTS_ROOT / args.dataset / sub / f"e2e_benchmark_{engine}.json"
            if not cfg_path.exists():
                print(f"  WARN no result JSON for {engine} {scope} p={npart} (run failed?)")
                reps.append({"num_partitions": npart, "rows_per_s": None,
                             "error": "no result json (subprocess failed before writing)"})
                continue
            cfg_json = json.loads(cfg_path.read_text())
            meta_json = cfg_json
            rec = _scope_result(cfg_json, scope)
            rec = dict(rec)
            rec["num_partitions"] = npart
            reps.append(rec)
            rps = rec.get("rows_per_s") or -1.0
            print(f"  -> {engine} {scope} p={npart}: "
                  f"{('%d rows/s' % rps) if rps and rps > 0 else 'FAILED'}")
            if rps and rps > best_rps:
                best_rps, best_rec = rps, dict(rec)

        if best_rec is None:
            best_rec = {"scope": scope, "rows_per_s": None,
                        "error": "all partition configs failed"}
        best_rec["scope"] = scope
        best_rec["partition_sweep"] = sorted(reps, key=lambda r: r.get("num_partitions", 0))
        scope_entries.append(best_rec)

    if meta_json is None:
        print(f"  all {engine} configs failed and produced no JSON.")
        return None

    final = dict(meta_json)
    final["results"] = scope_entries
    final["cold"] = True
    final["cold_method"] = "clear_gpu_caches.py + fresh process per (scope, num_partitions)"
    out_path = results_dir / f"e2e_benchmark_{engine}.json"
    out_path.write_text(json.dumps(final, indent=2))
    print(f"  COLD {engine.upper()} -> {out_path}")
    for e in scope_entries:
        rps = e.get("rows_per_s")
        print(f"    [{e['scope']}] best p={e.get('num_partitions')}: "
              f"{(f'{rps:,} rows/s' if rps else 'FAILED')}")
    return final


def run_cpu_direct(args, results_dir: Path):
    """CPU has no GPU JIT -> run once (both scopes in one process), un-cold."""
    print(f"\n{'=' * 78}\nCPU (natural, direct) scopes={args.scopes}\n{'=' * 78}")
    scope_arg = "both" if set(args.scopes) == {"combined", "train"} else args.scopes[0]
    cmd = [args.python, "-u", str(_BENCH_ROOT / "benchmark_e2e.py"),
           "--engine", "cpu", "--dataset", args.dataset, "--scope", scope_arg,
           "--ray-address", args.ray_address, "--read-source", args.read_source,
           "--results-subdir", args.results_subdir]
    for flag, val in (("--data-uri", args.data_uri), ("--cache-dir", args.cache_dir),
                      ("--out-dir", args.out_dir), ("--instance-type", args.instance_type)):
        if val:
            cmd += [flag, val]
    print("  " + " ".join(cmd))
    subprocess.run(cmd, check=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Cold per-config driver for the e2e GPU engines.")
    p.add_argument("--engine", choices=["isolated", "fused", "both", "all"], default="both",
                   help="GPU engines to run cold; 'all' also runs the CPU baseline (direct).")
    p.add_argument("--dataset", default="v3")
    p.add_argument("--scope", choices=["combined", "train", "both"], default="both")
    p.add_argument("--num-partitions", type=int, nargs="+", default=None,
                   help="override the per-engine tuned partition sweep.")
    p.add_argument("--input-blocks", type=int, default=4)
    p.add_argument("--read-block", type=int, default=8388608)
    p.add_argument("--read-gpu-fraction", type=float, default=0.25)
    p.add_argument("--build-fraction", type=float, default=0.5)
    p.add_argument("--ray-address", default="auto")
    p.add_argument("--data-uri", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--read-source", choices=["cache", "local"], default="cache")
    p.add_argument("--results-subdir", default="cluster")
    p.add_argument("--instance-type", default=None)
    p.add_argument("--shuffle-net", default="nvlink")
    p.add_argument("--out-dtype", choices=["int64", "int32"], default="int64")
    p.add_argument("--write-compression", default="default",
                   choices=["default", "snappy", "zstd", "none"])
    p.add_argument("--rmm-pool-size", default="auto")
    p.add_argument("--spill-memory-limit", default="auto")
    p.add_argument("--settle-seconds", type=int, default=25,
                   help="pause between cold configs so the prior config's GPU actors free VRAM.")
    p.add_argument("--keep-tmp", action="store_true")
    p.add_argument("--skip-cache-clear", action="store_true")
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    args.scopes = ["combined", "train"] if args.scope == "both" else [args.scope]
    gpu_engines = (["isolated", "fused"] if args.engine in ("both", "all")
                   else [args.engine])
    results_dir = RESULTS_ROOT / args.dataset / args.results_subdir
    results_dir.mkdir(parents=True, exist_ok=True)

    # CPU first (cheap, gives the baseline JSON for the speedup print).
    if args.engine == "all":
        run_cpu_direct(args, results_dir)

    finals = {}
    for engine in gpu_engines:
        print(f"\n{'=' * 78}\nCOLD E2E: {engine}  scopes={args.scopes} "
              f"partitions={args.num_partitions or TUNED_PARTITIONS[engine]}\n{'=' * 78}")
        finals[engine] = run_gpu_engine_cold(engine, args, results_dir)

    if not args.keep_tmp:
        shutil.rmtree(results_dir / "_cold_tmp", ignore_errors=True)

    # Summary vs the CPU baseline (per scope) if present.
    cpu_path = results_dir / "e2e_benchmark_cpu.json"
    cpu_json = json.loads(cpu_path.read_text()) if cpu_path.exists() else None
    print(f"\n{'=' * 78}\nCOLD E2E SUMMARY [{args.dataset}]  results -> {results_dir}\n{'=' * 78}")
    for scope in args.scopes:
        cpu_rps = _scope_result(cpu_json, scope).get("rows_per_s") if cpu_json else None
        print(f"  [{scope}] CPU baseline: {cpu_rps:,} rows/s" if cpu_rps else f"  [{scope}]")
        for engine in gpu_engines:
            fj = finals.get(engine)
            if not fj:
                continue
            rec = _scope_result(fj, scope)
            rps = rec.get("rows_per_s")
            if rps:
                vs = f" -> {rps / cpu_rps:.2f}x vs CPU" if cpu_rps else ""
                print(f"    {engine:8s}: {rps:,} rows/s (p={rec.get('num_partitions')}){vs}")
            else:
                print(f"    {engine:8s}: FAILED")


if __name__ == "__main__":
    main()
