# SPDX-License-Identifier: Apache-2.0
"""Cloud helpers for the read+tokenize benchmark on a multi-node Ray cluster.

Two utilities, both used by ``benchmarks/benchmark_read_tokenize.py`` when run
against an AWS cluster (``--ray-address auto``):

* ``cache_to_all_nodes`` -- the **S3 -> local NVMe -> GPU** read path. cuDF /
  Ray read fastest from local disk, and reading from S3 is "never direct", so we
  first sync the dataset from S3 to each node's local instance-store NVMe (one
  download task pinned per node), then point the read at those local paths.
* ``collect_cluster_env`` -- gathers per-node metadata (EC2 instance type, GPU
  model + VRAM, CPU count, library versions, Ray node resources) so every result
  JSON is self-describing: you can tell exactly what hardware / software produced
  each number.
"""

from __future__ import annotations

import os
import socket
import time
from typing import Any, Dict, List, Optional, Sequence


# --------------------------------------------------------------------------- #
# Per-node probes (run inside a Ray task on each node).
# --------------------------------------------------------------------------- #
def _imds_instance_type() -> Optional[str]:
    """EC2 instance type via IMDSv2 (best-effort; None off-EC2)."""
    import urllib.request

    try:
        tok_req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        token = urllib.request.urlopen(tok_req, timeout=1.0).read().decode()
        md_req = urllib.request.Request(
            "http://169.254.169.254/latest/meta-data/instance-type",
            headers={"X-aws-ec2-metadata-token": token},
        )
        return urllib.request.urlopen(md_req, timeout=1.0).read().decode()
    except Exception:
        return None


def _gpu_info() -> Dict[str, Any]:
    """GPU model names + total VRAM (best-effort via pynvml)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        names, mem_total = [], None
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            names.append(name.decode() if isinstance(name, bytes) else name)
            if mem_total is None:
                mem_total = int(pynvml.nvmlDeviceGetMemoryInfo(h).total)
        pynvml.nvmlShutdown()
        return {"names": names, "count": len(names),
                "mem_total_bytes": mem_total,
                "mem_total_gib": round(mem_total / 2**30, 1) if mem_total else None}
    except Exception:
        return {"names": [], "count": 0, "mem_total_bytes": None, "mem_total_gib": None}


def _lib_versions() -> Dict[str, Optional[str]]:
    """Installed dist versions (no heavy imports -- reads dist-info metadata)."""
    from importlib import metadata

    dists = {
        "ray": "ray", "cudf": "cudf-cu12", "cupy": "cupy-cuda12x",
        "kvikio": "kvikio-cu12", "pyarrow": "pyarrow", "pandas": "pandas",
        "numpy": "numpy", "scikit-learn": "scikit-learn", "s3fs": "s3fs",
    }
    out: Dict[str, Optional[str]] = {}
    for short, dist in dists.items():
        try:
            out[short] = metadata.version(dist)
        except Exception:
            out[short] = None
    return out


def _alive_node_ids() -> List[str]:
    import ray

    return [n["NodeID"] for n in ray.nodes() if n.get("Alive")]


def _one_task_per_node(remote_fn, *args):
    """Schedule ``remote_fn`` once on every alive node (hard node affinity)."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    refs = [
        remote_fn.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(nid, soft=False)
        ).remote(*args)
        for nid in _alive_node_ids()
    ]
    return ray.get(refs)


# --------------------------------------------------------------------------- #
# S3 -> local NVMe cache (one download per node).
# --------------------------------------------------------------------------- #
def cache_to_all_nodes(
    data_uri: str,
    local_dir: str,
    files: Sequence[str] = ("train.parquet", "val.parquet", "test.parquet"),
) -> Dict[str, Any]:
    """Sync ``{data_uri}/{f}`` -> ``{local_dir}/{f}`` on **every** node.

    Idempotent: a file already present at the right size is skipped, so re-runs
    on a warm cache are instant. Returns local paths (identical on every node)
    plus per-node timing for the result metadata.
    """
    import ray

    region = os.environ.get("AWS_DEFAULT_REGION", "us-west-2")

    @ray.remote(num_cpus=2)
    def _dl(uri: str, dest: str, fnames: Sequence[str]) -> Dict[str, Any]:
        # Use boto3 (sync botocore) rather than s3fs/aiobotocore: in the Docker
        # container the async IMDS credential fetch falls back to unsigned
        # requests, whereas sync botocore resolves the EC2 instance-role creds
        # reliably (verified: get_credentials() -> method "iam-role").
        import boto3
        from botocore.config import Config

        bucket, _, prefix = uri[len("s3://"):].partition("/")
        os.makedirs(dest, exist_ok=True)
        s3 = boto3.client("s3", region_name=region,
                          config=Config(max_pool_connections=16,
                                        retries={"max_attempts": 5, "mode": "standard"}))
        per_file = []
        for fn in fnames:
            key = f"{prefix.rstrip('/')}/{fn}" if prefix else fn
            dst = os.path.join(dest, fn)
            try:
                remote_size = int(s3.head_object(Bucket=bucket, Key=key)["ContentLength"])
            except Exception:
                remote_size = None
            if os.path.exists(dst) and remote_size and os.path.getsize(dst) == remote_size:
                per_file.append({"file": fn, "bytes": os.path.getsize(dst),
                                 "seconds": 0.0, "skipped": True})
                continue
            t0 = time.time()
            s3.download_file(bucket, key, dst)
            dt = time.time() - t0
            nbytes = os.path.getsize(dst)
            per_file.append({"file": fn, "bytes": nbytes, "seconds": round(dt, 2),
                             "skipped": False,
                             "MBps": round(nbytes / 2**20 / dt, 1) if dt > 0 else None})
        return {"host": socket.gethostname(), "dest": dest, "files": per_file}

    t0 = time.time()
    per_node = _one_task_per_node(_dl, data_uri, local_dir, list(files))
    wall = round(time.time() - t0, 2)
    local_paths = [os.path.join(local_dir, fn) for fn in files]
    return {
        "data_uri": data_uri,
        "local_dir": local_dir,
        "files": list(files),
        "local_paths": local_paths,
        "num_nodes": len(per_node),
        "wall_seconds": wall,
        "per_node": per_node,
    }


# --------------------------------------------------------------------------- #
# S3 prefix (directory tree) -> local NVMe cache (one sync per node).
# --------------------------------------------------------------------------- #
def cache_prefix_to_all_nodes(data_uri: str, local_dir: str) -> Dict[str, Any]:
    """Mirror **every object** under the S3 prefix ``data_uri`` to ``local_dir`` on
    **every** node, preserving the prefix-relative subpaths.

    The back-half tokenized input is a directory tree of many Parquet part files
    (one subdir per split: ``train/``, ``val/``, ``test/``), so unlike
    ``cache_to_all_nodes`` (a fixed list of named files) this lists the prefix and
    mirrors the whole tree. Each node ends up with the *full* input on its local
    NVMe (the read tasks can land on any node), exactly like the read+tokenize
    cache. Idempotent: an object already present at the right size is skipped, so
    re-runs on a warm cache are instant. Returns per-node timing for the metadata.
    """
    import ray

    region = os.environ.get("AWS_DEFAULT_REGION", "us-west-2")

    @ray.remote(num_cpus=4)
    def _dl(uri: str, dest: str) -> Dict[str, Any]:
        import boto3
        from botocore.config import Config

        bucket, _, prefix = uri[len("s3://"):].partition("/")
        prefix = prefix.rstrip("/")
        s3 = boto3.client("s3", region_name=region,
                          config=Config(max_pool_connections=32,
                                        retries={"max_attempts": 5, "mode": "standard"}))
        paginator = s3.get_paginator("list_objects_v2")
        downloaded = skipped = total_bytes = dl_bytes = 0
        t0 = time.time()
        for page in paginator.paginate(Bucket=bucket, Prefix=f"{prefix}/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/"):
                    continue
                rel = key[len(prefix) + 1:]
                dst = os.path.join(dest, rel)
                size = int(obj["Size"])
                total_bytes += size
                if os.path.exists(dst) and os.path.getsize(dst) == size:
                    skipped += 1
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                s3.download_file(bucket, key, dst)
                downloaded += 1
                dl_bytes += os.path.getsize(dst)
        dt = time.time() - t0
        return {"host": socket.gethostname(), "dest": dest,
                "downloaded": downloaded, "skipped": skipped,
                "total_bytes": total_bytes, "seconds": round(dt, 2),
                "MBps": round(dl_bytes / 2**20 / dt, 1) if dt > 0 and dl_bytes else None}

    t0 = time.time()
    per_node = _one_task_per_node(_dl, data_uri, local_dir)
    wall = round(time.time() - t0, 2)
    return {
        "data_uri": data_uri,
        "local_dir": local_dir,
        "num_nodes": len(per_node),
        "wall_seconds": wall,
        "per_node": per_node,
    }


# --------------------------------------------------------------------------- #
# Per-node output dir helpers (multi-node NVMe writes scatter part files).
# --------------------------------------------------------------------------- #
def reset_dir_all_nodes(path: str) -> None:
    """``rmtree`` + ``makedirs`` of ``path`` on **every** node.

    The fused GPU writer (and Ray's writers) emit part files onto the *local* NVMe
    of whichever node runs each write, but the fused operator only creates the
    output dir on the driver -- so a worker rank's ``cudf.to_parquet`` would hit a
    missing dir. Creating the (clean) dir on all nodes both fixes that and clears
    any stale part files from a prior config so a cluster-wide row count is exact.
    """
    import ray

    @ray.remote(num_cpus=0)
    def _reset(p: str) -> None:
        import shutil

        shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p, exist_ok=True)

    _one_task_per_node(_reset, path)


def count_rows_all_nodes(out_dir: str) -> int:
    """Sum Parquet ``num_rows`` across every node's local copy of ``out_dir``.

    ``write_parquet`` to a per-node NVMe path scatters part files across the
    cluster, so a single-driver ``read_parquet(out_dir).count()`` would see only
    the head's local files. This runs one task per node, reading just the Parquet
    footers (metadata) of that node's local part files, and sums the totals.
    """
    import ray

    @ray.remote(num_cpus=1)
    def _count(d: str) -> int:
        import glob
        import pyarrow.parquet as pq

        total = 0
        for f in glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True):
            try:
                total += pq.read_metadata(f).num_rows
            except Exception:
                pass
        return total

    return int(sum(_one_task_per_node(_count, out_dir)))


# --------------------------------------------------------------------------- #
# Cluster environment metadata.
# --------------------------------------------------------------------------- #
def collect_cluster_env() -> Dict[str, Any]:
    """Per-node hardware/software inventory + a rolled-up summary.

    Designed to be embedded verbatim in each result JSON so a reader can tell
    exactly what cluster (instance type, GPU model, library versions, node count)
    produced the numbers.
    """
    import ray

    @ray.remote(num_cpus=0)
    def _probe() -> Dict[str, Any]:
        return {
            "hostname": socket.gethostname(),
            "instance_type": _imds_instance_type(),
            "cpu_count": os.cpu_count(),
            "gpu": _gpu_info(),
            "versions": _lib_versions(),
        }

    per_node = _one_task_per_node(_probe)
    cluster = {}
    try:
        cluster = ray.cluster_resources()
    except Exception:
        cluster = {}

    instance_types = sorted({p["instance_type"] for p in per_node if p.get("instance_type")})
    gpu_models = sorted({n for p in per_node for n in p.get("gpu", {}).get("names", [])})
    gpu_mem = next((p["gpu"]["mem_total_gib"] for p in per_node
                    if p.get("gpu", {}).get("mem_total_gib")), None)
    versions = next((p["versions"] for p in per_node if p.get("versions")), {})

    return {
        "num_nodes": len(per_node),
        "instance_types": instance_types,
        "gpu_model": gpu_models[0] if gpu_models else None,
        "gpu_mem_gib_per_device": gpu_mem,
        "total_cpus": int(cluster.get("CPU", 0)),
        "total_gpus": int(cluster.get("GPU", 0)),
        "versions": versions,
        "per_node": per_node,
    }
