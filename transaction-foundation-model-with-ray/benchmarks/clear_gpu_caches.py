# SPDX-License-Identifier: Apache-2.0
"""Clear GPU JIT/compile caches on every Ray node so a benchmark run starts cold.

CuPy/CUDA cache compiled kernels under the user's HOME on each node, and that
cache persists across separate benchmark processes. The CPU read+tokenize path has
no GPU JIT, so to keep the GPU/hybrid runs apples-to-apples with the cold CPU run
(see writeups/gpu_read_tokenize_vram.md Section 9.5), wipe those caches on all
nodes before each GPU/hybrid run -- the GPU number then includes its own one-time
kernel-compile cost (no warm-up advantage).

Usage (on the cluster head, e.g. via `ray exec <cluster.yaml> '...'`):
    python clear_gpu_caches.py
"""
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

ray.init(address="auto", logging_level="ERROR")


@ray.remote(num_cpus=0)
def _clear():
    import os
    import shutil
    import socket

    cleared = []
    for p in ("~/.cupy", "~/.cudf", "~/.cache/numba", "~/.nv/ComputeCache", "~/.cache/cupy"):
        fp = os.path.expanduser(p)
        if os.path.isdir(fp):
            shutil.rmtree(fp, ignore_errors=True)
            cleared.append(p)
    return socket.gethostname(), cleared


nodes = [n["NodeID"] for n in ray.nodes() if n.get("Alive")]
res = ray.get([
    _clear.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n, soft=False)).remote()
    for n in nodes
])
for host, cleared in res:
    print(f"  cleared on {host}: {cleared}")
ray.shutdown()
