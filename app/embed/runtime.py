"""ONNX Runtime tuning shared by the three fastembed models.

The service runs three ONNX sessions per query (dense embedder, BM25, cross-encoder).
By default each session's worker threads spin-wait for a while after every call, so the
next session's threads find the cores busy: measured on a 16-core machine, a query took
~1.4 s instead of ~0.3 s. fastembed exposes no way to set the relevant session option, so
this wraps onnxruntime's InferenceSession to switch spinning off before any model loads.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

_patched = False


def disable_thread_spinning() -> None:
    """Idempotent: make every new onnxruntime session sleep idle threads instead of spinning."""
    global _patched
    if _patched:
        return
    import onnxruntime as ort

    original_init = ort.InferenceSession.__init__

    def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
        if sess_options is not None:
            sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            sess_options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        original_init(self, path_or_bytes, sess_options, *args, **kwargs)

    ort.InferenceSession.__init__ = __init__
    _patched = True


def cgroup_cpu_limit(root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """CPUs allowed by a container's CPU quota (cgroup v2 or v1), or None if unlimited.

    onnxruntime sizes its thread pool from the host's core count, so in a container
    limited to 2 CPUs on a 32-core host it would start 32 threads that fight over 2."""
    try:
        quota, period = (root / "cpu.max").read_text().split()[:2]
        if quota != "max":
            return max(1, math.ceil(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        quota = int((root / "cpu" / "cpu.cfs_quota_us").read_text())
        period = int((root / "cpu" / "cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def onnx_threads(configured: int = 0) -> int | None:
    """Threads per ONNX model: the configured value, else the CPUs this process may use
    when that is fewer than the machine has, else None (onnxruntime's default)."""
    if configured > 0:
        return configured
    limits = [n for n in (cgroup_cpu_limit(),) if n]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    usable = min(limits, default=None)
    if usable is None or usable >= (os.cpu_count() or usable):
        return None
    return usable
