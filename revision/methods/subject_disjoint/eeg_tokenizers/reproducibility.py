"""Scoped RNGs and full-state digests for the corrected inductive protocol.

The scoped torch RNG is process-global: run neural fits sequentially within a
process. Parallel neural experiments must use separate processes.
"""
from contextlib import contextmanager
import hashlib
import json
import random
import threading
from pathlib import Path
import numpy as np

PROTOCOL_VERSION = 'paper2-inductive-v2'
_RNG_LOCK = threading.RLock()

def array_digest(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(json.dumps([a.shape, a.dtype.str]).encode())
    if a.dtype.hasobject:
        h.update(json.dumps(a.tolist(), sort_keys=True, default=str).encode())
    else:
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()

def _jsonable(value):
    if isinstance(value, np.ndarray):
        return {'array_sha256': array_digest(value)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value

def state_digest(value):
    return hashlib.sha256(json.dumps(_jsonable(value), sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def implementation_digest():
    """All local package source bytes, including uncommitted repairs."""
    root=Path(__file__).parent
    h=hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        h.update(path.relative_to(root).as_posix().encode());h.update(path.read_bytes())
    return h.hexdigest()

def torch_state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(array_digest(value.detach().cpu().numpy()).encode())
    return h.hexdigest()

@contextmanager
def seeded_rng(seed, deterministic=True):
    """Seed/reset Python, NumPy and torch without affecting later fits.

    CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before process startup for
    deterministic matrix multiplication. Unsupported deterministic kernels fail
    explicitly; they are not silently replaced by a stochastic implementation.
    """
    with _RNG_LOCK:
        py_state, np_state = random.getstate(), np.random.get_state()
        try:
            import torch
        except ImportError:
            torch = None
        random.seed(int(seed)); np.random.seed(int(seed))
        if torch is None:
            try:
                yield
            finally:
                random.setstate(py_state); np.random.set_state(np_state)
            return
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        old_benchmark, old_cudnn = torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(seed))
                if deterministic:
                    torch.use_deterministic_algorithms(True)
                    torch.backends.cudnn.benchmark = False
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                yield
        finally:
            torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
            torch.backends.cudnn.benchmark = old_benchmark
            torch.backends.cudnn.deterministic = old_cudnn
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
            torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
            random.setstate(py_state); np.random.set_state(np_state)
