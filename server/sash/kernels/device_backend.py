"""Device abstraction helpers supporting NVIDIA CUDA, AMD ROCm, and Intel XPU.

Keeps all existing CUDA/ROCm paths zero-overhead while enabling native
``torch.xpu`` execution (streams, events, XPUGraph capture, RNG state,
memory/device queries) on Intel Arc / Battlemage GPUs.
"""
from __future__ import annotations

import torch


def is_cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def is_xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    return bool(xpu is not None and xpu.is_available())


def is_gpu_available() -> bool:
    return is_cuda_available() or is_xpu_available()


def is_xpu_device(device=None) -> bool:
    """Return True iff `device` (or the default accelerator) is Intel XPU."""
    if device is None:
        return (not is_cuda_available()) and is_xpu_available()
    if isinstance(device, torch.Tensor):
        return device.device.type == "xpu"
    if isinstance(device, torch.device):
        return device.type == "xpu"
    if isinstance(device, str):
        return torch.device(device).type == "xpu"
    if isinstance(device, int):
        return (not is_cuda_available()) and is_xpu_available()
    return False


def is_gpu_tensor(tensor: torch.Tensor) -> bool:
    """Return True iff `tensor` resides on a CUDA/ROCm or Intel XPU GPU."""
    return tensor.device.type in ("cuda", "xpu")


def default_device_type() -> str:
    return "xpu" if is_xpu_device(None) else "cuda"


def default_device_str(rank: int = 0, tp_size: int = 1) -> str:
    dev_type = default_device_type()
    return f"{dev_type}:{rank}" if tp_size > 1 else dev_type


def device_mod(device=None):
    return torch.xpu if is_xpu_device(device) else torch.cuda


def synchronize(device=None) -> None:
    if is_xpu_device(device):
        if is_xpu_available():
            torch.xpu.synchronize()
    else:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.synchronize()


def current_device(device=None) -> int:
    return int(device_mod(device).current_device())


def set_device(idx: int, device=None) -> None:
    device_mod(device).set_device(idx)


def Stream(device=None):
    mod = device_mod(device)
    if device is None:
        return mod.Stream()
    return mod.Stream(device=device)


def current_stream(device=None):
    mod = device_mod(device)
    if device is None:
        return mod.current_stream()
    return mod.current_stream(device)


def stream_ctx(stream):
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and hasattr(xpu, "Stream") and isinstance(stream, xpu.Stream):
        return xpu.stream(stream)
    return torch.cuda.stream(stream)


def Event(enable_timing: bool = False, device=None):
    return device_mod(device).Event(enable_timing=enable_timing)


def Graph(device=None):
    if is_xpu_device(device):
        return torch.xpu.XPUGraph()
    return torch.cuda.CUDAGraph()


def graph_ctx(graph, stream=None, **kwargs):
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and hasattr(xpu, "XPUGraph") and isinstance(graph, xpu.XPUGraph):
        if stream is not None:
            return xpu.graph(graph, stream=stream, **kwargs)
        return xpu.graph(graph, **kwargs)
    if stream is not None:
        return torch.cuda.graph(graph, stream=stream, **kwargs)
    return torch.cuda.graph(graph, **kwargs)


def get_rng_state(device=None):
    return device_mod(device).get_rng_state()


def set_rng_state(state, device=None) -> None:
    device_mod(device).set_rng_state(state)


def get_device_name(device=None) -> str:
    mod = device_mod(device)
    if device is None:
        return mod.get_device_name()
    return mod.get_device_name(device)


def get_device_properties(device=None):
    mod = device_mod(device)
    if device is None:
        return mod.get_device_properties()
    return mod.get_device_properties(device)


def make_pinned_zeros(*shape, dtype=None, device=None) -> torch.Tensor:
    """Allocate a pinned host zero tensor when supported by the active accelerator."""
    try:
        return torch.zeros(*shape, dtype=dtype, pin_memory=True)
    except RuntimeError:
        return torch.zeros(*shape, dtype=dtype)
