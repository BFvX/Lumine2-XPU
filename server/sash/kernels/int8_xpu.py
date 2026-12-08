"""Native W8A8 INT8 GEMM and fused Triton epilogue kernels for Intel XPU (Xe2 XMX).

Intel Battlemage (Xe2) XMX hardware natively accelerates INT8xINT8 matrix
multiplication (``torch._int_mm`` -> int32) at ~2x BF16 throughput and 0.5x
weight bandwidth.  This module provides per-channel INT8 weight quantization,
per-row dynamic INT8 activation quantization, and fused Triton epilogues that
eliminate intermediate int32->fp32->bf16 round-trips across prefill, T=4 decode,
MTP, and ViT while remaining 100% XPUGraph-safe with zero post-warmup JIT.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_INT8_MAX = 127.0


def int8_quant_w(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 weight quantization.

    w : [N, K] bf16/fp32 -> (w_i8 [N, K] int8 contiguous, scale_s [1, N] float32).
    Chunks very tall matrices (e.g. 248K lm_head) to avoid a 4 GB FP32 peak.
    """
    N, K = w.shape
    if N <= 32768:
        wf = w.float()
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale_w = _INT8_MAX / amax
        w_i8 = (wf * scale_w).round().clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8).contiguous()
        scale_s = (amax / _INT8_MAX).transpose(0, 1).contiguous().to(torch.float32)
        return w_i8, scale_s
    w_i8 = torch.empty((N, K), dtype=torch.int8, device=w.device)
    scale_s = torch.empty((1, N), dtype=torch.float32, device=w.device)
    for start in range(0, N, 32768):
        end = min(start + 32768, N)
        wf = w[start:end].float()
        amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        w_i8[start:end] = (wf * (_INT8_MAX / amax)).round().clamp(-_INT8_MAX, _INT8_MAX).to(torch.int8)
        scale_s[0, start:end] = (amax.squeeze(-1) / _INT8_MAX).to(torch.float32)
    return w_i8, scale_s


@triton.jit(do_not_specialize=["stride_x_row"])
def _int8_quant_act_row_kernel(
    X_ptr, Q_ptr, S_ptr,
    stride_x_row,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    xp = X_ptr + row * stride_x_row
    qp = Q_ptr + row * D
    if D <= BLOCK:
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(xp + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x)), 1e-12)
        inv = 127.0 / amax
        q = tl.clamp(tl.floor(x * inv + 0.5), -127.0, 127.0).to(tl.int8)
        tl.store(qp + cols, q, mask=mask)
        tl.store(S_ptr + row, amax / 127.0)
    else:
        amax = 1e-12
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            x = tl.load(xp + cols, mask=cols < D, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x)))
        inv = 127.0 / amax
        tl.store(S_ptr + row, amax / 127.0)
        for off in range(0, D, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < D
            x = tl.load(xp + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(tl.floor(x * inv + 0.5), -127.0, 127.0).to(tl.int8)
            tl.store(qp + cols, q, mask=mask)


def int8_quant_act_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic symmetric INT8 activation quantization -> ([M, D] int8, [M, 1] f32)."""
    x2d = x.reshape(-1, x.shape[-1])
    M, D = x2d.shape
    q = torch.empty((M, D), dtype=torch.int8, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    block = min(4096, triton.next_power_of_2(D))
    warps = max(4, min(16, block // 256))
    _int8_quant_act_row_kernel[(M,)](
        x2d, q, s, x2d.stride(0), D=D, BLOCK=block, num_warps=warps,
    )
    return q, s


@triton.jit(do_not_specialize=["stride_r"])
def _int8_epilogue_scale_kernel(
    RAW_ptr, SA_ptr, SB_ptr, OUT_ptr,
    stride_r,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    row64 = row.to(tl.int64)
    raw = tl.load(RAW_ptr + row64 * stride_r + cols, mask=mask, other=0).to(tl.float32)
    sa = tl.load(SA_ptr + row)
    sb = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    tl.store(OUT_ptr + row64 * N + cols, (raw * sa * sb).to(tl.bfloat16), mask=mask)


def int8_epilogue_scale(
    raw_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
) -> torch.Tensor:
    """Fused int32 * sa[M,1] * sb[1,N] -> bf16 [M, N] without fp32 intermediates."""
    M, N = raw_i32.shape
    out = torch.empty((M, N), dtype=torch.bfloat16, device=raw_i32.device)
    block_n = min(1024, triton.next_power_of_2(N))
    _int8_epilogue_scale_kernel[(M, triton.cdiv(N, block_n))](
        raw_i32, sa, sb, out, raw_i32.stride(0), N=N, BLOCK_N=block_n, num_warps=8,
    )
    return out


@triton.jit(do_not_specialize=["stride_r"])
def _int8_epilogue_scale_bias_kernel(
    RAW_ptr, SA_ptr, SB_ptr, BIAS_ptr, OUT_ptr,
    stride_r,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_GELU: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    raw = tl.load(RAW_ptr + row * stride_r + cols, mask=mask, other=0).to(tl.float32)
    sa = tl.load(SA_ptr + row)
    sb = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    b = tl.load(BIAS_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    val = raw * sa * sb + b
    if APPLY_GELU:
        # Exact tanh-approximation GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        c = 0.7978845608028654 * (val + 0.044715 * val * val * val)
        # tanh(c) = 2 / (1 + exp(-2c)) - 1 (numerically safe with clamped exponent)
        e = tl.exp(-2.0 * tl.abs(c))
        tanh_c = tl.where(c >= 0.0, (1.0 - e) / (1.0 + e), (e - 1.0) / (1.0 + e))
        val = 0.5 * val * (1.0 + tanh_c)
    tl.store(OUT_ptr + row * N + cols, val.to(tl.bfloat16), mask=mask)


def int8_epilogue_scale_bias(
    raw_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, bias: torch.Tensor,
    gelu: bool = False,
) -> torch.Tensor:
    """Fused int32 * sa * sb + bias (+ optional tanh GELU) -> bf16 [M, N]."""
    M, N = raw_i32.shape
    out = torch.empty((M, N), dtype=torch.bfloat16, device=raw_i32.device)
    block_n = min(1024, triton.next_power_of_2(N))
    _int8_epilogue_scale_bias_kernel[(M, triton.cdiv(N, block_n))](
        raw_i32, sa, sb, bias, out, raw_i32.stride(0),
        N=N, BLOCK_N=block_n, APPLY_GELU=gelu, num_warps=8,
    )
    return out


@triton.jit(do_not_specialize=["stride_x", "stride_r"])
def _int8_epilogue_add_bias_inplace_kernel(
    X_ptr, RAW_ptr, SA_ptr, SB_ptr, BIAS_ptr,
    stride_x, stride_r,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    xp = X_ptr + row * stride_x + cols
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    raw = tl.load(RAW_ptr + row * stride_r + cols, mask=mask, other=0).to(tl.float32)
    sa = tl.load(SA_ptr + row)
    sb = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    b = tl.load(BIAS_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(xp, (x + raw * sa * sb + b).to(tl.bfloat16), mask=mask)


def int8_epilogue_add_bias_(
    x: torch.Tensor, raw_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, bias: torch.Tensor,
) -> None:
    """In-place x += raw_i32 * sa * sb + bias (bf16)."""
    M, N = raw_i32.shape
    x2d = x.reshape(M, N)
    block_n = min(1024, triton.next_power_of_2(N))
    _int8_epilogue_add_bias_inplace_kernel[(M, triton.cdiv(N, block_n))](
        x2d, raw_i32, sa, sb, bias, x2d.stride(0), raw_i32.stride(0),
        N=N, BLOCK_N=block_n, num_warps=8,
    )


@triton.jit(do_not_specialize=["stride_x"])
def _fused_rms_norm_int8_kernel(
    X_ptr, W_ptr, Q_ptr, S_ptr,
    stride_x,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    xf = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = ((xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y)), 1e-12)
    q = tl.clamp(tl.floor(y * (127.0 / amax) + 0.5), -127.0, 127.0).to(tl.int8)
    tl.store(Q_ptr + row * D + cols, q, mask=mask)
    tl.store(S_ptr + row, amax / 127.0)


def fused_rms_norm_int8(
    x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass GemmaRMSNorm + per-row INT8 quant -> ([M, D] int8, [M, 1] f32)."""
    x2d = x.reshape(-1, x.shape[-1])
    M, D = x2d.shape
    q = torch.empty((M, D), dtype=torch.int8, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(D)
    _fused_rms_norm_int8_kernel[(M,)](
        x2d, w, q, s, x2d.stride(0), D=D, BLOCK=block, EPS=eps,
        num_warps=max(4, min(16, block // 256)),
    )
    return q, s


@triton.jit(do_not_specialize=["stride_x", "stride_r"])
def _fused_add_rms_norm_int8_kernel(
    X_ptr, R_ptr, W_ptr, Q_ptr, S_ptr,
    stride_x, stride_r,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    xp = X_ptr + row * stride_x + cols
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R_ptr + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    nx = (x + r).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = ((xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y)), 1e-12)
    q = tl.clamp(tl.floor(y * (127.0 / amax) + 0.5), -127.0, 127.0).to(tl.int8)
    tl.store(Q_ptr + row * D + cols, q, mask=mask)
    tl.store(S_ptr + row, amax / 127.0)


def fused_add_rms_norm_int8(
    x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass x += r (bf16) + GemmaRMSNorm + per-row INT8 quant."""
    D = x.shape[-1]
    x2d = x.reshape(-1, D)
    r2d = r.reshape(-1, D)
    M = x2d.shape[0]
    q = torch.empty((M, D), dtype=torch.int8, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(D)
    _fused_add_rms_norm_int8_kernel[(M,)](
        x2d, r2d, w, q, s, x2d.stride(0), r2d.stride(0), D=D, BLOCK=block, EPS=eps,
        num_warps=max(4, min(16, block // 256)),
    )
    return q, s


@triton.jit(do_not_specialize=["stride_x", "stride_r"])
def _fused_add_rms_norm_int8_scaled_kernel(
    X_ptr, RAW_ptr, SA_ptr, SB_ptr, W_ptr, Q_ptr, S_ptr,
    stride_x, stride_r,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    xp = X_ptr + row * stride_x + cols
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    raw = tl.load(RAW_ptr + row * stride_r + cols, mask=mask, other=0).to(tl.float32)
    sa = tl.load(SA_ptr + row)
    sb = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    r = (raw * sa * sb).to(tl.bfloat16).to(tl.float32)
    nx = (x + r).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = ((xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(y)), 1e-12)
    q = tl.clamp(tl.floor(y * (127.0 / amax) + 0.5), -127.0, 127.0).to(tl.int8)
    tl.store(Q_ptr + row * D + cols, q, mask=mask)
    tl.store(S_ptr + row, amax / 127.0)


def fused_add_rms_norm_int8_scaled(
    x: torch.Tensor, raw_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
    w: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass x += raw_i32 * sa * sb + GemmaRMSNorm + per-row INT8 quant."""
    D = x.shape[-1]
    x2d = x.reshape(-1, D)
    M = x2d.shape[0]
    q = torch.empty((M, D), dtype=torch.int8, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(D)
    _fused_add_rms_norm_int8_scaled_kernel[(M,)](
        x2d, raw_i32, sa, sb, w, q, s, x2d.stride(0), raw_i32.stride(0),
        D=D, BLOCK=block, EPS=eps, num_warps=max(4, min(16, block // 256)),
    )
    return q, s


@triton.jit(do_not_specialize=["stride_x", "stride_r"])
def _fused_add_gemma_rms_norm_int8_scaled_bf16_kernel(
    X_ptr, RAW_ptr, SA_ptr, SB_ptr, W_ptr, OUT_ptr,
    stride_x, stride_r,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    xp = X_ptr + row * stride_x + cols
    x = tl.load(xp, mask=mask, other=0.0).to(tl.float32)
    raw = tl.load(RAW_ptr + row * stride_r + cols, mask=mask, other=0).to(tl.float32)
    sa = tl.load(SA_ptr + row)
    sb = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    r = (raw * sa * sb).to(tl.bfloat16).to(tl.float32)
    nx = (x + r).to(tl.bfloat16)
    tl.store(xp, nx, mask=mask)
    xf = nx.to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
    tl.store(OUT_ptr + row * D + cols, y, mask=mask)


def fused_add_gemma_rms_norm_int8_scaled_bf16(
    x: torch.Tensor, raw_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
    w: torch.Tensor, eps: float = 1e-6,
) -> torch.Tensor:
    """Single-pass x += raw_i32 * sa * sb + final GemmaRMSNorm -> BF16."""
    orig = x.shape
    D = orig[-1]
    x2d = x.reshape(-1, D)
    M = x2d.shape[0]
    out = torch.empty((M, D), dtype=torch.bfloat16, device=x.device)
    block = triton.next_power_of_2(D)
    _fused_add_gemma_rms_norm_int8_scaled_bf16_kernel[(M,)](
        x2d, raw_i32, sa, sb, w, out, x2d.stride(0), raw_i32.stride(0),
        D=D, BLOCK=block, EPS=eps, num_warps=max(4, min(16, block // 256)),
    )
    return out.reshape(orig)


@triton.jit(do_not_specialize=["stride_gu"])
def _fused_silu_mul_int8_scaled_kernel(
    GU_ptr, SA_ptr, SB_ptr, Q_ptr, S_ptr,
    stride_gu,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fused int32 gateup dequant + silu(gate) * up + per-row INT8 quant."""
    row = tl.program_id(0)
    sa = tl.load(SA_ptr + row)
    g_base = GU_ptr + row * stride_gu
    u_base = g_base + INTER
    amax = 1e-12
    for off in range(0, INTER, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < INTER
        g_raw = tl.load(g_base + cols, mask=mask, other=0).to(tl.float32)
        u_raw = tl.load(u_base + cols, mask=mask, other=0).to(tl.float32)
        sb_g = tl.load(SB_ptr + cols, mask=mask, other=0.0)
        sb_u = tl.load(SB_ptr + INTER + cols, mask=mask, other=0.0)
        g = g_raw * sa * sb_g
        u = u_raw * sa * sb_u
        val = (g * (1.0 / (1.0 + tl.exp(-g)))) * u
        amax = tl.maximum(amax, tl.max(tl.abs(val)))
    inv = 127.0 / amax
    tl.store(S_ptr + row, amax / 127.0)
    q_base = Q_ptr + row * INTER
    for off in range(0, INTER, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < INTER
        g_raw = tl.load(g_base + cols, mask=mask, other=0).to(tl.float32)
        u_raw = tl.load(u_base + cols, mask=mask, other=0).to(tl.float32)
        sb_g = tl.load(SB_ptr + cols, mask=mask, other=0.0)
        sb_u = tl.load(SB_ptr + INTER + cols, mask=mask, other=0.0)
        g = g_raw * sa * sb_g
        u = u_raw * sa * sb_u
        val = (g * (1.0 / (1.0 + tl.exp(-g)))) * u
        q = tl.clamp(tl.floor(val * inv + 0.5), -127.0, 127.0).to(tl.int8)
        tl.store(q_base + cols, q, mask=mask)


@triton.jit(do_not_specialize=["stride_gu"])
def _fused_silu_mul_bf16_scaled_kernel(
    GU_ptr, SA_ptr, SB_ptr, OUT_ptr,
    stride_gu,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass int32 gateup dequant + silu(gate) * up -> bf16 [M, INTER]."""
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < INTER
    sa = tl.load(SA_ptr + row)
    g_base = GU_ptr + row * stride_gu
    g_raw = tl.load(g_base + cols, mask=mask, other=0).to(tl.float32)
    u_raw = tl.load(g_base + INTER + cols, mask=mask, other=0).to(tl.float32)
    sb_g = tl.load(SB_ptr + cols, mask=mask, other=0.0)
    sb_u = tl.load(SB_ptr + INTER + cols, mask=mask, other=0.0)
    g = g_raw * sa * sb_g
    u = u_raw * sa * sb_u
    val = (g * (1.0 / (1.0 + tl.exp(-g)))) * u
    tl.store(OUT_ptr + row * INTER + cols, val.to(tl.bfloat16), mask=mask)


def fused_silu_mul_bf16_scaled(
    gu_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
) -> torch.Tensor:
    """Single-pass int32 gateup dequant + silu(gate)*up -> bf16 [M, INTER]."""
    M, N2 = gu_i32.shape
    inter = N2 // 2
    out = torch.empty((M, inter), dtype=torch.bfloat16, device=gu_i32.device)
    block_n = min(1024, triton.next_power_of_2(inter))
    _fused_silu_mul_bf16_scaled_kernel[(M, triton.cdiv(inter, block_n))](
        gu_i32, sa, sb, out, gu_i32.stride(0),
        INTER=inter, BLOCK_N=block_n, num_warps=8,
    )
    return out


def fused_silu_mul_int8_scaled(
    gu_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused int32 gateup dequant + silu(gate)*up + per-row INT8 quant -> ([M, INTER] int8, [M, 1] f32)."""
    M, N2 = gu_i32.shape
    inter = N2 // 2
    q = torch.empty((M, inter), dtype=torch.int8, device=gu_i32.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=gu_i32.device)
    block = min(2048, triton.next_power_of_2(inter))
    _fused_silu_mul_int8_scaled_kernel[(M,)](
        gu_i32, sa, sb, q, s, gu_i32.stride(0),
        INTER=inter, BLOCK=block, num_warps=8,
    )
    return q, s


@triton.jit(do_not_specialize=["stride_o", "stride_g"])
def _fused_sigmoid_mul_int8_kernel(
    O_ptr, G_ptr, Q_ptr, S_ptr,
    stride_o, stride_g,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    o = tl.load(O_ptr + row * stride_o + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    val = o * (1.0 / (1.0 + tl.exp(-g)))
    amax = tl.maximum(tl.max(tl.abs(val)), 1e-12)
    q = tl.clamp(tl.floor(val * (127.0 / amax) + 0.5), -127.0, 127.0).to(tl.int8)
    tl.store(Q_ptr + row * D + cols, q, mask=mask)
    tl.store(S_ptr + row, amax / 127.0)


def fused_sigmoid_mul_int8(
    out: torch.Tensor, gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass out * sigmoid(gate) + per-row INT8 quant -> ([M, D] int8, [M, 1] f32)."""
    D = out.shape[-1]
    o2d = out.reshape(-1, D)
    g2d = gate.reshape(-1, D)
    M = o2d.shape[0]
    q = torch.empty((M, D), dtype=torch.int8, device=out.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=out.device)
    block = triton.next_power_of_2(D)
    _fused_sigmoid_mul_int8_kernel[(M,)](
        o2d, g2d, q, s, o2d.stride(0), g2d.stride(0),
        D=D, BLOCK=block, num_warps=max(4, min(16, block // 256)),
    )
    return q, s


@triton.jit(do_not_specialize=["stride_out_tok", "stride_z_tok"])
def _fused_rms_norm_gated_int8_1pass_kernel(
    OUT_ptr, Z_ptr, W_ptr, Q_ptr, S_ptr,
    stride_out_tok, stride_out_head,
    stride_z_tok, stride_z_head,
    H: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
):
    tok = tl.program_id(0)
    hs = tl.arange(0, H)[:, None]
    ds = tl.arange(0, D)[None, :]
    o = tl.load(OUT_ptr + tok * stride_out_tok + hs * stride_out_head + ds).to(tl.float32)
    z = tl.load(Z_ptr + tok * stride_z_tok + hs * stride_z_head + ds).to(tl.float32)
    w = tl.load(W_ptr + tl.arange(0, D))[None, :].to(tl.float32)
    rms_inv = tl.rsqrt(tl.sum(o * o, axis=1) / D + EPS)[:, None]
    normed = (o * rms_inv).to(tl.bfloat16) * w.to(tl.bfloat16)
    silu_z = (z / (1.0 + tl.exp(-z))).to(tl.bfloat16)
    val = (normed * silu_z).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(val)), 1e-12)
    q = tl.clamp(tl.floor(val * (127.0 / amax) + 0.5), -127.0, 127.0).to(tl.int8)
    tl.store(Q_ptr + tok * (H * D) + hs * D + ds, q)
    tl.store(S_ptr + tok, amax / 127.0)


def fused_rms_norm_gated_int8(
    out: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm(out)*w*silu(z) + per-token INT8 quant -> ([tokens, H*D] int8, [tokens, 1] f32)."""
    tokens, H, D = out.shape
    q = torch.empty((tokens, H * D), dtype=torch.int8, device=out.device)
    s = torch.empty((tokens, 1), dtype=torch.float32, device=out.device)
    _fused_rms_norm_gated_int8_1pass_kernel[(tokens,)](
        out, z, w, q, s,
        out.stride(0), out.stride(1),
        z.stride(0), z.stride(1),
        H=H, D=D, EPS=eps,
        num_warps=max(4, min(16, (H * D) // 256)),
    )
    return q, s


@triton.jit(do_not_specialize=["stride_x"])
def _fused_layer_norm_int8_kernel(
    X_ptr, W_ptr, B_ptr, Q_ptr, S_ptr,
    stride_x,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / D
    diff = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff) / D + EPS)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = diff * rstd * w + b
    amax = tl.maximum(tl.max(tl.abs(tl.where(mask, y, 0.0))), 1e-12)
    q = tl.clamp(tl.floor(y * (127.0 / amax) + 0.5), -127.0, 127.0).to(tl.int8)
    tl.store(Q_ptr + row * D + cols, q, mask=mask)
    tl.store(S_ptr + row, amax / 127.0)


def fused_layer_norm_int8(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass LayerNorm + per-row INT8 quant -> ([M, D] int8, [M, 1] f32) for ViT."""
    x2d = x.reshape(-1, x.shape[-1])
    M, D = x2d.shape
    q = torch.empty((M, D), dtype=torch.int8, device=x.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(D)
    _fused_layer_norm_int8_kernel[(M,)](
        x2d, w, b, q, s, x2d.stride(0), D=D, BLOCK=block, EPS=eps,
        num_warps=max(4, min(16, block // 256)),
    )
    return q, s


@triton.jit(do_not_specialize=["stride_r"])
def _fused_bias_gelu_int8_scaled_kernel(
    RAW_ptr, SA_ptr, SB_ptr, BIAS_ptr, Q_ptr, S_ptr,
    stride_r,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    sa = tl.load(SA_ptr + row)
    amax = 1e-12
    for off in range(0, N, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < N
        raw = tl.load(RAW_ptr + row * stride_r + cols, mask=mask, other=0).to(tl.float32)
        sb = tl.load(SB_ptr + cols, mask=mask, other=0.0)
        b = tl.load(BIAS_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        v = raw * sa * sb + b
        c = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        e = tl.exp(-2.0 * tl.abs(c))
        tanh_c = tl.where(c >= 0.0, (1.0 - e) / (1.0 + e), (e - 1.0) / (1.0 + e))
        y = tl.where(mask, 0.5 * v * (1.0 + tanh_c), 0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(y)))
    inv = 127.0 / amax
    tl.store(S_ptr + row, amax / 127.0)
    for off in range(0, N, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < N
        raw = tl.load(RAW_ptr + row * stride_r + cols, mask=mask, other=0).to(tl.float32)
        sb = tl.load(SB_ptr + cols, mask=mask, other=0.0)
        b = tl.load(BIAS_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        v = raw * sa * sb + b
        c = 0.7978845608028654 * (v + 0.044715 * v * v * v)
        e = tl.exp(-2.0 * tl.abs(c))
        tanh_c = tl.where(c >= 0.0, (1.0 - e) / (1.0 + e), (e - 1.0) / (1.0 + e))
        y = 0.5 * v * (1.0 + tanh_c)
        q = tl.clamp(tl.floor(y * inv + 0.5), -127.0, 127.0).to(tl.int8)
        tl.store(Q_ptr + row * N + cols, q, mask=mask)


def fused_bias_gelu_int8_scaled(
    raw_i32: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor, bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ViT fc1 int32 dequant + bias + tanh-GELU + per-row INT8 quant."""
    M, N = raw_i32.shape
    q = torch.empty((M, N), dtype=torch.int8, device=raw_i32.device)
    s = torch.empty((M, 1), dtype=torch.float32, device=raw_i32.device)
    block = min(2048, triton.next_power_of_2(N))
    _fused_bias_gelu_int8_scaled_kernel[(M,)](
        raw_i32, sa, sb, bias, q, s, raw_i32.stride(0),
        N=N, BLOCK=block, num_warps=8,
    )
    return q, s


def int8_mm_raw(x_i8: torch.Tensor, w_i8: torch.Tensor) -> torch.Tensor:
    """Native XPU INT8xINT8 -> int32 matmul (x_i8 [M, K], w_i8 [N, K] -> [M, N] int32)."""
    return torch._int_mm(x_i8, w_i8.t())


def int8_linear_from_i8(
    x_i8: torch.Tensor, sa: torch.Tensor, w_i8: torch.Tensor, sb: torch.Tensor,
    out_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """INT8xINT8 matmul + fused epilogue scale -> BF16."""
    raw = torch._int_mm(x_i8, w_i8.t())
    out = int8_epilogue_scale(raw, sa, sb)
    if out_shape is not None:
        return out.reshape(*out_shape[:-1], w_i8.shape[0])
    return out


def int8_linear_bf16(
    x_bf16: torch.Tensor, w_i8: torch.Tensor, sb: torch.Tensor,
) -> torch.Tensor:
    """Dynamic per-row INT8 quant of BF16 input + INT8xINT8 matmul + fused epilogue -> BF16."""
    orig = x_bf16.shape
    x_i8, sa = int8_quant_act_row(x_bf16)
    return int8_linear_from_i8(x_i8, sa, w_i8, sb, out_shape=orig)
