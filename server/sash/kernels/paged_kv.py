"""Paged-HND FP8 KV cache kernels for SM120 split-KV prefill and decode attention.

All kernels here are byte-for-byte equivalent to their contiguous counterparts; only the
K/V addressing changes from contiguous `tok*WIDTH + head*HD + d` to paged-HND
`(tok//PAGE)*s_page + head*s_head + (tok%PAGE)*s_tok + d` on a pool (num_pages, KVH, PAGE, D).

Pieces:
  PAGE_SIZE                         - tokens per page (128; divides kv_tile=128).
  alloc_paged_pool(...)             - one (num_pages, KVH, PAGE, D) pool.
  paged_append(pool, pos, x, ...)   - graph-safe flat-scatter append of x (T,KVH,D) at token `pos`.
  fused_decode_attn_fp8_paged(...)  - decode attention over the paged pool (fp8, bf16 math).
  merge_split_kv(...)               - fuse split-KV prefill O/LSE partials into BF16/FP16 out.
  paged_slide(pool, cos, sin, ...)  - eviction shift + bf16 RoPE spin-back (K) / shift (V).
  paged_slide_all(ex, ...)          - batched multi-layer paged slide / in-place RoPE spin-back.
"""
import torch
import triton
import triton.language as tl

from sash.kernels.kernels import _decode_attn_combine_kernel

PAGE_SIZE = 128


def num_pages(max_len, page=PAGE_SIZE):
    assert max_len % page == 0, f"max_len {max_len} must be a multiple of page {page}"
    return max_len // page


def alloc_paged_pool(max_len, kv_heads, head_dim, dtype, device, page=PAGE_SIZE):
    """HND pool (num_pages, KVH, PAGE, D). Contiguous; token t,head h,dim d at
    flat row t//PAGE*KVH*PAGE + h*PAGE + t%PAGE of pool.view(-1, D)."""
    return torch.zeros(num_pages(max_len, page), kv_heads, page, head_dim,
                       dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# Append (graph-safe flat scatter)
# ---------------------------------------------------------------------------
_append_idx_cache = {}


def _append_flat_idx(pos, T, kv_heads, page, device):
    """(T*KVH,) flat row indices into pool.view(num_pages*KVH*PAGE, D) for tokens
    [pos, pos+T), token-major/head-minor. Graph-safe: tensor arithmetic from `pos`
    (resident device scalar) + cached constant aranges."""
    key = (T, kv_heads, page, device)
    ja = _append_idx_cache.get(key)
    if ja is None:
        j = torch.arange(T, device=device, dtype=torch.int64)
        h = torch.arange(kv_heads, device=device, dtype=torch.int64)
        ja = (j, h)
        _append_idx_cache[key] = ja
    j, h = ja
    tok = pos.to(torch.int64) + j                       # (T,)
    pg = tok // page
    off = tok % page
    flat = pg[:, None] * (kv_heads * page) + h[None, :] * page + off[:, None]   # (T, KVH)
    return flat.reshape(-1)


def paged_append(pool, pos, x, page=PAGE_SIZE, fi=None):
    """Scatter x (T, KVH, D) into HND `pool` at token position `pos` (device scalar int).
    fp8-safe (uint8 view, since index_copy_ is unimplemented for fp8). In place, graph-safe."""
    T, KVH, D = x.shape
    npg = pool.shape[0]
    view = pool.view(npg * KVH * page, D)
    if fi is None:
        fi = _append_flat_idx(pos, T, KVH, page, pool.device)
    src = x.reshape(T * KVH, D)
    if pool.dtype == torch.float8_e4m3fn:
        view.view(torch.uint8).index_copy_(0, fi, src.view(torch.uint8))
    else:
        view.index_copy_(0, fi, src)


def _tok_flat(offset, n, kv_heads, page, device):
    tok = torch.arange(offset, offset + n, device=device, dtype=torch.int64)
    h = torch.arange(kv_heads, device=device, dtype=torch.int64)
    return ((tok // page)[:, None] * (kv_heads * page) + h[None, :] * page
            + (tok % page)[:, None]).reshape(-1)


def paged_gather_tokens(pool, offset, n, page=PAGE_SIZE):
    """Contiguous (1, n, KVH, D) copy of tokens [offset, offset+n) from the HND pool."""
    npg, KVH, PAGE, D = pool.shape
    fi = _tok_flat(offset, n, KVH, PAGE, pool.device)
    flat = pool.view(npg * KVH * PAGE, D)
    if pool.dtype == torch.float8_e4m3fn:
        g = flat.view(torch.uint8).index_select(0, fi).view(torch.float8_e4m3fn)
    else:
        g = flat.index_select(0, fi)
    return g.view(1, n, KVH, D)


def paged_scatter_tokens(pool, offset, data, page=PAGE_SIZE):
    """Write contiguous data (1, n, KVH, D) back to tokens [offset, offset+n) of the HND pool."""
    npg, KVH, PAGE, D = pool.shape
    n = data.shape[1]
    fi = _tok_flat(offset, n, KVH, PAGE, pool.device)
    src = data.reshape(n * KVH, D)
    flat = pool.view(npg * KVH * PAGE, D)
    if pool.dtype == torch.float8_e4m3fn:
        flat.view(torch.uint8).index_copy_(0, fi, src.view(torch.uint8))
    else:
        flat.index_copy_(0, fi, src)


# ---------------------------------------------------------------------------
# Decode attention (paged read)
# ---------------------------------------------------------------------------
@triton.jit
def _decode_attn_split_kernel_fp8_paged(
    Q, KC, VC, KVSEQ, OPART, OLSE,
    sq_m, sq_h, skc_pg, skc_h, skc_t, svc_pg, svc_h, svc_t,
    sp_s, sp_h, sp_m, sl_s, sl_h, SCALE,
    T: tl.constexpr, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, NSPLIT: tl.constexpr, PAGE: tl.constexpr,
):
    h  = tl.program_id(0)
    sp = tl.program_id(1)
    kv = tl.load(KVSEQ).to(tl.int32)
    total = kv + T
    nblk = tl.cdiv(total, BLOCK_N)
    per  = tl.cdiv(nblk, NSPLIT)
    b0   = sp * per
    b1   = tl.minimum(b0 + per, nblk)
    m_idx = tl.arange(0, BLOCK_M)
    d     = tl.arange(0, D)
    offn  = tl.arange(0, BLOCK_N)
    tpos  = m_idx // G
    q = tl.load(Q + m_idx[:, None] * sq_m + h * sq_h + d[None, :],
                mask=(m_idx < M)[:, None], other=0.0)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    for b in range(b0, b1):
        key  = b * BLOCK_N + offn
        page = key // PAGE
        off  = key % PAGE
        valid = key[None, :] <= (kv + tpos)[:, None]
        kt = tl.load(KC + page[None, :] * skc_pg + h * skc_h + off[None, :] * skc_t + d[:, None],
                     mask=(key < total)[None, :], other=0.0).to(tl.bfloat16)
        s  = tl.dot(q, kt) * SCALE
        s  = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p     = tl.exp(s - m_new[:, None])
        p     = tl.where(valid, p, 0.0)
        v = tl.load(VC + page[:, None] * svc_pg + h * svc_h + off[:, None] * svc_t + d[None, :],
                    mask=(key < total)[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    empty = l_i == 0.0
    out   = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
    lse   = tl.where(empty, float("-inf"), m_i + tl.log(tl.where(empty, 1.0, l_i)))
    tl.store(OPART + sp * sp_s + h * sp_h + m_idx[:, None] * sp_m + d[None, :], out,
             mask=(m_idx < M)[:, None])
    tl.store(OLSE  + sp * sl_s + h * sl_h + m_idx, lse, mask=m_idx < M)



@triton.jit
def _decode_attn_split_kernel_fp8_paged_xpu(
    Q, KC, VC, KVSEQ, OPART, OLSE,
    sq_m, sq_h, skc_pg, skc_h, skc_t, svc_pg, svc_h, svc_t,
    sp_s, sp_h, sp_m, sl_s, sl_h, SCALE,
    T: tl.constexpr, G: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, NSPLIT: tl.constexpr, PAGE: tl.constexpr,
):
    """Intel Xe2 coalesced paged-FP8 decode attention.

    Loads K as [BLOCK_N, D] along the contiguous D axis and uses tl.trans(k)
    with num_warps=16, num_stages=1 to eliminate Xe2 register spills and
    stride-256 scattered loads (~4.1x faster at 110K-128K KV, bit-exact).
    """
    h  = tl.program_id(0)
    sp = tl.program_id(1)
    kv = tl.load(KVSEQ).to(tl.int32)
    total = kv + T
    nblk = tl.cdiv(total, BLOCK_N)
    per  = tl.cdiv(nblk, NSPLIT)
    b0   = sp * per
    b1   = tl.minimum(b0 + per, nblk)
    m_idx = tl.arange(0, BLOCK_M)
    d     = tl.arange(0, D)
    offn  = tl.arange(0, BLOCK_N)
    tpos  = m_idx // G
    q = tl.load(Q + m_idx[:, None] * sq_m + h * sq_h + d[None, :],
                mask=(m_idx < M)[:, None], other=0.0)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    kc_head = KC + h.to(tl.int64) * skc_h
    vc_head = VC + h.to(tl.int64) * svc_h
    for b in range(b0, b1):
        start_n = b * BLOCK_N
        pg = start_n // PAGE
        in_pg = start_n % PAGE
        key = start_n + offn
        k_mask = (key < total)[:, None]
        valid = key[None, :] <= (kv + tpos)[:, None]
        k = tl.load(
            kc_head + pg.to(tl.int64) * skc_pg + (in_pg + offn)[:, None].to(tl.int64) * skc_t + d[None, :],
            mask=k_mask, other=0.0,
        ).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * SCALE
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.where(m_new == float("-inf"), 1.0, tl.exp(m_i - m_new))
        p     = tl.exp(s - m_new[:, None])
        p     = tl.where(valid, p, 0.0)
        v = tl.load(
            vc_head + pg.to(tl.int64) * svc_pg + (in_pg + offn)[:, None].to(tl.int64) * svc_t + d[None, :],
            mask=k_mask, other=0.0,
        ).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    empty = l_i == 0.0
    out   = tl.where(empty[:, None], 0.0, acc / tl.where(empty, 1.0, l_i)[:, None])
    lse   = tl.where(empty, float("-inf"), m_i + tl.log(tl.where(empty, 1.0, l_i)))
    tl.store(OPART + sp * sp_s + h * sp_h + m_idx[:, None] * sp_m + d[None, :], out,
             mask=(m_idx < M)[:, None])
    tl.store(OLSE  + sp * sl_s + h * sl_h + m_idx, lse, mask=m_idx < M)

def fused_decode_attn_fp8_paged(q, kpool, vpool, kv_seq, n_kv_heads, scale,
                                nsplit=32, block_n=64, _ws={}):
    """Same output/semantics as kernels.fused_decode_attn but K/V are FP8 HND paged pools."""
    _, T, QH, D = q.shape
    PAGE = kpool.shape[2]
    G = QH // n_kv_heads
    M = T * G
    qp = (q.view(1, T, n_kv_heads, G, D).permute(0, 1, 3, 2, 4)
           .reshape(M, n_kv_heads, D).contiguous())
    key = (nsplit, n_kv_heads, M, D, q.device)
    ws = _ws.get(key)
    if ws is None:
        ws = (torch.empty(nsplit, n_kv_heads, M, D, dtype=torch.float32, device=q.device),
              torch.empty(nsplit, n_kv_heads, M,    dtype=torch.float32, device=q.device))
        _ws[key] = ws
    part, lse = ws
    out = torch.empty_like(q)
    if q.device.type == "xpu" and PAGE % block_n == 0:
        _decode_attn_split_kernel_fp8_paged_xpu[(n_kv_heads, nsplit)](
            qp, kpool, vpool, kv_seq, part, lse,
            qp.stride(0), qp.stride(1),
            kpool.stride(0), kpool.stride(1), kpool.stride(2),
            vpool.stride(0), vpool.stride(1), vpool.stride(2),
            part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
            SCALE=scale, T=T, G=G, M=M, D=D, BLOCK_M=max(16, triton.next_power_of_2(M)),
            BLOCK_N=block_n, NSPLIT=nsplit, PAGE=PAGE,
            num_warps=16, num_stages=1)
    else:
        _decode_attn_split_kernel_fp8_paged[(n_kv_heads, nsplit)](
            qp, kpool, vpool, kv_seq, part, lse,
            qp.stride(0), qp.stride(1),
            kpool.stride(0), kpool.stride(1), kpool.stride(2),
            vpool.stride(0), vpool.stride(1), vpool.stride(2),
            part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
            # Hopper BF16 dot requires at least 16 rows; mask padding for T=1.
            SCALE=scale, T=T, G=G, M=M, D=D, BLOCK_M=max(16, triton.next_power_of_2(M)),
            BLOCK_N=block_n, NSPLIT=nsplit, PAGE=PAGE,
            num_warps=4, num_stages=2)
    _decode_attn_combine_kernel[(n_kv_heads, M)](
        part, lse, out,
        part.stride(0), part.stride(1), part.stride(2), lse.stride(0), lse.stride(1),
        out.stride(1), out.stride(2),
        G=G, M=M, D=D, NSPLIT=nsplit, num_warps=4)
    return out


# ---------------------------------------------------------------------------
# Prefill split-KV LSE combine
# ---------------------------------------------------------------------------
@triton.jit
def _prefill_split_combine_kernel(
    O_SPLIT, LSE, OUT,
    nc,
    QH: tl.constexpr, D: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    lse_base = LSE + t * nc * QH + h
    mx = float("-inf")
    for c in range(nc):
        lv = tl.load(lse_base + c * QH)
        mx = tl.maximum(mx, lv)
    acc = tl.zeros([D], dtype=tl.float32)
    den = 0.0
    o_base = O_SPLIT + (t * nc * QH + h) * D + d
    for c in range(nc):
        lv = tl.load(lse_base + c * QH)
        w = tl.math.exp2(lv - mx)
        w = tl.where((w == w) & (w != float("inf")), w, 0.0)
        ov = tl.load(o_base + c * (QH * D)).to(tl.float32)
        acc += ov * w
        den += w
    out = acc / tl.maximum(den, 1e-30)
    tl.store(OUT + (t * QH + h) * D + d, out.to(OUT.dtype.element_ty))


def merge_split_kv(o_split, lse, T, nc, out=None):
    """Combine split-KV prefill partials o_split (T*nc, QH, D) and base-2 lse (T*nc, QH) -> (1, T, QH, D)."""
    _, QH, D = o_split.shape
    if out is None:
        out = torch.empty(1, T, QH, D, device=o_split.device, dtype=o_split.dtype)
    _prefill_split_combine_kernel[(T, QH)](
        o_split, lse, out, nc, QH=QH, D=D, num_warps=4, num_stages=1
    )
    return out


# ---------------------------------------------------------------------------
# Paged FP8 split-KV prefill (SM89 Ada & no-CuTeDSL fallback)
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["Lq", "Lk", "s0", "nsplit", "so_c", "so_t", "sl_c", "sl_t"])
def _prefill_attn_split_kernel_fp8_paged(
    Q, KC, VC, O_PART, LSE_PART,
    sq_t, sq_h, sq_d,
    sk_pg, sk_h, sk_t,
    sv_pg, sv_h, sv_t,
    so_c, so_t, so_h, so_d,
    sl_c, sl_t, sl_h,
    sm_scale, Lq, Lk, s0, nsplit,
    G: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_QT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_FP8_DOT: tl.constexpr = True,
):
    """GQA-packed paged-FP8 causal prefill using native SM89+ FP8 Tensor Cores,
    or in-register BF16 dequantization when ``USE_FP8_DOT=False`` (e.g. RDNA3).

    Packs BLOCK_QT query tokens x G query heads into M = BLOCK_QT * G rows so
    all G query heads share a single FP8 page load for K and V. Uses a runtime
    ``nsplit`` to avoid post-warmup Triton JIT specializations across context
    lengths while saturating SMs/CUs up to 128K.
    """
    pid_m = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_s = tl.program_id(2)

    M: tl.constexpr = BLOCK_QT * G
    offs_m = tl.arange(0, M)
    qt_rel = offs_m // G
    g_rel = offs_m % G
    qt_pos = pid_m * BLOCK_QT + qt_rel
    h_pos = pid_kh * G + g_rel
    m_mask = qt_pos < Lq

    offs_d = tl.arange(0, D)
    q_ptrs = (
        Q + qt_pos[:, None].to(tl.int64) * sq_t
        + h_pos[:, None].to(tl.int64) * sq_h
        + offs_d[None, :].to(tl.int64) * sq_d
    )
    if USE_FP8_DOT:
        q_raw = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        q_mat = tl.clamp(q_raw, -448.0, 448.0).to(tl.float8e4nv)
    else:
        q_mat = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)

    hi = tl.minimum(s0 + (pid_m + 1) * BLOCK_QT, Lk)
    num_blocks = tl.cdiv(hi, BLOCK_N)
    blocks_per_split = tl.cdiv(num_blocks, nsplit)
    b_start = pid_s * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_blocks)

    o_ptrs = (
        O_PART + pid_s.to(tl.int64) * so_c
        + qt_pos[:, None].to(tl.int64) * so_t
        + h_pos[:, None].to(tl.int64) * so_h
        + offs_d[None, :].to(tl.int64) * so_d
    )
    lse_ptrs = (
        LSE_PART + pid_s.to(tl.int64) * sl_c
        + qt_pos.to(tl.int64) * sl_t
        + h_pos.to(tl.int64) * sl_h
    )

    offs_n = tl.arange(0, BLOCK_N)
    kc_head = KC + pid_kh.to(tl.int64) * sk_h
    vc_head = VC + pid_kh.to(tl.int64) * sv_h

    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, D], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    q_causal_pos = s0 + qt_pos

    for blk in range(b_start, b_end):
        start_n = blk * BLOCK_N
        pg = start_n // PAGE
        in_pg = start_n % PAGE
        n_pos = start_n + offs_n
        n_mask = n_pos < Lk
        k_ptrs = (
            kc_head + pg.to(tl.int64) * sk_pg
            + (in_pg + offs_n)[:, None].to(tl.int64) * sk_t
            + offs_d[None, :]
        )
        k_tile = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
        if not USE_FP8_DOT:
            k_tile = k_tile.to(tl.bfloat16)
        qk = tl.dot(q_mat, tl.trans(k_tile)) * qk_scale
        visible = (n_pos[None, :] <= q_causal_pos[:, None]) & n_mask[None, :]
        qk = tl.where(visible, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.where(visible, tl.math.exp2(qk - m_safe[:, None]), 0.0)
        alpha = tl.where(m_ij == float("-inf"), 1.0, tl.math.exp2(m_i - m_safe))
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v_ptrs = (
            vc_head + pg.to(tl.int64) * sv_pg
            + (in_pg + offs_n)[:, None].to(tl.int64) * sv_t
            + offs_d[None, :]
        )
        v_tile = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
        if USE_FP8_DOT:
            acc = tl.dot((p * 448.0).to(tl.float8e4nv), v_tile, acc)
        else:
            acc = tl.dot(p.to(tl.bfloat16), v_tile.to(tl.bfloat16), acc)
        m_i = m_ij

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    if USE_FP8_DOT:
        out_val = acc / (l_safe[:, None] * 448.0)
    else:
        out_val = acc / l_safe[:, None]
    lse_val = tl.where(l_i > 0.0, m_i + tl.math.log2(l_safe), float("-inf"))
    tl.store(o_ptrs, out_val.to(O_PART.type.element_ty), mask=m_mask[:, None])
    tl.store(lse_ptrs, lse_val, mask=m_mask)


def fused_prefill_attn_fp8_paged(
    q: torch.Tensor,
    kpool: torch.Tensor,
    vpool: torch.Tensor,
    kv_len: int,
    sm_scale: float,
    nsplit: int | None = None,
    use_fp8_dot: bool = True,
) -> torch.Tensor:
    """Direct paged-FP8 causal prefill without gathering/dequantizing KV to BF16.

    q: (1, Lq, H, D) BF16/FP16; kpool/vpool: (num_pages, KH, PAGE, D) float8_e4m3fn.
    """
    _, Lq, H, D = q.shape
    KH, PAGE = kpool.shape[1], kpool.shape[2]
    assert H % KH == 0, f"H={H} must be a multiple of KH={KH}"
    G = H // KH
    is_xpu = q.device.type == "xpu"
    is_rocm = getattr(torch.version, "hip", None) is not None
    if is_xpu:
        # Intel Xe2 (BMG) with 128 KB SLM and 16-wide sub-groups: keep M / num_warps <= 4 and BLOCK_N >= 32.
        block_qt = max(1, 32 // G)
        while block_qt * G < 16:
            block_qt *= 2
        block_n = min(64, PAGE)
        num_warps = max(4, (block_qt * G) // 4)
        num_stages = 1
    elif (not use_fp8_dot) or is_rocm:
        # BF16 dots use 2x tile bytes; keep tiles & pipeline depth within RDNA3's 64 KB LDS.
        block_qt = max(1, 32 // G)
        while block_qt * G < 16:
            block_qt *= 2
        block_n = min(32, PAGE)
        num_warps = 4
        num_stages = 1
    else:
        block_qt = max(1, 64 // G)
        while block_qt * G < 16:
            block_qt *= 2
        block_n = min(128, PAGE)
        num_warps = 8
        num_stages = 2
    if nsplit is None:
        if kv_len <= 2048:
            nsplit = 1
        elif kv_len <= 16384:
            nsplit = 2
        elif kv_len <= 24576:
            nsplit = 4
        else:
            nsplit = 8

    q_s = q[0]
    grid = (triton.cdiv(Lq, block_qt), KH, nsplit)
    if nsplit == 1:
        out = torch.empty((1, Lq, H, D), dtype=q.dtype, device=q.device)
        lse = torch.empty((1, Lq, H), dtype=torch.float32, device=q.device)
        _prefill_attn_split_kernel_fp8_paged[grid](
            q_s, kpool, vpool, out, lse,
            q_s.stride(0), q_s.stride(1), q_s.stride(2),
            kpool.stride(0), kpool.stride(1), kpool.stride(2),
            vpool.stride(0), vpool.stride(1), vpool.stride(2),
            0, out.stride(1), out.stride(2), out.stride(3),
            0, lse.stride(1), lse.stride(2),
            sm_scale, Lq, kv_len, kv_len - Lq, 1,
            G=G, D=D, PAGE=PAGE, BLOCK_QT=block_qt, BLOCK_N=block_n,
            USE_FP8_DOT=use_fp8_dot,
            num_warps=num_warps, num_stages=num_stages,
        )
        return out

    o_part = torch.empty((Lq, nsplit, H, D), dtype=q.dtype, device=q.device)
    lse_part = torch.empty((Lq, nsplit, H), dtype=torch.float32, device=q.device)
    _prefill_attn_split_kernel_fp8_paged[grid](
        q_s, kpool, vpool, o_part, lse_part,
        q_s.stride(0), q_s.stride(1), q_s.stride(2),
        kpool.stride(0), kpool.stride(1), kpool.stride(2),
        vpool.stride(0), vpool.stride(1), vpool.stride(2),
        o_part.stride(1), o_part.stride(0), o_part.stride(2), o_part.stride(3),
        lse_part.stride(1), lse_part.stride(0), lse_part.stride(2),
        sm_scale, Lq, kv_len, kv_len - Lq, nsplit,
        G=G, D=D, PAGE=PAGE, BLOCK_QT=block_qt, BLOCK_N=block_n,
        USE_FP8_DOT=use_fp8_dot,
        num_warps=num_warps, num_stages=num_stages,
    )
    return merge_split_kv(o_part.view(Lq * nsplit, H, D), lse_part.view(Lq * nsplit, H), Lq, nsplit)



# ---------------------------------------------------------------------------
# Intel XPU split-KV paged FP8 prefill via batched XMX FlashAttention
# ---------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_pages_per_split"])
def _paged_fp8_to_split_bhsd_kernel(
    K_IN, V_IN, K_OUT, V_OUT,
    n_pages_per_split,
    KH: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr,
):
    """Dequantize paged FP8 HND pool [S*pps, KH, PAGE, D] directly into split BHSD [S, KH, pps*PAGE, D]."""
    pg_global = tl.program_id(0)
    kh = tl.program_id(1)
    t_blk = tl.program_id(2)
    s = pg_global // n_pages_per_split
    pg_local = pg_global % n_pages_per_split
    ts = t_blk * 16 + tl.arange(0, 16)[:, None]
    ds = tl.arange(0, D)[None, :]
    in_off = ((pg_global.to(tl.int64) * KH + kh) * PAGE + ts) * D + ds
    chunk_toks = n_pages_per_split.to(tl.int64) * PAGE
    out_off = ((s.to(tl.int64) * KH + kh) * chunk_toks + pg_local.to(tl.int64) * PAGE + ts) * D + ds
    out_ty = K_OUT.dtype.element_ty
    tl.store(K_OUT + out_off, tl.load(K_IN + in_off).to(out_ty))
    tl.store(V_OUT + out_off, tl.load(V_IN + in_off).to(out_ty))


@triton.jit(do_not_specialize=["tok_start", "n_toks"])
def _paged_fp8_to_bhsd_range_kernel(
    K_IN, V_IN, K_OUT, V_OUT,
    tok_start, n_toks,
    KH: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr,
):
    """Dequantize paged FP8 HND tokens [tok_start, tok_start + n_toks) into contiguous BHSD [1, KH, n_toks, D]."""
    t_blk = tl.program_id(0)
    kh = tl.program_id(1)
    ts_rel = t_blk * 16 + tl.arange(0, 16)[:, None]
    mask = ts_rel < n_toks
    tok = tok_start.to(tl.int64) + ts_rel
    pg = tok // PAGE
    in_pg = tok % PAGE
    ds = tl.arange(0, D)[None, :]
    in_off = ((pg * KH + kh) * PAGE + in_pg) * D + ds
    out_off = (kh.to(tl.int64) * n_toks + ts_rel) * D + ds
    out_ty = K_OUT.dtype.element_ty
    tl.store(K_OUT + out_off, tl.load(K_IN + in_off, mask=mask, other=0.0).to(out_ty), mask=mask)
    tl.store(V_OUT + out_off, tl.load(V_IN + in_off, mask=mask, other=0.0).to(out_ty), mask=mask)


@triton.jit(do_not_specialize=[
    "S", "Lq", "has_rem",
    "so_s", "so_h", "so_t", "sl_s", "sl_h",
    "sr_h", "sr_t", "slr_h", "sc_h", "sc_t", "slc_h",
])
def _combine_split_sdpa_bshd_kernel(
    O_S, LSE_S, O_R, LSE_R, O_C, LSE_C, OUT,
    S, Lq, has_rem,
    so_s, so_h, so_t, sl_s, sl_h,
    sr_h, sr_t, slr_h, sc_h, sc_t, slc_h,
    QH: tl.constexpr, D: tl.constexpr,
):
    """Combine S batched prefix splits + optional remainder + causal tail using natural-log LSE -> [1, Lq, QH, D]."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    ds = tl.arange(0, D)

    mx = tl.load(LSE_C + h * slc_h + t).to(tl.float32)
    if has_rem != 0:
        mx = tl.maximum(mx, tl.load(LSE_R + h * slr_h + t).to(tl.float32))
    for s in range(0, S):
        mx = tl.maximum(mx, tl.load(LSE_S + s * sl_s + h * sl_h + t).to(tl.float32))

    wc = tl.exp(tl.load(LSE_C + h * slc_h + t).to(tl.float32) - mx)
    wc = tl.where(wc == wc, wc, 0.0)
    acc = tl.load(O_C + h * sc_h + t * sc_t + ds).to(tl.float32) * wc
    den = wc
    if has_rem != 0:
        wr = tl.exp(tl.load(LSE_R + h * slr_h + t).to(tl.float32) - mx)
        wr = tl.where(wr == wr, wr, 0.0)
        acc += tl.load(O_R + h * sr_h + t * sr_t + ds).to(tl.float32) * wr
        den += wr
    for s in range(0, S):
        ws = tl.exp(tl.load(LSE_S + s * sl_s + h * sl_h + t).to(tl.float32) - mx)
        ws = tl.where(ws == ws, ws, 0.0)
        acc += tl.load(O_S + s * so_s + h * so_h + t * so_t + ds).to(tl.float32) * ws
        den += ws

    out_val = acc / tl.maximum(den, 1e-30)
    tl.store(OUT + (t * QH + h) * D + ds, out_val.to(OUT.dtype.element_ty))


def xpu_split_prefill_attn_fp8_paged(
    q: torch.Tensor,
    kpool: torch.Tensor,
    vpool: torch.Tensor,
    kv_len: int,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    nsplit: int | None = None,
) -> torch.Tensor:
    """Split-KV paged-FP8 causal prefill using Intel XPU native XMX FlashAttention.

    PyTorch XPU's `_scaled_dot_product_flash_attention` does not split along KV
    internally and degrades super-linearly past ~16K KV (2.1s/8L at 128K).
    Dequantizing paged FP8 directly into S page-aligned [S, KH, chunk, D] BHSD
    chunks, running one batched XMX FlashAttention call over all S splits, and
    fusing the partial outputs + remainder + causal tail via natural-log LSE
    keeps latency linear in KV length (~9.5x faster at 128K, 0 post-warmup JIT).
    """
    _, Lq, QH, D = q.shape
    _, KH, PAGE, _ = kpool.shape
    assert kv_len >= Lq and Lq > 0
    prefix = kv_len - Lq
    need_elems = KH * kv_len * D
    if scratch is None or scratch[0].numel() < need_elems:
        k_buf = torch.empty(need_elems, dtype=q.dtype, device=q.device)
        v_buf = torch.empty(need_elems, dtype=q.dtype, device=q.device)
    else:
        k_buf, v_buf = scratch

    qt = q.transpose(1, 2)  # [1, QH, Lq, D]
    if prefix == 0:
        k_b = k_buf[:need_elems].view(1, KH, kv_len, D)
        v_b = v_buf[:need_elems].view(1, KH, kv_len, D)
        _paged_fp8_to_bhsd_range_kernel[(triton.cdiv(kv_len, 16), KH)](
            kpool, vpool, k_b, v_b, 0, kv_len, KH=KH, PAGE=PAGE, D=D, num_warps=4,
        )
        o_c, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            qt, k_b, v_b, dropout_p=0.0, is_causal=True,
        )
        return o_c.transpose(1, 2).contiguous()

    n_prefix_pages = prefix // PAGE
    if nsplit is None:
        # ~2560 tokens per split keeps XMX tiles in L2 and saturates all 32 Xe2 cores.
        S = min(48, prefix // 2560) if prefix >= 5120 else 1
    else:
        S = max(1, int(nsplit))
    if n_prefix_pages < 2:
        S = 1
    else:
        S = min(S, n_prefix_pages)

    if S <= 1:
        k_b = k_buf[:need_elems].view(1, KH, kv_len, D)
        v_b = v_buf[:need_elems].view(1, KH, kv_len, D)
        _paged_fp8_to_bhsd_range_kernel[(triton.cdiv(kv_len, 16), KH)](
            kpool, vpool, k_b, v_b, 0, kv_len, KH=KH, PAGE=PAGE, D=D, num_warps=4,
        )
        o1, lse1, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            qt, k_b[:, :, :prefix], v_b[:, :, :prefix], dropout_p=0.0, is_causal=False,
        )
        o2, lse2, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            qt, k_b[:, :, prefix:], v_b[:, :, prefix:], dropout_p=0.0, is_causal=True,
        )
        out = torch.empty((1, Lq, QH, D), dtype=q.dtype, device=q.device)
        _combine_split_sdpa_bshd_kernel[(Lq, QH)](
            o1, lse1, o2, lse2, o2, lse2, out,
            1, Lq, 0,
            o1.stride(0), o1.stride(1), o1.stride(2), lse1.stride(0), lse1.stride(1),
            o2.stride(1), o2.stride(2), lse2.stride(1),
            o2.stride(1), o2.stride(2), lse2.stride(1),
            QH=QH, D=D, num_warps=4,
        )
        return out

    pps = n_prefix_pages // S
    chunk_toks = pps * PAGE
    split_toks = S * chunk_toks
    split_elems = S * KH * chunk_toks * D
    k_chunks = k_buf[:split_elems].view(S, KH, chunk_toks, D)
    v_chunks = v_buf[:split_elems].view(S, KH, chunk_toks, D)
    _paged_fp8_to_split_bhsd_kernel[(S * pps, KH, PAGE // 16)](
        kpool, vpool, k_chunks, v_chunks, pps, KH=KH, PAGE=PAGE, D=D, num_warps=4,
    )
    o_s, lse_s, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        qt.expand(S, QH, Lq, D), k_chunks, v_chunks, dropout_p=0.0, is_causal=False,
    )

    rem_prefix = prefix - split_toks
    tail_total = kv_len - split_toks
    tail_elems = KH * tail_total * D
    k_tail = k_buf[split_elems : split_elems + tail_elems].view(1, KH, tail_total, D)
    v_tail = v_buf[split_elems : split_elems + tail_elems].view(1, KH, tail_total, D)
    _paged_fp8_to_bhsd_range_kernel[(triton.cdiv(tail_total, 16), KH)](
        kpool, vpool, k_tail, v_tail, split_toks, tail_total, KH=KH, PAGE=PAGE, D=D, num_warps=4,
    )
    has_rem = 1 if rem_prefix > 0 else 0
    if has_rem:
        o_r, lse_r, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            qt, k_tail[:, :, :rem_prefix], v_tail[:, :, :rem_prefix], dropout_p=0.0, is_causal=False,
        )
    else:
        o_r, lse_r = o_s, lse_s
    o_c, lse_c, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        qt, k_tail[:, :, rem_prefix:], v_tail[:, :, rem_prefix:], dropout_p=0.0, is_causal=True,
    )

    out = torch.empty((1, Lq, QH, D), dtype=q.dtype, device=q.device)
    _combine_split_sdpa_bshd_kernel[(Lq, QH)](
        o_s, lse_s, o_r, lse_r, o_c, lse_c, out,
        S, Lq, has_rem,
        o_s.stride(0), o_s.stride(1), o_s.stride(2), lse_s.stride(0), lse_s.stride(1),
        o_r.stride(1), o_r.stride(2), lse_r.stride(1),
        o_c.stride(1), o_c.stride(2), lse_c.stride(1),
        QH=QH, D=D, num_warps=4,
    )
    return out

# ---------------------------------------------------------------------------
# Eviction (paged shift + bf16 RoPE spin-back) -- host-side, not graph-captured
# ---------------------------------------------------------------------------
@triton.jit
def _paged_slide_kernel(PTR, C, S, n, offset, drop,
                        S_PAGE, S_HEAD, S_TOK, PAGE: tl.constexpr,
                        HD: tl.constexpr, RD: tl.constexpr, HEADS: tl.constexpr,
                        TILE_ROWS: tl.constexpr, COLS: tl.constexpr,
                        ROTATE_LAYER: tl.constexpr, FP8: tl.constexpr,
                        DROP_ZERO: tl.constexpr):
    column_owner = tl.program_id(0)
    if FP8:
        ptr = PTR.to(tl.pointer_type(tl.float8e4nv))
    else:
        ptr = PTR.to(tl.pointer_type(tl.bfloat16))
    if DROP_ZERO:
        head = column_owner
        column_block = 0
    else:
        head = column_owner // (HD // COLS)
        column_block = column_owner % (HD // COLS)
    rotate = ROTATE_LAYER & (column_block == 0)
    if DROP_ZERO and not rotate:
        return
    local_rows = tl.arange(0, TILE_ROWS)
    if rotate:
        # Each thread privately owns paired rotary elements (d_half, d_half + RD//2),
        # eliminating any cross-lane or cross-warp RAW hazard for in-place drop==0 updates.
        d_half = tl.arange(0, RD // 2)
        cos = tl.load(C + d_half).to(tl.float32)
        sin = tl.load(S + d_half).to(tl.float32)
        for start in range(0, n, TILE_ROWS):
            rows = start + local_rows
            valid = rows[:, None] < n
            src_tok = offset + (rows[:, None] if DROP_ZERO else drop + rows[:, None])
            src_base = (src_tok // PAGE) * S_PAGE + head * S_HEAD + (src_tok % PAGE) * S_TOK
            x0 = tl.load(ptr + src_base + d_half[None, :], mask=valid, other=0.0).to(tl.float32)
            x1 = tl.load(ptr + src_base + (d_half + RD // 2)[None, :], mask=valid, other=0.0).to(tl.float32)
            neg_x1 = (x1.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
            y0 = ((x0 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
                  - (neg_x1 * sin[None, :]).to(tl.bfloat16).to(tl.float32))
            y1 = ((x1 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
                  - (x0 * sin[None, :]).to(tl.bfloat16).to(tl.float32))
            if DROP_ZERO:
                dst_base = src_base
            else:
                dst_tok = offset + rows[:, None]
                dst_base = (dst_tok // PAGE) * S_PAGE + head * S_HEAD + (dst_tok % PAGE) * S_TOK
            if FP8:
                tl.store(ptr + dst_base + d_half[None, :], y0.to(tl.float8e4nv), mask=valid)
                tl.store(ptr + dst_base + (d_half + RD // 2)[None, :], y1.to(tl.float8e4nv), mask=valid)
            else:
                tl.store(ptr + dst_base + d_half[None, :], y0.to(tl.bfloat16), mask=valid)
                tl.store(ptr + dst_base + (d_half + RD // 2)[None, :], y1.to(tl.bfloat16), mask=valid)
            if not DROP_ZERO:
                # Inter-iteration barrier: when drop == TILE_ROWS, iteration k+1 stores into
                # rows that iteration k loaded from; all warps must finish loads before next tile stores.
                tl.debug_barrier()
    else:
        d = column_block * COLS + tl.arange(0, COLS)
        for start in range(0, n, TILE_ROWS):
            rows = start + local_rows
            valid = rows[:, None] < n
            src_tok = offset + drop + rows[:, None]
            src_base = (src_tok // PAGE) * S_PAGE + head * S_HEAD + (src_tok % PAGE) * S_TOK
            value = tl.load(ptr + src_base + d[None, :], mask=valid, other=0.0)
            dst_tok = offset + rows[:, None]
            dst_base = (dst_tok // PAGE) * S_PAGE + head * S_HEAD + (dst_tok % PAGE) * S_TOK
            tl.store(ptr + dst_base + d[None, :], value, mask=valid)
            # Inter-iteration barrier: prevents iteration k+1 from overwriting iteration k's source rows.
            tl.debug_barrier()


def paged_slide(pool, cos, sin, n, offset, drop, rotate, tile_rows=128, num_warps=8):
    """In-place: move suffix tokens [offset+drop, offset+drop+n) -> [offset, offset+n); if
    `rotate`, apply bf16 RoPE spin-back to the first RD dims (K layers). RD=64 (one CTA/pair)."""
    if n <= 0 or (drop == 0 and not rotate):
        return
    npg, heads, PAGE, dim = pool.shape
    fp8 = pool.dtype == torch.float8_e4m3fn
    drop_zero = drop == 0
    tile = tile_rows if drop_zero else min(tile_rows, 2 ** (drop.bit_length() - 1))
    assert tile > 0 and tile & (tile - 1) == 0 and (drop_zero or tile <= drop)
    grid_cols = heads if drop_zero else heads * (dim // 64)
    _paged_slide_kernel[(grid_cols,)](
        pool, cos, sin, n, offset, drop,
        heads * PAGE * dim, PAGE * dim, dim, PAGE,
        dim, 64, heads, tile, 64, ROTATE_LAYER=rotate, FP8=fp8,
        DROP_ZERO=drop_zero,
        num_warps=num_warps, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _paged_slide_batch_kernel(P, C, S, n, offset, drop,
                              S_PAGE, S_HEAD, S_TOK, PAGE: tl.constexpr,
                              HD: tl.constexpr, RD: tl.constexpr,
                              LAYERS: tl.constexpr, HEADS: tl.constexpr,
                              TILE_ROWS: tl.constexpr, COLS: tl.constexpr,
                              ROTATE_K: tl.constexpr, FP8: tl.constexpr,
                              DROP_ZERO: tl.constexpr):
    group = tl.program_id(0)
    column_owner = tl.program_id(1)
    if FP8:
        ptr = tl.load(P + group).to(tl.pointer_type(tl.float8e4nv))
    else:
        ptr = tl.load(P + group).to(tl.pointer_type(tl.bfloat16))
    if DROP_ZERO:
        head = column_owner
        column_block = 0
    else:
        head = column_owner // (HD // COLS)
        column_block = column_owner % (HD // COLS)
    # Runtime branch is uniform for every thread in this CTA.
    rotate = ROTATE_K & (group < LAYERS) & (column_block == 0)
    if DROP_ZERO and not rotate:
        return
    local_rows = tl.arange(0, TILE_ROWS)
    if rotate:
        # Same-thread half-dim paired registers: each thread privately loads (d_half, d_half + RD//2)
        # and writes back to the exact same addresses (zero in-place barrier needed when DROP_ZERO).
        d_half = tl.arange(0, RD // 2)
        cos = tl.load(C + d_half).to(tl.float32)
        sin = tl.load(S + d_half).to(tl.float32)
        for start in range(0, n, TILE_ROWS):
            rows = start + local_rows
            valid = rows[:, None] < n
            src_tok = offset + (rows[:, None] if DROP_ZERO else drop + rows[:, None])
            src_base = (src_tok // PAGE) * S_PAGE + head * S_HEAD + (src_tok % PAGE) * S_TOK
            x0 = tl.load(ptr + src_base + d_half[None, :], mask=valid, other=0.0).to(tl.float32)
            x1 = tl.load(ptr + src_base + (d_half + RD // 2)[None, :], mask=valid, other=0.0).to(tl.float32)
            neg_x1 = (x1.to(tl.uint32, bitcast=True) ^ 0x80000000).to(tl.float32, bitcast=True)
            y0 = ((x0 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
                  - (neg_x1 * sin[None, :]).to(tl.bfloat16).to(tl.float32))
            y1 = ((x1 * cos[None, :]).to(tl.bfloat16).to(tl.float32)
                  - (x0 * sin[None, :]).to(tl.bfloat16).to(tl.float32))
            if DROP_ZERO:
                dst_base = src_base
            else:
                dst_tok = offset + rows[:, None]
                dst_base = (dst_tok // PAGE) * S_PAGE + head * S_HEAD + (dst_tok % PAGE) * S_TOK
            if FP8:
                tl.store(ptr + dst_base + d_half[None, :], y0.to(tl.float8e4nv), mask=valid)
                tl.store(ptr + dst_base + (d_half + RD // 2)[None, :], y1.to(tl.float8e4nv), mask=valid)
            else:
                tl.store(ptr + dst_base + d_half[None, :], y0.to(tl.bfloat16), mask=valid)
                tl.store(ptr + dst_base + (d_half + RD // 2)[None, :], y1.to(tl.bfloat16), mask=valid)
            if not DROP_ZERO:
                # Inter-iteration barrier: when drop == TILE_ROWS, iteration k+1 stores into
                # rows that iteration k loaded from; all warps must finish loads before next tile stores.
                tl.debug_barrier()
    else:
        d = column_block * COLS + tl.arange(0, COLS)
        for start in range(0, n, TILE_ROWS):
            rows = start + local_rows
            valid = rows[:, None] < n
            src_tok = offset + drop + rows[:, None]
            src_base = (src_tok // PAGE) * S_PAGE + head * S_HEAD + (src_tok % PAGE) * S_TOK
            value = tl.load(ptr + src_base + d[None, :], mask=valid, other=0.0)
            dst_tok = offset + rows[:, None]
            dst_base = (dst_tok // PAGE) * S_PAGE + head * S_HEAD + (dst_tok % PAGE) * S_TOK
            tl.store(ptr + dst_base + d[None, :], value, mask=valid)
            # Inter-iteration barrier: prevents iteration k+1 from overwriting iteration k's source rows.
            tl.debug_barrier()


def paged_slide_all(ex, offset, seq, drop, rope_count, tile_rows=128, num_warps=8):
    """Batched in-place paged KV shift + bf16 RoPE spin-back across all layers in one launch."""
    if drop < 0 or offset + drop > seq or (drop == 0 and not rope_count):
        return
    n = seq - drop - offset
    if n <= 0:
        return
    layers = list(ex.kv.values())
    first = layers[0][0]
    npg, heads, PAGE, dim = first.shape
    fp8 = first.dtype == torch.float8_e4m3fn
    assert (first.dtype == torch.bfloat16 or fp8) and dim % 64 == 0
    assert offset >= 0 and seq <= npg * PAGE
    if not hasattr(ex, "_paged_slide_ptrs"):
        tensors = [pair[0] for pair in layers] + [pair[1] for pair in layers]
        assert all(t.shape == first.shape and t.dtype == first.dtype and t.is_contiguous() for t in tensors)
        ex._paged_slide_ptrs = torch.tensor(
            [((t.data_ptr() + (1 << 63)) % (1 << 64)) - (1 << 63) for t in tensors],
            device=first.device, dtype=torch.int64,
        )
    cos, sin = ex._spinback_factors(rope_count)
    assert cos.numel() == 64 and sin.numel() == 64, "All RoPE pairs must belong to one CTA"
    drop_zero = drop == 0
    tile = tile_rows if drop_zero else min(tile_rows, 2 ** (drop.bit_length() - 1))
    assert tile > 0 and tile & (tile - 1) == 0 and (drop_zero or tile <= drop)
    grid_groups = len(layers) if drop_zero else len(layers) * 2
    grid_cols = heads if drop_zero else heads * (dim // 64)
    _paged_slide_batch_kernel[(grid_groups, grid_cols)](
        ex._paged_slide_ptrs, cos, sin, n, offset, drop,
        heads * PAGE * dim, PAGE * dim, dim, PAGE,
        dim, 64, len(layers), heads, tile, 64,
        ROTATE_K=bool(rope_count), FP8=fp8, DROP_ZERO=drop_zero,
        num_warps=num_warps, num_stages=1, enable_fp_fusion=False,
    )
