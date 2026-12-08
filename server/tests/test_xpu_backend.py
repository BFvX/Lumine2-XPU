"""Unit and live-GPU tests for Intel XPU dispatch, ArchProfile, and Xe2 Triton kernels."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sash import config
from sash.kernels import arch_profile
from sash.kernels import attention_portable as ap
from sash.kernels import causal_conv1d_triton
from sash.kernels import device_backend as db
from sash.kernels import kv_backend
from sash.kernels import paged_kv as pkv


def _has_xpu() -> bool:
    return db.is_xpu_available()


def _ref_br_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    B, T_q, QH, D = q.shape
    T_k = k.shape[1]
    KVH = k.shape[2]
    rep = QH // KVH
    qf = q.transpose(1, 2).float()
    kf = k.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    vf = v.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (D ** -0.5)
    if causal:
        offset = T_k - T_q
        q_pos = torch.arange(T_q, device=q.device)[:, None]
        k_pos = torch.arange(T_k, device=q.device)[None, :]
        mask = k_pos <= (offset + q_pos)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).transpose(1, 2)


def _triton_cache_count(jit_fn) -> int:
    dc = getattr(jit_fn, "device_caches", None)
    if dc is not None:
        return sum(len(entry[0]) if isinstance(entry, tuple) else len(entry) for entry in dc.values())
    c = getattr(jit_fn, "cache", {})
    return sum(len(v) for v in c.values())


class XPUConfigAndDispatchTests(unittest.TestCase):
    def test_recommended_backend_routes_xpu_to_portable(self):
        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(torch, "xpu", create=True) as mock_xpu,
        ):
            mock_xpu.is_available.return_value = True
            self.assertEqual(config.recommended_backend(), "portable")

    def test_resolve_arch_profile_xpu_defaults(self):
        prof = arch_profile.resolve_arch_profile((0, 0), sm_count=32, kv_heads=4, env={}, is_xpu=True)
        self.assertEqual(prof.arch_name, "xpu")
        self.assertTrue(prof.is_xpu)
        self.assertFalse(prof.is_rocm)
        self.assertFalse(prof.is_sm90)
        self.assertFalse(prof.is_sm120)
        self.assertFalse(prof.supports_fp8_mm)
        self.assertFalse(prof.use_fast_accum)
        self.assertEqual(prof.kv_backend_kind, "paged_fp8")
        self.assertEqual(prof.decode_nsplit, 64)
        self.assertTrue(prof.unified_decode_graph)
        self.assertFalse(prof.fused_fp8_decode)
        self.assertFalse(prof.vit_fp8_opt)
        prof_ov = arch_profile.resolve_arch_profile(
            (0, 0), sm_count=32, kv_heads=4,
            env={"FUSED_DECODE_NSPLIT": "32", "UNIFIED_DECODE_GRAPH": "0"},
            is_xpu=True,
        )
        self.assertEqual(prof_ov.decode_nsplit, 32)
        self.assertFalse(prof_ov.unified_decode_graph)
        backend = kv_backend.make_kv_backend(prof, q_heads=16, kv_heads=4, head_dim=256, dtype=torch.bfloat16)
        self.assertIsInstance(backend, kv_backend.PagedFP8Backend)
        self.assertFalse(backend.uses_sm120_prefill)
        self.assertFalse(backend.uses_triton_fp8_prefill)
        self.assertFalse(backend.triton_prefill_use_fp8_dot)

    def test_fa3_backend_rejects_xpu(self):
        import sash.kernels.attention_backend as ab

        try:
            with (
                patch.dict("os.environ", {"ATTENTION_BACKEND": "fa3"}, clear=False),
                patch.object(torch.version, "hip", None),
                patch.object(torch.cuda, "is_available", return_value=False),
                patch.object(torch, "xpu", create=True) as mock_xpu,
                self.assertRaisesRegex(RuntimeError, r"Intel XPU"),
            ):
                mock_xpu.is_available.return_value = True
                mock_xpu.get_device_name.return_value = "Intel(R) Graphics [0xe223]"
                importlib.reload(ab)
        finally:
            importlib.reload(ab)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_paged_fp8_prefill_and_decode_parity_zero_extra_jit(self):
        torch.manual_seed(0)
        dev = "xpu"
        H, KH, D = 16, 4, 256
        max_len = 1024
        sm_scale = D ** -0.5

        k_all = torch.randn(1, max_len, KH, D, device=dev, dtype=torch.bfloat16) * 0.5
        v_all = torch.randn(1, max_len, KH, D, device=dev, dtype=torch.bfloat16) * 0.5
        k_fp8 = k_all.to(torch.float8_e4m3fn)
        v_fp8 = v_all.to(torch.float8_e4m3fn)
        kpool = pkv.alloc_paged_pool(max_len, KH, D, torch.float8_e4m3fn, dev)
        vpool = pkv.alloc_paged_pool(max_len, KH, D, torch.float8_e4m3fn, dev)
        fi = pkv._tok_flat(0, max_len, KH, pkv.PAGE_SIZE, dev)
        pkv.paged_append(kpool, None, k_fp8[0], fi=fi)
        pkv.paged_append(vpool, None, v_fp8[0], fi=fi)

        q_warm = torch.randn(1, 16, H, D, device=dev, dtype=torch.bfloat16) * 0.5
        pkv.fused_prefill_attn_fp8_paged(
            q_warm, kpool, vpool, 256, sm_scale, nsplit=2, use_fp8_dot=False,
        )
        cache_before = _triton_cache_count(pkv._prefill_attn_split_kernel_fp8_paged)

        for Lq, Lk, nsplit in ((1, 50, 1), (1, 50, 4), (13, 129, 2), (45, 218, 4), (137, 1024, 8)):
            with self.subTest(Lq=Lq, Lk=Lk, nsplit=nsplit):
                q = torch.randn(1, Lq, H, D, device=dev, dtype=torch.bfloat16) * 0.5
                ref = _ref_br_causal_attn(
                    q, k_fp8[:, :Lk].to(torch.bfloat16), v_fp8[:, :Lk].to(torch.bfloat16), causal=True,
                )
                actual = pkv.fused_prefill_attn_fp8_paged(
                    q, kpool, vpool, Lk, sm_scale, nsplit=nsplit, use_fp8_dot=False,
                )
                self.assertFalse(torch.isnan(actual).any())
                torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.02)

        cache_after = _triton_cache_count(pkv._prefill_attn_split_kernel_fp8_paged)
        self.assertEqual(cache_after, cache_before, "Unexpected post-warmup Triton JIT specialization")

        qd = torch.randn(1, 4, H, D, device=dev, dtype=torch.bfloat16) * 0.5
        od = pkv.fused_decode_attn_fp8_paged(
            qd, kpool, vpool, torch.tensor([256], dtype=torch.int32, device=dev), KH, sm_scale,
        )
        ref_d = _ref_br_causal_attn(
            qd, k_fp8[:, :260].to(torch.bfloat16), v_fp8[:, :260].to(torch.bfloat16), causal=True,
        )
        torch.testing.assert_close(od.float(), ref_d, atol=0.02, rtol=0.02)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_portable_attention_and_causal_conv1d(self):
        torch.manual_seed(1)
        dev = "xpu"
        self.assertEqual(ap._probe_sdpa_path(torch.device(dev), torch.bfloat16, 72, False), "flash")
        self.assertEqual(ap._probe_sdpa_path(torch.device(dev), torch.bfloat16, 256, True), "flash")
        for T_q, T_k, QH, KVH, D in ((16, 16, 16, 4, 256), (37, 193, 16, 4, 256), (64, 64, 16, 16, 72)):
            with self.subTest(T_q=T_q, T_k=T_k, D=D):
                q = torch.randn(1, T_q, QH, D, device=dev, dtype=torch.bfloat16) * 0.5
                k = torch.randn(1, T_k, KVH, D, device=dev, dtype=torch.bfloat16) * 0.5
                v = torch.randn(1, T_k, KVH, D, device=dev, dtype=torch.bfloat16) * 0.5
                causal = (D == 256)
                actual = ap.flash_attn_func(q, k, v, causal=causal)
                ref = _ref_br_causal_attn(q, k, v, causal=causal)
                torch.testing.assert_close(actual.float(), ref, atol=0.02, rtol=0.02)

        x = torch.randn(1, 64, 32, device=dev, dtype=torch.bfloat16) * 0.5
        w = torch.randn(64, 4, device=dev, dtype=torch.bfloat16) * 0.5
        y_tri = causal_conv1d_triton.causal_conv1d_fn(x, w, activation="silu")
        y_ref = causal_conv1d_triton._causal_conv1d_pytorch(x, w, activation="silu")
        torch.testing.assert_close(y_tri.float(), y_ref.float(), atol=0.02, rtol=0.02)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_graph_capture_and_replay(self):
        a = torch.randn(4, 256, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(256, 256, device="xpu", dtype=torch.bfloat16)
        s = db.Stream("xpu")
        with db.stream_ctx(s):
            _ = a @ b
        db.synchronize("xpu")
        g = db.Graph("xpu")
        with db.graph_ctx(g, stream=s):
            out = a @ b
        a.fill_(0.5)
        g.replay()
        db.synchronize("xpu")
        torch.testing.assert_close(out.float(), (a @ b).float(), atol=1e-2, rtol=1e-2)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_native_bf16_helpers(self):
        from sash.kernels.decode_gemm_bk import fp8w_bf16a_gemm
        from sash.kernels.kernels import fused_rms_norm_gated_bf16

        torch.manual_seed(2)
        dev = "xpu"
        x = torch.randn(1, 4, 256, device=dev, dtype=torch.bfloat16)
        w = torch.randn(512, 256, device=dev, dtype=torch.bfloat16)
        torch.testing.assert_close(
            fp8w_bf16a_gemm(x, w, None),
            torch.nn.functional.linear(x, w),
            atol=0.0, rtol=0.0,
        )
        o = torch.randn(17, 8, 128, device=dev, dtype=torch.bfloat16) * 0.5
        z = torch.randn(17, 8, 128, device=dev, dtype=torch.bfloat16) * 0.5
        nw = torch.randn(128, device=dev, dtype=torch.bfloat16) * 0.5
        actual = fused_rms_norm_gated_bf16(o, z, nw)
        of = o.float()
        rms_inv = torch.rsqrt((of * of).mean(dim=-1, keepdim=True) + 1e-6)
        ref = (((of * rms_inv).to(torch.bfloat16) * nw) * torch.nn.functional.silu(z.float()).to(torch.bfloat16)).reshape(17, -1)
        torch.testing.assert_close(actual.float(), ref.float(), atol=2e-2, rtol=2e-2)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_w8a8_int8_kernels_and_graph_parity(self):
        from sash.kernels import int8_xpu as i8
        from sash.kernels.decode_gemm_bk import fp8w_bf16a_gemm

        torch.manual_seed(3)
        dev = "xpu"
        x = torch.randn(1, 17, 512, device=dev, dtype=torch.bfloat16) * 0.5
        nw = torch.randn(512, device=dev, dtype=torch.bfloat16) * 0.1
        W = torch.randn(512, 512, device=dev, dtype=torch.bfloat16) * 0.05
        w_i8, w_s = i8.int8_quant_w(W)

        y_ref = torch.nn.functional.linear(x, W)
        y_i8 = fp8w_bf16a_gemm(x, w_i8, w_s)
        cos = torch.nn.functional.cosine_similarity(y_i8.float().flatten(), y_ref.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.999)

        # Fused norm + _int_mm + fused residual add + norm
        q0, s0 = i8.fused_rms_norm_int8(x, nw)
        raw0 = i8.int8_mm_raw(q0, w_i8)
        xc = x.clone()
        q1, s1 = i8.fused_add_rms_norm_int8_scaled(xc, raw0, s0, w_s, nw)
        exact_nx = (x + (raw0.float() * s0 * w_s).to(torch.bfloat16).view_as(x)).to(torch.bfloat16)
        torch.testing.assert_close(xc.float(), exact_nx.float(), atol=1e-2, rtol=1e-2)

        # Single-pass fused_silu_mul_bf16_scaled (used by int8_hybrid)
        Wgu = torch.randn(2048, 512, device=dev, dtype=torch.bfloat16) * 0.05
        wgu_i8, wgu_s = i8.int8_quant_w(Wgu)
        gu_raw = i8.int8_mm_raw(q1, wgu_i8)
        act_bf = i8.fused_silu_mul_bf16_scaled(gu_raw, s1, wgu_s)
        gu_bf = i8.int8_epilogue_scale(gu_raw, s1, wgu_s)
        g_ref, u_ref = gu_bf.chunk(2, dim=-1)
        act_ref = (torch.nn.functional.silu(g_ref.float()) * u_ref.float()).to(torch.bfloat16)
        cos_act = torch.nn.functional.cosine_similarity(act_bf.float().flatten(), act_ref.float().flatten(), dim=0).item()
        self.assertGreater(cos_act, 0.9995)

        # XPUGraph capture & replay of _int_mm + fused epilogue at T=4
        x4 = torch.randn(1, 4, 512, device=dev, dtype=torch.bfloat16) * 0.5
        s = db.Stream(dev)
        with db.stream_ctx(s):
            for _ in range(3):
                _ = fp8w_bf16a_gemm(x4, w_i8, w_s)
        db.synchronize(dev)
        g = db.Graph(dev)
        with db.graph_ctx(g, stream=s):
            out_g = fp8w_bf16a_gemm(x4, w_i8, w_s)
        x4.mul_(0.5)
        g.replay()
        db.synchronize(dev)
        torch.testing.assert_close(out_g.float(), fp8w_bf16a_gemm(x4, w_i8, w_s).float(), atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
