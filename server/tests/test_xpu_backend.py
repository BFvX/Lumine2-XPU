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

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_causal_conv1d_silu_btc_parity(self):
        from sash.kernels.causal_conv1d_triton import causal_conv1d_fn, causal_conv1d_silu_btc

        torch.manual_seed(11)
        dev = "xpu"
        B, C, W = 1, 8192, 4
        conv_w = torch.randn(C, W, device=dev, dtype=torch.bfloat16) * 0.2
        init = torch.randn(B, C, W - 1, device=dev, dtype=torch.bfloat16) * 0.5
        for T in (1, 2, 3, 17, 137):
            # Strided [B, T, C] view matching dn_prefill's split([8192, 4096, 32, 32])
            full = torch.randn(B, T, C + 4160, device=dev, dtype=torch.bfloat16) * 0.5
            qkv = full[:, :, :C]
            self.assertEqual(qkv.stride(2), 1)
            self.assertNotEqual(qkv.stride(1), C)
            ref = causal_conv1d_fn(
                qkv.transpose(1, 2), conv_w, bias=None, activation="silu", initial_states=init,
            ).transpose(1, 2).contiguous()
            got = causal_conv1d_silu_btc(qkv, conv_w, initial_states=init)
            self.assertTrue(got.is_contiguous())
            torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
            ref_no_init = causal_conv1d_fn(
                qkv.transpose(1, 2), conv_w, bias=None, activation="silu",
            ).transpose(1, 2).contiguous()
            got_no_init = causal_conv1d_silu_btc(qkv, conv_w)
            torch.testing.assert_close(got_no_init, ref_no_init, atol=0.0, rtol=0.0)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_vit_qkv_rope_and_gelu_inplace_parity(self):
        from sash.kernels.kernels import fused_vit_qkv_bias_rope, gelu_tanh_inplace_

        torch.manual_seed(13)
        dev = "xpu"
        for N, H, HD in ((64, 16, 72), (37, 12, 64)):
            qkv = torch.randn(N, 3 * H * HD, device=dev, dtype=torch.bfloat16)
            bias = torch.randn(3 * H * HD, device=dev, dtype=torch.bfloat16) * 0.1
            cos = torch.randn(N, HD, device=dev, dtype=torch.bfloat16)
            sin = torch.randn(N, HD, device=dev, dtype=torch.bfloat16)
            q, k, v = fused_vit_qkv_bias_rope(qkv, bias, cos, sin, H)

            # Exact reference matching unfused BF16 bias add + RoPE
            qkv_b = (qkv.float() + bias.float()).to(torch.bfloat16).view(N, 3, H, HD)
            half = HD // 2
            c = cos[:, :half].float().unsqueeze(1)
            s = sin[:, :half].float().unsqueeze(1)
            def _rot(t):
                t1, t2 = t[..., :half].float(), t[..., half:].float()
                return torch.cat([t1 * c - t2 * s, t2 * c + t1 * s], dim=-1).to(torch.bfloat16)
            torch.testing.assert_close(q, _rot(qkv_b[:, 0]), atol=0.0, rtol=0.0)
            torch.testing.assert_close(k, _rot(qkv_b[:, 1]), atol=0.0, rtol=0.0)
            torch.testing.assert_close(v, qkv_b[:, 2], atol=0.0, rtol=0.0)

        # In-place tanh-GELU parity including extreme magnitudes
        x = torch.randn(128, 4304, device=dev, dtype=torch.bfloat16) * 3.0
        x[0, :4] = torch.tensor([-1000.0, -20.0, 20.0, 1000.0], device=dev, dtype=torch.bfloat16)
        ref = torch.nn.functional.gelu(x, approximate="tanh")
        got = gelu_tanh_inplace_(x.clone())
        self.assertTrue(torch.isfinite(got).all())
        torch.testing.assert_close(got.float(), ref.float(), atol=1e-2, rtol=1e-2)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_phase_draft_head_int8_and_graph_parity(self):
        from sash.kernels.int8_xpu import int8_quant_w
        from sash.kernels.phase_draft_head import phase_adaptive_draft_head

        torch.manual_seed(17)
        dev = "xpu"
        V, H = 4096, 512
        full_bf16 = torch.randn(V, H, device=dev, dtype=torch.bfloat16) * 0.05
        full_i8, full_s = int8_quant_w(full_bf16)
        short_ids = torch.arange(0, 192, dtype=torch.long, device=dev)
        reason_ids = torch.arange(0, 1024, dtype=torch.long, device=dev)
        short_w, short_s = full_i8[short_ids].contiguous(), full_s[:, short_ids].contiguous()
        reason_w, reason_s = full_i8[reason_ids].contiguous(), full_s[:, reason_ids].contiguous()

        for M in (1, 4):
            x = torch.randn(1, M, H, device=dev, dtype=torch.bfloat16) * 0.5
            for phase_val, use_rids, rtemp, atemp in [
                (False, True, 0.8, 1.0),
                (True, True, 0.8, 1.0),
                (True, False, 1.0, 0.5),
            ]:
                phase = torch.tensor(phase_val, dtype=torch.bool, device=dev)
                out = phase_adaptive_draft_head(
                    x, full_i8, full_s, short_w, short_s, short_ids, phase,
                    reason_w=reason_w if use_rids else None,
                    reason_scale=reason_s if use_rids else None,
                    reason_ids=reason_ids if use_rids else None,
                    reason_temp=rtemp, action_temp=atemp,
                )
                active_ids = (reason_ids if use_rids else torch.arange(V, device=dev)) if phase_val else short_ids
                temp = rtemp if phase_val else atemp
                ref = (x.reshape(M, H).float() @ full_bf16[active_ids].float().t()) / temp
                got = out.reshape(M, V)[:, active_ids]
                cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
                self.assertGreater(cos, 0.998)
                if active_ids.numel() < V:
                    off_mask = torch.ones(V, dtype=torch.bool, device=dev)
                    off_mask[active_ids] = False
                    self.assertTrue((out.reshape(M, V)[:, off_mask] <= -1e29).all())

        # XPUGraph dynamic phase flip without recapture
        x4 = torch.randn(1, 4, H, device=dev, dtype=torch.bfloat16) * 0.5
        phase = torch.tensor(False, dtype=torch.bool, device=dev)
        s = db.Stream(dev)
        with db.stream_ctx(s):
            for _ in range(3):
                _ = phase_adaptive_draft_head(x4, full_i8, full_s, short_w, short_s, short_ids, phase)
        db.synchronize(dev)
        g = db.Graph(dev)
        with db.graph_ctx(g, stream=s):
            out_g = phase_adaptive_draft_head(x4, full_i8, full_s, short_w, short_s, short_ids, phase)
        phase.fill_(True)
        g.replay()
        db.synchronize(dev)
        ref_full = phase_adaptive_draft_head(x4, full_i8, full_s, short_w, short_s, short_ids, phase)
        torch.testing.assert_close(out_g, ref_full, atol=0.0, rtol=0.0)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_quarot_rotation_and_fused_hadamard_parity(self):
        from sash.kernels import int8_xpu as i8

        torch.manual_seed(23)
        dev = "xpu"
        self.assertTrue(i8.can_use_quarot(4096, 12288, 128, 32))
        self.assertTrue(i8.can_use_quarot(1024, 3584, 128, 16))
        self.assertFalse(i8.can_use_quarot(3072, 8192, 128, 16))

        q_signs, q_h_sub = i8.make_kronecker_rotation(4096, seed=2026, device=dev)
        x = torch.randn(3, 4096, device=dev, dtype=torch.bfloat16) * 0.5
        x_rot = i8.apply_Q_right(x, q_signs, q_h_sub)
        x_back = i8.apply_QT_right(x_rot, q_signs, q_h_sub)
        torch.testing.assert_close(x_back.float(), x.float(), atol=2e-2, rtol=2e-2)

        W_in = torch.randn(256, 4096, device=dev, dtype=torch.bfloat16) * 0.05
        W_out = torch.randn(4096, 256, device=dev, dtype=torch.bfloat16) * 0.05
        y_in_ref = torch.nn.functional.linear(x, W_in)
        y_in_rot = torch.nn.functional.linear(x_rot, i8.apply_Q_right(W_in, q_signs, q_h_sub))
        torch.testing.assert_close(y_in_rot.float(), y_in_ref.float(), atol=5e-2, rtol=5e-2)
        h_mid = torch.randn(3, 256, device=dev, dtype=torch.bfloat16) * 0.5
        y_out_ref = i8.apply_Q_right(torch.nn.functional.linear(h_mid, W_out), q_signs, q_h_sub)
        y_out_rot = torch.nn.functional.linear(h_mid, i8.apply_QT_left(W_out, q_signs, q_h_sub))
        torch.testing.assert_close(y_out_rot.float(), y_out_ref.float(), atol=5e-2, rtol=5e-2)

        had_128 = i8.make_hadamard_matrix(128, seed=2026, device=dev)
        for M in (4, 17):
            o = torch.randn(M, 32, 128, device=dev, dtype=torch.bfloat16) * 0.5
            z = torch.randn(M, 32, 128, device=dev, dtype=torch.bfloat16) * 0.5
            nw = torch.randn(128, device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
            q_i8, s_a = i8.fused_rms_norm_gated_had128_int8(o, z, nw, had_128)
            of = o.float()
            g_ref = of * torch.rsqrt((of * of).mean(dim=-1, keepdim=True) + 1e-6) * nw.float() * torch.nn.functional.silu(z.float())
            rot_ref = (g_ref.to(torch.bfloat16) @ had_128).float().reshape(M, -1)
            cos = torch.nn.functional.cosine_similarity((q_i8.float() * s_a).flatten(), rot_ref.flatten(), dim=0).item()
            self.assertGreater(cos, 0.999)

        had_256_t = i8.make_hadamard_matrix(256, seed=2027, device=dev).t().contiguous()
        W_dn = torch.randn(512, 1024, device=dev, dtype=torch.bfloat16) * 0.05
        W_dn_i8, W_dn_s = i8.int8_quant_w(i8.apply_block_hadamard(W_dn, had_256_t))
        gu_raw = torch.randint(-4000, 4000, (4, 2048), dtype=torch.int32, device=dev)
        sa = torch.rand(4, 1, dtype=torch.float32, device=dev) * 0.01
        sb = torch.rand(1, 2048, dtype=torch.float32, device=dev) * 0.01
        y_ref = torch.nn.functional.linear(i8.fused_silu_mul_bf16_scaled(gu_raw, sa, sb), W_dn)
        act_i8, act_s = i8.fused_silu_mul_had_int8_scaled(gu_raw, sa, sb, had_256_t)
        y_got = i8.int8_epilogue_scale(i8.int8_mm_raw(act_i8, W_dn_i8), act_s, W_dn_s)
        cos_dn = torch.nn.functional.cosine_similarity(y_got.float().flatten(), y_ref.float().flatten(), dim=0).item()
        self.assertGreater(cos_dn, 0.999)

        s = db.Stream(dev)
        with db.stream_ctx(s):
            for _ in range(3):
                _a, _s = i8.fused_silu_mul_had_int8_scaled(gu_raw, sa, sb, had_256_t)
                _ = i8.int8_epilogue_scale(i8.int8_mm_raw(_a, W_dn_i8), _s, W_dn_s)
        db.synchronize(dev)
        g = db.Graph(dev)
        with db.graph_ctx(g, stream=s):
            _a, _s = i8.fused_silu_mul_had_int8_scaled(gu_raw, sa, sb, had_256_t)
            out_g = i8.int8_epilogue_scale(i8.int8_mm_raw(_a, W_dn_i8), _s, W_dn_s)
        g.replay()
        db.synchronize(dev)
        torch.testing.assert_close(out_g.float(), y_got.float(), atol=0.0, rtol=0.0)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_int8_noncontiguous_slice_parity(self):
        from sash.kernels import int8_xpu as i8

        torch.manual_seed(31)
        dev = "xpu"
        full = torch.randn(5, 1024, device=dev, dtype=torch.bfloat16) * 0.5
        sliced = full[:, ::2]  # shape [5, 512], stride(-1) == 2 != 1
        self.assertEqual(sliced.stride(-1), 2)
        contig = sliced.contiguous()

        q_s, sc_s = i8.int8_quant_act_row(sliced)
        q_c, sc_c = i8.int8_quant_act_row(contig)
        torch.testing.assert_close(q_s, q_c, atol=0, rtol=0)
        torch.testing.assert_close(sc_s, sc_c, atol=0.0, rtol=0.0)

        W = torch.randn(256, 512, device=dev, dtype=torch.bfloat16) * 0.05
        w_i8, w_s = i8.int8_quant_w(W)
        y_s = i8.int8_linear_bf16(sliced, w_i8, w_s)
        y_c = i8.int8_linear_bf16(contig, w_i8, w_s)
        torch.testing.assert_close(y_s, y_c, atol=0.0, rtol=0.0)

        nw = torch.randn(512, device=dev, dtype=torch.bfloat16) * 0.1
        nb = torch.randn(512, device=dev, dtype=torch.bfloat16) * 0.1
        rn_s, rns_s = i8.fused_rms_norm_int8(sliced, nw)
        rn_c, rns_c = i8.fused_rms_norm_int8(contig, nw)
        torch.testing.assert_close(rn_s, rn_c, atol=0, rtol=0)
        torch.testing.assert_close(rns_s, rns_c, atol=0.0, rtol=0.0)

        ln_s, lns_s = i8.fused_layer_norm_int8(sliced, nw, nb)
        ln_c, lns_c = i8.fused_layer_norm_int8(contig, nw, nb)
        torch.testing.assert_close(ln_s, ln_c, atol=0, rtol=0)
        torch.testing.assert_close(lns_s, lns_c, atol=0.0, rtol=0.0)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_phase_top_p_segmented_fallback(self):
        import sash.kernels.phase_temperature as pt

        torch.manual_seed(37)
        dev = "xpu"
        logits = torch.randn(4, 8192, device=dev, dtype=torch.float32)
        tokens = torch.tensor([10, 20, 30, 40], device=dev, dtype=torch.long)
        initial = torch.tensor(True, device=dev, dtype=torch.bool)
        action_ids = torch.arange(0, 64, device=dev, dtype=torch.long)

        orig_impl = pt._TOP_P_IMPL
        try:
            pt._TOP_P_IMPL = "segmented"
            out_seg, ph_seg = pt.scale_target(
                logits, tokens, initial, 1.0, 1.0,
                reasoning_top_p=0.95, action_top_p=0.99, action_token_ids=action_ids,
            )
            pt._TOP_P_IMPL = "pytorch"
            out_pt, ph_pt = pt.scale_target(
                logits, tokens, initial, 1.0, 1.0,
                reasoning_top_p=0.95, action_top_p=0.99, action_token_ids=action_ids,
            )
            torch.testing.assert_close(out_seg, out_pt, atol=0.0, rtol=0.0)
            torch.testing.assert_close(ph_seg, ph_pt)
        finally:
            pt._TOP_P_IMPL = orig_impl

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_vit_bf16_layernorm_eps_is_1e6(self):
        from pathlib import Path
        engine_src = (Path(__file__).resolve().parent.parent / "sash" / "engine.py").read_text(encoding="utf-8")
        # Every F.layer_norm in engine.py's ViT path must pass eps=1e-6 (matching Qwen3.5 checkpoint).
        ln_lines = [line.strip() for line in engine_src.splitlines() if "F.layer_norm(" in line]
        self.assertGreaterEqual(len(ln_lines), 3)
        for line in ln_lines:
            self.assertIn("eps=1e-6", line, f"Missing eps=1e-6 in: {line}")
        # Verify eps=1e-6 vs default 1e-5 matters on low-variance ViT patches (e.g., uniform dark sky).
        x = torch.full((4, 1152), 1.0, device="xpu", dtype=torch.bfloat16)
        x[:, 0] += 0.01
        w = torch.ones(1152, device="xpu", dtype=torch.bfloat16)
        b = torch.zeros(1152, device="xpu", dtype=torch.bfloat16)
        y_1e6 = torch.nn.functional.layer_norm(x, [1152], w, b, eps=1e-6)
        y_1e5 = torch.nn.functional.layer_norm(x, [1152], w, b)
        self.assertGreater((y_1e6.float() - y_1e5.float()).abs().max().item(), 1.0)

    @unittest.skipUnless(_has_xpu(), "requires Intel XPU")
    @torch.inference_mode()
    def test_xpu_split_prefill_fp8_paged_parity_and_zero_extra_jit(self):
        import triton
        from sash.kernels import paged_kv as pkv
        from sash.kernels.attention_portable import _sdpa_flash_prefill

        torch.manual_seed(41)
        dev = "xpu"
        QH, KH, D, MAX_LK = 16, 4, 256, 16384
        kc = pkv.alloc_paged_pool(MAX_LK, KH, D, torch.float8_e4m3fn, dev)
        vc = pkv.alloc_paged_pool(MAX_LK, KH, D, torch.float8_e4m3fn, dev)
        kc.copy_((torch.randn(kc.shape, device=dev, dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn))
        vc.copy_((torch.randn(vc.shape, device=dev, dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn))
        scratch = (
            torch.empty(KH * MAX_LK * D, dtype=torch.bfloat16, device=dev),
            torch.empty(KH * MAX_LK * D, dtype=torch.bfloat16, device=dev),
        )

        # Warmup mirror of PagedFP8Backend.warmup_attn_splits
        q_w = torch.zeros((1, 17, QH, D), dtype=torch.bfloat16, device=dev)
        pkv.xpu_split_prefill_attn_fp8_paged(q_w, kc, vc, 17, scratch=scratch)
        pkv.xpu_split_prefill_attn_fp8_paged(q_w, kc, vc, 64, scratch=scratch, nsplit=1)
        pkv.xpu_split_prefill_attn_fp8_paged(q_w, kc, vc, 512, scratch=scratch, nsplit=2)
        pkv.xpu_split_prefill_attn_fp8_paged(q_w, kc, vc, 273, scratch=scratch, nsplit=2)

        compiles = []
        orig_compile = triton.compile
        try:
            def _spy(*a, **kw):
                compiles.append(a[0].name if a else "?")
                return orig_compile(*a, **kw)
            triton.compile = _spy
            for Lq, Lk in (
                (1, 1), (1, 17), (1, 6000),
                (17, 17), (17, 257),
                (418, 8192), (523, 12288), (893, 16384),
            ):
                q = torch.randn(1, Lq, QH, D, device=dev, dtype=torch.bfloat16) * 0.25
                out = pkv.xpu_split_prefill_attn_fp8_paged(q, kc, vc, Lk, scratch=scratch)
                ka = pkv.paged_gather_tokens(kc, 0, Lk).to(torch.bfloat16)
                va = pkv.paged_gather_tokens(vc, 0, Lk).to(torch.bfloat16)
                ref = _sdpa_flash_prefill(q, ka, va, causal=True)
                torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)
        finally:
            triton.compile = orig_compile
        self.assertEqual(compiles, [], f"Unexpected post-warmup Triton compiles: {compiles}")

    def test_xpu_idle_cooldown_nudge_debounce_and_dormancy(self):
        import time
        from sash.kernels.device_backend import XpuIdleCooldownNudge

        calls: list[float] = []
        nudger = XpuIdleCooldownNudge(delays=(0.04, 0.09))
        try:
            # Rapid activity pushes the deadline forward so no nudge fires mid-burst.
            for _ in range(4):
                nudger.schedule(lambda: calls.append(time.monotonic()))
                time.sleep(0.015)
            self.assertEqual(len(calls), 0)
            # After burst stops, exactly 2 nudges fire and then worker goes dormant.
            time.sleep(0.18)
            self.assertEqual(len(calls), 2)
            time.sleep(0.08)
            self.assertEqual(len(calls), 2)
            # A subsequent burst re-arms and fires 2 more nudges cleanly.
            nudger.schedule(lambda: calls.append(time.monotonic()))
            time.sleep(0.15)
            self.assertEqual(len(calls), 4)
        finally:
            nudger.stop()


if __name__ == "__main__":
    unittest.main()
