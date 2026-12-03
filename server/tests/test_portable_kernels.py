"""Tests for portable Triton/SDPA fallbacks (attention_portable & causal_conv1d_triton)."""
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import config
from sash.kernels import attention_portable as ap
from sash.kernels.causal_conv1d_triton import (
    _causal_conv1d_pytorch,
    causal_conv1d_fn,
)


def _ref_attention(q, k, v, causal=False):
    B, Lq, H, D = q.shape
    Lk, KH = k.shape[1], k.shape[2]
    G = H // KH
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(G, dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(G, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (D ** -0.5)
    if causal:
        s0 = Lk - Lq
        q_idx = torch.arange(Lq, device=q.device)[:, None] + s0
        k_idx = torch.arange(Lk, device=q.device)[None, :]
        scores = scores.masked_fill(k_idx > q_idx, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).transpose(1, 2).to(q.dtype)


class PortableConfigTests(unittest.TestCase):
    def test_portable_backend_is_valid_choice(self):
        env = {"ATTENTION_BACKEND": "portable"}
        config.apply_defaults(env)
        self.assertEqual(env["ATTENTION_BACKEND"], "portable")

    def test_recommended_backend_falls_back_to_portable_when_flash_attn_absent(self):
        with mock.patch.object(config, "_module_installed", return_value=False):
            self.assertEqual(config.recommended_backend(), "portable")


class CausalConv1dTritonTests(unittest.TestCase):
    def test_cpu_fallback_matches_reference(self):
        x = torch.randn(1, 32, 20, dtype=torch.bfloat16)
        w = torch.randn(32, 4, dtype=torch.bfloat16)
        b = torch.randn(32, dtype=torch.bfloat16)
        init = torch.randn(1, 32, 3, dtype=torch.bfloat16)
        y = causal_conv1d_fn(x, w, bias=b, activation="silu", initial_states=init)
        ref = _causal_conv1d_pytorch(x, w, bias=b, activation="silu", initial_states=init)
        self.assertTrue(torch.allclose(y, ref, atol=1e-2, rtol=1e-2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_triton_matches_reference_all_layouts(self):
        torch.manual_seed(0)
        for layout in ("channel_last", "channel_first"):
            for use_init in (False, True):
                for use_bias in (False, True):
                    for act in (None, "silu"):
                        B, C, L, W = 1, 256, 137, 4
                        if layout == "channel_last":
                            x = torch.randn(B, L, C, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                            init = (
                                torch.randn(B, W - 1, C, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                                if use_init else None
                            )
                        else:
                            x = torch.randn(B, C, L, device="cuda", dtype=torch.bfloat16)
                            init = (
                                torch.randn(B, C, W - 1, device="cuda", dtype=torch.bfloat16)
                                if use_init else None
                            )
                        w = torch.randn(C, W, device="cuda", dtype=torch.bfloat16) * 0.25
                        b = torch.randn(C, device="cuda", dtype=torch.bfloat16) * 0.1 if use_bias else None
                        y = causal_conv1d_fn(x, w, bias=b, activation=act, initial_states=init)
                        ref = _causal_conv1d_pytorch(x, w, bias=b, activation=act, initial_states=init)
                        self.assertEqual(y.stride(), x.stride())
                        diff = (y - ref).abs().max().item()
                        self.assertLess(diff, 0.05, f"{layout} init={use_init} bias={use_bias} act={act}: {diff}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PortableAttentionTests(unittest.TestCase):
    def test_prefill_and_vit_sdpa_and_triton(self):
        torch.manual_seed(1)
        shapes = [
            (128, 128, 16, 16, 72, False),   # ViT shape (D=72)
            (137, 137, 16, 4, 256, True),    # Cold prefill (Lq == Lk)
            (65, 513, 16, 4, 256, True),     # Incremental prefill (Lq < Lk, bottom-right causal)
        ]
        for Lq, Lk, H, KH, D, causal in shapes:
            q = torch.randn(1, Lq, H, D, device="cuda", dtype=torch.bfloat16) * 0.5
            k = torch.randn(1, Lk, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
            v = torch.randn(1, Lk, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
            ref = _ref_attention(q, k, v, causal=causal)
            out_dispatch = ap.flash_attn_func(q, k, v, causal=causal)
            out_triton = ap._launch_triton_prefill(q, k, v, causal=causal)
            self.assertLess((out_dispatch - ref).abs().max().item(), 0.03)
            self.assertLess((out_triton - ref).abs().max().item(), 0.03)

    def test_kvcache_correctness_and_cuda_graph(self):
        torch.manual_seed(2)
        L, H, KH, D = 4096, 16, 4, 256
        for T in (1, 4):
            for seq in (0, 13, 257, 1025):
                kc = torch.randn(1, L, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
                vc = torch.randn(1, L, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
                q = torch.randn(1, T, H, D, device="cuda", dtype=torch.bfloat16) * 0.5
                k = torch.randn(1, T, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
                v = torch.randn(1, T, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
                sl = torch.tensor([seq], dtype=torch.int32, device="cuda")

                kc_ref, vc_ref = kc.clone(), vc.clone()
                kc_ref[:, seq : seq + T] = k
                vc_ref[:, seq : seq + T] = v
                ref = _ref_attention(q, kc_ref[:, : seq + T], vc_ref[:, : seq + T], causal=True)

                out = ap.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=sl, causal=True)
                self.assertEqual((kc - kc_ref).abs().max().item(), 0.0)
                self.assertEqual((vc - vc_ref).abs().max().item(), 0.0)
                self.assertLess((out - ref).abs().max().item(), 0.03)

        # Verify CUDA graph capture + replay with mutated cache_seqlens.
        kc = torch.randn(1, L, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
        vc = torch.randn(1, L, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
        q = torch.randn(1, 1, H, D, device="cuda", dtype=torch.bfloat16) * 0.5
        k = torch.randn(1, 1, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
        v = torch.randn(1, 1, KH, D, device="cuda", dtype=torch.bfloat16) * 0.5
        sl = torch.tensor([8], dtype=torch.int32, device="cuda")
        for _ in range(3):
            ap.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=sl, causal=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_g = ap.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=sl, causal=True)

        sl.fill_(333)
        kc_ref, vc_ref = kc.clone(), vc.clone()
        kc_ref[:, 333:334] = k
        vc_ref[:, 333:334] = v
        ref = _ref_attention(q, kc_ref[:, :334], vc_ref[:, :334], causal=True)
        graph.replay()
        torch.cuda.synchronize()
        self.assertLess((out_g - ref).abs().max().item(), 0.03)


if __name__ == "__main__":
    unittest.main()
