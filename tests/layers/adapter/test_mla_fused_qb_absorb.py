# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU_PREFILL_FUSED_QB_ABSORB: adapter routing in mla_attention_op and attention."""

from types import SimpleNamespace

import pytest
import torch
from vllm.compilation import backends as vllm_compilation_backends

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmMultiHeadLatentAttentionWrapper,
)
from vllm_torchtpu.layers.adapter.prefill_token_split import TokenSplit


@pytest.mark.parametrize("count", [1, 2])
def test_norm_and_gather_latents_fused_qb_absorb_routing(monkeypatch, count):
    """_norm_and_gather_latents routes to gather_quantized_absorb_columns only
    when token_split.fused_qb_absorb and all prologue/backbone/token gates hold,
    and falls back to gather_quantized_columns otherwise."""
    monkeypatch.setattr(envs, "TPU_MLA_ABSORB_Q_FROM_HEAD", True)
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "backbone")

    tokens, rows = 512, 32
    q_lora, kv_lora, rope_dim, heads = 1536, 512, 64, 64
    w_uk_t = torch.randn(heads, 192, kv_lora, dtype=torch.bfloat16)

    wrapper = object.__new__(VllmMultiHeadLatentAttentionWrapper)
    wrapper.q_lora_rank = q_lora
    wrapper.kv_lora_rank = kv_lora
    wrapper.qk_rope_head_dim = rope_dim
    wrapper.qk_head_dim = 256
    wrapper.q_a_layernorm = lambda x: x * 2
    wrapper.kv_a_layernorm = lambda x: x * 3
    wrapper.fp8_q_latent_projections = count
    wrapper.dcp_q_replicate = True
    wrapper.decode_prologue = True
    wrapper._rope_neox_permuted = True
    wrapper.mla_attn = SimpleNamespace(
        W_UK_T_dcp_qrep=w_uk_t, W_UK_T_dcp_qrep_scale=None
    )
    q_b_proj = SimpleNamespace(name="q_b")
    wq_b = SimpleNamespace(name="wq_b")
    wrapper._q_latent_projection_modules = lambda: (
        (q_b_proj,) if count == 1 else (q_b_proj, wq_b)
    )
    wrapper.indexer = (
        SimpleNamespace(
            wk_weights_proj=lambda h: (torch.ones(rows, 128, dtype=h.dtype),)
        )
        if count == 2
        else None
    )

    calls = []

    def fake_absorb(tok, projs, w_uk, q_part, *rest):
        calls.append(("absorb", tok, len(projs), w_uk is w_uk_t))
        ql_nope = torch.zeros(tok, heads, kv_lora, dtype=q_part.dtype)
        q_pe = torch.zeros(tok, heads, 128, dtype=q_part.dtype)
        extra = (torch.zeros(tok, 4096, dtype=q_part.dtype),) if len(projs) == 2 else ()
        return (
            ql_nope,
            q_pe,
            *extra,
            *(torch.zeros(tok, r.shape[-1], dtype=r.dtype) for r in rest),
        )

    def fake_plain(tok, projs, q_part, *rest):
        calls.append(("plain", tok, len(projs)))
        q_out = torch.zeros(tok, heads * 256, dtype=q_part.dtype)
        extra = (torch.zeros(tok, 4096, dtype=q_part.dtype),) if len(projs) == 2 else ()
        return (
            q_out,
            *extra,
            *(torch.zeros(tok, r.shape[-1], dtype=r.dtype) for r in rest),
        )

    qkv_lora = torch.ones(rows, q_lora + kv_lora + rope_dim, dtype=torch.bfloat16)
    hidden = torch.ones(rows, 6144, dtype=torch.bfloat16)

    # 1. fused_qb_absorb=True -> routes to gather_quantized_absorb_columns
    ts_on = SimpleNamespace(
        quantized_gather=True,
        fused_qb_absorb=True,
        gather_quantized_absorb_columns=fake_absorb,
        gather_quantized_columns=fake_plain,
    )
    q_c, kv_n, k_pe, idx_kw, q, ql_nope = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts_on
    )
    assert calls == [("absorb", tokens, count, True)]
    assert q_c is None
    assert q.shape == (tokens, heads, 128)
    assert ql_nope is not None and ql_nope.shape == (tokens, heads, kv_lora)
    assert (set(idx_kw.keys()) == {"kw", "q_index"}) if count == 2 else (idx_kw == {})

    # 2. fused_qb_absorb=False -> routes to gather_quantized_columns
    calls.clear()
    ts_off = SimpleNamespace(
        quantized_gather=True,
        fused_qb_absorb=False,
        gather_quantized_absorb_columns=fake_absorb,
        gather_quantized_columns=fake_plain,
    )
    q_c2, _, _, idx_kw2, q2, ql_nope2 = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts_off
    )
    assert calls == [("plain", tokens, count)]
    assert q_c2 is None and ql_nope2 is None
    assert q2.shape == (tokens, heads * 256)
    assert (set(idx_kw2.keys()) == {"kw", "q_index"}) if count == 2 else (idx_kw2 == {})

    # 3. MTP drafter (model_tag != 'backbone') -> falls back to plain even
    # with fused_qb_absorb=True.
    calls.clear()
    monkeypatch.setattr(vllm_compilation_backends, "model_tag", "eagle")
    _, _, _, _, q3, ql_nope3 = wrapper._norm_and_gather_latents(
        qkv_lora, hidden, tokens, ts_on
    )
    assert calls == [("plain", tokens, count)]
    assert ql_nope3 is None and q3.shape == (tokens, heads * 256)


def test_token_split_gather_quantized_absorb_columns_narrows_and_splits():
    """TokenSplit.gather_quantized_absorb_columns unpacks
    `(ql_nope, q_pe, [q_index,] *parts)` and narrows padded rows to `tokens`."""
    ts = object.__new__(TokenSplit)
    calls = []

    def fake_op(q, rest_cat, w1, s1, w_uk, rank):
        calls.append((q.shape, rest_cat.shape, w1.shape, s1.shape, w_uk.shape))
        padded_t = 544
        return (
            torch.ones(padded_t, 64, 512, dtype=q.dtype),
            torch.full((padded_t, 64, 128), 2.0, dtype=q.dtype),
            torch.cat(
                [
                    torch.full((padded_t, 512), 3.0, dtype=q.dtype),
                    torch.full((padded_t, 64), 4.0, dtype=q.dtype),
                ],
                dim=-1,
            ),
        )

    ts._quantized_gather_absorb = {1: fake_op}
    proj = SimpleNamespace(
        weight=torch.zeros(1536, 64 * 256, dtype=torch.float8_e4m3fn),
        weight_scale=torch.ones(64 * 256, dtype=torch.float32),
    )
    w_uk = torch.zeros(64, 192, 512, dtype=torch.bfloat16)
    q = torch.ones(34, 1536, dtype=torch.bfloat16)
    kv = torch.ones(34, 512, dtype=torch.bfloat16)
    k_pe = torch.ones(34, 64, dtype=torch.bfloat16)

    ql_nope, q_pe, kv_out, k_pe_out = ts.gather_quantized_absorb_columns(
        512, (proj,), w_uk, q, kv, k_pe
    )
    assert len(calls) == 1
    assert ql_nope.shape == (512, 64, 512)
    assert q_pe.shape == (512, 64, 128)
    assert kv_out.shape == (512, 512) and float(kv_out[0, 0]) == 3.0
    assert k_pe_out.shape == (512, 64) and float(k_pe_out[0, 0]) == 4.0
