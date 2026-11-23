# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Row-compaction levers of the NVFP4 W4A8 decode MoE op (CPU only).

Covers ``TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS``: env parsing, admission (row
buckets above the cap are not admitted) and the op body's dispatch (calls above
the cap, or padded above it, take the grouped-matmul path and a psum).
"""

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

import vllm_torchtpu.envs as envs
from tests.kernels.test_moe_tp_decode_nvfp4 import (
    BF16,
    F32,
    FP4,
    FP8,
    N_RANKS,
    ROUTED_SCALE,
    _load_precedence_modules,
    _load_runtime_modules,
    _new_routed_experts,
    _set_runner_quant_method,
    _set_runner_shared_experts,
    _tpu7x,
    _zeros_fp4,
)
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel

_MAX_ROWS_ENV = "TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS"


def test_max_rows_env_default_and_parsing(monkeypatch):
    env: Any = envs
    monkeypatch.delenv(_MAX_ROWS_ENV, raising=False)
    assert env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS == 0
    monkeypatch.setenv(_MAX_ROWS_ENV, "64")
    assert env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS == 64
    monkeypatch.setenv(_MAX_ROWS_ENV, "")
    assert env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS == 0
    monkeypatch.setenv(_MAX_ROWS_ENV, "-16")
    with pytest.raises(ValueError, match=_MAX_ROWS_ENV):
        _ = env.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS


def _patch_tpu7x(monkeypatch):
    info = _tpu7x()
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)
    from jax._src.pallas.mosaic import tpu_info as mosaic_tpu_info

    monkeypatch.setattr(mosaic_tpu_info, "get_tpu_info", lambda: info)


def test_row_cap_ok(monkeypatch):
    pm = _load_precedence_modules(monkeypatch)
    ok = pm.adapter._row_cap_ok
    assert all(ok(m, 0) for m in kernel.EXTENDED_ROW_BUCKETS)
    assert [m for m in kernel.EXTENDED_ROW_BUCKETS if ok(m, 64)] == [16, 32, 48, 64]
    assert [m for m in kernel.EXTENDED_ROW_BUCKETS if ok(m, 80)] == [
        16,
        32,
        48,
        64,
        80,
    ]
    assert not any(ok(m, 8) for m in kernel.EXTENDED_ROW_BUCKETS)


def _dispatch_harness(monkeypatch):
    """The NVFP4 op body with spies on its three paths (as
    ``test_m80_m96_tpu7x_lowering_and_pad_rows_dispatch``)."""
    pm = _load_precedence_modules(monkeypatch)
    _patch_tpu7x(monkeypatch)
    calls: list[tuple[str, int]] = []

    def _spy_decode(x_in, _sc, _b, n_valid, *_rest, **_kw):
        m = int(x_in.shape[0])
        calls.append(("decode", m))
        rows_iota = jnp.arange(m, dtype=jnp.int32)[:, None]
        vals = jnp.where(
            rows_iota < n_valid, (rows_iota + 1).astype(BF16), jnp.zeros((m, 1), BF16)
        )
        return jnp.broadcast_to(vals, x_in.shape)

    def _spy_tp_chain(x_in, *_a, **_k):
        calls.append(("tp_chain", int(x_in.shape[0])))
        return jnp.full_like(x_in, 2.0)

    def _spy_prefill(x_in, *_a, **_k):
        calls.append(("prefill", int(x_in.shape[0])))
        return jnp.full_like(x_in, 9.0)

    monkeypatch.setattr(pm.adapter.kernel, "moe_tp_decode_nvfp4", _spy_decode)
    monkeypatch.setattr(pm.fp8_decode, "_tp_chain", _spy_tp_chain)
    monkeypatch.setattr(pm.adapter, "_prefill_chain", _spy_prefill)
    weights = (
        jnp.zeros((16, 2048, 512), FP4),
        jnp.zeros((16, 256, 2048), FP4),
        jnp.ones((16, 4, 1, 512), F32),
        jnp.ones((16, 1, 1, 2048), F32),
        jnp.zeros((2048, 256), FP8),
        jnp.ones((256,), F32),
        jnp.zeros((128, 2048), FP8),
        jnp.ones((2048,), F32),
    )

    def run(
        n_tok: int,
        *,
        max_rows: int,
        pad_rows: bool = False,
        rows_above_64: bool = False,
        pad_tail: int = 0,
    ):
        body = pm.adapter._op_body(
            pm.adapter._OpStatics(
                topk=4,
                routed_scale=ROUTED_SCALE,
                activation="silu",
                use_sparse_core=False,
                onehot_threshold=0,
                pad_rows=pad_rows,
                prefill_above=envs.bucket_gate_edge(512),
                prefill_act_mode="w4a8",
                rows_above_64=rows_above_64,
                max_rows=max_rows,
            ),
            n_ranks=N_RANKS,
            axis="d",
        )
        pmask = np.zeros((max(n_tok, 128),), dtype=bool)
        if pad_tail:
            pmask[n_tok - pad_tail : n_tok] = True
        ops = (
            jnp.zeros((n_tok, 2048), BF16),
            jnp.zeros((n_tok, 16), F32),
            jnp.zeros((16,), F32),
            jnp.asarray(pmask),
            *weights,
            jnp.zeros((1, 1), jnp.int32),
            jnp.zeros((1, 1), jnp.int32),
        )
        calls.clear()
        out = jax.vmap(body, axis_name="d")(*(jnp.stack([a, a]) for a in ops))
        assert out.shape == (2, n_tok, 2048)
        assert len(calls) == 1
        return calls[0], np.asarray(out[0], dtype=np.float32)

    return run


def test_max_rows_op_body_dispatch(monkeypatch):
    """Calls above TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS (or padded above it) take
    the grouped-matmul path and a psum; calls at or below it, and every call
    with the cap off, keep the kernel."""
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    run = _dispatch_harness(monkeypatch)

    # Cap off: every bucket runs the kernel.
    for n_tok in kernel.ROW_BUCKETS:
        assert run(n_tok, max_rows=0)[0] == ("decode", n_tok)

    # Cap 64: 16..64 keep the kernel; 80 and 96 take the GMM path.
    for n_tok in (16, 32, 48, 64):
        assert run(n_tok, max_rows=64)[0] == ("decode", n_tok)
    for n_tok in (80, 96):
        assert run(n_tok, max_rows=64)[0] == ("tp_chain", n_tok)
    # Below the smallest bucket still pads to 16 and slices.
    tag, out = run(8, max_rows=64)
    assert tag == ("decode", 16)
    np.testing.assert_array_equal(out[:, 0], np.arange(1, 9, dtype=np.float32))

    # Padding never lifts a call above the cap.
    assert run(50, max_rows=64, pad_rows=True)[0] == ("decode", 64)
    assert run(70, max_rows=64, pad_rows=True)[0] == ("tp_chain", 70)
    assert run(50, max_rows=64, pad_rows=False)[0] == ("tp_chain", 50)
    tag, out = run(60, max_rows=64, pad_rows=True, pad_tail=3)
    assert tag == ("decode", 64)
    np.testing.assert_array_equal(
        out[:, 0], np.where(np.arange(60) < 57, np.arange(1, 61), 0).astype(np.float32)
    )

    # Extended buckets (TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64) under a cap.
    for n_tok in (112, 128):
        assert run(n_tok, max_rows=0, rows_above_64=True)[0] == ("decode", n_tok)
        assert run(n_tok, max_rows=96, rows_above_64=True)[0] == ("tp_chain", n_tok)
    assert run(96, max_rows=96, rows_above_64=True)[0] == ("decode", 96)

    # The prefill cut-over is unchanged.
    assert run(512, max_rows=64)[0] == ("prefill", 512)


def test_max_rows_composes_with_shared_cap(monkeypatch):
    """TPU_MOE_TP_DECODE_MAX_ROWS (both kernels) still applies; the tighter of
    the two caps wins."""
    run = _dispatch_harness(monkeypatch)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_MAX_ROWS", "48")
    assert run(48, max_rows=0)[0] == ("decode", 48)
    assert run(64, max_rows=0)[0] == ("tp_chain", 64)
    assert run(64, max_rows=80)[0] == ("tp_chain", 64)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_MAX_ROWS", "96")
    assert run(80, max_rows=64)[0] == ("tp_chain", 80)
    assert run(64, max_rows=64)[0] == ("decode", 64)


def _tp8_runner(rt):
    """A GLM-5.2 TP8 NVFP4 MoERunner, as the arming tests build it."""
    t = rt.torch
    VllmMoERunner = rt.moe_runner.VllmMoERunner
    qm = rt.nvfp4.VllmNvfp4MoEMethod(
        SimpleNamespace(group_size=16),
        SimpleNamespace(has_bias=False, is_act_and_mul=True),
    )
    qm._tpu_activation_str = "silu"
    layer = _new_routed_experts(rt, rt.nvfp4.RoutedExperts)
    layer.quant_method = qm
    layer.w13_weight = _zeros_fp4(t, 256, 6144, 256)
    layer.w2_weight = _zeros_fp4(t, 256, 256, 3072)
    layer.w13_weight_scale = t.ones(256, 12, 1, 512, dtype=t.float32)
    layer.w2_weight_scale = t.ones(256, 1, 1, 6144, dtype=t.float32)
    layer.e_score_correction_bias = t.zeros(256, dtype=t.float32)
    layer.global_num_experts = 256
    layer.use_grouped_topk = False
    layer.num_expert_group = 1
    layer.topk_group = 1
    layer.scoring_func = "sigmoid"
    layer.renormalize = True
    layer.custom_routing_function = None
    layer.routed_scaling_factor = 1.0
    r: Any = VllmMoERunner.__new__(VllmMoERunner)
    t.nn.Module.__init__(r)
    r.layer_name = "model.layers.3.mlp"
    r.routed_experts = layer
    _set_runner_quant_method(r, qm)
    r.moe_config = SimpleNamespace(
        experts_per_token=8,
        is_sequence_parallel=False,
        skip_final_all_reduce=False,
        moe_parallel_config=SimpleNamespace(
            use_ep=False,
            ep_size=1,
            tp_size=N_RANKS,
            dp_size=1,
            pcp_size=1,
            enable_eplb=False,
        ),
    )
    r.gate = object()
    r.shared_expert_gate = None
    r.routed_input_transform = None
    r.routed_output_transform = None
    r.router = object()
    r.routed_scaling_factor = 2.5
    _set_runner_shared_experts(r, "shared_mlp")
    return r


@pytest.mark.parametrize(
    "cap, rows_above_64, want",
    [
        ("", False, kernel.ROW_BUCKETS),
        ("0", True, kernel.EXTENDED_ROW_BUCKETS),
        ("64", False, (16, 32, 48, 64)),
        ("80", True, (16, 32, 48, 64, 80)),
        ("100", True, (16, 32, 48, 64, 80, 96)),
        ("8", False, ()),
    ],
)
def test_max_rows_admission(monkeypatch, cap, rows_above_64, want):
    """Admission drops the row buckets above the cap and records it in the
    op statics; a cap below every bucket refuses the layer."""
    rt = _load_runtime_modules(monkeypatch)
    t = rt.torch
    adapter = rt.adapter
    monkeypatch.setattr(pltpu, "get_tpu_info", _tpu7x)
    monkeypatch.delenv("TPU_MOE_TP_DECODE_MAX_ROWS", raising=False)
    monkeypatch.setenv("TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64", str(int(rows_above_64)))
    monkeypatch.setenv(_MAX_ROWS_ENV, cap)
    shared_tensors = (
        t.zeros(6144, 512, dtype=t.float8_e4m3fn),
        t.zeros(512, dtype=t.float32),
        t.zeros(256, 6144, dtype=t.float8_e4m3fn),
        t.zeros(6144, dtype=t.float32),
    )
    monkeypatch.setattr(
        adapter.fp8_decode, "_shared_slice", lambda _r: shared_tensors, raising=False
    )
    adm = adapter._admit(_tp8_runner(rt), N_RANKS)
    if not want:
        assert isinstance(adm, str) and "admits no token count" in adm
        return
    assert not isinstance(adm, str), adm
    assert adm.rows == tuple(want)
    assert adm.statics.max_rows == int(cap or 0)
    assert adm.statics.rows_above_64 is rows_above_64
