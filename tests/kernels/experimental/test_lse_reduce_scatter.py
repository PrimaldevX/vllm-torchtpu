# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""TPU_DCP_MERGE_LSE_RS, no TPU needed: the log-sum-exp reduce-scatter of the
V-space merge over a 16-core mesh.

- Each core's result is the float64 softmax merge, over every core, of the
  bf16 W_UV projections of its head block, within 6 bf16 ulps of the largest
  term (Pallas interpret mode, cores in a shuffled chip order, rows where a
  core owns no key carry NaN partials and log-sum-exp -inf).
- Positive control: the same result is far from an equal-weight merge.
- The shape gate takes the served buckets (1,024 and 2,048 tokens, bf16 or
  fp8 W_UV) and refuses chunks that do not fill whole head-block tiles.

The kernel tests run on 16 devices; CPU virtual devices are sufficient, e.g.
XLA_FLAGS=--xla_force_host_platform_device_count=16."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.kernels.experimental import lse_reduce_scatter as lrs
from vllm_torchtpu.kernels.experimental import rotated_collectives

RANKS, H, C, V = 16, 64, 128, 256
CHUNK, CHUNKS = 96, 3
O_PARTS = 4
ULPS = 6


@pytest.fixture(scope="module")
def merge():
    """(kernel result [cores, H / 16, t, V], projections [cores, H, t, V],
    log-sum-exps [cores, H, t]) in float64."""
    if jax.device_count() != RANKS:
        pytest.skip("requires 16 devices; CPU virtual devices are sufficient")
    t = CHUNK * CHUNKS
    rng = np.random.default_rng(0)
    o = jnp.asarray(rng.standard_normal((RANKS, t, H, C)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((H, C, V)) * 0.1, jnp.float8_e4m3fn)
    scale = jnp.asarray(rng.random((H, V)) + 0.5, jnp.float32)
    lse = (rng.standard_normal((RANKS, t, H)) * 3 + 20).astype(np.float32)
    lse[rng.random((RANKS, t, H)) < 0.15] = -np.inf
    lse[:, :5] = -np.inf
    o = o.at[:, :5].set(jnp.nan)

    cores = [
        ((x, y, z), k)
        for x in range(2)
        for y in range(2)
        for z in range(2)
        for k in range(2)
    ]
    order = rng.permutation(RANKS)
    table = jnp.asarray(
        rotated_collectives.peer_table([cores[i] for i in order], "reduce_scatter")
    )
    mesh = Mesh(np.asarray(jax.devices()[:RANKS]).reshape(1, RANKS), ("lane", "dcp"))
    spec = P("dcp")

    def body(x, lse_, rank):
        parts = [x[0][c * CHUNK : (c + 1) * CHUNK] for c in range(CHUNKS)]
        parts += parts[-1:] * (O_PARTS - CHUNKS)
        return lrs.lse_matmul_reduce_scatter_chunks(
            tuple(parts),
            w,
            scale,
            lse_[0],
            rank,
            table,
            axis="dcp",
            other_ids={"lane": 0},
            chunk_tokens=CHUNK,
            interpret=pltpu.InterpretParams(),
        )[None]

    def put(a):
        return jax.device_put(a, NamedSharding(mesh, spec))

    run = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(spec,) * 3, out_specs=spec, check_vma=False
        )
    )
    got = run(
        put(o),
        put(jnp.asarray(lse)),
        put(jnp.arange(RANKS, dtype=jnp.int32).reshape(RANKS, 1)),
    )

    proj = (
        jnp.einsum(
            "nthc,hcv->nhtv",
            o.astype(jnp.float32),
            w.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        * scale[None, :, None, :]
    )
    proj = np.asarray(proj.astype(jnp.bfloat16).astype(jnp.float32), np.float64)
    return (
        np.asarray(got).astype(np.float64),
        proj,
        np.transpose(lse, (0, 2, 1)).astype(np.float64),
    )


@pytest.fixture(scope="module")
def merge8():
    """8-core (2x2x1) counterpart of `merge` with race detection enabled across
    3 chunks (exercising the 2-stage buffer rotation and `free` semaphore)."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call

    ranks = 8
    chunk = 128
    if jax.device_count() != ranks:
        pytest.skip("requires 8 devices; CPU virtual devices are sufficient")
    t = chunk * CHUNKS
    rng = np.random.default_rng(8)
    o = jnp.asarray(rng.standard_normal((ranks, t, H, C)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((H, C, V)) * 0.1, jnp.float8_e4m3fn)
    scale = jnp.asarray(rng.random((H, V)) + 0.5, jnp.float32)
    lse = (rng.standard_normal((ranks, t, H)) * 3 + 20).astype(np.float32)
    lse[rng.random((ranks, t, H)) < 0.15] = -np.inf
    lse[:, :5] = -np.inf
    o = o.at[:, :5].set(jnp.nan)

    cores = [((x, y, 0), k) for x in range(2) for y in range(2) for k in range(2)]
    order = rng.permutation(ranks)
    table = jnp.asarray(
        rotated_collectives.peer_table([cores[i] for i in order], "reduce_scatter")
    )
    mesh = Mesh(np.asarray(jax.devices()[:ranks]).reshape(1, ranks), ("lane", "dcp"))
    spec = P("dcp")

    def body(x, lse_, rank):
        parts = [x[0][c * chunk : (c + 1) * chunk] for c in range(CHUNKS)]
        parts += parts[-1:] * (O_PARTS - CHUNKS)
        return lrs.lse_matmul_reduce_scatter_chunks(
            tuple(parts),
            w,
            scale,
            lse_[0],
            rank,
            table,
            axis="dcp",
            other_ids={"lane": 0},
            chunk_tokens=chunk,
            interpret=pltpu.InterpretParams(detect_races=True),
        )[None]

    def put(a):
        return jax.device_put(a, NamedSharding(mesh, spec))

    run = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(spec,) * 3, out_specs=spec, check_vma=False
        )
    )
    pltpu.reset_tpu_interpret_mode_state()
    got = jax.block_until_ready(
        run(
            put(o),
            put(jnp.asarray(lse)),
            put(jnp.arange(ranks, dtype=jnp.int32).reshape(ranks, 1)),
        )
    )
    assert not interpret_pallas_call.races.races_found

    proj = (
        jnp.einsum(
            "nthc,hcv->nhtv",
            o.astype(jnp.float32),
            w.astype(jnp.float32),
            precision=jax.lax.Precision.HIGHEST,
        )
        * scale[None, :, None, :]
    )
    proj = np.asarray(proj.astype(jnp.bfloat16).astype(jnp.float32), np.float64)
    return (
        np.asarray(got).astype(np.float64),
        proj,
        np.transpose(lse, (0, 2, 1)).astype(np.float64),
    )


def _elements_off(got, proj, weights, ranks=RANKS):
    """Elements of `got` more than ULPS bf16 ulps of the largest live term
    away from the `weights` merge of `proj`, over every core's head block."""
    terms = np.where(weights[..., None] > 0, proj, 0.0)
    want = (terms * weights[..., None]).sum(axis=0)
    hb = H // ranks
    off = 0
    for core in range(ranks):
        heads = slice(core * hb, (core + 1) * hb)
        err = np.abs(got[core] - want[heads]) / (
            np.abs(terms[:, heads]).max(axis=0) + 1e-30
        )
        off += int(np.count_nonzero(~(err <= ULPS * 2.0**-8)))
    return off


def _softmax_weights(lse):
    top = lse.max(axis=0)
    w = np.exp(lse - np.where(np.isfinite(top), top, 0.0))
    total = w.sum(axis=0)
    return np.where(total > 0, w / np.where(total > 0, total, 1.0), 0.0)


@pytest.mark.multichip
def test_result_is_the_softmax_merge_of_the_projections(merge):
    got, proj, lse = merge
    assert _elements_off(got, proj, _softmax_weights(lse)) == 0


@pytest.mark.multichip
def test_the_comparison_sees_the_merge_weights(merge):
    got, proj, lse = merge
    equal = np.where(np.isfinite(lse), 1.0, 0.0) / RANKS
    assert _elements_off(got, proj, equal) > 0


@pytest.mark.multichip
def test_8core_result_is_the_softmax_merge_of_the_projections(merge8):
    got, proj, lse = merge8
    assert _elements_off(got, proj, _softmax_weights(lse), ranks=8) == 0


@pytest.mark.multichip
def test_8core_comparison_sees_the_merge_weights(merge8):
    got, proj, lse = merge8
    equal = np.where(np.isfinite(lse), 1.0, 0.0) / 8
    assert _elements_off(got, proj, equal, ranks=8) > 0


@pytest.mark.parametrize("cores", [8, 16])
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
@pytest.mark.parametrize("w_bytes", [1, 2])
def test_takes_the_served_buckets(cores, tokens, w_bytes):
    assert lrs.chunks_supports(tokens, 64, 512, 256, w_bytes, cores=cores)


@pytest.mark.multichip
def test_8core_t4096_two_chunks_matches_reference():
    """8-core (2x2x1) T=4096 merge split into 2 chunks of 2048 tokens with
    bf16 W_UV (C=512, V=256, H=64) matches the unsharded softmax merge and
    an XLA all-gather + bf16 reduce-scatter reference."""
    ranks = 8
    if jax.device_count() != ranks:
        pytest.skip("requires 8 devices; CPU virtual devices are sufficient")
    t, c_lat, chunks = 4096, 512, 2
    span = t // chunks
    rng = np.random.default_rng(4096)
    o = jnp.asarray(rng.standard_normal((ranks, t, H, c_lat)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((H, c_lat, V)) * 0.05, jnp.bfloat16)
    lse = (rng.standard_normal((ranks, t, H)) * 3 + 20).astype(np.float32)
    lse[rng.random((ranks, t, H)) < 0.15] = -np.inf
    lse[:, :5] = -np.inf
    o = o.at[:, :5].set(jnp.nan)

    cores = [((x, y, 0), k) for x in range(2) for y in range(2) for k in range(2)]
    order = rng.permutation(ranks)
    table = jnp.asarray(
        rotated_collectives.peer_table([cores[i] for i in order], "reduce_scatter")
    )
    mesh = Mesh(np.asarray(jax.devices()[:ranks]).reshape(1, ranks), ("lane", "dcp"))
    spec = P("dcp")

    def body(x, lse_, rank):
        parts = [x[0][c * span : (c + 1) * span] for c in range(chunks)]
        parts += parts[-1:] * (O_PARTS - chunks)
        return lrs.lse_matmul_reduce_scatter_chunks(
            tuple(parts),
            w,
            None,
            lse_[0],
            rank,
            table,
            axis="dcp",
            other_ids={"lane": 0},
            interpret=pltpu.InterpretParams(),
        )[None]

    def put(a):
        return jax.device_put(a, NamedSharding(mesh, spec))

    run = jax.jit(
        jax.shard_map(
            body, mesh=mesh, in_specs=(spec,) * 3, out_specs=spec, check_vma=False
        )
    )
    pltpu.reset_tpu_interpret_mode_state()
    got = np.asarray(
        jax.block_until_ready(
            run(
                put(o),
                put(jnp.asarray(lse)),
                put(jnp.arange(ranks, dtype=jnp.int32).reshape(ranks, 1)),
            )
        )
    ).astype(np.float64)

    proj = jnp.einsum(
        "nthc,hcv->nhtv",
        o.astype(jnp.float32),
        w.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    proj_f64 = np.asarray(proj.astype(jnp.bfloat16).astype(jnp.float32), np.float64)
    lse_ht = np.transpose(lse, (0, 2, 1)).astype(np.float64)
    weights = _softmax_weights(lse_ht)
    assert _elements_off(got, proj_f64, weights, ranks=ranks) == 0

    # Also compare against XLA LSE all-gather + bf16-rounded sequential RS.
    hb = H // ranks
    terms_bf16 = jnp.where(
        jnp.asarray(weights[..., None], jnp.float32) > 0,
        proj.astype(jnp.bfloat16).astype(jnp.float32)
        * jnp.asarray(weights[..., None], jnp.float32),
        0.0,
    ).astype(jnp.bfloat16)
    acc = terms_bf16[0]
    for r in range(1, ranks):
        acc = (acc.astype(jnp.float32) + terms_bf16[r].astype(jnp.float32)).astype(
            jnp.bfloat16
        )
    xla_ref = np.asarray(acc, np.float64)
    terms_f64 = np.where(weights[..., None] > 0, proj_f64, 0.0)
    for core in range(ranks):
        heads = slice(core * hb, (core + 1) * hb)
        denom = np.abs(terms_f64[:, heads]).max(axis=0) + 1e-30
        err_vs_xla = np.abs(got[core] - xla_ref[heads]) / denom
        assert int(np.count_nonzero(~(err_vs_xla <= (ULPS + 2) * 2.0**-8))) == 0


def test_lse_rs_applies_at_t4096_with_env_knobs(monkeypatch):
    """`lse_rs_applies` at T=4096, H=64, C=512, V=256 on 8 DCP cores activates
    when `TPU_DCP_MERGE_LSE_RS_MAX_TOKENS=4096` and
    `TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS=4096` bound `_merge_chunks(4096)` to 2."""
    from vllm_torchtpu.layers.adapter import cp_mla_attention

    monkeypatch.setattr(cp_mla_attention, "_LSE_RS_WORLD", 8)
    monkeypatch.setattr(cp_mla_attention, "_LSE_RS_OPS", {False: object(), True: object()})
    monkeypatch.setenv("TPU_DCP_MERGE_RS_BF16", "1")
    monkeypatch.setenv("TPU_DCP_MERGE_CHUNKED", "8")
    monkeypatch.setenv("TPU_DCP_MERGE_CHUNKED_MIN_TOKENS", "512")
    monkeypatch.setenv("TPU_DCP_MERGE_CHUNKED_LSE_AG", "1")
    monkeypatch.setenv("TPU_DCP_MERGE_CHUNKED_LSE_AG_MAX_TOKENS", "4096")
    monkeypatch.setenv("TPU_DCP_MERGE_CHUNKED_SMALL", "2")
    monkeypatch.setenv("TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS", "2048")
    monkeypatch.setenv("TPU_DCP_MERGE_LSE_RS_MAX_TOKENS", "2048")

    chunks_v16 = cp_mla_attention._merge_chunks(4096)
    assert chunks_v16 == 8
    assert not cp_mla_attention.lse_rs_applies(4096, chunks_v16, 64, 512, 256, 2)

    monkeypatch.setenv("TPU_DCP_MERGE_CHUNKED_SMALL_MAX_TOKENS", "4096")
    monkeypatch.setenv("TPU_DCP_MERGE_LSE_RS_MAX_TOKENS", "4096")
    chunks_v17 = cp_mla_attention._merge_chunks(4096)
    assert chunks_v17 == 2
    for w_bytes in (1, 2):
        assert cp_mla_attention.lse_rs_applies(4096, chunks_v17, 64, 512, 256, w_bytes)


@pytest.mark.parametrize(
    "tokens, heads, cores",
    [
        (1000, 64, 16),  # not whole 256-row chunks
        (1024, 48, 16),  # 3 head blocks per 16-head group do not pair up
        (1024, 32, 16),  # 2-head blocks leave 192-row parts, not whole 128-row tiles
        (1000, 64, 8),  # not whole 256-row chunks on 8 cores
        (1024, 48, 8),  # 6-head blocks do not divide 16-head groups on 8 cores
    ],
)
def test_refuses_chunks_without_whole_head_block_tiles(tokens, heads, cores):
    assert not lrs.chunks_supports(tokens, heads, 512, 256, cores=cores)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16])
def test_refuses_o_parts_that_are_not_bf16(dtype):
    """The kernel reads 2 bf16 heads from each 32-bit word of the o parts."""
    o = jnp.zeros((256, 64, 512), dtype)
    with pytest.raises(ValueError, match="takes bf16 o parts"):
        lrs.lse_matmul_reduce_scatter_chunks(
            (o,),
            jnp.zeros((64, 512, 256), jnp.float8_e4m3fn),
            None,
            jnp.zeros((256, 64), jnp.float32),
            jnp.zeros((1,), jnp.int32),
            jnp.zeros((rotated_collectives.CORES,), jnp.int32),
            axis="dcp",
        )
