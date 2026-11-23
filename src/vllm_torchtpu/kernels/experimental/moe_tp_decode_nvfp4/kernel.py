# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 W4A8 decode MoE layer of one TP or EPxTP rank in one pallas_call.

Follows the single-program structure of ``moe_tp_decode.kernel`` (reusing its
in-kernel ``all_reduce``, ``_route`` / ``_route_fast``, ``_compact_vector``,
online-FP8 ``_shared_expert`` and ``_combine``) while replacing the routed
expert weight ring with grouped whole-expert FP4 slots:

  1. Routed ``w13 [El, H, 2I]`` and ``w2 [El, I, H]`` (``float4_e2m1fn``) are
     viewed in HBM as ``uint32 [El, H // 8, 2I]`` and ``uint32 [El, I // 8, H]``
     (8 K-rows per 32-bit word) and streamed whole into an ``nb``-slot VMEM
     ring (``nb = 4`` for ``TP8`` and ``EP2xTP4``, stepping down to ``3`` / ``2``
     when wider ``I`` requires it, e.g. ``EP4xTP2``).
  2. Each ring slot groups ``g = group_size(I, El)`` active local experts side
     by side along ``N`` (``g = 2`` at TP8 ``I = 256``, ``g = 1`` at EP2xTP4
     ``I = 512``, capping ``g * 2I <= 1024``), so each 512-row ``w13``
     K-block widens ``fp4 -> fp8`` in VMEM and executes one wide ``[M, 512] x
     [512, g * 2I]`` FP8 MXU dot, scaled in ``f32`` by the ``x`` and ``w13``
     block scales and summed in ``f32``. Tail lanes when ``active_count % g != 0``
     clamp their HBM source index to ``active[0]`` and mask their routing
     coefficient to ``0.0``.
  3. Each expert in the group runs ``silu(gate) * up`` in ``f32``, masks rows
     where ``coeff == 0`` (preventing non-finite padded rows from propagating
     NaNs), dynamically quantizes per row to ``FP8``, and accumulates its
     block-scaled ``w2`` down projection (``fp4 -> fp8`` widen per ``bk2``
     K-block) into ``owner_ref [M, H] f32``.

Row-gathered schedule (``row_gather``, ``TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER``):
with top-8 of 256 experts a local expert holds ~``M / 32`` routed rows, so the
dense schedule spends most MXU and epilogue work on rows whose coefficient is
0. After routing, the vector units list for every routing column the 8-row
groups holding a row with a nonzero weight there (``_store_group_table``), and
the list travels to SMEM while the shared expert runs. The ring, its DMAs and
its expert order are unchanged; each expert of a slot then runs BOTH matmuls
on its listed groups only, ``_rg_batch_groups(M)`` groups (32 rows, one FP8
sublane tile) per batch: the batch's rows of ``x`` (FP8 values kept as exact
``f32``, so 8-row groups load at any multiple of 8), of its block scales and
of the routing table are gathered, the gate_up chain, SiLU, row scale, FP8
rounding and down chain run on the batch, and each row is added back into
``owner_ref``. The first batch of each expert is straight-line code (its
gate_up issued one ring item ahead, as in the dense schedule); an expert whose
rows span more groups runs the rest in a loop before the next expert. Every
gathered row gets the dense schedule's ops in the same order (an MXU dot row
depends on its own LHS row only), and each ``owner_ref`` element receives the
same additions in the same expert order; a row left out has a zero
coefficient and would only add ``+-0`` to an accumulator that starts at
``+0``, so the output bits are the same for finite routed weights and scales.
Kernel names gain ``-rg``.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode import all_reduce
from vllm_torchtpu.kernels.experimental.moe_tp_decode.kernel import (
    _GATHER,
    _GROUP,
    FP8,
    FP8_MAX,
    PAIR,
    _combine,
    _compact_vector,
    _Meta,
    _route,
    _route_fast,
    _shared_expert,
    _store_group_table,
    _unused,
    exact_in_bf16,
)
from vllm_torchtpu.kernels.quantized_matmul.util import quantize_block

FP4 = jnp.float4_e2m1fn
ROW_BUCKETS = (16, 32, 48, 64, 80, 96)
EXTENDED_ROW_BUCKETS = (*ROW_BUCKETS, 112, 128)
DP_ROW_BUCKETS = (*EXTENDED_ROW_BUCKETS, 144, 160, 176, 192)
_PACK4 = 8
_Q_BLOCK = 512
_H_ALIGN = 512
_W2_N_CHUNK = 2048
_GROUP_COLS = 1024
_MAX_GROUP = 4
_NUM_BUFFERS = 4
_RING_BUFFER_CANDIDATES = (4, 3, 2)
VMEM_HEADROOM = 1.25
VMEM_FRACTION = 0.875


def group_size(i: int, local_experts: int) -> int:
    """Experts grouped per gate/up dot slot (2 at I=256, 1 at I>=512)."""
    return min(_MAX_GROUP, local_experts, max(1, _GROUP_COLS // (2 * i)))


def _rg_batch_groups(m: int) -> int:
    """row_gather: 8-row groups per gathered batch (4 = 32 rows, one FP8
    sublane tile; all of them below 32 rows)."""
    return min(_GATHER, m // _GROUP)


def _rg_slots(m: int) -> int:
    """row_gather: group-table rows at m rows, the m / 8 groups rounded up to
    whole batches (the dummy group m / 8 fills the rest)."""
    gb = _rg_batch_groups(m)
    return pl.cdiv(m // _GROUP, gb) * gb


def _split_entry(n_valid_ref, rank_ref, e0_ref, *refs, **kwargs):
    return _kernel(_Meta((n_valid_ref, rank_ref, e0_ref)), *refs, **kwargs)


def _shared_scratch_dtype(m: int):
    """Above 128 rows, stage the shared-expert output in bf16 (which _combine
    immediately rounds to anyway) to keep 192-row row_gather within VMEM."""
    return jnp.bfloat16 if m > EXTENDED_ROW_BUCKETS[-1] else jnp.float32


def _vmem_plan(
    m,
    h,
    i,
    b13,
    b2,
    group,
    num_experts,
    shared_inter,
    info,
    spec,
    nb: int = _NUM_BUFFERS,
    row_gather: bool = False,
):
    """(need_bytes, vmem_limit_bytes), or None if limit exceeds budget.

    row_gather: x's routed copy holds its FP8 values as f32 and, like its
    block scales, owner_ref and the routing table, one dummy 8-row group past
    the m rows; plus the group table (VMEM side).
    """
    t = functools.partial(all_reduce.tiled_bytes, info=info)
    e_pad = pl.cdiv(num_experts, info.num_lanes) * info.num_lanes
    f32, bf16, u32 = jnp.float32, jnp.bfloat16, jnp.uint32
    rows = m + _GROUP if row_gather else m
    shared_dt = _shared_scratch_dtype(m)
    fixed = (
        2 * t((m, h), bf16)  # x in, out
        + t((m, e_pad), f32)  # scores
        + t((1, e_pad), f32)  # bias
        + t((h, 2 * shared_inter), FP8)  # shared gate_up
        + t((1, 2 * shared_inter), f32)
        + t((shared_inter, h), FP8)  # shared down
        + t((1, h), f32)
        + t((rows, h), f32 if row_gather else FP8)  # xq (also sxq when dense)
        + t((h // _Q_BLOCK, rows, info.num_lanes), f32)  # xs
        + t((rows, h), f32)  # owner
        + t((m, h), shared_dt)  # shared
        + t((rows, e_pad), f32)  # wtab
        + t((4, e_pad), jnp.int32)  # hits_v
    )
    if row_gather:
        fixed += (
            t((m, h), FP8)  # sxq (per row; row_gather xq is f32)
            + t((_rg_slots(m) + 1, e_pad), jnp.int32)  # group table
        )
    slot = (
        t((h // _PACK4, group * 2 * i), u32)
        + t((group, i // _PACK4, h), u32)
        + t((b13, 1, group * 2 * i), f32)
        + t((group, b2, 1, h), f32)
    )
    ar_bytes = all_reduce.vmem_bytes(spec, info)
    need = fixed + nb * slot + ar_bytes
    if m > EXTENDED_ROW_BUCKETS[-1]:
        # all_reduce.vmem_bytes already budgets 2 * [m, h] f32 for epilogue
        # temporaries; avoid scaling that transient allowance a second time.
        ar_tmp = 2 * t((m, h), f32)
        limit = int((need - ar_tmp) * VMEM_HEADROOM) + ar_tmp
    else:
        limit = int(need * VMEM_HEADROOM)
    if limit > int(info.vmem_capacity_bytes * VMEM_FRACTION):
        return None
    return need, min(limit, info.vmem_capacity_bytes)


def _select_vmem_plan(
    m,
    h,
    i,
    b13,
    b2,
    group,
    num_experts,
    shared_inter,
    info,
    spec,
    row_gather: bool = False,
) -> tuple[int, int, int] | None:
    """Return ``(nb, need_bytes, vmem_limit_bytes)`` for the deepest ring in
    ``(4, 3, 2)`` that fits within the VMEM fraction, or ``None``."""
    for nb in _RING_BUFFER_CANDIDATES:
        plan = _vmem_plan(
            m,
            h,
            i,
            b13,
            b2,
            group,
            num_experts,
            shared_inter,
            info,
            spec,
            nb=nb,
            row_gather=row_gather,
        )
        if plan is not None:
            return nb, plan[0], plan[1]
    return None


def kernel_name(
    experts: int,
    m: int,
    h: int,
    i: int,
    shared_inter: int,
    n_ranks: int,
    num_experts: int | None = None,
    fast: bool = False,
    split_meta: bool = True,
    w2_n_chunk: int = _W2_N_CHUNK,
    nb: int = _NUM_BUFFERS,
    pair_rows: int = 0,
    piece_rows: int = 0,
    row_gather: bool = False,
) -> str:
    g = group_size(i, experts)
    name = (
        f"moe_tp_decode_nvfp4-e_{experts}-m_{m}-h_{h}-i_{i}-g_{g}"
        f"-fs_{shared_inter}-nb_{nb}-n_{n_ranks}"
    )
    if w2_n_chunk != _W2_N_CHUNK:
        name += f"-nc_{w2_n_chunk}"
    if split_meta:
        name += "-sm"
    if num_experts is not None and num_experts != experts:
        name += f"-ne_{num_experts}"
    if pair_rows:
        name += f"-pairs_{pair_rows}"
    if piece_rows:
        name += f"-pieces_{piece_rows}"
    if fast:
        name += "-fast"
    if row_gather:
        name += "-rg"
    return name


def can_use_moe_tp_decode_nvfp4(
    x,
    scores,
    bias,
    w13,
    w2,
    s13,
    s2,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    *,
    topk: int,
    n_ranks: int,
    w2_n_chunk: int = _W2_N_CHUNK,
    ag_pairs: int = 0,
    exchange_pieces: int = 0,
    row_buckets: tuple[int, ...] = ROW_BUCKETS,
    row_gather: bool = False,
) -> bool:
    """Trace-time admission for the NVFP4 W4A8 TP/EPxTP decode kernel
    (``row_gather``: its row-gathered schedule)."""
    info = pltpu.get_tpu_info()
    if info.num_cores != 1 or not info.is_matmul_supported(FP8, FP8):
        return False
    if w2_n_chunk <= 0 or w2_n_chunk % info.num_lanes != 0:
        return False
    if x.ndim != 2 or scores.ndim != 2 or bias.ndim != 1:
        return False
    if w13.ndim != 3 or w2.ndim != 3 or shared_w13.ndim != 2 or shared_w2.ndim != 2:
        return False
    if s13.ndim != 4 or s2.ndim != 4:
        return False
    m, h = x.shape
    experts, i, out = w2.shape
    num_experts, shared_inter = scores.shape[1], shared_w2.shape[0]
    if m not in row_buckets or scores.shape != (m, num_experts):
        return False
    if row_gather and m % _GROUP:
        return False
    if bias.shape != (num_experts,) or experts <= 0 or num_experts % experts:
        return False
    if not 0 < topk <= num_experts or i <= 0 or i % info.num_lanes:
        return False
    packed_row_tile = info.num_sublanes * _PACK4
    if h % _H_ALIGN or h % _Q_BLOCK or h % packed_row_tile or i % packed_row_tile:
        return False
    if shared_inter <= 0 or shared_inter % PAIR:
        return False
    if out != h or w13.shape != (experts, h, 2 * i):
        return False
    b13 = h // _Q_BLOCK
    if s13.shape != (experts, b13, 1, 2 * i):
        return False
    b2 = s2.shape[1]
    min_bk2 = max(info.num_lanes, packed_row_tile)
    if b2 <= 0 or i % b2 != 0:
        return False
    bk2 = i // b2
    if bk2 < min_bk2 or bk2 % info.num_lanes != 0 or bk2 % packed_row_tile != 0:
        return False
    if s2.shape != (experts, b2, 1, h):
        return False
    shared = (shared_w13.shape, shared_s13.shape, shared_w2.shape, shared_s2.shape)
    fs = shared_inter
    if shared != ((h, 2 * fs), (2 * fs,), (fs, h), (h,)):
        return False
    if x.dtype != jnp.bfloat16 or scores.dtype != jnp.float32:
        return False
    if w13.dtype != FP4 or w2.dtype != FP4:
        return False
    if shared_w13.dtype != FP8 or shared_w2.dtype != FP8:
        return False
    if any(s.dtype != jnp.float32 for s in (bias, s13, s2, shared_s13, shared_s2)):
        return False
    if not all_reduce.supported(n_ranks, m, h, info):
        return False
    try:
        spec = all_reduce.make_spec(n_ranks, m, h, ag_pairs, exchange_pieces)
    except ValueError:
        return False
    g = group_size(i, experts)
    plan = _select_vmem_plan(
        m,
        h,
        i,
        b13,
        b2,
        g,
        num_experts,
        shared_inter,
        info,
        spec,
        row_gather=row_gather,
    )
    return plan is not None


def _quantize_blocks_f32(x, q_ref, scale_ref):
    """Quantize ``x [m, h]`` bf16 to FP8 per ``_Q_BLOCK`` columns with f32 scales."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK].astype(jnp.float32)
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_ref[:, k : k + _Q_BLOCK] = (block * inv).astype(FP8)
        scale_ref[k // _Q_BLOCK] = jnp.broadcast_to(scale, (m, lanes))


def _quantize_blocks_rows_f32(x, q_ref, scale_ref):
    """``_quantize_blocks_f32`` for the row-gathered schedule: the same FP8
    values, stored as (exact) f32 in ``q_ref [m + 8, h]`` so that any 8-row
    group loads as whole f32 tiles; rows ``m ..`` (the dummy group) of
    ``q_ref`` and of ``scale_ref [h / 512, m + 8, lanes]`` are zero."""
    m, h = x.shape
    lanes = scale_ref.shape[-1]
    extra = q_ref.shape[0] - m
    for k in range(0, h, _Q_BLOCK):
        block = x[:, k : k + _Q_BLOCK].astype(jnp.float32)
        scale = jnp.max(jnp.abs(block), axis=1, keepdims=True) / FP8_MAX
        inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
        q_ref[pl.ds(0, m), k : k + _Q_BLOCK] = (
            (block * inv).astype(FP8).astype(jnp.float32)
        )
        scale_ref[k // _Q_BLOCK, pl.ds(0, m), :] = jnp.broadcast_to(scale, (m, lanes))
    q_ref[pl.ds(m, extra), :] = jnp.zeros((extra, h), jnp.float32)
    scale_ref[:, pl.ds(m, extra), :] = jnp.zeros(
        (scale_ref.shape[0], extra, lanes), jnp.float32
    )


def _row_gathered_experts(
    xq_ref,
    xs_ref,
    owner_ref,
    wtab_ref,
    w1_ref,
    w2_ref,
    s1_ref,
    s2_ref,
    grp_s_ref,
    *,
    m: int,
    h: int,
    g: int,
    nb: int,
    bk2: int,
    e0,
    count,
    n_main,
    active_clamped,
    transfers,
    fast: bool,
    w2_n_chunk: int,
):
    """The routed experts of the row-gathered schedule, into owner_ref.

    The dense schedule's ring, DMAs and expert order; each lane (expert) of a
    ring item runs gate_up and the down projection on the 8-row groups that
    grp_s_ref lists for its routing column, _rg_batch_groups(m) groups per
    batch. The first batch's gate_up is issued one ring item ahead (beside
    the same lane's finish of the item before), as the dense gate_up is; an
    expert's other batches run whole, in a loop, before the next lane, so
    every owner_ref element receives its additions in expert order.
    """
    two_i = s1_ref.shape[-1] // g
    i = two_i // 2
    lanes = xs_ref.shape[-1]
    rows1_u32 = _Q_BLOCK // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)
    dummy = m // _GROUP  # the dummy group: zero x, scales and routing rows
    gb = _rg_batch_groups(m)
    rows_b = gb * _GROUP
    slots = grp_s_ref.shape[0] - 1
    batch_cols = lax.broadcasted_iota(jnp.int32, (rows_b, wtab_ref.shape[1]), 1)

    def expert(j):
        """(live, routing column) of compacted expert j (a tail lane j >= count
        is not live: it runs on the dummy group with coefficient 0)."""
        return j < count, e0 + active_clamped(j)

    def batch_rows(live, col, b):
        """The 8-row slices of batch b of routing column col."""
        rows = []
        for t in range(gb):
            gid = jnp.where(live, grp_s_ref[b * gb + t, col], dummy)
            rows.append(pl.ds(pl.multiple_of(gid * _GROUP, _GROUP), _GROUP))
        return rows

    def gather(ref, rows, cols):
        return jnp.concatenate([ref[r, cols] for r in rows], axis=0)

    def gate_up(slot, k, rows):
        """The dense gate_up of lane k of slot, on the gathered rows."""
        lanes_k = pl.ds(k * two_i, two_i)
        acc = jnp.zeros((rows_b, two_i), jnp.float32)
        for b in range(h // _Q_BLOCK):
            wb = pltpu.bitcast(
                w1_ref[slot, pl.ds(b * rows1_u32, rows1_u32), lanes_k], FP4
            ).astype(FP8)
            s1_b = s1_ref[slot, b, :, lanes_k]
            xq_b = gather(xq_ref, rows, pl.ds(b * _Q_BLOCK, _Q_BLOCK)).astype(FP8)
            part = jnp.matmul(xq_b, wb, preferred_element_type=jnp.float32)
            xs_g = jnp.concatenate([xs_ref[b, r, :] for r in rows], axis=0)
            xs_b = jnp.concatenate([xs_g] * (two_i // lanes), axis=1)
            acc = acc + part * xs_b * s1_b
        return acc

    def finish(slot, k, rows, acc, live, col):
        """The dense finish of lane k of slot on the gathered rows (gate_up
        result acc), each row added into its owner_ref row."""
        coeff = jnp.where(
            live,
            jnp.sum(
                jnp.where(batch_cols == col, gather(wtab_ref, rows, slice(None)), 0.0),
                axis=1,
                keepdims=True,
            ),
            0.0,
        )
        act = jax.nn.silu(acc[:, :i]) * acc[:, i:]
        mid = jnp.where(coeff != 0, act * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        for n0 in range(0, h, n_chunk):
            width = min(n_chunk, h - n0)
            n1 = n0 + width
            acc2 = jnp.zeros((rows_b, width), jnp.float32)
            for c in range(i // bk2):
                wb2 = pltpu.bitcast(
                    w2_ref[
                        slot,
                        k,
                        pl.ds(c * rows2_u32, rows2_u32),
                        pl.ds(n0, width),
                    ],
                    FP4,
                ).astype(FP8)
                part2 = jnp.matmul(
                    mq[:, c * bk2 : (c + 1) * bk2],
                    wb2,
                    preferred_element_type=jnp.float32,
                )
                acc2 = acc2 + part2 * s2_ref[slot, k, c, :, n0:n1]
            y = acc2 * ms
            for t, r in enumerate(rows):
                owner_ref[r, pl.ds(n0, width)] += y[t * _GROUP : (t + 1) * _GROUP]

    def first_gate_up(q, k):
        """Lane k of ring item q: gate_up on its first batch."""
        live, col = expert(q * g + k)
        return gate_up(q % nb, k, batch_rows(live, col, 0))

    def finish_lane(q, k, acc):
        """Lane k of ring item q: finish its first batch (gate_up result acc),
        then run its other batches whole."""
        slot = q % nb
        live, col = expert(q * g + k)
        finish(slot, k, batch_rows(live, col, 0), acc, live, col)
        n_batches = jnp.where(live, lax.div(grp_s_ref[slots, col] + (gb - 1), gb), 1)

        def more(b, carry):
            rows = batch_rows(live, col, b)
            finish(slot, k, rows, gate_up(slot, k, rows), live, col)
            return carry

        lax.fori_loop(1, n_batches, more, 0)

    def advance(step, accs):
        """Item step + 1's first-batch gate_ups, each issued before the same
        lane of item step finishes."""
        nxt = []
        for k in range(g):
            nxt.append(first_gate_up(step + 1, k))
            finish_lane(step, k, accs[k])
        return tuple(nxt)

    def first():
        return tuple(first_gate_up(jnp.int32(0), k) for k in range(g))

    def last(q, accs):
        for k in range(g):
            finish_lane(q, k, accs[k])

    def ring_step(step, accs, refill: bool):
        for copy in transfers(step + 1):
            copy.wait()
        accs = advance(step, accs)
        if refill:
            for copy in transfers(step + nb):
                copy.start()
        return accs

    @(pl.when(n_main > 0) if fast else _unused)
    def run_experts_fast():
        for copy in transfers(jnp.int32(0)):
            copy.wait()
        n_refill = jnp.maximum(n_main - nb, 0)
        accs = lax.fori_loop(0, n_refill, lambda s, a: ring_step(s, a, True), first())
        accs = lax.fori_loop(
            n_refill, n_main - 1, lambda s, a: ring_step(s, a, False), accs
        )
        last(n_main - 1, accs)

    @(_unused if fast else pl.when(n_main > 0))
    def run_experts():
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def group_body(step, accs):
            for copy in transfers(step + 1):
                copy.wait()
            accs = advance(step, accs)

            @pl.when(step + nb < n_main)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return accs

        accs = lax.fori_loop(0, n_main - 1, group_body, first())
        last(n_main - 1, accs)


def _kernel(
    meta_ref,
    x_ref,
    scores_ref,
    bias_ref,
    w1_hbm,
    w2_hbm,
    s1_hbm,
    s2_hbm,
    sw13_hbm,
    ss13_hbm,
    sw2_hbm,
    ss2_hbm,
    out_ref,
    w1_ref,
    w2_ref,
    s1_ref,
    s2_ref,
    sw13_ref,
    ss13_ref,
    sw2_ref,
    ss2_ref,
    xq_ref,
    xs_ref,
    owner_ref,
    shared_ref,
    wtab_ref,
    hits_v_ref,
    hits_s_ref,
    active_ids_ref,
    ring_sem,
    shared_sem,
    hit_sem,
    *ar_scr,
    local_experts: int,
    group: int,
    bk2: int,
    topk: int,
    routed_scale: float,
    ar_spec: all_reduce.AllReduceSpec,
    fast: bool = False,
    w2_n_chunk: int = _W2_N_CHUNK,
    row_gather: bool = False,
):
    # row_gather: sxq (VMEM), the group table (VMEM, SMEM), and its DMA
    # semaphore come first in *ar_scr; xq_ref holds x's FP8 values as f32, and
    # xq_ref, xs_ref, owner_ref and wtab_ref hold one dummy 8-row group past
    # row m. Dense (not row_gather) reuses xq_ref for sxq before quantizing xq.
    rg_scr, ar_scr = (ar_scr[:4], ar_scr[4:]) if row_gather else ((), ar_scr)
    all_reduce.prologue(ar_spec)
    w1_u32 = w1_hbm.bitcast(jnp.uint32)
    w2_u32 = w2_hbm.bitcast(jnp.uint32)

    m, h = x_ref.shape
    g = group
    nb = w1_ref.shape[0]
    two_i = s1_ref.shape[-1] // g
    i = two_i // 2
    n_valid = meta_ref[0]
    rank = meta_ref[1]
    e0 = meta_ref[2]
    # The routing table's m rows (row_gather appends the dummy group's).
    wtab_main = wtab_ref.at[pl.ds(0, m)] if row_gather else wtab_ref

    shared_copies = (
        pltpu.make_async_copy(sw13_hbm, sw13_ref, shared_sem.at[0]),
        pltpu.make_async_copy(ss13_hbm, ss13_ref, shared_sem.at[1]),
        pltpu.make_async_copy(sw2_hbm, sw2_ref, shared_sem.at[2]),
        pltpu.make_async_copy(ss2_hbm, ss2_ref, shared_sem.at[3]),
    )
    for copy in shared_copies:
        copy.start()

    def store_hits():
        hit = jnp.any(wtab_main[...] != 0, axis=0, keepdims=True)
        hits_v_ref[0:1, :] = jnp.where(hit, 1, 0).astype(jnp.int32)

    def copy_hits():
        hit_copy = pltpu.make_async_copy(hits_v_ref, hits_s_ref, hit_sem.at[0])
        hit_copy.start()
        hit_copy.wait()

    def store_active():
        ids, n_active = _compact_vector(wtab_main[...], e0, local_experts)
        hits_v_ref[2:3, 0 : ids.shape[1]] = ids.astype(jnp.int32)
        hits_v_ref[3:4, :] = jnp.broadcast_to(
            n_active, (1, hits_v_ref.shape[1])
        ).astype(jnp.int32)

    if fast:
        wtab, flag = _route_fast(scores_ref[...], bias_ref[...], n_valid, topk=topk)
        wtab_main[...] = wtab
        store_active()
        hits_v_ref[1:2, :] = jnp.broadcast_to(flag, (1, hits_v_ref.shape[1])).astype(
            jnp.int32
        )
        copy_hits()

        @pl.when(hits_s_ref[1, 0] != 0)
        def _exact_routing():
            wtab_main[...] = _route(scores_ref[...], bias_ref[...], n_valid, topk=topk)
            store_active()
            copy_hits()

    else:
        wtab_main[...] = _route(scores_ref[...], bias_ref[...], n_valid, topk=topk)
        store_hits()
        copy_hits()

    if row_gather:
        # From the final routing table; on its way to SMEM while the shared
        # expert and the x quantization run. The dummy group's routing rows
        # are zero, so its rows get coefficient 0 like any unrouted row.
        sxq_ref, grp_v_ref, grp_s_ref, grp_sem = rg_scr
        wtab_ref[pl.ds(m, _GROUP), :] = jnp.zeros(
            (_GROUP, wtab_ref.shape[1]), jnp.float32
        )
        _store_group_table(wtab_main[...], grp_v_ref)
        grp_copy = pltpu.make_async_copy(grp_v_ref, grp_s_ref, grp_sem.at[0])
        grp_copy.start()
    else:
        sxq_ref = xq_ref

    def compact(e, cnt):
        e_pad = hits_s_ref.shape[1]
        col = jnp.minimum(e0 + e, e_pad - 1)
        hit = jnp.logical_and(e0 + e < e_pad, hits_s_ref[0, col] != 0)
        active_ids_ref[cnt] = e
        return cnt + hit.astype(jnp.int32)

    if fast:
        count = hits_s_ref[3, 0]
    else:
        active_ids_ref[0] = jnp.int32(0)
        count = lax.fori_loop(0, local_experts, compact, jnp.int32(0))

    n_main = lax.div(count + (g - 1), g)

    def active_clamped(j):
        """Local expert id for compacted index j; tail indices >= count clamp
        to active[0] so group DMAs stay in bounds while finish_group zeroes coeff."""
        j_safe = jnp.where(j < count, j, jnp.int32(0))
        return hits_s_ref[2, j_safe] if fast else active_ids_ref[j_safe]

    def transfers(q):
        slot = q % nb
        copies = []
        for k in range(g):
            e = active_clamped(q * g + k)
            lanes_slice = pl.ds(k * two_i, two_i)
            copies.extend(
                (
                    pltpu.make_async_copy(
                        w1_u32.at[e],
                        w1_ref.at[slot, :, lanes_slice],
                        ring_sem.at[slot, 4 * k],
                    ),
                    pltpu.make_async_copy(
                        w2_u32.at[e],
                        w2_ref.at[slot, k],
                        ring_sem.at[slot, 4 * k + 1],
                    ),
                    pltpu.make_async_copy(
                        s1_hbm.at[e],
                        s1_ref.at[slot, :, :, lanes_slice],
                        ring_sem.at[slot, 4 * k + 2],
                    ),
                    pltpu.make_async_copy(
                        s2_hbm.at[e],
                        s2_ref.at[slot, k],
                        ring_sem.at[slot, 4 * k + 3],
                    ),
                )
            )
        return copies

    if fast:

        def prime_fast(item, carry):
            for copy in transfers(item):
                copy.start()
            return carry

        lax.fori_loop(0, jnp.minimum(n_main, nb), prime_fast, 0)
    else:

        def prime(step):
            @pl.when(step < n_main)
            def start():
                for copy in transfers(step):
                    copy.start()

        for s in range(nb):
            prime(jnp.int32(s))

    for copy in shared_copies:
        copy.wait()

    if row_gather:
        owner_ref[...] = jnp.zeros(owner_ref.shape, jnp.float32)
    else:
        owner_ref[...] = jnp.zeros((m, h), jnp.float32)
    sxq, sxs = quantize_block(x_ref[...], axis=1, target_dtype=FP8)
    sxq_ref[...] = sxq
    _shared_expert(sxq_ref, sxs, sw13_ref, ss13_ref, sw2_ref, ss2_ref, shared_ref)
    if row_gather:
        _quantize_blocks_rows_f32(x_ref[...], xq_ref, xs_ref)
        grp_copy.wait()
        _row_gathered_experts(
            xq_ref,
            xs_ref,
            owner_ref,
            wtab_ref,
            w1_ref,
            w2_ref,
            s1_ref,
            s2_ref,
            grp_s_ref,
            m=m,
            h=h,
            g=g,
            nb=nb,
            bk2=bk2,
            e0=e0,
            count=count,
            n_main=n_main,
            active_clamped=active_clamped,
            transfers=transfers,
            fast=fast,
            w2_n_chunk=w2_n_chunk,
        )
        all_reduce.epilogue(
            ar_spec,
            rank,
            n_valid,
            _combine(owner_ref[pl.ds(0, m), :], shared_ref[...], routed_scale),
            out_ref,
            ar_scr,
        )
        return
    _quantize_blocks_f32(x_ref[...], xq_ref, xs_ref)

    expert_columns = lax.broadcasted_iota(jnp.int32, wtab_ref.shape, 1)
    lanes = xs_ref.shape[-1]
    cols = g * two_i
    rows1_u32 = _Q_BLOCK // _PACK4
    rows2_u32 = bk2 // _PACK4
    n_chunk = min(h, w2_n_chunk)

    def gate_up(slot):
        acc = jnp.zeros((m, cols), jnp.float32)
        for b in range(h // _Q_BLOCK):
            wb = pltpu.bitcast(
                w1_ref[slot, pl.ds(b * rows1_u32, rows1_u32), :], FP4
            ).astype(FP8)
            s1_b = s1_ref[slot, b, :, :]
            part = jnp.matmul(
                xq_ref[:, b * _Q_BLOCK : (b + 1) * _Q_BLOCK],
                wb,
                preferred_element_type=jnp.float32,
            )
            xs_b = jnp.concatenate([xs_ref[b]] * (cols // lanes), axis=1)
            acc = acc + part * xs_b * s1_b
        return acc

    def finish_one(j, slot, k: int, ak):
        e = active_clamped(j)
        coeff = jnp.where(
            j < count,
            jnp.sum(
                jnp.where(expert_columns == e0 + e, wtab_ref[...], 0.0),
                axis=1,
                keepdims=True,
            ),
            0.0,
        )
        act = jax.nn.silu(ak[:, :i]) * ak[:, i:]
        mid = jnp.where(coeff != 0, act * coeff, 0.0)
        ms = jnp.max(jnp.abs(mid), axis=1, keepdims=True) / FP8_MAX
        mq = (mid * jnp.where(ms == 0, 0.0, 1.0 / ms)).astype(FP8)
        for n0 in range(0, h, n_chunk):
            width = min(n_chunk, h - n0)
            n1 = n0 + width
            acc2 = jnp.zeros((m, width), jnp.float32)
            for c in range(i // bk2):
                wb2 = pltpu.bitcast(
                    w2_ref[
                        slot,
                        k,
                        pl.ds(c * rows2_u32, rows2_u32),
                        pl.ds(n0, width),
                    ],
                    FP4,
                ).astype(FP8)
                part2 = jnp.matmul(
                    mq[:, c * bk2 : (c + 1) * bk2],
                    wb2,
                    preferred_element_type=jnp.float32,
                )
                acc2 = acc2 + part2 * s2_ref[slot, k, c, :, n0:n1]
            owner_ref[:, n0:n1] += acc2 * ms

    def finish_group(q, slot, acc1):
        for k in range(g):
            finish_one(q * g + k, slot, k, acc1[:, k * two_i : (k + 1) * two_i])

    def ring_step(step, acc1, refill: bool):
        nxt = step + 1
        for copy in transfers(nxt):
            copy.wait()
        acc1_next = gate_up(nxt % nb)
        finish_group(step, step % nb, acc1)
        if refill:
            for copy in transfers(step + nb):
                copy.start()
        return acc1_next

    @(pl.when(n_main > 0) if fast else _unused)
    def run_experts_fast():
        for copy in transfers(jnp.int32(0)):
            copy.wait()
        n_refill = jnp.maximum(n_main - nb, 0)
        acc1 = lax.fori_loop(
            0, n_refill, lambda s, a: ring_step(s, a, True), gate_up(0)
        )
        acc1 = lax.fori_loop(
            n_refill, n_main - 1, lambda s, a: ring_step(s, a, False), acc1
        )
        finish_group(n_main - 1, (n_main - 1) % nb, acc1)

    @(_unused if fast else pl.when(n_main > 0))
    def run_experts():
        for copy in transfers(jnp.int32(0)):
            copy.wait()

        def group_body(step, acc1):
            nxt = step + 1
            for copy in transfers(nxt):
                copy.wait()
            acc1_next = gate_up(nxt % nb)
            finish_group(step, step % nb, acc1)

            @pl.when(step + nb < n_main)
            def refill():
                for copy in transfers(step + nb):
                    copy.start()

            return acc1_next

        acc1 = lax.fori_loop(0, n_main - 1, group_body, gate_up(0))
        finish_group(n_main - 1, (n_main - 1) % nb, acc1)

    all_reduce.epilogue(
        ar_spec,
        rank,
        n_valid,
        _combine(owner_ref[...], shared_ref[...], routed_scale),
        out_ref,
        ar_scr,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "routed_scale",
        "topk",
        "n_ranks",
        "fast",
        "hbm_operands",
        "split_meta",
        "w2_n_chunk",
        "ag_pairs",
        "exchange_pieces",
        "row_gather",
    ),
)
def moe_tp_decode_nvfp4(
    x,
    scores,
    bias,
    n_valid,
    rank,
    w13,
    w2,
    s13,
    s2,
    shared_w13,
    shared_s13,
    shared_w2,
    shared_s2,
    experts_start=0,
    *,
    routed_scale: float,
    topk: int,
    n_ranks: int,
    fast: bool = False,
    hbm_operands: bool = False,
    split_meta: bool = True,
    w2_n_chunk: int = _W2_N_CHUNK,
    ag_pairs: int = 0,
    exchange_pieces: int = 0,
    row_gather: bool = False,
):
    """The layer's bf16 [N, D] output, summed over the n_ranks TP/EPxTP mesh.

    row_gather: the row-gathered schedule (module docstring;
    TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER), the same output bits for finite
    routed weights and scales.
    """
    if not exact_in_bf16(routed_scale):
        raise ValueError(f"routed_scale {routed_scale!r} is not exact in bf16")
    m, h = x.shape
    experts, i, _ = w2.shape
    b13 = s13.shape[1]
    b2 = s2.shape[1]
    bk2 = i // b2
    num_experts = scores.shape[1]
    shared_inter = shared_w2.shape[0]
    info = pltpu.get_tpu_info()
    if w2_n_chunk <= 0 or w2_n_chunk % info.num_lanes != 0:
        raise ValueError(
            f"w2_n_chunk {w2_n_chunk} must be positive and a multiple of "
            f"{info.num_lanes}"
        )
    if row_gather and m % _GROUP:
        raise ValueError(f"row_gather needs a multiple of {_GROUP} rows, got {m}")
    ar_spec = all_reduce.make_spec(n_ranks, m, h, ag_pairs, exchange_pieces)
    g = group_size(i, experts)
    plan = _select_vmem_plan(
        m,
        h,
        i,
        b13,
        b2,
        g,
        num_experts,
        shared_inter,
        info,
        ar_spec,
        row_gather=row_gather,
    )
    if plan is None:
        raise ValueError(
            "moe_tp_decode_nvfp4 does not fit VMEM; check can_use_moe_tp_decode_nvfp4"
        )
    nb, _, limit = plan
    e_pad = pl.cdiv(num_experts, info.num_lanes) * info.num_lanes
    padded_active = max(1, pl.cdiv(experts, g) * g)
    # row_gather: x's routed copy as f32, and one dummy 8-row group past row
    # m in it, its block scales, owner_ref and the routing table.
    rows = m + _GROUP if row_gather else m
    rg_scratch = (
        [
            pltpu.VMEM((m, h), FP8),
            pltpu.VMEM((_rg_slots(m) + 1, e_pad), jnp.int32),
            pltpu.SMEM((_rg_slots(m) + 1, e_pad), jnp.int32),
            pltpu.SemaphoreType.DMA((1,)),
        ]
        if row_gather
        else []
    )
    scores = scores.astype(jnp.float32)
    bias = bias.astype(jnp.float32)
    if e_pad != num_experts:
        scores = jnp.pad(scores, ((0, 0), (0, e_pad - num_experts)))
        bias = jnp.pad(bias, (0, e_pad - num_experts), constant_values=-jnp.inf)
    if split_meta:
        metas = tuple(
            jnp.asarray(v, jnp.int32).reshape(1) for v in (n_valid, rank, experts_start)
        )
    else:
        metas = (
            jnp.stack(
                [
                    jnp.asarray(n_valid, jnp.int32).reshape(()),
                    jnp.asarray(rank, jnp.int32).reshape(()),
                    jnp.asarray(experts_start, jnp.int32).reshape(()),
                ]
            ),
        )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    s13_4d = s13[:, :, None, :] if s13.ndim == 3 else s13
    s2_4d = s2[:, :, None, :] if s2.ndim == 3 else s2
    if s13_4d.shape != (experts, b13, 1, 2 * i) or s2_4d.shape != (
        experts,
        b2,
        1,
        h,
    ):
        raise ValueError(
            f"Expected 4D scale shapes {(experts, b13, 1, 2 * i)} and "
            f"{(experts, b2, 1, h)}, got {s13.shape} and {s2.shape}"
        )
    weights = (
        w13,
        w2,
        s13_4d,
        s2_4d,
        shared_w13,
        shared_s13.reshape(1, 2 * shared_inter),
        shared_w2,
        shared_s2.reshape(1, h),
    )
    if hbm_operands:
        weights = tuple(
            pltpu.with_memory_space_constraint(w, pltpu.HBM) for w in weights
        )
    return pl.pallas_call(
        functools.partial(
            _split_entry if split_meta else _kernel,
            local_experts=experts,
            group=g,
            bk2=bk2,
            topk=topk,
            routed_scale=float(routed_scale),
            ar_spec=ar_spec,
            fast=fast,
            w2_n_chunk=w2_n_chunk,
            row_gather=row_gather,
        ),
        out_shape=jax.ShapeDtypeStruct((m, h), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(metas),
            in_specs=[vmem, vmem, vmem, *[hbm] * 8],
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((nb, h // _PACK4, g * 2 * i), jnp.uint32),
                pltpu.VMEM((nb, g, i // _PACK4, h), jnp.uint32),
                pltpu.VMEM((nb, b13, 1, g * 2 * i), jnp.float32),
                pltpu.VMEM((nb, g, b2, 1, h), jnp.float32),
                pltpu.VMEM((h, 2 * shared_inter), FP8),
                pltpu.VMEM((1, 2 * shared_inter), jnp.float32),
                pltpu.VMEM((shared_inter, h), FP8),
                pltpu.VMEM((1, h), jnp.float32),
                pltpu.VMEM((rows, h), jnp.float32 if row_gather else FP8),
                pltpu.VMEM((h // _Q_BLOCK, rows, info.num_lanes), jnp.float32),
                pltpu.VMEM((rows, h), jnp.float32),
                pltpu.VMEM((m, h), _shared_scratch_dtype(m)),
                pltpu.VMEM((rows, e_pad), jnp.float32),
                pltpu.VMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((4 if fast else 1, e_pad), jnp.int32),
                pltpu.SMEM((padded_active,), jnp.int32),
                pltpu.SemaphoreType.DMA((nb, 4 * g)),
                pltpu.SemaphoreType.DMA((4,)),
                pltpu.SemaphoreType.DMA((1,)),
                *rg_scratch,
                *all_reduce.scratch_shapes(ar_spec),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=limit, collective_id=all_reduce.COLLECTIVE_ID
        ),
        name=kernel_name(
            experts,
            m,
            h,
            i,
            shared_inter,
            n_ranks,
            num_experts,
            fast,
            split_meta,
            w2_n_chunk,
            nb=nb,
            pair_rows=ar_spec.pair_rows,
            piece_rows=ar_spec.piece_rows,
            row_gather=row_gather,
        ),
    )(
        *metas,
        x,
        scores,
        bias.reshape(1, e_pad),
        *weights,
    )
