# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Torch bridge for kernels/experimental/moe_tp_decode_nvfp4.

Mirrors ``layers/adapter/moe_tp_decode.py`` for ``VllmNvfp4MoEMethod`` layers
and ``VllmFp8MoEMethodTPU`` layers requantized to unpacked K-major
``float4_e2m1fn_x2`` behind ``USE_MOE_TP_DECODE_NVFP4_KERNEL`` (default off):
  - At ``n < 16`` (and between buckets when ``TPU_MOE_TP_DECODE_PAD_ROWS=1``),
    pads ``x`` and ``scores`` to the next ``m in ROW_BUCKETS``, runs
    ``moe_tp_decode_nvfp4`` (W4A8 grouped FP4 decode kernel + in-kernel
    all-reduce), and slices ``[:n]``.
  - At ``n in (16, 32, 48, 64, 80, 96)``, runs ``moe_tp_decode_nvfp4`` directly.
  - At ``n > 96`` (mixed / prefill buckets), runs
    ``fused_moe_prefill_nvfp4_stage_a`` when ``FUSED_MOE_PREFILL_NVFP4_KERNEL``
    is enabled and admitted above the mode cutoff, else ``moe_tp_decode._tp_chain``
    plus ``lax.psum`` on the same K-major FP4 weights and 4D block scales.
  - ``TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS`` (0 = off) caps the kernel's row
    counts: calls above it (or padded above it) take the ``n > 96`` path.
  - ``TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER=1`` runs the kernel's row-gathered
    schedule (each expert's matmuls on the 8-row groups routed to it; same
    output bits) at row counts from ``TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS``
    (default 48) whose VMEM plan fits, the dense schedule elsewhere.
  - With ``TPU_PREFILL_SEQ_PARALLEL=1`` and ``FUSED_MOE_PREFILL_NVFP4_KERNEL=1``,
    ``arm_token_split_op`` builds the ``own_rows`` split variant (``_split_body``),
    routing and quantizing each core's rows locally, all-gathering activations +
    routes, and returning each core's scattered ``own_rows`` from
    ``fused_moe_prefill_nvfp4_stage_a(..., scatter=True)``.

Supports both EP x TP MoE (e.g. ``EP2xTP4`` or ``EP4xTP2`` via
``ENABLE_EXPERT_PARALLEL=true`` and ``TPU_MOE_EP_TP_SIZE``, where
``ep_size * tp_size == n_ranks`` with linear expert placement) and plain TP MoE
(``tp_size == n_ranks``).
"""

import dataclasses
from typing import Any, cast

import jax
import jax.numpy as jnp
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental import (
    fused_moe_prefill_nvfp4 as prefill_nvfp4,
)
from vllm_torchtpu.kernels.experimental import moe_tp_decode_nvfp4 as kernel
from vllm_torchtpu.layers.adapter import moe_tp_decode as fp8_decode
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import align_to

logger = init_logger(__name__)

_ENV_FLAG = "USE_MOE_TP_DECODE_NVFP4_KERNEL"
_OP_ATTR = "_moe_tp_decode_nvfp4_op"
_OP_PREQUANT_ATTR = "_moe_tp_decode_nvfp4_op_prequant"
_OP_SPLIT_ATTR = "_moe_tp_decode_nvfp4_op_split"
_OP_SPLIT_PREQUANT_ATTR = "_moe_tp_decode_nvfp4_op_split_prequant"
_PREFILL_PROBE_ROWS = 128
_PREFILL_MIN_TOKENS: dict[prefill_nvfp4.ActMode, int] = {
    "w4a16": 2048,
    "w4a8": 512,
}
_BUFFERS = (
    "_moe_tp_decode_nvfp4_sw13",
    "_moe_tp_decode_nvfp4_ss13",
    "_moe_tp_decode_nvfp4_sw2",
    "_moe_tp_decode_nvfp4_ss2",
    "_moe_tp_decode_nvfp4_bias",
    "_moe_tp_decode_nvfp4_rank",
    "_moe_tp_decode_nvfp4_e0",
)

_OPS: dict[tuple, Any] = {}


@dataclasses.dataclass(frozen=True)
class _OpStatics(fp8_decode._OpStatics):
    prefill_act_mode: prefill_nvfp4.ActMode = "w4a16"
    split_meta: bool = True
    w2_n_chunk: int = 2048
    rows_above_64: bool = False
    # TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS: the kernel runs only at row counts up
    # to this (0: every row bucket); larger calls take the GMM path and a psum.
    max_rows: int = 0
    # TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER(_MIN_ROWS): the kernel's row-gathered
    # schedule at row counts from row_gather_min_rows where it fits VMEM.
    # Same output bits.
    row_gather: bool = False
    row_gather_min_rows: int = 48


def _row_buckets(rows_above_64: bool) -> tuple[int, ...]:
    """Decode row buckets enabled for ``moe_tp_decode_nvfp4``."""
    return kernel.EXTENDED_ROW_BUCKETS if rows_above_64 else kernel.ROW_BUCKETS


def _row_cap_ok(m: int, max_rows: int) -> bool:
    """Whether ``TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS`` (``max_rows``, 0 = no cap)
    lets the kernel run an ``m``-row call."""
    return max_rows <= 0 or m <= max_rows


def moe_tp_decode_nvfp4_supported(quant_method: Any) -> bool:
    """Whether arming gave this layer's quant method the fused FP4 TP op."""
    return getattr(quant_method, _OP_ATTR, None) is not None


def _proposed_routed_sds(
    layer: Any,
    *,
    requant_block: int,
    clamp_per_matrix: bool = True,
) -> (
    tuple[
        jax.ShapeDtypeStruct,
        jax.ShapeDtypeStruct,
        tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct],
    ]
    | str
):
    """Describe the K-major FP4 weights and 4D scales ``_prepare_moe_weights``
    will emit for ``layer`` before checkpoint tensors are mutated."""
    if requant_block <= 0:
        return f"invalid requant_block {requant_block}"
    w13_u8, w2_u8 = layer.w13_weight.data, layer.w2_weight.data
    experts = int(w13_u8.shape[0])
    hidden = int(w13_u8.shape[-1]) * 2
    inter = int(w2_u8.shape[-1]) * 2
    b13 = min(requant_block, hidden) if clamp_per_matrix else requant_block
    b2 = min(requant_block, inter) if clamp_per_matrix else requant_block
    if (
        hidden % b13 == 0
        and inter % b2 == 0
        and (not clamp_per_matrix or (b13 % 16 == 0 and b2 % 16 == 0))
    ):
        inter_out = inter
    else:
        if hidden % requant_block != 0:
            return (
                f"hidden ({hidden}) is not divisible by weight block ({requant_block})"
            )
        inter_out = align_to(inter, requant_block)
        b13 = b2 = requant_block
    return (
        jax.ShapeDtypeStruct((experts, hidden, 2 * inter_out), jnp.float4_e2m1fn),
        jax.ShapeDtypeStruct((experts, inter_out, hidden), jnp.float4_e2m1fn),
        (
            jax.ShapeDtypeStruct(
                (experts, hidden // b13, 1, 2 * inter_out), jnp.float32
            ),
            jax.ShapeDtypeStruct((experts, inter_out // b2, 1, hidden), jnp.float32),
        ),
    )


def _admit(
    runner: Any,
    n_ranks: int,
    *,
    proposed_routed: tuple[Any, Any, tuple[Any, Any]] | None = None,
    pre_load: bool = False,
) -> fp8_decode._Admitted | str:
    """Admission check for one ``MoERunner``, or a human-readable refusal."""
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )
    from vllm_torchtpu.layers.adapter.quantization.nvfp4 import VllmNvfp4MoEMethod

    try:
        from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
    except ImportError:
        VllmFp8MoEMethodTPU = None  # type: ignore[assignment,misc]

    def _accept_qm(qm: Any, layer: Any) -> str | None:
        if type(qm) is VllmNvfp4MoEMethod:
            return None
        if (
            VllmFp8MoEMethodTPU is not None
            and type(qm) is VllmFp8MoEMethodTPU
            and hasattr(torch, "float4_e2m1fn_x2")
            and getattr(layer, "w13_weight", None) is not None
            and layer.w13_weight.dtype == torch.float4_e2m1fn_x2
        ):
            return None
        return f"quant method {type(qm).__name__} is not VllmNvfp4MoEMethod"

    def _pre_check() -> str | None:
        if enable_pipelined_collective_and_compute():
            return "the MoE path owns its collectives (TPU_MOE_COLLECTION_CHUNK_SIZE)"
        return None

    def _get_scales(layer: Any) -> tuple[torch.Tensor, torch.Tensor] | str:
        w13_scale = getattr(layer, "w13_weight_scale", None)
        if w13_scale is None:
            w13_scale = getattr(layer, "w13_weight_scale_inv", None)
        w2_scale = getattr(layer, "w2_weight_scale", None)
        if w2_scale is None:
            w2_scale = getattr(layer, "w2_weight_scale_inv", None)
        if w13_scale is None or w2_scale is None:
            return "missing w13_weight_scale / w2_weight_scale"
        return (w13_scale, w2_scale)

    ag_pairs = int(envs.TPU_MOE_TP_DECODE_AG_PAIRS)
    exchange_pieces = int(envs.TPU_MOE_TP_DECODE_EXCHANGE_PIECES)
    rows_above_64 = bool(envs.TPU_MOE_TP_DECODE_NVFP4_ROWS_ABOVE_64)
    row_buckets = _row_buckets(rows_above_64)
    max_rows = int(envs.TPU_MOE_TP_DECODE_NVFP4_MAX_ROWS)

    def _can_use_admit(*args, topk: int, n_ranks: int) -> bool:
        return _row_cap_ok(args[0].shape[0], max_rows) and (
            kernel.can_use_moe_tp_decode_nvfp4(
                *args,
                topk=topk,
                n_ranks=n_ranks,
                ag_pairs=ag_pairs,
                exchange_pieces=exchange_pieces,
                row_buckets=row_buckets,
            )
        )

    def _build_statics(
        base: dict[str, Any],
        rnr: Any,
        hidden: int,
        topk: int,
        scales: tuple[torch.Tensor, torch.Tensor],
        shared: tuple[torch.Tensor, ...],
    ) -> _OpStatics:
        layer = rnr.routed_experts
        w13_scale, w2_scale = scales
        sw13_t, ss13_t, sw2_t, ss2_t = shared
        prefill_above: int | None = None
        prefill_act_mode: prefill_nvfp4.ActMode = "w4a16"
        if envs.FUSED_MOE_PREFILL_NVFP4_KERNEL:
            cand_act_mode = cast(
                prefill_nvfp4.ActMode, envs.FUSED_MOE_PREFILL_NVFP4_ACT_MODE
            )
            reason = prefill_nvfp4.fused_moe_prefill_nvfp4_unsupported_reason(
                jax.ShapeDtypeStruct((_PREFILL_PROBE_ROWS, hidden), jnp.bfloat16),
                fp8_decode._sds(layer.w13_weight),
                fp8_decode._sds(layer.w2_weight),
                fp8_decode._sds(w13_scale),
                fp8_decode._sds(w2_scale),
                fp8_decode._sds(sw13_t),
                fp8_decode._sds(ss13_t),
                fp8_decode._sds(sw2_t),
                fp8_decode._sds(ss2_t),
                jax.ShapeDtypeStruct((_PREFILL_PROBE_ROWS, topk), jnp.bfloat16),
                jax.ShapeDtypeStruct((_PREFILL_PROBE_ROWS, topk), jnp.int32),
                act_mode=cand_act_mode,
            )
            if reason is None:
                min_tokens = _PREFILL_MIN_TOKENS[cand_act_mode]
                prefill_above = max(row_buckets[-1], envs.bucket_gate_edge(min_tokens))
                prefill_act_mode = cand_act_mode
            else:
                logger.warning_once(
                    "moe_tp_decode_nvfp4: FUSED_MOE_PREFILL_NVFP4_KERNEL=1 "
                    "refused prefill (act_mode=%s, w13=%s %s, w2=%s, "
                    "s13=%s, s2=%s, shared_w13=%s): %s",
                    cand_act_mode,
                    tuple(layer.w13_weight.shape),
                    str(layer.w13_weight.dtype),
                    tuple(layer.w2_weight.shape),
                    tuple(w13_scale.shape),
                    tuple(w2_scale.shape),
                    tuple(sw13_t.shape),
                    reason,
                )
        return _OpStatics(
            **base,
            prefill_above=prefill_above,
            prefill_act_mode=prefill_act_mode,
            split_meta=bool(envs.TPU_MOE_TP_DECODE_SPLIT_META),
            rows_above_64=rows_above_64,
            max_rows=max_rows,
            row_gather=bool(envs.TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER),
            row_gather_min_rows=int(envs.TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER_MIN_ROWS),
        )

    return fp8_decode._admit_common(
        runner,
        n_ranks,
        quant_cls=VllmNvfp4MoEMethod,
        accept_qm=_accept_qm,
        pre_check=_pre_check,
        get_scales=_get_scales,
        row_buckets=row_buckets,
        can_use_fn=_can_use_admit,
        no_rows_msg=lambda w13, scales, shared: (
            f"the kernel admits no token count (w13 {list(w13.shape)} "
            f"{w13.dtype}, s13 {list(scales[0].shape)}, "
            f"s2 {list(scales[1].shape)}, shared w13 {list(shared[0].shape)})"
        ),
        build_statics=_build_statics,
        proposed_routed=proposed_routed,
        pre_load=pre_load,
    )


def precheck_admission(
    layer: Any,
    *,
    requant_block: int,
    clamp_per_matrix: bool = True,
) -> str | None:
    """Return ``None`` if ``layer`` will arm after load-time requantization,
    else a human-readable refusal reason."""
    runner = fp8_decode.routed_experts_runner(layer)
    if runner is None:
        return "routed experts layer has no MoERunner"
    qm = layer.quant_method
    if moe_tp_decode_nvfp4_supported(qm):
        return None
    if fp8_decode.moe_tp_decode_supported(qm):
        return "moe_tp_decode already serves this layer"
    proposed = _proposed_routed_sds(
        layer,
        requant_block=requant_block,
        clamp_per_matrix=clamp_per_matrix,
    )
    if isinstance(proposed, str):
        return proposed
    topo = fp8_decode._topology()
    res = fp8_decode._admit_runner(
        runner,
        topo,
        lambda r, n: _admit(r, n, proposed_routed=proposed, pre_load=True),
        pre_load=True,
    )
    return res if isinstance(res, str) else None


def _prefill_chain(
    x,
    scores,
    bias,
    is_pad,
    w13,
    w2,
    s13,
    s2,
    sw13,
    ss13,
    sw2,
    ss2,
    st: _OpStatics,
    axis: str,
    e0,
    x_q=None,
    x_scale=None,
):
    """Reduced layer output via ``fused_moe_prefill_nvfp4_stage_a``."""
    logger.info(
        "moe_tp_decode_nvfp4: fused MoE prefill kernel (%s) traced for %d tokens",
        st.prefill_act_mode,
        x.shape[0],
    )
    w, ids = fp8_decode._route(x, scores, bias, is_pad, st)
    prequant_kw = (
        {"x_q": x_q, "x_scale": x_scale}
        if x_q is not None and st.prefill_act_mode == "w4a8"
        else {}
    )
    return prefill_nvfp4.fused_moe_prefill_nvfp4_stage_a(
        x,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        None,
        w,
        ids.astype(jnp.int32),
        axis_name=axis,
        expert_start=e0.astype(jnp.int32) if st.use_ep else None,
        routed_scale=st.routed_scale,
        act_mode=st.prefill_act_mode,
        w2_n_chunk=st.w2_n_chunk,
        **prequant_kw,
    )


def _op_body(statics: _OpStatics, n_ranks: int, axis: str):
    """Per-rank body under ``shard_map`` over ``axis``."""
    row_buckets = _row_buckets(statics.rows_above_64)

    def _above(
        x,
        scores,
        bias,
        is_pad,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        *,
        statics,
        axis,
        e0,
        prequant,
    ):
        if not prefill_nvfp4.can_use_fused_moe_prefill_nvfp4(
            x,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            jax.ShapeDtypeStruct((x.shape[0], statics.topk), jnp.bfloat16),
            jax.ShapeDtypeStruct((x.shape[0], statics.topk), jnp.int32),
            act_mode=statics.prefill_act_mode,
            w2_n_chunk=statics.w2_n_chunk,
        ):
            partial = fp8_decode._tp_chain(
                x,
                scores,
                bias,
                is_pad,
                w13,
                w2,
                s13,
                s2,
                sw13,
                ss13,
                sw2,
                ss2,
                statics,
                e0.reshape(()),
            )
            return jax.lax.psum(partial, axis)
        return _prefill_chain(
            x,
            scores,
            bias,
            is_pad,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            statics,
            axis,
            e0.reshape(()),
            *prequant,
        )

    def _can_use(x, scores, bias, *weights, row_gather: bool = False) -> bool:
        return (
            x.shape[0] in row_buckets
            and _row_cap_ok(x.shape[0], statics.max_rows)
            and kernel.can_use_moe_tp_decode_nvfp4(
                x,
                scores,
                bias,
                *weights,
                topk=statics.topk,
                n_ranks=n_ranks,
                w2_n_chunk=statics.w2_n_chunk,
                ag_pairs=statics.ag_pairs,
                exchange_pieces=statics.exchange_pieces,
                row_buckets=row_buckets,
                row_gather=row_gather,
            )
        )

    def _decode(x, scores, bias, n_valid, rank, *weights_and_e0):
        # TPU_MOE_TP_DECODE_NVFP4_ROW_GATHER: a static choice per traced row
        # count; the dense schedule where the gathered one does not fit VMEM.
        row_gather = (
            statics.row_gather
            and x.shape[0] >= statics.row_gather_min_rows
            and _can_use(x, scores, bias, *weights_and_e0[:-1], row_gather=True)
        )
        return kernel.moe_tp_decode_nvfp4(
            x,
            scores,
            bias,
            n_valid,
            rank,
            *weights_and_e0,
            routed_scale=statics.routed_scale,
            topk=statics.topk,
            n_ranks=n_ranks,
            fast=statics.fast,
            hbm_operands=statics.hbm_operands,
            split_meta=statics.split_meta,
            w2_n_chunk=statics.w2_n_chunk,
            ag_pairs=statics.ag_pairs,
            exchange_pieces=statics.exchange_pieces,
            **({"row_gather": True} if row_gather else {}),
        )

    return fp8_decode._make_op_body(
        statics,
        n_ranks,
        axis,
        row_buckets=row_buckets,
        can_use_fn=_can_use,
        decode_fn=_decode,
        above_fn=_above,
    )


def _split_body(statics: _OpStatics, n_ranks: int, axis: str, rotated=None):
    """Per-rank body for ``TPU_PREFILL_SEQ_PARALLEL`` over ``own_rows``.

    Each core receives its ``own_rows`` slice ``[T // n_ranks, H]`` of ``x`` and
    ``scores``, routes locally, quantizes locally to ``FP8`` when
    ``prefill_act_mode == "w4a8"``, all-gathers activations + routes across
    ``axis``, and runs ``fused_moe_prefill_nvfp4_stage_a(..., scatter=True)``
    (dropping the trailing ``all-gather`` after ``reduce-scatter``) on both
    ``EP x TP`` (via ``e0``) and plain ``TP`` layers.
    """

    def body(
        x,
        scores,
        bias,
        pad_mask,
        w13,
        w2,
        s13,
        s2,
        sw13,
        ss13,
        sw2,
        ss2,
        rank,
        e0,
        *prequant,
    ):
        n = x.shape[0] * n_ranks
        if statics.prefill_above is None or n <= statics.prefill_above:
            raise ValueError(
                "the split NVFP4 MoE op serves only the prefill kernel's token "
                f"counts, not {n}"
            )
        if not prefill_nvfp4.can_use_fused_moe_prefill_nvfp4(
            jax.ShapeDtypeStruct((n, x.shape[1]), x.dtype),
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            jax.ShapeDtypeStruct((n, statics.topk), jnp.bfloat16),
            jax.ShapeDtypeStruct((n, statics.topk), jnp.int32),
            act_mode=statics.prefill_act_mode,
            w2_n_chunk=statics.w2_n_chunk,
        ):
            raise ValueError(
                "the split NVFP4 MoE op requires an admitted "
                f"fused_moe_prefill_nvfp4 shape (tokens={n}, "
                f"act_mode={statics.prefill_act_mode})"
            )
        logger.info(
            "moe_tp_decode_nvfp4: split fused MoE prefill kernel (%s) traced "
            "for %d tokens",
            statics.prefill_act_mode,
            n,
        )
        # Read mesh index from `rank` data operand (never `lax.axis_index`,
        # whose `partition-id` is refused by XLA's SPMD partitioner).
        is_pad = fp8_decode.own_rows(pad_mask[:n], rank.reshape(()), n_ranks)
        w, ids = fp8_decode._route(x, scores, bias, is_pad, statics)
        core_major = bool(envs.TPU_MOE_PREFILL_GATHER_ONCE)
        expert_start = e0.reshape(()).astype(jnp.int32) if statics.use_ep else None
        rot_rank = rank.reshape(1) if rotated is not None and core_major else None
        rs_table = rotated[1] if rotated is not None and core_major else None
        cs_table = rotated[2] if rotated is not None and core_major else None

        if statics.prefill_act_mode == "w4a8":
            x_q, x_scale = (
                prequant
                if prequant
                else fp8_decode._quantize_rows(x, jnp.float8_e4m3fn)
            )
            if core_major:
                w, ids, x_scale = fp8_decode.gather_routes(w, ids, x_scale, axis)
                if rotated is not None and fp8_decode.row_all_gather.supports(
                    x_q.shape, x_q.dtype, cores=n_ranks
                ):
                    x_q = fp8_decode.row_all_gather.all_gather(
                        x_q, rank.reshape(1), jnp.asarray(rotated[0]), axis=axis
                    )
                else:
                    x_q = jax.lax.all_gather(x_q, axis, axis=0, tiled=True)
            else:
                x_q, x_scale, w, ids = (
                    fp8_decode.gather_rows(a, axis)
                    for a in (x_q, x_scale, w, ids.astype(jnp.int32))
                )
            return prefill_nvfp4.fused_moe_prefill_nvfp4_stage_a(
                None,
                w13,
                w2,
                s13,
                s2,
                sw13,
                ss13,
                sw2,
                ss2,
                None,
                w,
                ids.astype(jnp.int32),
                axis_name=axis,
                expert_start=expert_start,
                routed_scale=statics.routed_scale,
                act_mode="w4a8",
                w2_n_chunk=statics.w2_n_chunk,
                x_q=x_q,
                x_scale=x_scale,
                scatter=True,
                core_major=core_major,
                rank=rot_rank,
                rs_table=rs_table,
                cs_table=cs_table,
            ).astype(x.dtype)

        topk = ids.shape[1]
        raw_routes = jnp.concatenate(
            [ids.astype(jnp.int32), fp8_decode._as_words(w)], axis=1
        )
        if core_major:
            packed = jax.lax.all_gather(raw_routes, axis, axis=0, tiled=True)
            if rotated is not None and fp8_decode.row_all_gather.supports(
                x.shape, x.dtype, cores=n_ranks
            ):
                gx = fp8_decode.row_all_gather.all_gather(
                    x, rank.reshape(1), jnp.asarray(rotated[0]), axis=axis
                )
            else:
                gx = jax.lax.all_gather(x, axis, axis=0, tiled=True)
        else:
            packed = fp8_decode.gather_rows(raw_routes, axis)
            gx = fp8_decode.gather_rows(x, axis)
        ids_full = packed[:, :topk]
        w_full = fp8_decode._from_words(packed[:, topk:], w.dtype)
        return prefill_nvfp4.fused_moe_prefill_nvfp4_stage_a(
            gx,
            w13,
            w2,
            s13,
            s2,
            sw13,
            ss13,
            sw2,
            ss2,
            None,
            w_full,
            ids_full,
            axis_name=axis,
            expert_start=expert_start,
            routed_scale=statics.routed_scale,
            act_mode="w4a16",
            w2_n_chunk=statics.w2_n_chunk,
            scatter=True,
            core_major=core_major,
            rank=rot_rank,
            rs_table=rs_table,
            cs_table=cs_table,
        ).astype(x.dtype)

    return body


def _get_op(
    mesh: Any,
    statics: _OpStatics,
    prequant: bool = False,
    split: bool = False,
):
    """One ``pallas.jax_op`` per distinct closure, built at arming."""
    if split:
        rotated = fp8_decode._rotated_tables(mesh)
        extra_key = (
            bool(envs.TPU_MOE_PREFILL_GATHER_ONCE),
            rotated is not None,
            bool(rotated is not None and envs.TPU_MOE_PREFILL_COMBINE_SCATTER),
        )
        make_body = lambda st, n_ranks, axis: _split_body(  # noqa: E731
            st, n_ranks, axis, rotated
        )
    else:
        extra_key = ()
        make_body = _op_body
    return fp8_decode._build_jax_op(
        _OPS,
        mesh,
        statics,
        op_prefix="pallas::moe_tp_decode_nvfp4",
        make_body=make_body,
        prequant=prequant,
        split=split,
        extra_key=extra_key,
    )


def should_arm() -> bool:
    """Whether ``load_model`` should call ``arm`` for NVFP4 MoE layers."""
    return envs.USE_MOE_TP_DECODE_NVFP4_KERNEL


def arm(model: torch.nn.Module, draft_model: torch.nn.Module | None = None) -> int:
    """Arm every admitted NVFP4 MoE layer of ``model`` and ``draft_model``."""
    return fp8_decode._arm_layers(
        model,
        draft_model,
        is_already_armed=lambda qm: (
            moe_tp_decode_nvfp4_supported(qm) or fp8_decode.moe_tp_decode_supported(qm)
        ),
        admit_fn=_admit,
        get_op_fn=lambda mesh, statics: _get_op(mesh, statics),
        op_attr=_OP_ATTR,
        buffers=_BUFFERS,
        env_flag=_ENV_FLAG,
        log_tag="moe_tp_decode_nvfp4",
        log_obj=logger,
    )


def arm_token_split_op(layer: Any, slot: Any) -> tuple[Any, int, torch.Tensor] | None:
    """``TPU_PREFILL_SEQ_PARALLEL``: build (at load, outside Dynamo) the split
    variant of an armed NVFP4/FP4 layer's op when ``FUSED_MOE_PREFILL_NVFP4_KERNEL``
    is active and admitted on ``layer``. Returns ``(mesh, prefill_above, rank)``
    or ``None``."""
    if not envs.FUSED_MOE_PREFILL_NVFP4_KERNEL:
        return None
    op = getattr(layer.quant_method, _OP_ATTR, None)
    if op is None:
        return None
    entry = next(((k, v) for k, v in _OPS.items() if v is op), None)
    if entry is None:
        return None
    (mesh, statics, prequant, split, *_), _ = entry
    if prequant or split or statics.prefill_above is None:
        return None
    method = layer.quant_method
    setattr(method, _OP_SPLIT_ATTR, _get_op(mesh, statics, split=True))
    if getattr(method, _OP_PREQUANT_ATTR, None) is not None:
        setattr(method, _OP_SPLIT_PREQUANT_ATTR, _get_op(mesh, statics, True, True))
    setattr(layer, fp8_decode.TOKEN_SPLIT_MOE_ATTR, slot)
    return mesh, statics.prefill_above, layer._moe_tp_decode_nvfp4_rank


def moe_tp_decode_nvfp4_forward(
    quant_method: Any, layer: Any, x: torch.Tensor, router_logits: torch.Tensor
) -> torch.Tensor:
    """Forward of an armed NVFP4/FP4 layer: reduced ``shared + scale * routed``
    (or scattered ``own_rows`` when ``TPU_PREFILL_SEQ_PARALLEL`` sets the slot)."""
    scale_attrs = (
        ("w13_weight_scale", "w2_weight_scale")
        if hasattr(layer, "w13_weight_scale")
        else ("w13_weight_scale_inv", "w2_weight_scale_inv")
    )
    return fp8_decode._forward_armed(
        quant_method,
        layer,
        x,
        router_logits,
        op_attr=_OP_ATTR,
        buffers=_BUFFERS,
        scale_attrs=scale_attrs,
        log_tag="moe_tp_decode_nvfp4",
        op_prequant_attr=_OP_PREQUANT_ATTR,
        op_split_attr=_OP_SPLIT_ATTR,
        op_split_prequant_attr=_OP_SPLIT_PREQUANT_ATTR,
    )
