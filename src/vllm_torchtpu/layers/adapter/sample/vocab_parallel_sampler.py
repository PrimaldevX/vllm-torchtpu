# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Vocabulary-parallel target LM head projection, bonus sampling, and
speculative rejection verification without gathering full-vocabulary logits.

When ``TPU_SAMPLER_VOCAB_PARALLEL_TARGET`` is enabled and a step requests no
logprobs and carries no structured-output grammar:

1. Each TP rank projects hidden states onto its local ``[rows, V_shard]`` slice
   of ``lm_head``, applies ``soft_cap`` and ``scale`` locally, and masks any
   out-of-vocabulary padding columns (``>= org_vocab_size``) to ``-inf``,
   eliminating the ``[rows, V]`` full-vocabulary all-gather.
2. Bonus rows and speculative verify rows are concatenated into a single
   ``[num_reqs + verify_rows, V_shard]`` batch so masking, partition-function
   reduction, draft-token probability lookup, and two-stage inverse-CDF
   categorical sampling share one fused pass and minimal scalar collectives.
3. Optional ``top_k > 0`` and ``top_p < 1.0`` constraints are resolved across
   shards via distributed radix float32 threshold bisection without gathering
   logits or sorting vocabulary slices.
4. Both ``synthetic_mode=True`` and ``synthetic_mode=False`` rejection sampling
   as well as ``all_greedy=True`` and mixed greedy/non-greedy batches are
   supported inside compiled graphs. Rank-specific shard bounds
   (``org_vocab_start``, ``num_org_local``) are passed as device ``int32``
   scalars so every TP rank traces an identical HLO graph for peer replay.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)

from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    TEMPERATURE_EPS,
    _greedy_rejection_sample,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    MASKED_LOGIT_VALUE,
    _float32_bsearch,
)
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )
    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

logger = init_logger(__name__)

SAMPLING_EPS = 1e-5
# Default radix bits for distributed shard bisection: 2 bits/round evaluates
# 3 thresholds at a time (~18 MB f32 working set at [80, 19008], fitting well
# inside 64 MB VMEM without spills) in 16 rounds of <1 KB all-reduces.
VP_DEFAULT_RADIX_BITS = 2


@dataclass(frozen=True)
class VocabParallelTargetHead:
    """Target LM head metadata and rank-local device scalar bounds."""

    owner: torch.nn.Module
    tp_size: int
    org_vocab_size: int
    local_vocab_size: int
    org_vocab_start: torch.Tensor  # int32 scalar on device
    num_org_local: torch.Tensor  # int32 scalar on device


def resolve_target_head(
    model: torch.nn.Module,
    dp_lockstep: bool,
    device: torch.device | str,
) -> VocabParallelTargetHead:
    """Locate the target model's ``lm_head`` and ``logits_processor`` and build
    device-tensor shard bounds compatible with cross-rank HLO peer replay."""
    compute_logits = getattr(type(model), "compute_logits", None)
    if getattr(compute_logits, "__module__", "").startswith("vllm_torchtpu."):
        raise NotImplementedError(
            f"TPU_SAMPLER_VOCAB_PARALLEL_TARGET: {type(model).__name__} "
            "computes its logits in a TPU-specific compute_logits; unset "
            "TPU_SAMPLER_VOCAB_PARALLEL_TARGET for this model."
        )
    owner = None
    for module in model.modules():
        processor = getattr(module, "logits_processor", None)
        head = getattr(module, "lm_head", None)
        if (
            processor is not None
            and head is not None
            and hasattr(processor, "_apply_head")
            and hasattr(head, "shard_indices")
        ):
            owner = module
            break
    if owner is None:
        raise NotImplementedError(
            f"TPU_SAMPLER_VOCAB_PARALLEL_TARGET: {type(model).__name__} has no "
            "module with an lm_head and a standard LogitsProcessor; unset "
            "TPU_SAMPLER_VOCAB_PARALLEL_TARGET for this model."
        )

    processor = cast("LogitsProcessor", owner.logits_processor)
    head = cast("VocabParallelEmbedding", owner.lm_head)
    if getattr(processor, "logits_as_input", False):
        raise NotImplementedError(
            "TPU_SAMPLER_VOCAB_PARALLEL_TARGET does not support "
            "logits_as_input=True; unset TPU_SAMPLER_VOCAB_PARALLEL_TARGET."
        )
    if processor.scale <= 0.0:
        raise NotImplementedError(
            "TPU_SAMPLER_VOCAB_PARALLEL_TARGET requires a positive logit "
            f"scale, got {processor.scale}."
        )
    tp_size = int(getattr(head, "tp_size", 1))
    if dp_lockstep and tp_size > 1:
        raise NotImplementedError(
            "TPU_SAMPLER_VOCAB_PARALLEL_TARGET with expert-parallel data "
            "parallelism and a tensor-parallel LM head is not supported; "
            "unset TPU_SAMPLER_VOCAB_PARALLEL_TARGET or use TP alone."
        )

    shard = head.shard_indices
    start_idx = int(shard.org_vocab_start_index)
    local_vocab_size = int(head.weight.shape[0])
    if hasattr(shard, "org_vocab_end_index"):
        num_org_local = int(shard.org_vocab_end_index - start_idx)
    else:
        num_pad = int(getattr(shard, "num_org_vocab_padding", 0))
        num_org_local = max(local_vocab_size - num_pad, 0)
    org_vocab_size = int(getattr(processor, "org_vocab_size", local_vocab_size * tp_size))

    return VocabParallelTargetHead(
        owner=owner,
        tp_size=tp_size,
        org_vocab_size=org_vocab_size,
        local_vocab_size=local_vocab_size,
        org_vocab_start=torch.tensor(start_idx, dtype=torch.int32, device=device),
        num_org_local=torch.tensor(num_org_local, dtype=torch.int32, device=device),
    )


def step_eligible(
    input_batch: InputBatch, requests: Mapping[str, CachedRequestState]
) -> bool:
    """Whether a step can keep target logits vocab-sharded: no logprobs and no
    structured-output grammar mask."""
    if input_batch.max_num_logprobs is not None:
        return False
    for req_id in input_batch.req_ids:
        if req_id is None:
            continue
        params = requests[req_id].sampling_params
        if params is not None and params.structured_outputs is not None:
            logger.warning_once(
                "TPU_SAMPLER_VOCAB_PARALLEL_TARGET: steps with a "
                "structured-output request fall back to full logits"
            )
            return False
    return True


def log_step_path(is_spec_step: bool, req_ids: Sequence[str | None]) -> None:
    """Log once per path when real served traffic uses vocab-parallel target
    sampling."""
    if all(req_id is None or req_id.startswith("__") for req_id in req_ids):
        return
    if is_spec_step:
        logger.info_once(
            "TPU_SAMPLER_VOCAB_PARALLEL_TARGET: a speculative verify step "
            "sampled directly from vocab-sharded target logits"
        )
    else:
        logger.info_once(
            "TPU_SAMPLER_VOCAB_PARALLEL_TARGET: a non-speculative step "
            "sampled directly from vocab-sharded target logits"
        )


def compute_local_logits(
    head_info: VocabParallelTargetHead,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Compute shard-local logits ``[rows, V_shard]`` with ``soft_cap``,
    ``scale``, and ``-inf`` padding mask applied locally (no TP all-gather)."""
    processor = cast("LogitsProcessor", head_info.owner.logits_processor)
    head = cast("VocabParallelEmbedding", head_info.owner.lm_head)
    logits = processor._apply_head(head, hidden_states, embedding_bias=None)
    if processor.soft_cap is not None:
        logits = torch.tanh(logits / processor.soft_cap) * processor.soft_cap
    if processor.scale != 1.0:
        logits = logits * processor.scale
    width = logits.shape[-1]
    col_idx = torch.arange(width, dtype=torch.int32, device=logits.device)
    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)
    return torch.where(col_idx.unsqueeze(0) < head_info.num_org_local, logits, neg_inf)


def materialize_full_logits_fallback(
    local_logits: torch.Tensor,
    head_info: VocabParallelTargetHead,
) -> torch.Tensor:
    """Defensive fallback reconstructing full ``[rows, org_vocab_size]`` logits
    from ``local_logits`` if a caller ever requires full logits post-forward."""
    if head_info.tp_size > 1:
        full = tensor_model_parallel_all_gather(local_logits, dim=-1)
    else:
        full = local_logits
    return full[..., : head_info.org_vocab_size]


def _tp_all_reduce_sum(x: torch.Tensor, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return x
    return tensor_model_parallel_all_reduce(x)


def _tp_all_gather_ranks(x: torch.Tensor, tp_size: int) -> torch.Tensor:
    """All-gather ``x`` along a leading ``tp_size`` axis: ``[tp_size, *x.shape]``."""
    if tp_size <= 1:
        return x.unsqueeze(0)
    return tensor_model_parallel_all_gather(x, dim=0).view(tp_size, *x.shape)


def vocab_parallel_argmax_tokens(
    local_logits: torch.Tensor,
    org_vocab_start: torch.Tensor,
    num_org_local: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    """Exact vocab-parallel argmax returning ``int32[rows]``, breaking ties in
    favor of the lowest global token ID identically to full-vocab ``argmax``."""
    rows, width = local_logits.shape
    col_idx = torch.arange(width, dtype=torch.int32, device=local_logits.device)
    neg_inf = torch.tensor(
        float("-inf"), dtype=local_logits.dtype, device=local_logits.device
    )
    masked = torch.where(col_idx.unsqueeze(0) < num_org_local, local_logits, neg_inf)
    local_idx = torch.argmax(masked, dim=-1)
    local_max = torch.gather(masked, -1, local_idx.unsqueeze(-1)).squeeze(-1).float()
    local_gid = (local_idx.to(torch.int32) + org_vocab_start).float()
    if tp_size <= 1:
        return local_gid.to(torch.int32)
    pair = torch.stack([local_max, local_gid], dim=-1)  # [rows, 2]
    gathered = _tp_all_gather_ranks(pair, tp_size)  # [tp_size, rows, 2]
    best_rank = torch.argmax(gathered[..., 0], dim=0, keepdim=True)  # [1, rows]
    return (
        torch.gather(gathered[..., 1], 0, best_rank).reshape(rows).to(torch.int32)
    )


def vocab_parallel_apply_top_k_top_p(
    scaled_logits: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    valid_col_mask: torch.Tensor,
    tp_size: int,
    need_top_k: bool = True,
    need_top_p: bool = True,
    radix_bits: int = VP_DEFAULT_RADIX_BITS,
) -> torch.Tensor:
    """Apply exact ``top_k`` then ``top_p`` masking across vocab-sharded
    ``float32[rows, V_shard]`` logits without gathering full logits."""
    eff_radix = radix_bits if radix_bits > 0 else VP_DEFAULT_RADIX_BITS
    neg_inf = torch.full_like(scaled_logits, float("-inf"))
    masked_logits = torch.where(valid_col_mask, scaled_logits, neg_inf)

    if need_top_k:
        k_f32 = top_k.squeeze(-1).to(torch.float32)

        def topk_predicate(threshold: torch.Tensor) -> torch.Tensor:
            neg_threshold = (-threshold).unsqueeze(-1)
            local_gt = torch.sum(
                (masked_logits > neg_threshold).to(torch.int32),
                dim=-1,
                dtype=torch.int32,
            )
            global_gt = _tp_all_reduce_sum(local_gt.to(torch.float32), tp_size)
            return global_gt >= k_f32

        cutoff = -_float32_bsearch(
            masked_logits.shape[:-1],
            topk_predicate,
            masked_logits.device,
            radix_bits=eff_radix,
        )
        topk_masked = torch.where(
            masked_logits >= cutoff.unsqueeze(-1),
            masked_logits,
            torch.full_like(masked_logits, MASKED_LOGIT_VALUE),
        )
        masked_logits = torch.where(top_k > 0, topk_masked, masked_logits)
        masked_logits = torch.where(valid_col_mask, masked_logits, neg_inf)

    if not need_top_p:
        return masked_logits

    # Compute exact shard-local global softmax probabilities via 2-scalar/row gather.
    local_max = torch.amax(masked_logits, dim=-1, keepdim=True)
    safe_local_max = torch.where(
        torch.isfinite(local_max), local_max, torch.zeros_like(local_max)
    )
    local_exp = torch.exp(masked_logits - safe_local_max)
    local_sum = torch.sum(local_exp, dim=-1, keepdim=True)
    ms_gathered = _tp_all_gather_ranks(
        torch.cat([local_max, local_sum], dim=-1), tp_size
    )  # [tp_size, rows, 2]
    global_max = torch.amax(ms_gathered[..., 0:1], dim=0)
    safe_global_max = torch.where(
        torch.isfinite(global_max), global_max, torch.zeros_like(global_max)
    )
    global_sum = torch.sum(
        ms_gathered[..., 1:2] * torch.exp(ms_gathered[..., 0:1] - safe_global_max),
        dim=0,
    )
    local_probs = (
        local_exp
        * torch.exp(safe_local_max - safe_global_max)
        / torch.clamp(global_sum, min=1e-30)
    )

    p_1d = top_p.squeeze(-1).to(torch.float32)
    zero_probs = torch.zeros_like(local_probs)

    def topp_predicate(threshold: torch.Tensor) -> torch.Tensor:
        thresh = threshold.unsqueeze(-1)
        local_mass = torch.sum(
            torch.where(local_probs >= thresh, local_probs, zero_probs),
            dim=-1,
        )
        global_mass = _tp_all_reduce_sum(local_mass, tp_size)
        return global_mass < p_1d

    prob_cutoff = _float32_bsearch(
        local_probs.shape[:-1],
        topp_predicate,
        local_probs.device,
        radix_bits=eff_radix,
    ).unsqueeze(-1)
    topp_masked = torch.where(
        local_probs >= prob_cutoff,
        masked_logits,
        torch.full_like(masked_logits, MASKED_LOGIT_VALUE),
    )
    masked_logits = torch.where(top_p < 1.0, topp_masked, masked_logits)
    return torch.where(valid_col_mask, masked_logits, neg_inf)


def vocab_parallel_categorical_and_draft_probs(
    raw_local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    is_greedy: torch.Tensor,
    draft_token_ids: torch.Tensor,
    u_1d: torch.Tensor,
    org_vocab_start: torch.Tensor,
    num_org_local: torch.Tensor,
    tp_size: int,
    need_top_k: bool = True,
    need_top_p: bool = True,
    radix_bits: int = VP_DEFAULT_RADIX_BITS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample tokens from the (optionally draft-residual) masked categorical
    distribution and compute exact target probabilities of ``draft_token_ids``.

    For rows with ``draft_token_ids[i] < 0`` (such as bonus rows or non-spec
    decode rows), no draft mass is subtracted and ``sampled_tokens[i]`` is
    drawn from the full masked target distribution. For verify rows with
    ``draft_token_ids[i] >= 0``, ``sampled_tokens[i]`` is drawn from the exact
    Leviathan residual ``max(0, p_target - delta_draft)`` (falling back to the
    exact global raw argmax when residual mass is zero or ``is_greedy[i]``).

    Returns:
      ``(sampled_tokens_i32, target_draft_probs_f32, global_raw_argmax_i32)``
      each of shape ``[rows]``.
    """
    rows, width = raw_local_logits.shape
    device = raw_local_logits.device
    if rows == 0:
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
        empty_f32 = torch.empty((0,), dtype=torch.float32, device=device)
        return empty_i32, empty_f32, empty_i32

    col_idx = torch.arange(width, dtype=torch.int32, device=device)
    valid_col_mask = col_idx.unsqueeze(0) < num_org_local
    neg_inf_raw = torch.tensor(
        float("-inf"), dtype=raw_local_logits.dtype, device=device
    )
    clean_raw = torch.where(valid_col_mask, raw_local_logits, neg_inf_raw)

    # 1. Local raw argmax (tie-breaking to lowest global token ID).
    local_raw_idx = torch.argmax(clean_raw, dim=-1)
    local_raw_max = (
        torch.gather(clean_raw, -1, local_raw_idx.unsqueeze(-1)).squeeze(-1).float()
    )
    local_raw_gid = (local_raw_idx.to(torch.int32) + org_vocab_start).float()

    # 2. Temperature scaling + optional distributed top-k / top-p masking.
    scaled_logits = clean_raw.to(torch.float32) / (
        temperatures.to(torch.float32) + TEMPERATURE_EPS
    )
    masked_logits = vocab_parallel_apply_top_k_top_p(
        scaled_logits,
        top_k,
        top_p,
        valid_col_mask,
        tp_size=tp_size,
        need_top_k=need_top_k,
        need_top_p=need_top_p,
        radix_bits=radix_bits,
    )

    # 3. Shard-local shifted exponentials and draft-token local lookup.
    local_m = torch.amax(masked_logits, dim=-1)
    safe_m = torch.where(torch.isfinite(local_m), local_m, torch.zeros_like(local_m))
    local_exp = torch.exp(masked_logits - safe_m.unsqueeze(-1))
    local_s = torch.sum(local_exp, dim=-1)

    draft_i64 = draft_token_ids.to(torch.int64)
    valid_draft = draft_i64 >= 0
    rel_draft = draft_i64 - org_vocab_start.to(torch.int64)
    owns_draft = (
        valid_draft & (rel_draft >= 0) & (rel_draft < num_org_local.to(torch.int64))
    )
    safe_rel_draft = rel_draft.clamp(min=0, max=width - 1)
    gathered_draft_e = torch.gather(
        local_exp, -1, safe_rel_draft.unsqueeze(-1)
    ).squeeze(-1)
    local_draft_e = torch.where(
        owns_draft, gathered_draft_e, torch.zeros_like(gathered_draft_e)
    )

    # 4. Exchange 5 scalars per row across TP ranks.
    stats = torch.stack(
        [local_raw_max, local_raw_gid, local_m, local_s, local_draft_e], dim=-1
    )  # [rows, 5]
    g = _tp_all_gather_ranks(stats, tp_size)  # [tp_size, rows, 5]

    best_raw_rank = torch.argmax(g[..., 0], dim=0, keepdim=True)
    global_raw_argmax = (
        torch.gather(g[..., 1], 0, best_raw_rank).reshape(rows).to(torch.int32)
    )

    rank_m = g[..., 2]
    rank_s = g[..., 3]
    rank_draft_e = g[..., 4]
    global_M = torch.amax(rank_m, dim=0, keepdim=True)
    safe_global_M = torch.where(
        torch.isfinite(global_M), global_M, torch.zeros_like(global_M)
    )
    rank_scale = torch.exp(rank_m - safe_global_M)  # in [0, 1]
    rank_mass = rank_s * rank_scale
    global_Z = torch.sum(rank_mass, dim=0)
    draft_mass = torch.sum(rank_draft_e * rank_scale, dim=0)
    target_draft_probs = draft_mass / torch.clamp(global_Z, min=1e-30)

    rank_rec_s = torch.clamp(rank_s - rank_draft_e, min=0.0)
    rank_rec_mass = rank_rec_s * rank_scale
    global_rec_Z = torch.sum(rank_rec_mass, dim=0)
    has_recovery_mass = global_rec_Z > 0.0

    # 5. Stage-1 cross-rank inverse-CDF: pick winning rank identically on all ranks.
    u_clamped = torch.clamp(
        u_1d.to(torch.float32),
        min=0.0,
        max=1.0 - torch.finfo(torch.float32).eps,
    )
    target_cum = u_clamped * global_rec_Z  # [rows]
    cum_rank_mass = torch.cumsum(rank_rec_mass, dim=0)  # [tp_size, rows]
    rank_ids = torch.arange(tp_size, dtype=torch.int32, device=device).unsqueeze(1)
    last_pos_rank = torch.amax(
        torch.where(rank_rec_mass > 0.0, rank_ids, torch.zeros_like(rank_ids)),
        dim=0,
        keepdim=True,
    )
    rank_above = (cum_rank_mass > target_cum.unsqueeze(0)) | (
        rank_ids == last_pos_rank
    )
    first_rank = torch.amin(
        torch.where(rank_above, rank_ids, torch.full_like(rank_ids, tp_size)),
        dim=0,
    )  # int32[rows]
    prev_rank_cum = torch.where(
        first_rank > 0,
        torch.gather(
            cum_rank_mass,
            0,
            (first_rank - 1).clamp(min=0).to(torch.int64).unsqueeze(0),
        ).reshape(rows),
        torch.zeros_like(target_cum),
    )
    rem_mass = torch.clamp(target_cum - prev_rank_cum, min=0.0)

    # 6. Stage-2 two-level block-128 inverse-CDF inside each shard.
    replacement_e = torch.where(
        owns_draft, torch.zeros_like(gathered_draft_e), gathered_draft_e
    )
    local_rec_exp = local_exp.scatter(
        1, safe_rel_draft.unsqueeze(-1), replacement_e.unsqueeze(-1)
    )
    this_scale = torch.exp(safe_m - safe_global_M.reshape(rows)).unsqueeze(-1)
    local_rec_mass = local_rec_exp * this_scale  # [rows, width], bounded in [0, width]

    pad_cols = (-width) % CANDIDATE_BLOCK
    if pad_cols > 0:
        padded_mass = torch.cat(
            [
                local_rec_mass,
                local_rec_mass.new_zeros((rows, pad_cols)),
            ],
            dim=-1,
        )
    else:
        padded_mass = local_rec_mass
    num_blocks = padded_mass.shape[-1] // CANDIDATE_BLOCK
    blocks = padded_mass.view(rows, num_blocks, CANDIDATE_BLOCK)

    block_sums = torch.sum(blocks, dim=-1)  # [rows, num_blocks]
    block_cdf = torch.cumsum(block_sums, dim=-1)
    block_ids = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    last_pos_block = torch.amax(
        torch.where(block_sums > 0.0, block_ids, torch.zeros_like(block_ids)),
        dim=-1,
        keepdim=True,
    )
    block_above = (block_cdf > rem_mass.unsqueeze(-1)) | (block_ids == last_pos_block)
    win_block = torch.amin(
        torch.where(block_above, block_ids, torch.full_like(block_ids, num_blocks)),
        dim=-1,
    )  # int32[rows]
    prev_block_cdf = torch.where(
        win_block > 0,
        torch.gather(
            block_cdf,
            1,
            (win_block - 1).clamp(min=0).to(torch.int64).unsqueeze(-1),
        ).reshape(rows),
        torch.zeros_like(rem_mass),
    )
    in_block_target = torch.clamp(rem_mass - prev_block_cdf, min=0.0)

    chosen_block = torch.gather(
        blocks,
        1,
        win_block.to(torch.int64).view(rows, 1, 1).expand(rows, 1, CANDIDATE_BLOCK),
    ).squeeze(1)  # [rows, 128]
    lane_cdf = torch.cumsum(chosen_block, dim=-1)
    lane_ids = torch.arange(
        CANDIDATE_BLOCK, dtype=torch.int32, device=device
    ).unsqueeze(0)
    last_pos_lane = torch.amax(
        torch.where(chosen_block > 0.0, lane_ids, torch.zeros_like(lane_ids)),
        dim=-1,
        keepdim=True,
    )
    lane_above = (lane_cdf > in_block_target.unsqueeze(-1)) | (
        lane_ids == last_pos_lane
    )
    win_lane = torch.amin(
        torch.where(
            lane_above, lane_ids, torch.full_like(lane_ids, CANDIDATE_BLOCK)
        ),
        dim=-1,
    )
    local_col = (win_block * CANDIDATE_BLOCK + win_lane).clamp(max=width - 1)
    local_cand_gid = local_col + org_vocab_start  # int32[rows]

    # 7. Exchange 1 candidate token ID per row across TP ranks.
    if tp_size <= 1:
        sampled_gid = local_cand_gid
    else:
        gathered_cands = _tp_all_gather_ranks(
            local_cand_gid.to(torch.float32).unsqueeze(-1), tp_size
        ).squeeze(-1)  # [tp_size, rows]
        sampled_gid = (
            torch.gather(gathered_cands, 0, first_rank.to(torch.int64).unsqueeze(0))
            .reshape(rows)
            .to(torch.int32)
        )

    final_tokens = torch.where(
        is_greedy | ~has_recovery_mass, global_raw_argmax, sampled_gid
    )
    return final_tokens, target_draft_probs, global_raw_argmax


def sample_from_local_logits_impl(
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    u_1d: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    org_vocab_start: torch.Tensor,
    num_org_local: torch.Tensor,
    tp_size: int,
    all_greedy: bool = False,
    need_top_k: bool = True,
    need_top_p: bool = True,
    radix_bits: int = VP_DEFAULT_RADIX_BITS,
) -> torch.Tensor:
    """Sample ``[rows, 1]`` ``int64`` tokens from vocab-sharded logits for
    non-speculative steps or non-verify chunks."""
    if all_greedy:
        tokens = vocab_parallel_argmax_tokens(
            local_logits, org_vocab_start, num_org_local, tp_size
        )
        return tokens.to(torch.int64).unsqueeze(-1)
    rows = local_logits.shape[0]
    is_greedy = temperatures.squeeze(-1) <= SAMPLING_EPS
    no_drafts = torch.full((rows,), -1, dtype=torch.int64, device=local_logits.device)
    tokens, _, _ = vocab_parallel_categorical_and_draft_probs(
        raw_local_logits=local_logits,
        temperatures=temperatures,
        top_k=top_k,
        top_p=top_p,
        is_greedy=is_greedy,
        draft_token_ids=no_drafts,
        u_1d=u_1d,
        org_vocab_start=org_vocab_start,
        num_org_local=num_org_local,
        tp_size=tp_size,
        need_top_k=need_top_k,
        need_top_p=need_top_p,
        radix_bits=radix_bits,
    )
    return tokens.to(torch.int64).unsqueeze(-1)


def spec_sample_verify_vocab_parallel_impl(
    local_logits: torch.Tensor,
    bonus_logits_indices: torch.Tensor,
    target_logits_indices: torch.Tensor,
    req_temperatures: torch.Tensor | None,
    req_top_k: torch.Tensor | None,
    req_top_p: torch.Tensor | None,
    draft_token_ids: torch.Tensor,
    draft_lengths: torch.Tensor,
    segment_ids: torch.Tensor,
    group_indices: torch.Tensor,
    bonus_u: torch.Tensor | None,
    accept_u: torch.Tensor | None,
    recover_u: torch.Tensor | None,
    org_vocab_start: torch.Tensor,
    num_org_local: torch.Tensor,
    tp_size: int,
    max_draft_tokens: int,
    synthetic_conditional_rates: torch.Tensor | None,
    synthetic_mode: bool,
    all_greedy: bool = False,
    need_top_k: bool = True,
    need_top_p: bool = True,
    radix_bits: int = VP_DEFAULT_RADIX_BITS,
    verify_rows: int = 0,
    graph_rng: bool = False,
) -> torch.Tensor:
    """Fused bonus-token sampling + speculative rejection verification on
    vocab-sharded ``local_logits`` ``[padded_logits_len, V_shard]``.

    Supports both ``all_greedy=True`` and ``all_greedy=False``, and both
    ``synthetic_mode=True`` and ``synthetic_mode=False``, with ``bonus_u``,
    ``accept_u``, and ``recover_u`` as 1-D uniforms (drawn in-graph when
    ``graph_rng=True``).
    """
    device = local_logits.device
    batch_size = bonus_logits_indices.shape[0]
    full_target_rows = target_logits_indices.shape[0]

    if all_greedy:
        if graph_rng and synthetic_mode:
            accept_u = torch.rand(
                draft_token_ids.shape, dtype=torch.float32, device=device
            )
        row_argmax = vocab_parallel_argmax_tokens(
            local_logits, org_vocab_start, num_org_local, tp_size
        )
        bonus_token_ids = torch.index_select(row_argmax, 0, bonus_logits_indices)
        target_argmax = torch.index_select(row_argmax, 0, target_logits_indices)
        return _greedy_rejection_sample(
            draft_token_ids=draft_token_ids,
            target_logits_argmax=target_argmax,
            num_draft_tokens=draft_lengths,
            bonus_token_ids=bonus_token_ids,
            segment_ids=segment_ids,
            group_indices=group_indices,
            max_draft_tokens=max_draft_tokens,
            accept_u=accept_u,
            synthetic_conditional_rates=synthetic_conditional_rates,
            synthetic_mode=synthetic_mode,
        )

    assert req_temperatures is not None
    assert req_top_k is not None
    assert req_top_p is not None
    if graph_rng:
        bonus_u = torch.rand((batch_size,), dtype=torch.float32, device=device)
        accept_u = torch.rand(
            draft_token_ids.shape, dtype=torch.float32, device=device
        )
        recover_u = torch.rand((full_target_rows,), dtype=torch.float32, device=device)
    assert bonus_u is not None and accept_u is not None and recover_u is not None

    if verify_rows:
        target_logits_indices = target_logits_indices[:verify_rows]
        draft_token_ids = draft_token_ids[:verify_rows]
        segment_ids = segment_ids[:verify_rows]
        group_indices = group_indices[:verify_rows]
        accept_u = accept_u[:verify_rows]
        recover_u = recover_u[:verify_rows]

    total_tokens = draft_token_ids.shape[0]
    bonus_local = torch.index_select(local_logits, 0, bonus_logits_indices)
    target_local = torch.index_select(local_logits, 0, target_logits_indices)
    combined_local = torch.cat([bonus_local, target_local], dim=0)

    safe_seg = segment_ids.clamp(min=0, max=batch_size - 1)
    verify_temps = req_temperatures[safe_seg]
    verify_top_k = req_top_k[safe_seg]
    verify_top_p = req_top_p[safe_seg]

    combined_temps = torch.cat([req_temperatures, verify_temps], dim=0)
    combined_top_k = torch.cat([req_top_k, verify_top_k], dim=0)
    combined_top_p = torch.cat([req_top_p, verify_top_p], dim=0)
    combined_is_greedy = torch.cat(
        [
            req_temperatures.squeeze(-1) <= SAMPLING_EPS,
            verify_temps.squeeze(-1) == 0,
        ],
        dim=0,
    )
    bonus_no_drafts = torch.full((batch_size,), -1, dtype=torch.int64, device=device)
    combined_drafts = torch.cat(
        [bonus_no_drafts, draft_token_ids.to(torch.int64)], dim=0
    )
    combined_u = torch.cat([bonus_u.reshape(-1), recover_u.reshape(-1)], dim=0)

    combined_tokens, combined_draft_probs, combined_raw_argmax = (
        vocab_parallel_categorical_and_draft_probs(
            raw_local_logits=combined_local,
            temperatures=combined_temps,
            top_k=combined_top_k,
            top_p=combined_top_p,
            is_greedy=combined_is_greedy,
            draft_token_ids=combined_drafts,
            u_1d=combined_u,
            org_vocab_start=org_vocab_start,
            num_org_local=num_org_local,
            tp_size=tp_size,
            need_top_k=need_top_k,
            need_top_p=need_top_p,
            radix_bits=radix_bits,
        )
    )

    bonus_token_ids = combined_tokens[:batch_size]
    recovered_token_ids = combined_tokens[batch_size:]
    target_token_probs = combined_draft_probs[batch_size:]
    target_logits_argmax = combined_raw_argmax[batch_size:]
    verify_is_greedy = combined_is_greedy[batch_size:]

    valid_draft_token_ids = draft_token_ids >= 0
    if synthetic_mode:
        assert synthetic_conditional_rates is not None
        conditional_rates = synthetic_conditional_rates[group_indices.to(torch.int64)]
        accepted = accept_u < conditional_rates
    else:
        accepted = torch.where(
            verify_is_greedy,
            draft_token_ids.to(torch.int32) == target_logits_argmax,
            accept_u < target_token_probs,
        )
    accepted = accepted & valid_draft_token_ids

    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
    match_mask = segment_ids.unsqueeze(0) == batch_indices
    draft_limits = draft_lengths.to(group_indices.dtype).unsqueeze(1)
    valid_slot_mask = torch.any(
        match_mask & (group_indices.unsqueeze(0) < draft_limits), dim=0
    )
    large_value = total_tokens

    if total_tokens > 0:
        rejection_indices = torch.where(
            valid_slot_mask & ~accepted,
            group_indices,
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        masked_rejection_indices = torch.where(
            match_mask,
            rejection_indices.unsqueeze(0),
            torch.tensor(large_value, dtype=torch.int32, device=device),
        )
        first_rejection_idx_per_segment = torch.min(
            masked_rejection_indices, dim=1
        ).values
        first_rejection_idx_broadcast = first_rejection_idx_per_segment[safe_seg]
        before_rejection = valid_slot_mask & (
            group_indices < first_rejection_idx_broadcast
        )
        at_rejection = valid_slot_mask & (
            group_indices == first_rejection_idx_broadcast
        )
        main_tokens = torch.where(
            before_rejection,
            draft_token_ids.to(torch.int32),
            torch.where(
                at_rejection,
                recovered_token_ids,
                torch.tensor(PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=device),
            ),
        )
    else:
        first_rejection_idx_per_segment = torch.full(
            (batch_size,), large_value, dtype=torch.int32, device=device
        )
        main_tokens = torch.tensor([], dtype=torch.int32, device=device)

    all_accepted = first_rejection_idx_per_segment == large_value
    no_draft_tokens = draft_lengths == 0
    should_get_bonus = all_accepted | no_draft_tokens

    selected_tokens = torch.full(
        (batch_size + 1, max_draft_tokens + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )
    seg_i64 = segment_ids.to(torch.int64)
    grp_i64 = group_indices.to(torch.int64)
    scatter_segment_ids = torch.where(
        valid_slot_mask,
        seg_i64,
        torch.full_like(seg_i64, batch_size),
    )
    scatter_group_indices = torch.where(
        valid_slot_mask, grp_i64, torch.zeros_like(grp_i64)
    )
    selected_tokens[scatter_segment_ids, scatter_group_indices] = main_tokens

    accepted_count = torch.where(
        all_accepted,
        draft_lengths,
        first_rejection_idx_per_segment,
    ).to(torch.int64)
    batch_range = torch.arange(batch_size, dtype=torch.int64, device=device)
    bonus_token_at_accepted_count = torch.where(
        should_get_bonus,
        bonus_token_ids.to(torch.int32),
        selected_tokens[batch_range, accepted_count],
    )
    selected_tokens[batch_range, accepted_count] = bonus_token_at_accepted_count
    return selected_tokens[:batch_size]
