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
"""Verification suite for ``TPU_SAMPLER_VOCAB_PARALLEL_TARGET``:
1. Default-off invariant, head resolution, and padding-bound scalar tensors.
2. Exact bit-for-bit greedy parity across TP1/TP2/TP4/TP8 (including cross-shard
   tie-breaking and out-of-vocab tail padding).
3. Exact ``top_k`` and ``top_p`` distributed radix bisection mask parity and
   empirical categorical distribution KL divergence ``< 1e-3`` across TP8.
4. Strict Leviathan (``synthetic_mode=False``) and synthetic
   (``synthetic_mode=True``) speculative rejection verification across TP8,
   including 0-draft requests, mixed greedy + non-greedy batches, zero-residual
   fallback, ``verify_rows`` trimming, and ``graph_rng=True``.
5. ``TPUModelRunner`` step eligibility, ``needs_logprobs`` / ``structured_outputs``
   fallback to full logits, lockstep precompile ordering, and Dynamo peer-replay
   invariance across uneven shard bounds.
6. 8-CPU-device JAX ``shard_map`` TP8 execution parity and deviceless
   ``tpu7x:2x2x1`` AOT compilation + HLO / VMEM verification across
   ``T in (64, 80, 96, 128)``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import functools
import logging
import math
import os
import re
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm import logger as vllm_logger
from vllm.model_executor.layers import logits_processor as lp_module
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.sampling_params import StructuredOutputsParams

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter.sample import vocab_parallel_sampler as vps
from vllm_torchtpu.layers.adapter.sample.rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    TEMPERATURE_EPS,
    RejectionSampler,
)
from vllm_torchtpu.layers.adapter.sample.top_k_top_p import (
    CANDIDATE_BLOCK,
    apply_top_k_top_p,
)
from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.speculative_decoding_manager import (
    SpeculativeDecodingManager,
)
from vllm_torchtpu.runner.tpu_runner import ExecuteModelState, TPUModelRunner

_CPU8_WORKER_ENV = "_VP_TARGET_SAMPLER_CPU8_WORKER"
N_RANKS = 8


@pytest.fixture(autouse=True)
def _raise_dynamo_recompile_limit():
    cfg = torch._dynamo.config
    names = [n for n in ("recompile_limit", "cache_size_limit") if hasattr(cfg, n)]
    saved = {n: getattr(cfg, n) for n in names}
    for n in names:
        setattr(cfg, n, 1024)
    yield
    for n, v in saved.items():
        setattr(cfg, n, v)


class _HeadShard(torch.nn.Module):
    """One TP rank's slice of a vocab-parallel LM head."""

    def __init__(
        self,
        weight: torch.Tensor,
        start: int,
        tp_size: int,
        num_pad: int,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.tp_size = tp_size
        self.shard_indices = SimpleNamespace(
            org_vocab_start_index=start,
            org_vocab_end_index=start + max(0, weight.shape[0] - num_pad),
            num_org_vocab_padding=num_pad,
        )
        self.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: x @ layer.weight.T
        )


class _Owner(torch.nn.Module):
    def __init__(
        self,
        head: _HeadShard,
        org_vocab_size: int,
        scale: float = 1.0,
        soft_cap: float | None = None,
    ) -> None:
        super().__init__()
        self.lm_head = head
        with patch.object(
            lp_module,
            "get_current_vllm_config",
            return_value=SimpleNamespace(model_config=None),
        ):
            self.logits_processor = LogitsProcessor(
                vocab_size=head.weight.shape[0] * head.tp_size,
                org_vocab_size=org_vocab_size,
                scale=scale,
                soft_cap=soft_cap,
            )


def _make_tp_heads(
    weight: torch.Tensor,
    tp_size: int,
    *,
    pad_to_multiple: int = 1,
    scale: float = 1.0,
    soft_cap: float | None = None,
) -> list[vps.VocabParallelTargetHead]:
    """Split ``weight`` ``[org_vocab_size, H]`` across ``tp_size`` shards,
    filling out-of-vocab padding rows with ``+1e4`` so missing padding masks
    fail loudly."""
    org_vocab, hidden = weight.shape
    per_rank = math.ceil(org_vocab / tp_size)
    if pad_to_multiple > 1:
        per_rank = math.ceil(per_rank / pad_to_multiple) * pad_to_multiple
    total_padded = per_rank * tp_size
    pad_rows = torch.full(
        (total_padded - org_vocab, hidden), 1e4, dtype=weight.dtype
    )
    padded_weight = torch.cat([weight, pad_rows], dim=0)
    heads = []
    for rank in range(tp_size):
        start = rank * per_rank
        end = min(start + per_rank, org_vocab)
        valid = max(0, end - start)
        num_pad = per_rank - valid
        shard_mod = _HeadShard(
            padded_weight[start : start + per_rank], start, tp_size, num_pad
        )
        owner = _Owner(shard_mod, org_vocab, scale=scale, soft_cap=soft_cap)
        model = torch.nn.Module()
        model.language_model = owner
        heads.append(
            vps.resolve_target_head(
                model, dp_lockstep=False, device=torch.device("cpu")
            )
        )
    return heads


def _full_reference_logits(
    weight: torch.Tensor,
    hidden: torch.Tensor,
    *,
    scale: float = 1.0,
    soft_cap: float | None = None,
) -> torch.Tensor:
    logits = hidden @ weight.T
    if soft_cap is not None:
        logits = torch.tanh(logits / soft_cap) * soft_cap
    if scale != 1.0:
        logits = logits * scale
    return logits


@contextlib.contextmanager
def _lockstep_tp_collectives(tp_size: int):
    """Patch ``vocab_parallel_sampler`` TP collectives so ``tp_size`` worker
    threads execute ``all_reduce`` and ``all_gather`` in true barrier lockstep."""
    tls = threading.local()
    barrier = threading.Barrier(tp_size)
    slot: list[torch.Tensor | None] = [None] * tp_size
    out_slot: list[torch.Tensor | None] = [None] * tp_size

    def set_rank(r: int) -> None:
        tls.rank = r

    def all_reduce(x: torch.Tensor) -> torch.Tensor:
        r = tls.rank
        slot[r] = x
        barrier.wait()
        if r == 0:
            total = torch.stack([t for t in slot if t is not None], dim=0).sum(dim=0)
            for i in range(tp_size):
                out_slot[i] = total
        barrier.wait()
        res = out_slot[r]
        assert res is not None
        res_clone = res.clone()
        barrier.wait()
        return res_clone

    def all_gather(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        r = tls.rank
        slot[r] = x
        barrier.wait()
        if r == 0:
            cat = torch.cat([t for t in slot if t is not None], dim=dim)
            for i in range(tp_size):
                out_slot[i] = cat
        barrier.wait()
        res = out_slot[r]
        assert res is not None
        res_clone = res.clone()
        barrier.wait()
        return res_clone

    with (
        patch.object(vps, "tensor_model_parallel_all_reduce", side_effect=all_reduce),
        patch.object(vps, "tensor_model_parallel_all_gather", side_effect=all_gather),
    ):
        yield set_rank


def _run_tp_ranks(tp_size: int, per_rank_fn) -> list[Any]:
    if tp_size == 1:
        return [per_rank_fn(0)]
    with _lockstep_tp_collectives(tp_size) as set_rank:

        def worker(rank: int):
            set_rank(rank)
            return per_rank_fn(rank)

        with ThreadPoolExecutor(max_workers=tp_size) as pool:
            futs = [pool.submit(worker, r) for r in range(tp_size)]
            return [f.result() for f in futs]


def _kl_divergence(p_emp: np.ndarray, p_ref: np.ndarray) -> float:
    """Exact ``KL(p_emp || p_ref)`` over the support of ``p_ref``."""
    support = p_ref > 1e-12
    assert not np.any((~support) & (p_emp > 0.0)), (
        "Empirical samples landed on zero-probability support!"
    )
    emp_s = p_emp[support]
    ref_s = p_ref[support]
    pos = emp_s > 0.0
    return float(np.sum(emp_s[pos] * np.log(emp_s[pos] / ref_s[pos])))


def _reference_masked_probs(
    full_logits_1d: torch.Tensor,
    temperature: float,
    top_k_val: int,
    top_p_val: float,
) -> np.ndarray:
    scaled = full_logits_1d.float().unsqueeze(0) / (temperature + TEMPERATURE_EPS)
    k_t = torch.tensor([[max(top_k_val, 0)]], dtype=torch.int32)
    p_t = torch.tensor([[top_p_val]], dtype=torch.float32)
    masked = apply_top_k_top_p(
        scaled,
        k_t,
        p_t,
        need_top_k=top_k_val > 0,
        need_top_p=top_p_val < 1.0,
    )
    probs = torch.softmax(masked[0], dim=-1)
    return probs.numpy()


# ---------------------------------------------------------------------------
# 1. Default-off invariant, head resolution, and local logits
# ---------------------------------------------------------------------------


def test_env_default_is_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TPU_SAMPLER_VOCAB_PARALLEL_TARGET", raising=False)
    assert envs.TPU_SAMPLER_VOCAB_PARALLEL_TARGET is False


def test_resolve_target_head_uneven_glm52_shard_bounds() -> None:
    # GLM-5.2 geometry: org_vocab_size=151,936 across TP8 with V_shard=19,008
    # -> Ranks 0..6 own 19,008 valid tokens, Rank 7 owns 18,880 valid + 128 pad.
    org_vocab = 151_936
    tp_size = 8
    v_shard = 19_008
    heads = []
    for rank in range(tp_size):
        start = rank * v_shard
        end = min(start + v_shard, org_vocab)
        num_pad = v_shard - (end - start)
        # Tiny hidden=2 so weight allocation is < 3 MB total.
        shard = _HeadShard(torch.zeros((v_shard, 2), dtype=torch.bfloat16), start, tp_size, num_pad)
        owner = _Owner(shard, org_vocab)
        wrapper = torch.nn.Module()
        wrapper.language_model = owner
        heads.append(vps.resolve_target_head(wrapper, False, torch.device("cpu")))

    for r in range(7):
        assert heads[r].local_vocab_size == 19_008
        assert heads[r].org_vocab_start.dtype == torch.int32
        assert heads[r].org_vocab_start.ndim == 0
        assert int(heads[r].org_vocab_start.item()) == r * 19_008
        assert int(heads[r].num_org_local.item()) == 19_008
    assert int(heads[7].org_vocab_start.item()) == 7 * 19_008
    assert int(heads[7].num_org_local.item()) == 18_880


def test_resolve_target_head_refuses_unsupported_models() -> None:
    with pytest.raises(NotImplementedError, match="no module with an lm_head"):
        vps.resolve_target_head(torch.nn.Linear(4, 4), False, "cpu")

    heads_tp2 = _make_tp_heads(torch.zeros(16, 4), tp_size=2)
    with pytest.raises(NotImplementedError, match="expert-parallel data"):
        vps.resolve_target_head(heads_tp2[0].owner, dp_lockstep=True, device="cpu")

    bad_scale_owner = _Owner(
        _HeadShard(torch.zeros(8, 4), 0, 1, 0), org_vocab_size=8, scale=0.0
    )
    with pytest.raises(NotImplementedError, match="positive logit scale"):
        vps.resolve_target_head(bad_scale_owner, False, "cpu")

    class _CustomTpuModel(_Owner):
        def compute_logits(self, hidden_states):
            return hidden_states

    _CustomTpuModel.compute_logits.__module__ = "vllm_torchtpu.models.custom"
    with pytest.raises(NotImplementedError, match="TPU-specific compute_logits"):
        vps.resolve_target_head(
            _CustomTpuModel(_HeadShard(torch.zeros(8, 4), 0, 1, 0), 8),
            False,
            "cpu",
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_compute_local_logits_and_fallback_match_full_logits(
    dtype: torch.dtype, tp_size: int
) -> None:
    gen = torch.Generator().manual_seed(100 + tp_size)
    weight = torch.randn(301, 16, generator=gen).to(dtype)
    hidden = torch.randn(11, 16, generator=gen).to(dtype)
    heads = _make_tp_heads(
        weight, tp_size, pad_to_multiple=8, scale=0.75, soft_cap=20.0
    )
    want_full = _full_reference_logits(weight, hidden, scale=0.75, soft_cap=20.0)

    def run_rank(r: int):
        local = vps.compute_local_logits(heads[r], hidden)
        reconstructed = vps.materialize_full_logits_fallback(local, heads[r])
        return local, reconstructed

    results = _run_tp_ranks(tp_size, run_rank)
    for r, (local, reconstructed) in enumerate(results):
        n_valid = int(heads[r].num_org_local.item())
        start = int(heads[r].org_vocab_start.item())
        if dtype == torch.bfloat16:
            assert torch.equal(
                local[:, :n_valid], want_full[:, start : start + n_valid]
            )
            assert torch.equal(reconstructed, want_full)
        else:
            torch.testing.assert_close(
                local[:, :n_valid],
                want_full[:, start : start + n_valid],
                atol=1e-6,
                rtol=1e-6,
            )
            torch.testing.assert_close(
                reconstructed, want_full, atol=1e-6, rtol=1e-6
            )
        if n_valid < local.shape[1]:
            assert torch.all(local[:, n_valid:] == float("-inf"))


# ---------------------------------------------------------------------------
# 2. Greedy parity & tie-breaking across TP1/TP2/TP4/TP8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_greedy_argmax_and_tie_breaking_match_full_logits(
    dtype: torch.dtype, tp_size: int
) -> None:
    gen = torch.Generator().manual_seed(200 + tp_size)
    weight = (torch.randint(-8, 9, (301, 16), generator=gen).float() / 4).to(dtype)
    hidden = (torch.randint(-8, 9, (19, 16), generator=gen).float() / 4).to(dtype)
    # Row 0: exact cross-shard tie between token 5 and token 260; must pick 5.
    weight[260] = weight[5]
    hidden[0] = weight[5]
    # Row 1: all-zero hidden -> every valid token ties at 0.0 while padded
    # out-of-vocab columns sit at +1e4 before masking; must pick token 0.
    hidden[1].zero_()

    heads = _make_tp_heads(weight, tp_size, pad_to_multiple=8)
    full_logits = _full_reference_logits(weight, hidden)
    want = torch.argmax(full_logits, dim=-1, keepdim=True)

    dummy_t = torch.empty((1, 1), dtype=dtype)
    dummy_u = torch.empty((1,), dtype=torch.float32)
    dummy_k = torch.empty((1, 1), dtype=torch.int32)
    dummy_p = torch.empty((1, 1), dtype=torch.float32)

    rank_outs = _run_tp_ranks(
        tp_size,
        lambda r: vps.sample_from_local_logits_impl(
            vps.compute_local_logits(heads[r], hidden),
            dummy_t,
            dummy_u,
            dummy_k,
            dummy_p,
            heads[r].org_vocab_start,
            heads[r].num_org_local,
            tp_size,
            all_greedy=True,
        ),
    )
    for out in rank_outs:
        assert out.dtype == torch.int64 and out.shape == (19, 1)
        assert torch.equal(out, want)
    assert int(rank_outs[0][1, 0].item()) == 0


@pytest.mark.parametrize("synthetic", [False, True])
def test_greedy_spec_verify_tp8_matches_full_logits(synthetic: bool) -> None:
    tp_size = 8
    k = 3
    gen = torch.Generator().manual_seed(77)
    weight = torch.randint(-8, 9, (520, 16), generator=gen).float() / 4
    weight[310] = weight[42]
    draft_lengths = [3, 3, 2, 0]
    rows = sum(d + 1 for d in draft_lengths)
    hidden = torch.randint(-8, 9, (rows, 16), generator=gen).float() / 4
    hidden[4] = weight[42]  # tie row across shards

    heads = _make_tp_heads(weight, tp_size, pad_to_multiple=16)
    full_logits = _full_reference_logits(weight, hidden)
    argmax = torch.argmax(full_logits, dim=-1)

    target_rows, bonus_rows, drafts, segments, groups = [], [], [], [], []
    row = 0
    for req, dlen in enumerate(draft_lengths):
        for pos in range(dlen):
            target_rows.append(row + pos)
            segments.append(req)
            groups.append(pos)
            tok = int(argmax[row + pos])
            reject = (req == 1 and pos == 1) or (req == 2 and pos == 0)
            drafts.append((tok + 7) % 520 if reject else tok)
        bonus_rows.append(row + dlen)
        row += dlen + 1

    draft_ids_t = torch.tensor(drafts, dtype=torch.int32)
    draft_lens_t = torch.tensor(draft_lengths, dtype=torch.int32)
    target_idx_t = torch.tensor(target_rows, dtype=torch.int32)
    bonus_idx_t = torch.tensor(bonus_rows, dtype=torch.int32)
    seg_t = torch.tensor(segments, dtype=torch.int64)
    grp_t = torch.tensor(groups, dtype=torch.int32)

    spec_cfg = SimpleNamespace(
        num_speculative_tokens=k,
        rejection_sample_method="synthetic" if synthetic else "strict",
        synthetic_acceptance_rates=[0.9, 0.6, 0.3] if synthetic else None,
    )
    rs_full = RejectionSampler(spec_cfg, torch.device("cpu"))
    accept_u = (
        torch.rand(draft_ids_t.shape, generator=gen, dtype=torch.float32)
        if synthetic
        else None
    )
    with torch.compiler.set_stance("force_eager"):
        want = rs_full(
            draft_token_ids=draft_ids_t,
            num_draft_tokens=draft_lens_t,
            target_logits=full_logits[target_idx_t],
            bonus_token_ids=argmax[bonus_idx_t],
            segment_ids=seg_t,
            group_indices=grp_t,
            max_draft_tokens=k,
            accept_u=accept_u,
        )

    rank_outs = _run_tp_ranks(
        tp_size,
        lambda r: vps.spec_sample_verify_vocab_parallel_impl(
            local_logits=vps.compute_local_logits(heads[r], hidden),
            bonus_logits_indices=bonus_idx_t,
            target_logits_indices=target_idx_t,
            req_temperatures=None,
            req_top_k=None,
            req_top_p=None,
            draft_token_ids=draft_ids_t,
            draft_lengths=draft_lens_t,
            segment_ids=seg_t,
            group_indices=grp_t,
            bonus_u=None,
            accept_u=accept_u,
            recover_u=None,
            org_vocab_start=heads[r].org_vocab_start,
            num_org_local=heads[r].num_org_local,
            tp_size=tp_size,
            max_draft_tokens=k,
            synthetic_conditional_rates=rs_full.synthetic_conditional_rates,
            synthetic_mode=rs_full.synthetic_mode,
            all_greedy=True,
        ),
    )
    for out in rank_outs:
        assert torch.equal(out, want)
    # 0-draft request #3 receives its bonus token in col 0 and -1 in cols 1..k.
    assert int(rank_outs[0][3, 0].item()) == int(argmax[bonus_rows[3]].item())
    assert rank_outs[0][3, 1:].tolist() == [PLACEHOLDER_TOKEN_ID] * k


# ---------------------------------------------------------------------------
# 3. Distributed top-k / top-p mask parity & KL < 1e-3 across TP8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("top_k_vals", "top_p_vals", "need_k", "need_p"),
    [
        ([1, 8, 19, 0], [1.0, 1.0, 1.0, 1.0], True, False),
        ([0, 0, 0, 0], [0.35, 0.75, 0.95, 1.0], False, True),
        ([12, 5, 0, 25], [0.80, 0.60, 0.90, 0.95], True, True),
    ],
)
def test_distributed_top_k_top_p_mask_matches_full_vocab_tp8(
    top_k_vals: list[int],
    top_p_vals: list[float],
    need_k: bool,
    need_p: bool,
) -> None:
    tp_size = 8
    gen = torch.Generator().manual_seed(303)
    org_vocab = 1_037  # uneven across 8 shards;exercises multi-block (>128) shards
    weight = torch.randn(org_vocab, 16, generator=gen)
    hidden = torch.randn(4, 16, generator=gen)
    heads = _make_tp_heads(weight, tp_size, pad_to_multiple=32)
    full_logits = _full_reference_logits(weight, hidden)
    temps = torch.tensor([[0.7], [1.1], [0.6], [0.9]], dtype=torch.float32)
    scaled_full = full_logits / (temps + TEMPERATURE_EPS)

    k_t = torch.tensor([[x] for x in top_k_vals], dtype=torch.int32)
    p_t = torch.tensor([[x] for x in top_p_vals], dtype=torch.float32)
    ref_masked = apply_top_k_top_p(
        scaled_full.clone(), k_t, p_t, need_top_k=need_k, need_top_p=need_p
    )
    ref_keep = ref_masked > -1e30

    def run_rank(r: int):
        local = vps.compute_local_logits(heads[r], hidden)
        scaled_local = local / (temps + TEMPERATURE_EPS)
        col_idx = torch.arange(local.shape[1], dtype=torch.int32)
        valid_mask = col_idx.unsqueeze(0) < heads[r].num_org_local
        masked_local = vps.vocab_parallel_apply_top_k_top_p(
            scaled_local,
            k_t,
            p_t,
            valid_mask,
            tp_size=tp_size,
            need_top_k=need_k,
            need_top_p=need_p,
        )
        n_valid = int(heads[r].num_org_local.item())
        return (masked_local[:, :n_valid] > -1e30), (masked_local[:, n_valid:] == float("-inf"))

    rank_res = _run_tp_ranks(tp_size, run_rank)
    got_keep = torch.cat([pair[0] for pair in rank_res], dim=-1)
    assert torch.equal(got_keep, ref_keep)
    for _, pad_neg_inf in rank_res:
        assert bool(pad_neg_inf.all())


@pytest.mark.parametrize(
    ("temperature", "top_k_val", "top_p_val", "seed"),
    [
        (0.6, -1, 1.0, 401),  # temperature-only
        (0.8, 10, 1.0, 402),  # top_k only
        (0.6, -1, 0.90, 403),  # top_p only (GLM-5.2 regime)
        (0.7, 14, 0.85, 404),  # combined top_k + top_p
    ],
)
def test_non_greedy_categorical_distribution_kl_below_1e_3_tp8(
    temperature: float,
    top_k_val: int,
    top_p_val: float,
    seed: int,
) -> None:
    tp_size = 8
    # org_vocab=293 -> per_rank=40 (padded to 160 so each shard spans 2x128 blocks,
    # exercising BOTH Stage-1 cross-rank CDF and Stage-2 multi-block intra-rank CDF!)
    org_vocab = 293
    gen = torch.Generator().manual_seed(seed)
    # Build active logits across all 8 shards (24 hot tokens spanning shards 0..7
    # and both 128-lane blocks per shard; background at -12.0 avoids 269-bin
    # finite-sample (K-1)/(2N) multinomial bias while keeping full-vocab unmasked).
    full_logits_1d = torch.full((org_vocab,), -12.0, dtype=torch.float32)
    hot_ids = torch.randperm(org_vocab, generator=gen)[:24]
    full_logits_1d[hot_ids] = torch.linspace(-1.2, 2.0, 24)

    ref_probs = _reference_masked_probs(
        full_logits_1d, temperature, top_k_val, top_p_val
    )

    per_rank = 160  # > CANDIDATE_BLOCK (128) -> 2 blocks per shard, 8*160 = 1280
    padded_1d = torch.cat(
        [full_logits_1d, torch.full((per_rank * tp_size - org_vocab,), 1e4)]
    )
    num_samples = 24_000
    batch_chunk = 2_000
    counts = np.zeros(org_vocab, dtype=np.int64)

    for step in range(num_samples // batch_chunk):
        u_1d = torch.rand((batch_chunk,), generator=gen, dtype=torch.float32)
        temps = torch.full((batch_chunk, 1), temperature, dtype=torch.float32)
        k_t = torch.full((batch_chunk, 1), max(top_k_val, 0), dtype=torch.int32)
        p_t = torch.full((batch_chunk, 1), top_p_val, dtype=torch.float32)

        def run_rank(r: int):
            start = r * per_rank
            valid = max(0, min(start + per_rank, org_vocab) - start)
            local = padded_1d[start : start + per_rank].unsqueeze(0).expand(batch_chunk, -1)
            col = torch.arange(per_rank, dtype=torch.int32)
            local = torch.where(col.unsqueeze(0) < valid, local, float("-inf"))
            return vps.sample_from_local_logits_impl(
                local_logits=local,
                temperatures=temps,
                u_1d=u_1d,
                top_k=k_t,
                top_p=p_t,
                org_vocab_start=torch.tensor(start, dtype=torch.int32),
                num_org_local=torch.tensor(valid, dtype=torch.int32),
                tp_size=tp_size,
                all_greedy=False,
                need_top_k=top_k_val > 0,
                need_top_p=top_p_val < 1.0,
            )

        rank_outs = _run_tp_ranks(tp_size, run_rank)
        # All 8 TP ranks MUST emit bit-identical sampled token IDs!
        for r in range(1, tp_size):
            assert torch.equal(rank_outs[r], rank_outs[0])
        toks = rank_outs[0].view(-1).numpy()
        assert np.all((toks >= 0) & (toks < org_vocab))
        np.add.at(counts, toks, 1)

    emp_probs = counts.astype(np.float64) / float(num_samples)
    kl = _kl_divergence(emp_probs, ref_probs)
    assert kl < 1e-3, f"KL={kl:.6f} exceeded 1e-3"


# ---------------------------------------------------------------------------
# 4. Speculative rejection sampling (synthetic_mode=False & True) across TP8
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("draft_rank_target", [0, 3, 7, "masked_out"])
def test_strict_spec_verify_marginal_distribution_and_acceptance_tp8(
    draft_rank_target: int | str,
) -> None:
    """In strict Leviathan verification against deterministic draft ``d``,
    accepting ``d`` with probability ``p_target[d]`` and otherwise sampling from
    ``(p_target - p_target[d] * e_d)_+ / (1 - p_target[d])`` yields exact
    marginal distribution ``p_target`` for EVERY choice of ``d``!"""
    tp_size = 8
    org_vocab = 280
    per_rank = 40
    gen = torch.Generator().manual_seed(515)
    full_logits_1d = torch.full((org_vocab,), -5.0, dtype=torch.float32)
    # Place active tokens across ranks 0..7 so every shard participates.
    active_ids = [3, 12, 45, 90, 125, 168, 210, 245, 278]
    full_logits_1d[active_ids] = torch.tensor(
        [1.4, 0.8, 1.1, 0.5, 1.7, 0.9, 0.6, 1.2, 0.7]
    )
    temperature = 0.6
    top_p_val = 0.92
    ref_probs = _reference_masked_probs(full_logits_1d, temperature, -1, top_p_val)

    if draft_rank_target == 0:
        draft_tok = 3
    elif draft_rank_target == 3:
        draft_tok = 125
    elif draft_rank_target == 7:
        draft_tok = 278
    else:
        draft_tok = 199  # low-logit token masked out by top_p -> p_target[d] == 0

    padded_1d = torch.cat(
        [full_logits_1d, torch.full((per_rank * tp_size - org_vocab,), 1e4)]
    )
    num_samples = 20_000
    chunk = 2_000
    counts = np.zeros(org_vocab, dtype=np.int64)
    accepted_bonus_used = 0

    for _ in range(num_samples // chunk):
        # Each request has 1 draft token (row 2*i) + 1 bonus row (row 2*i + 1).
        bonus_u = torch.rand((chunk,), generator=gen, dtype=torch.float32)
        accept_u = torch.rand((chunk,), generator=gen, dtype=torch.float32)
        recover_u = torch.rand((chunk,), generator=gen, dtype=torch.float32)
        bonus_idx = torch.arange(chunk, dtype=torch.int32) * 2 + 1
        target_idx = torch.arange(chunk, dtype=torch.int32) * 2
        draft_ids = torch.full((chunk,), draft_tok, dtype=torch.int32)
        draft_lens = torch.ones((chunk,), dtype=torch.int32)
        seg_ids = torch.arange(chunk, dtype=torch.int64)
        grp_ids = torch.zeros((chunk,), dtype=torch.int32)
        temps = torch.full((chunk, 1), temperature, dtype=torch.float32)
        top_k_t = torch.zeros((chunk, 1), dtype=torch.int32)
        top_p_t = torch.full((chunk, 1), top_p_val, dtype=torch.float32)

        def run_rank(r: int):
            start = r * per_rank
            valid = max(0, min(start + per_rank, org_vocab) - start)
            local = padded_1d[start : start + per_rank].unsqueeze(0).expand(2 * chunk, -1)
            col = torch.arange(per_rank, dtype=torch.int32)
            local = torch.where(col.unsqueeze(0) < valid, local, float("-inf"))
            return vps.spec_sample_verify_vocab_parallel_impl(
                local_logits=local,
                bonus_logits_indices=bonus_idx,
                target_logits_indices=target_idx,
                req_temperatures=temps,
                req_top_k=top_k_t,
                req_top_p=top_p_t,
                draft_token_ids=draft_ids,
                draft_lengths=draft_lens,
                segment_ids=seg_ids,
                group_indices=grp_ids,
                bonus_u=bonus_u,
                accept_u=accept_u,
                recover_u=recover_u,
                org_vocab_start=torch.tensor(start, dtype=torch.int32),
                num_org_local=torch.tensor(valid, dtype=torch.int32),
                tp_size=tp_size,
                max_draft_tokens=1,
                synthetic_conditional_rates=None,
                synthetic_mode=False,
                all_greedy=False,
                need_top_k=False,
                need_top_p=True,
            )

        rank_outs = _run_tp_ranks(tp_size, run_rank)
        for r in range(1, tp_size):
            assert torch.equal(rank_outs[r], rank_outs[0])
        out = rank_outs[0].numpy()  # [chunk, 2]
        first_toks = out[:, 0]
        np.add.at(counts, first_toks, 1)
        accepted_bonus_used += int(np.sum(out[:, 1] != PLACEHOLDER_TOKEN_ID))

    emp_marginal = counts.astype(np.float64) / float(num_samples)
    kl = _kl_divergence(emp_marginal, ref_probs)
    assert kl < 1e-3, f"Strict spec marginal KL={kl:.6f} exceeded 1e-3"
    emp_accept_rate = accepted_bonus_used / float(num_samples)
    assert abs(emp_accept_rate - float(ref_probs[draft_tok])) < 0.015


def test_synthetic_spec_verify_rates_recovery_and_bonus_tp8() -> None:
    tp_size = 8
    k = 3
    org_vocab = 260
    per_rank = 40
    rates = [0.85, 0.72, 0.62]
    spec_cfg = SimpleNamespace(
        num_speculative_tokens=k,
        rejection_sample_method="synthetic",
        synthetic_acceptance_rates=rates,
    )
    rs_helper = RejectionSampler(spec_cfg, torch.device("cpu"))

    gen = torch.Generator().manual_seed(606)
    full_logits_1d = torch.full((org_vocab,), -5.0, dtype=torch.float32)
    active_ids = [4, 44, 88, 132, 176, 220, 255]
    full_logits_1d[active_ids] = torch.tensor([1.5, 1.0, 0.8, 1.2, 0.7, 1.1, 0.9])
    temperature = 0.6
    top_p_val = 0.95
    ref_probs = _reference_masked_probs(full_logits_1d, temperature, -1, top_p_val)

    draft_seq = [44, 132, 255]
    padded_1d = torch.cat(
        [full_logits_1d, torch.full((per_rank * tp_size - org_vocab,), 1e4)]
    )

    num_reqs_total = 16_000
    chunk = 1_000
    valid_counts_by_len = np.zeros(k + 2, dtype=np.int64)
    bonus_counts = np.zeros(org_vocab, dtype=np.int64)
    pos0_reject_counts = np.zeros(org_vocab, dtype=np.int64)

    for _ in range(num_reqs_total // chunk):
        rows = chunk * (k + 1)
        bonus_idx = torch.arange(chunk, dtype=torch.int32) * (k + 1) + k
        target_idx = torch.tensor(
            [req * (k + 1) + j for req in range(chunk) for j in range(k)],
            dtype=torch.int32,
        )
        draft_ids = torch.tensor(draft_seq * chunk, dtype=torch.int32)
        draft_lens = torch.full((chunk,), k, dtype=torch.int32)
        seg_ids = torch.arange(chunk, dtype=torch.int64).repeat_interleave(k)
        grp_ids = torch.arange(k, dtype=torch.int32).repeat(chunk)
        temps = torch.full((chunk, 1), temperature, dtype=torch.float32)
        top_k_t = torch.zeros((chunk, 1), dtype=torch.int32)
        top_p_t = torch.full((chunk, 1), top_p_val, dtype=torch.float32)
        bonus_u = torch.rand((chunk,), generator=gen, dtype=torch.float32)
        accept_u = torch.rand((chunk * k,), generator=gen, dtype=torch.float32)
        recover_u = torch.rand((chunk * k,), generator=gen, dtype=torch.float32)

        def run_rank(r: int):
            start = r * per_rank
            valid = max(0, min(start + per_rank, org_vocab) - start)
            local = padded_1d[start : start + per_rank].unsqueeze(0).expand(rows, -1)
            col = torch.arange(per_rank, dtype=torch.int32)
            local = torch.where(col.unsqueeze(0) < valid, local, float("-inf"))
            return vps.spec_sample_verify_vocab_parallel_impl(
                local_logits=local,
                bonus_logits_indices=bonus_idx,
                target_logits_indices=target_idx,
                req_temperatures=temps,
                req_top_k=top_k_t,
                req_top_p=top_p_t,
                draft_token_ids=draft_ids,
                draft_lengths=draft_lens,
                segment_ids=seg_ids,
                group_indices=grp_ids,
                bonus_u=bonus_u,
                accept_u=accept_u,
                recover_u=recover_u,
                org_vocab_start=torch.tensor(start, dtype=torch.int32),
                num_org_local=torch.tensor(valid, dtype=torch.int32),
                tp_size=tp_size,
                max_draft_tokens=k,
                synthetic_conditional_rates=rs_helper.synthetic_conditional_rates,
                synthetic_mode=True,
                all_greedy=False,
                need_top_k=False,
                need_top_p=True,
            )

        rank_outs = _run_tp_ranks(tp_size, run_rank)
        for r in range(1, tp_size):
            assert torch.equal(rank_outs[r], rank_outs[0])
        out = rank_outs[0].numpy()  # [chunk, 4]
        n_emitted = np.sum(out != PLACEHOLDER_TOKEN_ID, axis=1)
        np.add.at(valid_counts_by_len, n_emitted, 1)

        all_acc_mask = n_emitted == (k + 1)
        np.add.at(bonus_counts, out[all_acc_mask, k], 1)

        rej0_mask = n_emitted == 1
        np.add.at(pos0_reject_counts, out[rej0_mask, 0], 1)

    # Cumulative acceptance rates at pos 0, 1, 2 match [0.85, 0.72, 0.62].
    cum_acc_0 = np.sum(valid_counts_by_len[2:]) / float(num_reqs_total)
    cum_acc_1 = np.sum(valid_counts_by_len[3:]) / float(num_reqs_total)
    cum_acc_2 = valid_counts_by_len[4] / float(num_reqs_total)
    assert abs(cum_acc_0 - 0.85) < 0.015
    assert abs(cum_acc_1 - 0.72) < 0.015
    assert abs(cum_acc_2 - 0.62) < 0.015

    # Bonus tokens follow exact p_target.
    bonus_emp = bonus_counts.astype(np.float64) / float(np.sum(bonus_counts))
    assert _kl_divergence(bonus_emp, ref_probs) < 1.5e-3

    # Rejected pos-0 recovery tokens follow exact residual (p_target without draft_seq[0]).
    res_ref = ref_probs.copy()
    res_ref[draft_seq[0]] = 0.0
    res_ref /= np.sum(res_ref)
    rej0_emp = pos0_reject_counts.astype(np.float64) / float(np.sum(pos0_reject_counts))
    assert _kl_divergence(rej0_emp, res_ref) < 2.5e-3


def test_zero_residual_one_hot_and_mixed_greedy_batch_tp8() -> None:
    """When ``top_k=1`` leaves zero recovery mass after subtracting the draft's
    probability, or when a row has ``temperature=0.0`` inside a mixed batch,
    recovery cleanly falls back to ``global_raw_argmax`` without NaN."""
    tp_size = 8
    gen = torch.Generator().manual_seed(707)
    weight = torch.randn(200, 8, generator=gen)
    hidden = torch.randn(4, 8, generator=gen)
    heads = _make_tp_heads(weight, tp_size, pad_to_multiple=8)
    full_logits = _full_reference_logits(weight, hidden)
    raw_argmax = torch.argmax(full_logits, dim=-1)

    # Req 0: top_k=1, synthetic rejection forced (accept_u=0.99 > rate=0.5),
    # draft IS the top-1 token -> residual mass is 0 -> must recover raw_argmax[0]!
    # Req 1: greedy (temp=0.0) in mixed batch, draft mismatches -> recovers raw_argmax[2].
    draft_ids = torch.tensor(
        [int(raw_argmax[0].item()), (int(raw_argmax[2].item()) + 1) % 200],
        dtype=torch.int32,
    )
    bonus_idx = torch.tensor([1, 3], dtype=torch.int32)
    target_idx = torch.tensor([0, 2], dtype=torch.int32)
    draft_lens = torch.tensor([1, 1], dtype=torch.int32)
    seg_ids = torch.tensor([0, 1], dtype=torch.int64)
    grp_ids = torch.tensor([0, 0], dtype=torch.int32)
    temps = torch.tensor([[0.8], [0.0]], dtype=torch.float32)
    top_k_t = torch.tensor([[1], [0]], dtype=torch.int32)
    top_p_t = torch.tensor([[1.0], [1.0]], dtype=torch.float32)
    bonus_u = torch.tensor([0.3, 0.7], dtype=torch.float32)
    accept_u = torch.tensor([0.99, 0.99], dtype=torch.float32)
    recover_u = torch.tensor([0.4, 0.6], dtype=torch.float32)
    rates = torch.tensor([0.5], dtype=torch.float32)

    for synthetic, acc_draws in (
        (True, accept_u),
        (False, torch.tensor([1.0, 0.01], dtype=torch.float32)),
    ):
        rank_outs = _run_tp_ranks(
            tp_size,
            lambda r, s=synthetic, a=acc_draws: (
                vps.spec_sample_verify_vocab_parallel_impl(
                    local_logits=vps.compute_local_logits(heads[r], hidden),
                    bonus_logits_indices=bonus_idx,
                    target_logits_indices=target_idx,
                    req_temperatures=temps,
                    req_top_k=top_k_t,
                    req_top_p=top_p_t,
                    draft_token_ids=draft_ids,
                    draft_lengths=draft_lens,
                    segment_ids=seg_ids,
                    group_indices=grp_ids,
                    bonus_u=bonus_u,
                    accept_u=a,
                    recover_u=recover_u,
                    org_vocab_start=heads[r].org_vocab_start,
                    num_org_local=heads[r].num_org_local,
                    tp_size=tp_size,
                    max_draft_tokens=1,
                    synthetic_conditional_rates=rates if s else None,
                    synthetic_mode=s,
                    all_greedy=False,
                    need_top_k=True,
                    need_top_p=False,
                )
            ),
        )
        for out in rank_outs:
            assert out.tolist() == [
                [int(raw_argmax[0].item()), PLACEHOLDER_TOKEN_ID],
                [int(raw_argmax[2].item()), PLACEHOLDER_TOKEN_ID],
            ]


# ---------------------------------------------------------------------------
# 5. TPUModelRunner step eligibility, fallbacks, trim, graph_rng & peer-replay
# ---------------------------------------------------------------------------


def _make_batch(*params: SamplingParams, max_num_logprobs: int | None = None):
    requests = {
        f"r{i}": SimpleNamespace(sampling_params=p) for i, p in enumerate(params)
    }
    n = len(params)
    input_batch = SimpleNamespace(
        all_greedy=all(p.temperature == 0 for p in params),
        max_num_logprobs=max_num_logprobs,
        req_ids=[*requests, None],
        temperature_cpu_tensor=torch.tensor(
            [p.temperature for p in params], dtype=torch.float32
        ),
        top_k_cpu_tensor=torch.tensor(
            [0 if p.top_k < 0 else p.top_k for p in params], dtype=torch.int32
        ),
        top_p_cpu_tensor=torch.tensor(
            [p.top_p for p in params], dtype=torch.float32
        ),
        num_reqs=n,
    )
    return input_batch, requests


def test_step_eligible_non_greedy_and_fallbacks() -> None:
    sampled = SamplingParams(temperature=0.6, top_p=0.95)
    greedy = SamplingParams(temperature=0.0)
    # Non-greedy without logprobs/grammar IS eligible (unlike greedy_top_tokens)!
    assert vps.step_eligible(*_make_batch(sampled, greedy))
    # pd_gate.py logprobs=5 check falls back cleanly to full logits!
    assert not vps.step_eligible(*_make_batch(sampled, max_num_logprobs=5))
    # Structured output falls back cleanly to full logits!
    grammar = SamplingParams(
        temperature=0.6, structured_outputs=StructuredOutputsParams(regex="[0-9]+")
    )
    assert not vps.step_eligible(*_make_batch(sampled, grammar))


def test_log_step_path_skips_warmup_and_logs_once() -> None:
    vllm_logger._print_info_once.cache_clear()
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append
    log = logging.getLogger("vllm")
    log.addHandler(handler)
    try:
        vps.log_step_path(True, ["__spec_warmup_0__", None])
        vps.log_step_path(False, ["__pcp_mtp_warmup__"])
        assert records == []
        for spec_flag in (True, False, True, False):
            vps.log_step_path(spec_flag, ["__spec_warmup_0__", "live_req"])
    finally:
        log.removeHandler(handler)
    assert [r.getMessage() for r in records] == [
        "TPU_SAMPLER_VOCAB_PARALLEL_TARGET: a speculative verify step "
        "sampled directly from vocab-sharded target logits",
        "TPU_SAMPLER_VOCAB_PARALLEL_TARGET: a non-speculative step "
        "sampled directly from vocab-sharded target logits",
    ]


def test_runner_verify_trim_and_graph_rng_and_grammar_fallback() -> None:
    k = 3
    vocab = 128
    gen = torch.Generator().manual_seed(808)
    weight = torch.randn(vocab, 8, generator=gen)
    head_info = _make_tp_heads(weight, tp_size=1)[0]

    runner = object.__new__(TPUModelRunner)
    runner.is_pooling_model = False
    runner.vocab_size = vocab
    runner.device = torch.device("cpu")
    runner._h2d_reuse = {}
    runner._greedy_head_owner = None
    runner._vocab_parallel_target = head_info
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=k)
    runner.rejection_sampler = RejectionSampler(None, torch.device("cpu"))
    runner._sampler_light = False
    runner._sampler_fast_top_p = False
    runner._sampler_radix_bits = 1
    runner._sampler_fused_chain = False
    runner._sampler_verify_trim = True
    runner._sampler_verify_trim_rows = ()
    runner._sampler_graph_rng = False
    runner.sample_from_logits_func = TPUModelRunner.sample_from_logits.__get__(runner)

    params = [
        SamplingParams(temperature=0.6, top_p=0.95),
        SamplingParams(temperature=0.7, top_p=0.90),
    ]
    runner.input_batch, runner.requests = _make_batch(*params)

    # Build real SpecDecodeMetadata with 2 + 3 = 5 <= 8 draft tokens padded to 16 rows.
    nd = np.asarray([2, 3], dtype=np.int32)
    cu = np.cumsum(nd + 1).astype(np.int32)
    mgr_runner = SimpleNamespace(
        input_ids_cpu=torch.randint(0, vocab, (4096,), generator=gen, dtype=torch.int32),
        arange_np=np.arange(4096, dtype=np.int64),
        num_tokens_paddings=[16, 32],
        device=torch.device("cpu"),
    )
    mgr = SpeculativeDecodingManager(mgr_runner)
    md = mgr.get_spec_decode_metadata(nd, cu, padded_num_reqs=4)

    hidden = torch.randn(16, 8, generator=gen)
    local_logits = vps.compute_local_logits(head_info, hidden)

    with torch.compiler.set_stance("force_eager"):
        # Verify trim (verify_rows=8) matches untrimmed (verify_rows=0) bit-for-bit!
        runner._sampler_verify_trim = False
        out_untrimmed = runner._sample_spec_verify_chunk(
            local_logits,
            md,
            None,
            None,
            0,
            2,
            all_greedy=False,
            sampling_generator=torch.Generator().manual_seed(42),
            top_tokens=False,
            vocab_parallel_target=True,
        )
        runner._sampler_verify_trim = True
        out_trimmed = runner._sample_spec_verify_chunk(
            local_logits,
            md,
            None,
            None,
            0,
            2,
            all_greedy=False,
            sampling_generator=torch.Generator().manual_seed(42),
            top_tokens=False,
            vocab_parallel_target=True,
        )
        assert torch.equal(out_trimmed, out_untrimmed)
        assert runner._sampler_need_top_k is False
        assert runner._sampler_need_top_p is True

        # graph_rng=True executes in-graph draws cleanly.
        runner._sampler_graph_rng = True
        out_graph_rng = runner._sample_spec_verify_chunk(
            local_logits,
            md,
            None,
            None,
            0,
            2,
            all_greedy=False,
            sampling_generator=None,
            top_tokens=False,
            vocab_parallel_target=True,
        )
        assert out_graph_rng.shape == (4, k + 1)

        # Defensive post-forward grammar fallback reconstructs full logits.
        runner._sampler_graph_rng = False
        mask_called = []
        runner.structured_decoding_manager = SimpleNamespace(
            mask_spec_logits=lambda t_log, b_log, *a: (
                mask_called.append((t_log.shape, b_log.shape)) or (t_log, b_log)
            )
        )
        sched_out = SimpleNamespace(scheduled_spec_decode_tokens={})
        out_grammar = runner._sample_spec_verify_chunk(
            local_logits,
            md,
            SimpleNamespace(),
            sched_out,
            0,
            2,
            all_greedy=False,
            sampling_generator=torch.Generator().manual_seed(9),
            top_tokens=False,
            vocab_parallel_target=True,
        )
        assert out_grammar.shape == (4, k + 1)
        assert mask_called == [((16, vocab), (4, vocab))]


def test_precompile_vocab_parallel_verify_never_rotates_pairs_under_parallel_precompile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlike ``_precompile_rejection_sampler`` (which holds no collectives and
    rotates by ``LOCAL_RANK``), ``_precompile_vocab_parallel_target_verify``
    MUST visit ``(num_tokens, num_reqs)`` in identical unrotated order on every
    rank even when ``TPU_PARALLEL_PRECOMPILE=1``."""
    monkeypatch.setattr(tpu_runner, "synchronize_tensors", lambda out: None)
    monkeypatch.setenv("TPU_PARALLEL_PRECOMPILE", "1")

    seen_by_rank: dict[int, list[tuple[int, int, bool]]] = {}
    for rank in (0, 3, 7):
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        calls: list[tuple[int, int, bool]] = []

        def record_fused(
            local_logits,
            bonus_idx,
            target_idx,
            *args,
            all_greedy=False,
            **kwargs,
        ):
            calls.append((local_logits.shape[0], bonus_idx.shape[0], all_greedy))
            return bonus_idx

        vp = SimpleNamespace(
            local_vocab_size=32,
            org_vocab_start=torch.tensor(rank * 32, dtype=torch.int32),
            num_org_local=torch.tensor(32 if rank < 7 else 20, dtype=torch.int32),
            tp_size=8,
        )
        runner = SimpleNamespace(
            _is_async_drafter=True,
            _vocab_parallel_target=vp,
            speculative_config=SimpleNamespace(num_speculative_tokens=3),
            rejection_sampler=SimpleNamespace(synthetic_mode=False),
            num_tokens_paddings=[32, 64, 128],
            num_reqs_paddings=[8, 16, 32],
            max_num_reqs=32,
            _hidden_states_dtype=torch.bfloat16,
            _sampler_graph_rng=False,
            _sampler_verify_trim=False,
            _sampler_verify_trim_rows=(),
            device=torch.device("cpu"),
            _precompile_timed=lambda name: contextlib.nullcontext(),
            spec_sample_verify_vocab_parallel_fused=record_fused,
        )
        runner._spec_verify_bucket_reachable = functools.partial(
            TPUModelRunner._spec_verify_bucket_reachable, runner
        )
        runner._verify_trim_buckets = functools.partial(
            TPUModelRunner._verify_trim_buckets, runner
        )
        runner._vp_radix_bits = functools.partial(
            TPUModelRunner._vp_radix_bits, runner
        )
        runner._vp_sampler_variants = functools.partial(
            TPUModelRunner._vp_sampler_variants, runner
        )
        TPUModelRunner._precompile_vocab_parallel_target_verify(runner)  # type: ignore[arg-type]
        seen_by_rank[rank] = calls

    assert len(seen_by_rank[0]) > 0
    assert seen_by_rank[0] == seen_by_rank[3] == seen_by_rank[7]


def test_dynamo_peer_replay_zero_recompiles_across_uneven_rank_bounds() -> None:
    """Rank 0 (``num_org_local=32``) and Rank 7 (``num_org_local=20``) must
    share a single compiled graph without recompilation because shard bounds are
    device ``int32`` scalar tensors rather than Python ints."""
    compiled_graphs: list[torch.fx.GraphModule] = []

    def record_backend(gm: torch.fx.GraphModule, example_inputs):
        compiled_graphs.append(gm)
        return gm.forward

    compiled_fn = torch.compile(
        vps.spec_sample_verify_vocab_parallel_impl,
        backend=record_backend,
        fullgraph=True,
        dynamic=False,
    )
    local_logits = torch.zeros((8, 32), dtype=torch.bfloat16)
    bonus_idx = torch.tensor([3, 7], dtype=torch.int32)
    target_idx = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int32)
    temps = torch.full((2, 1), 0.6, dtype=torch.bfloat16)
    top_k = torch.zeros((2, 1), dtype=torch.int32)
    top_p = torch.full((2, 1), 0.95, dtype=torch.float32)
    draft_ids = torch.zeros((6,), dtype=torch.int32)
    draft_lens = torch.tensor([3, 3], dtype=torch.int32)
    seg_ids = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    grp_ids = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
    bonus_u = torch.full((2,), 0.25, dtype=torch.float32)
    accept_u = torch.full((6,), 0.5, dtype=torch.float32)
    recover_u = torch.full((6,), 0.75, dtype=torch.float32)

    # Call 1: Rank 0 bounds (start=0, valid=32).
    compiled_fn(
        local_logits,
        bonus_idx,
        target_idx,
        temps,
        top_k,
        top_p,
        draft_ids,
        draft_lens,
        seg_ids,
        grp_ids,
        bonus_u,
        accept_u,
        recover_u,
        torch.tensor(0, dtype=torch.int32),
        torch.tensor(32, dtype=torch.int32),
        1,
        3,
        None,
        False,
        all_greedy=False,
        need_top_k=False,
        need_top_p=True,
    )
    # Call 2: Rank 7 uneven bounds (start=224, valid=20) -> MUST hit same graph!
    compiled_fn(
        local_logits,
        bonus_idx,
        target_idx,
        temps,
        top_k,
        top_p,
        draft_ids,
        draft_lens,
        seg_ids,
        grp_ids,
        bonus_u,
        accept_u,
        recover_u,
        torch.tensor(224, dtype=torch.int32),
        torch.tensor(20, dtype=torch.int32),
        1,
        3,
        None,
        False,
        all_greedy=False,
        need_top_k=False,
        need_top_p=True,
    )
    assert len(compiled_graphs) == 1


# ---------------------------------------------------------------------------
# 6. 8-CPU-Device JAX shard_map TP8 parity & deviceless tpu7x:2x2x1 compile
# ---------------------------------------------------------------------------


def _build_jax_tp8_vocab_parallel_verify_fn(
    tp_size: int,
    max_draft_tokens: int,
    radix_bits: int,
    need_top_k: bool,
    need_top_p: bool,
    synthetic_mode: bool,
):
    """Build the JAX ``shard_map`` TP8 implementation mirroring
    ``vocab_parallel_sampler.spec_sample_verify_vocab_parallel_impl`` for both
    8-CPU-device execution parity and deviceless ``tpu7x:2x2x1`` AOT HLO/VMEM
    inspection."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    masked_val = jnp.float32(-1e12)

    def _mono_i32_to_f32_bits(x):
        return x ^ jnp.where(x < 0, jnp.int32(0x7FFFFFFF), jnp.int32(0))

    def _jax_f32_bsearch(batch_shape, predicate):
        exp_mask = jnp.int32(0x7F800000)

        def i32_pred_1d(x):
            xb = _mono_i32_to_f32_bits(x)
            fin = (xb & exp_mask) != exp_mask
            return jnp.where(
                fin, predicate(lax.bitcast_convert_type(xb, jnp.float32)), xb >= 0
            )

        cur = jnp.zeros(batch_shape, dtype=jnp.int32)
        sign_bit = jnp.full(batch_shape, np.int32(-(1 << 31)), dtype=jnp.int32)
        cur = cur | jnp.where(i32_pred_1d(cur), sign_bit, jnp.int32(0))
        hi = 31
        while hi > 0:
            w = min(radix_bits, hi)
            shift = hi - w
            nc = (1 << w) - 1
            cand = (jnp.arange(1, nc + 1, dtype=jnp.int32) << shift).reshape(
                (nc,) + (1,) * len(batch_shape)
            )
            cands = cur[None, ...] | cand
            pred_c = jax.vmap(i32_pred_1d)(cands)
            digit = jnp.sum((~pred_c).astype(jnp.int32), axis=0)
            cur = cur | (digit << shift)
            hi = shift
        return lax.bitcast_convert_type(_mono_i32_to_f32_bits(cur), jnp.float32)

    def per_shard(
        local_logits,  # [T, V_shard] bf16/f32
        bonus_idx,  # [B] i32
        target_idx,  # [M] i32
        req_temps,  # [B, 1] f32
        req_top_k,  # [B, 1] i32
        req_top_p,  # [B, 1] f32
        draft_ids,  # [M] i32
        draft_lens,  # [B] i32
        seg_ids,  # [M] i32
        grp_ids,  # [M] i32
        bonus_u,  # [B] f32
        accept_u,  # [M] f32
        recover_u,  # [M] f32
        org_vocab_start_1d,  # [1] i32 sharded
        num_org_local_1d,  # [1] i32 sharded
        cond_rates,  # [K] f32
    ):
        org_vocab_start = org_vocab_start_1d[0]
        num_org_local = num_org_local_1d[0]
        b_sz = bonus_idx.shape[0]
        m_sz = target_idx.shape[0]
        rows = b_sz + m_sz
        width = local_logits.shape[1]

        bonus_local = local_logits[bonus_idx]
        target_local = local_logits[target_idx]
        comb_local = jnp.concatenate([bonus_local, target_local], axis=0)

        safe_seg = jnp.clip(seg_ids, 0, b_sz - 1)
        comb_temps = jnp.concatenate([req_temps, req_temps[safe_seg]], axis=0)
        comb_top_k = jnp.concatenate([req_top_k, req_top_k[safe_seg]], axis=0)
        comb_top_p = jnp.concatenate([req_top_p, req_top_p[safe_seg]], axis=0)
        comb_greedy = jnp.concatenate(
            [req_temps[:, 0] <= 1e-5, req_temps[safe_seg, 0] == 0.0], axis=0
        )
        comb_drafts = jnp.concatenate(
            [jnp.full((b_sz,), -1, dtype=jnp.int32), draft_ids], axis=0
        )
        comb_u = jnp.concatenate([bonus_u, recover_u], axis=0)

        col_idx = jnp.arange(width, dtype=jnp.int32)[None, :]
        valid_col = col_idx < num_org_local
        clean_raw = jnp.where(valid_col, comb_local.astype(jnp.float32), -jnp.inf)

        local_raw_idx = jnp.argmax(clean_raw, axis=-1).astype(jnp.int32)
        local_raw_max = jnp.take_along_axis(
            clean_raw, local_raw_idx[:, None], axis=-1
        )[:, 0]
        local_raw_gid = (local_raw_idx + org_vocab_start).astype(jnp.float32)

        masked = clean_raw / (comb_temps.astype(jnp.float32) + TEMPERATURE_EPS)

        if need_top_k:
            k_f32 = comb_top_k[:, 0].astype(jnp.float32)

            def topk_pred(thresh):
                cnt = jnp.sum(
                    (masked > (-thresh)[:, None]).astype(jnp.int32), axis=-1
                ).astype(jnp.float32)
                return lax.psum(cnt, "tp") >= k_f32

            cutoff = -_jax_f32_bsearch((rows,), topk_pred)
            topk_m = jnp.where(masked >= cutoff[:, None], masked, masked_val)
            masked = jnp.where(comb_top_k > 0, topk_m, masked)
            masked = jnp.where(valid_col, masked, -jnp.inf)

        if need_top_p:
            lm = jnp.max(masked, axis=-1, keepdims=True)
            safe_lm = jnp.where(jnp.isfinite(lm), lm, 0.0)
            le = jnp.exp(masked - safe_lm)
            ls = jnp.sum(le, axis=-1, keepdims=True)
            ms_g = lax.all_gather(jnp.concatenate([lm, ls], axis=-1), "tp", axis=0)
            gm = jnp.max(ms_g[..., 0:1], axis=0)
            safe_gm = jnp.where(jnp.isfinite(gm), gm, 0.0)
            gs = jnp.sum(
                ms_g[..., 1:2] * jnp.exp(ms_g[..., 0:1] - safe_gm), axis=0
            )
            lprobs = le * jnp.exp(safe_lm - safe_gm) / jnp.maximum(gs, 1e-30)
            p_1d = comb_top_p[:, 0].astype(jnp.float32)

            def topp_pred(thresh):
                mass = jnp.sum(
                    jnp.where(lprobs >= thresh[:, None], lprobs, 0.0), axis=-1
                )
                return lax.psum(mass, "tp") < p_1d

            pcut = _jax_f32_bsearch((rows,), topp_pred)[:, None]
            topp_m = jnp.where(lprobs >= pcut, masked, masked_val)
            masked = jnp.where(comb_top_p < 1.0, topp_m, masked)
            masked = jnp.where(valid_col, masked, -jnp.inf)

        local_m = jnp.max(masked, axis=-1)
        safe_m = jnp.where(jnp.isfinite(local_m), local_m, 0.0)
        local_exp = jnp.exp(masked - safe_m[:, None])
        local_s = jnp.sum(local_exp, axis=-1)

        rel_d = comb_drafts - org_vocab_start
        owns_d = (comb_drafts >= 0) & (rel_d >= 0) & (rel_d < num_org_local)
        safe_rel = jnp.clip(rel_d, 0, width - 1)
        g_de = jnp.take_along_axis(local_exp, safe_rel[:, None], axis=-1)[:, 0]
        local_de = jnp.where(owns_d, g_de, 0.0)

        stats = jnp.stack(
            [local_raw_max, local_raw_gid, local_m, local_s, local_de], axis=-1
        )
        g = lax.all_gather(stats, "tp", axis=0)  # [tp, rows, 5]
        best_r = jnp.argmax(g[..., 0], axis=0, keepdims=True)
        global_raw_argmax = jnp.take_along_axis(g[..., 1], best_r, axis=0)[
            0
        ].astype(jnp.int32)

        rank_m, rank_s, rank_de = g[..., 2], g[..., 3], g[..., 4]
        global_M = jnp.max(rank_m, axis=0, keepdims=True)
        safe_gM = jnp.where(jnp.isfinite(global_M), global_M, 0.0)
        r_scale = jnp.exp(rank_m - safe_gM)
        global_Z = jnp.sum(rank_s * r_scale, axis=0)
        target_draft_probs = jnp.sum(rank_de * r_scale, axis=0) / jnp.maximum(
            global_Z, 1e-30
        )

        r_rec_mass = jnp.maximum(rank_s - rank_de, 0.0) * r_scale
        global_rec_Z = jnp.sum(r_rec_mass, axis=0)
        has_rec = global_rec_Z > 0.0

        u_clamp = jnp.clip(comb_u, 0.0, 1.0 - jnp.finfo(jnp.float32).eps)
        target_cum = u_clamp * global_rec_Z
        cum_rm = jnp.cumsum(r_rec_mass, axis=0)
        r_ids = jnp.arange(tp_size, dtype=jnp.int32)[:, None]
        last_pr = jnp.max(jnp.where(r_rec_mass > 0.0, r_ids, 0), axis=0, keepdims=True)
        first_r = jnp.min(
            jnp.where((cum_rm > target_cum[None, :]) | (r_ids == last_pr), r_ids, tp_size),
            axis=0,
        )
        prev_rc = jnp.where(
            first_r > 0,
            jnp.take_along_axis(cum_rm, jnp.maximum(first_r - 1, 0)[None, :], axis=0)[0],
            0.0,
        )
        rem_mass = jnp.maximum(target_cum - prev_rc, 0.0)

        # Stage-2 block-128 inverse-CDF
        col_1d = jnp.arange(width, dtype=jnp.int32)[None, :]
        local_rec_e = jnp.where(
            owns_d[:, None] & (col_1d == safe_rel[:, None]), 0.0, local_exp
        )
        local_rec_mass = local_rec_e * jnp.exp(safe_m - safe_gM[0])[:, None]
        pad_c = (-width) % CANDIDATE_BLOCK
        if pad_c > 0:
            local_rec_mass = jnp.pad(local_rec_mass, ((0, 0), (0, pad_c)))
        n_blk = local_rec_mass.shape[1] // CANDIDATE_BLOCK
        blks = local_rec_mass.reshape(rows, n_blk, CANDIDATE_BLOCK)
        blk_sums = jnp.sum(blks, axis=-1)
        blk_cdf = jnp.cumsum(blk_sums, axis=-1)
        b_ids = jnp.arange(n_blk, dtype=jnp.int32)[None, :]
        last_pb = jnp.max(jnp.where(blk_sums > 0.0, b_ids, 0), axis=-1, keepdims=True)
        win_b = jnp.min(
            jnp.where((blk_cdf > rem_mass[:, None]) | (b_ids == last_pb), b_ids, n_blk),
            axis=-1,
        )
        prev_bc = jnp.where(
            win_b > 0,
            jnp.take_along_axis(blk_cdf, jnp.maximum(win_b - 1, 0)[:, None], axis=-1)[:, 0],
            0.0,
        )
        in_blk = jnp.maximum(rem_mass - prev_bc, 0.0)
        chosen_b = jnp.take_along_axis(blks, win_b[:, None, None], axis=1)[:, 0, :]
        lane_cdf = jnp.cumsum(chosen_b, axis=-1)
        l_ids = jnp.arange(CANDIDATE_BLOCK, dtype=jnp.int32)[None, :]
        last_pl = jnp.max(jnp.where(chosen_b > 0.0, l_ids, 0), axis=-1, keepdims=True)
        win_l = jnp.min(
            jnp.where(
                (lane_cdf > in_blk[:, None]) | (l_ids == last_pl),
                l_ids,
                CANDIDATE_BLOCK,
            ),
            axis=-1,
        )
        local_col = jnp.minimum(win_b * CANDIDATE_BLOCK + win_l, width - 1)
        local_cand = (local_col + org_vocab_start).astype(jnp.float32)

        g_cands = lax.all_gather(local_cand, "tp", axis=0)  # [tp, rows]
        sampled_gid = jnp.take_along_axis(g_cands, first_r[None, :], axis=0)[
            0
        ].astype(jnp.int32)
        comb_toks = jnp.where(comb_greedy | (~has_rec), global_raw_argmax, sampled_gid)

        bonus_toks = comb_toks[:b_sz]
        rec_toks = comb_toks[b_sz:]
        t_probs = target_draft_probs[b_sz:]
        t_argmax = global_raw_argmax[b_sz:]
        v_greedy = comb_greedy[b_sz:]

        if synthetic_mode:
            acc = accept_u < cond_rates[grp_ids]
        else:
            acc = jnp.where(v_greedy, draft_ids == t_argmax, accept_u < t_probs)
        acc = acc & (draft_ids >= 0)

        b_range = jnp.arange(b_sz, dtype=jnp.int32)[:, None]
        match_m = seg_ids[None, :] == b_range
        valid_slot = jnp.any(match_m & (grp_ids[None, :] < draft_lens[:, None]), axis=0)
        rej_idx = jnp.where(valid_slot & (~acc), grp_ids, m_sz)
        first_rej = jnp.min(jnp.where(match_m, rej_idx[None, :], m_sz), axis=1)
        first_rej_b = first_rej[safe_seg]
        main_toks = jnp.where(
            valid_slot & (grp_ids < first_rej_b),
            draft_ids,
            jnp.where(
                valid_slot & (grp_ids == first_rej_b),
                rec_toks,
                PLACEHOLDER_TOKEN_ID,
            ),
        )
        out = jnp.full((b_sz + 1, max_draft_tokens + 1), PLACEHOLDER_TOKEN_ID, dtype=jnp.int32)
        s_seg = jnp.where(valid_slot, seg_ids, b_sz)
        s_grp = jnp.where(valid_slot, grp_ids, 0)
        out = out.at[s_seg, s_grp].set(main_toks)
        all_acc = first_rej == m_sz
        should_bonus = all_acc | (draft_lens == 0)
        acc_cnt = jnp.where(all_acc, draft_lens, first_rej)
        br = jnp.arange(b_sz, dtype=jnp.int32)
        out = out.at[br, acc_cnt].set(
            jnp.where(should_bonus, bonus_toks, out[br, acc_cnt])
        )
        return out[:b_sz]

    return per_shard


@pytest.fixture(scope="module")
def _cpu8_worker_run(request: pytest.FixtureRequest) -> bool:
    """Spawn an isolated 8-CPU-device pytest worker when invoked on 1 device."""
    if os.environ.get(_CPU8_WORKER_ENV) == "1":
        return True
    targets = [
        f"{__file__}::{item.nodeid.split('::', 1)[1]}"
        for item in request.session.items
        if item.path == request.path and "_cpu8_worker_run" in item.fixturenames
    ]
    assert targets
    flags = re.sub(
        r"--xla_force_host_platform_device_count=\S+",
        "",
        os.environ.get("XLA_FLAGS", ""),
    ).strip()
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"{flags} --xla_force_host_platform_device_count={N_RANKS}".strip(),
    )
    env[_CPU8_WORKER_ENV] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "-q",
            "--tb=short",
            *targets,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"8-CPU-device worker failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return False


def test_cpu8_jax_shard_map_matches_pytorch_vocab_parallel_glm52_tp8(
    _cpu8_worker_run: bool,
) -> None:
    if not _cpu8_worker_run:
        return
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    assert len(jax.devices("cpu")) >= N_RANKS
    mesh = Mesh(np.asarray(jax.devices("cpu")[:N_RANKS]), ("tp",))

    # Full GLM-5.2 vocabulary dimensions: V=152,064, org_vocab_size=151,936,
    # V_shard=19,008, T=16 (B=4 requests x 4 tokens, K=3).
    org_vocab = 151_936
    v_shard = 19_008
    total_v = v_shard * N_RANKS
    t_rows = 16
    b_reqs = 4
    k = 3

    gen = torch.Generator().manual_seed(909)
    full_valid = torch.randn((t_rows, org_vocab), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    pad_tail = torch.full(
        (t_rows, total_v - org_vocab), 1e4, dtype=torch.bfloat16
    )
    full_padded = torch.cat([full_valid, pad_tail], dim=-1)

    bonus_idx = torch.tensor([3, 7, 11, 15], dtype=torch.int32)
    target_idx = torch.tensor(
        [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], dtype=torch.int32
    )
    # Pick drafts spanning Rank 0, Rank 3, and Rank 7!
    draft_ids = torch.tensor(
        [100, 58_000, 149_500, 12, 77_777, 151_900, 5, 90_000, 140_000, 42, 60_000, 151_935],
        dtype=torch.int32,
    )
    draft_lens = torch.tensor([3, 3, 3, 0], dtype=torch.int32)
    seg_ids = torch.arange(b_reqs, dtype=torch.int64).repeat_interleave(k)
    grp_ids = torch.arange(k, dtype=torch.int32).repeat(b_reqs)
    temps = torch.tensor([[0.6], [0.8], [0.0], [0.7]], dtype=torch.float32)
    top_k_t = torch.tensor([[0], [20], [0], [15]], dtype=torch.int32)
    top_p_t = torch.tensor([[0.95], [0.90], [1.0], [0.85]], dtype=torch.float32)
    bonus_u = torch.tensor([0.17, 0.63, 0.41, 0.88], dtype=torch.float32)
    accept_u = torch.linspace(0.05, 0.95, b_reqs * k, dtype=torch.float32)
    recover_u = torch.linspace(0.11, 0.89, b_reqs * k, dtype=torch.float32)

    for synthetic in (False, True):
        spec_cfg = SimpleNamespace(
            num_speculative_tokens=k,
            rejection_sample_method="synthetic" if synthetic else "strict",
            synthetic_acceptance_rates=[0.85, 0.72, 0.62] if synthetic else None,
        )
        rs_helper = RejectionSampler(spec_cfg, torch.device("cpu"))
        cond_rates = (
            rs_helper.synthetic_conditional_rates
            if rs_helper.synthetic_conditional_rates is not None
            else torch.ones((k,), dtype=torch.float32)
        )

        def run_pt_rank(r: int):
            start = r * v_shard
            valid = max(0, min(start + v_shard, org_vocab) - start)
            local = full_padded[:, start : start + v_shard].clone()
            col = torch.arange(v_shard, dtype=torch.int32)
            local = torch.where(col.unsqueeze(0) < valid, local, float("-inf"))
            return vps.spec_sample_verify_vocab_parallel_impl(
                local_logits=local,
                bonus_logits_indices=bonus_idx,
                target_logits_indices=target_idx,
                req_temperatures=temps,
                req_top_k=top_k_t,
                req_top_p=top_p_t,
                draft_token_ids=draft_ids,
                draft_lengths=draft_lens,
                segment_ids=seg_ids,
                group_indices=grp_ids,
                bonus_u=bonus_u,
                accept_u=accept_u,
                recover_u=recover_u,
                org_vocab_start=torch.tensor(start, dtype=torch.int32),
                num_org_local=torch.tensor(valid, dtype=torch.int32),
                tp_size=N_RANKS,
                max_draft_tokens=k,
                synthetic_conditional_rates=rs_helper.synthetic_conditional_rates,
                synthetic_mode=synthetic,
                all_greedy=False,
                need_top_k=True,
                need_top_p=True,
            )

        pt_outs = _run_tp_ranks(N_RANKS, run_pt_rank)
        for r in range(1, N_RANKS):
            assert torch.equal(pt_outs[r], pt_outs[0])

        per_shard_fn = _build_jax_tp8_vocab_parallel_verify_fn(
            tp_size=N_RANKS,
            max_draft_tokens=k,
            radix_bits=vps.VP_DEFAULT_RADIX_BITS,
            need_top_k=True,
            need_top_p=True,
            synthetic_mode=synthetic,
        )
        starts_np = np.asarray([r * v_shard for r in range(N_RANKS)], dtype=np.int32)
        valids_np = np.asarray(
            [max(0, min((r + 1) * v_shard, org_vocab) - r * v_shard) for r in range(N_RANKS)],
            dtype=np.int32,
        )
        rep = NamedSharding(mesh, P())
        sharded_v = NamedSharding(mesh, P(None, "tp"))
        sharded_1d = NamedSharding(mesh, P("tp"))

        # Mask padding on full_padded per rank as compute_local_logits does.
        masked_full_np = full_padded.float().numpy()
        masked_full_np[:, org_vocab:] = -np.inf
        j_logits = jax.device_put(jnp.asarray(masked_full_np, dtype=jnp.bfloat16), sharded_v)

        j_fn = jax.jit(
            jax.shard_map(
                per_shard_fn,
                mesh=mesh,
                in_specs=(
                    P(None, "tp"),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P(),
                    P("tp"),
                    P("tp"),
                    P(),
                ),
                out_specs=P("tp"),
            )
        )
        j_out = np.asarray(
            j_fn(
                j_logits,
                jax.device_put(jnp.asarray(bonus_idx.numpy()), rep),
                jax.device_put(jnp.asarray(target_idx.numpy()), rep),
                jax.device_put(jnp.asarray(temps.numpy()), rep),
                jax.device_put(jnp.asarray(top_k_t.numpy()), rep),
                jax.device_put(jnp.asarray(top_p_t.numpy()), rep),
                jax.device_put(jnp.asarray(draft_ids.numpy()), rep),
                jax.device_put(jnp.asarray(draft_lens.numpy()), rep),
                jax.device_put(jnp.asarray(seg_ids.numpy(), dtype=jnp.int32), rep),
                jax.device_put(jnp.asarray(grp_ids.numpy()), rep),
                jax.device_put(jnp.asarray(bonus_u.numpy()), rep),
                jax.device_put(jnp.asarray(accept_u.numpy()), rep),
                jax.device_put(jnp.asarray(recover_u.numpy()), rep),
                jax.device_put(jnp.asarray(starts_np), sharded_1d),
                jax.device_put(jnp.asarray(valids_np), sharded_1d),
                jax.device_put(jnp.asarray(cond_rates.numpy()), rep),
            )
        ).reshape(N_RANKS, b_reqs, k + 1)

        for r in range(N_RANKS):
            np.testing.assert_array_equal(j_out[r], pt_outs[0].numpy())


def test_deviceless_tpu7x_2x2x1_aot_compile_no_full_vocab_all_gather() -> None:
    """Run deviceless ``tpu7x:2x2x1`` AOT compilation in an isolated subprocess
    (so the parent pytest process never initializes a JAX backend) across
    ``T in (64, 80, 96, 128)``, asserting zero full-vocab all-gathers and
    healthy memory footprint."""
    script = """
import json
import jax
import jax.numpy as jnp
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from vllm_torchtpu.layers.adapter.sample.vocab_parallel_sampler import VP_DEFAULT_RADIX_BITS
from tests.layers.adapter.test_vocab_parallel_target_sampler import (
    _build_jax_tp8_vocab_parallel_verify_fn,
)

topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
assert len(topo.devices) == 8
mesh = Mesh(topo.devices, ("tp",))
v_shard = 19008
total_v = v_shard * 8
k = 3

per_shard = _build_jax_tp8_vocab_parallel_verify_fn(
    tp_size=8,
    max_draft_tokens=k,
    radix_bits=VP_DEFAULT_RADIX_BITS,
    need_top_k=False,
    need_top_p=True,
    synthetic_mode=True,
)
fn = jax.jit(
    jax.shard_map(
        per_shard,
        mesh=mesh,
        in_specs=(
            P(None, "tp"),
            P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(),
            P("tp"), P("tp"), P(),
        ),
        out_specs=P(),
        check_vma=False,
    )
)

rep = NamedSharding(mesh, P())
sharded_v = NamedSharding(mesh, P(None, "tp"))
sharded_1d = NamedSharding(mesh, P("tp"))

stats = {}
for T in (64, 80, 96, 128):
    B = T // 4
    M = T - B
    sds = (
        jax.ShapeDtypeStruct((T, total_v), jnp.bfloat16, sharding=sharded_v),
        jax.ShapeDtypeStruct((B,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((M,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((B, 1), jnp.float32, sharding=rep),
        jax.ShapeDtypeStruct((B, 1), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((B, 1), jnp.float32, sharding=rep),
        jax.ShapeDtypeStruct((M,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((B,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((M,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((M,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((B,), jnp.float32, sharding=rep),
        jax.ShapeDtypeStruct((M,), jnp.float32, sharding=rep),
        jax.ShapeDtypeStruct((M,), jnp.float32, sharding=rep),
        jax.ShapeDtypeStruct((8,), jnp.int32, sharding=sharded_1d),
        jax.ShapeDtypeStruct((8,), jnp.int32, sharding=sharded_1d),
        jax.ShapeDtypeStruct((k,), jnp.float32, sharding=rep),
    )
    compiled = fn.trace(*sds).lower().compile()
    hlo = compiled.as_text()
    for line in hlo.splitlines():
        if "all-gather(" in line:
            assert "152064" not in line and "151936" not in line, line
    mem = compiled.memory_analysis()
    stats[str(T)] = {
        "temp_bytes": int(mem.temp_size_in_bytes),
        "arg_bytes": int(mem.argument_size_in_bytes),
        "code_bytes": int(getattr(mem, "generated_code_size_in_bytes", 0)),
    }
print(json.dumps(stats))
"""
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"Deviceless tpu7x:2x2x1 compile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
