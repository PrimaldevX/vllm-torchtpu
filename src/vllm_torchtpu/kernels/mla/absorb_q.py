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
"""MLA query absorption `q_nope @ W_UK`, read and written token-major (Pallas).

The MLA attention kernels take q token-major, `[T, H, kv_lora_rank]`, but a
batched matmul over heads is head-major: XLA transposes q_nope to
`[H, T, nope]`, multiplies, and transposes the result back. This kernel reads
q_nope and writes the absorbed q token-major.

`absorb_q_head` takes the q projection's output `[T, H * (nope + rope)]` as
the projection writes it and returns the absorbed q and, in the attention
kernel's head-major tiles, the last `HEAD_TAIL_LANES` lanes of each head (all the
attention kernel reads of the raw q head), so XLA never copies the whole q
into the attention kernel's layout.

`absorb_q_full` (TPU_MLA_ABSORB_FULL_Q) is that kernel on the q_b projection
output itself, `[T, H * head_dim]`, handed over without any per-head view of q
(tokens on sublanes, as q_b wrote it); below `MIN_TOKENS` it takes XLA's einsum
on the per-head view instead.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Tokens per grid step, measured fastest at 64 heads x 512; 256 does not fit
# VMEM beside W_UK.
MAX_BLOCK_TOKENS = 128
# Below this, XLA's matmul is as fast: it prefetches W_UK into VMEM under the
# previous op, while the kernel has to read it itself (measured at decode).
MIN_TOKENS = 256
# The raw q head lanes the sparse MLA attention kernel reads with its
# in-kernel rope: q_nope[128:192] | q_pe.
HEAD_TAIL_LANES = 128


def _kernel(q_ref, w_ref, o_ref):
    q = pltpu.einshape("thd->htd", q_ref[...])
    out = [
        jnp.dot(q[h], w_ref[h], preferred_element_type=jnp.float32)
        for h in range(q.shape[0])
    ]
    o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out).astype(o_ref.dtype))


def _head_kernel(q_ref, w_ref, o_ref, pe_ref):
    heads, nope, _ = w_ref.shape
    width = q_ref.shape[1] // heads
    lanes = pe_ref.shape[2]
    out = [
        jnp.dot(
            q_ref[:, h * width : h * width + nope],
            w_ref[h],
            preferred_element_type=jnp.float32,
        ).astype(o_ref.dtype)
        for h in range(heads)
    ]
    o_ref[...] = pltpu.einshape("htd->thd", jnp.stack(out))
    pe = [q_ref[:, (h + 1) * width - lanes : (h + 1) * width] for h in range(heads)]
    pe_ref[...] = pltpu.einshape("htd->thd", jnp.stack(pe))


def head_block_tokens(
    tokens: int,
    heads: int,
    width: int,
    nope: int,
    rank: int,
    itemsize: int,
    vmem: int,
    sublanes: int,
) -> int:
    """The largest power-of-two token block of `absorb_q_head` whose VMEM fits
    `vmem` beside the single-buffered W_UK: per token, the double-buffered
    input row and both outputs, and the stacked copy of each output the
    kernel builds before its relayout. 256 tokens at 32 heads, 128 at 64
    (heads x nope 192 x rank 512, bf16, 56 MiB)."""
    w_uk = heads * nope * rank
    per_token = heads * (2 * width + 3 * rank + 3 * HEAD_TAIL_LANES)
    fit = (vmem // itemsize - w_uk) // per_token
    # Token blocks are a multiple of the sublane count.
    if fit < sublanes:
        raise ValueError(
            f"absorb_q_head: {heads} heads x {width} x rank {rank} leave VMEM "
            f"for {fit} tokens per block, under {sublanes}"
        )
    return min(tokens, 1 << (fit.bit_length() - 1))


def absorb_q_head(q2d: jax.Array, w_uk_t: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`out[t, h] = q[t, h, :nope] @ w_uk_t[h]` (the same bits as `absorb_q`
    of that slice) and `pe[t, h] = q[t, h, -HEAD_TAIL_LANES:]`, with `q` the
    `[T, H, nope + rope]` view of `q2d`.

    Args:
      q2d: `[T, H * (nope + rope)]`, q_nope in the first `nope` lanes of each
        head; `T >= MIN_TOKENS`.
      w_uk_t: `[H, nope, R]`.

    Returns:
      `[T, H, R]` and `[T, H, HEAD_TAIL_LANES]` in `q2d.dtype`.
    """
    tokens = q2d.shape[0]
    heads, nope, rank = w_uk_t.shape
    pe_lanes = HEAD_TAIL_LANES
    assert tokens >= MIN_TOKENS, tokens
    info = pltpu.get_tpu_info()
    vmem_limit = info.vmem_capacity_bytes * 7 // 8
    width = q2d.shape[1] // heads
    block = head_block_tokens(
        tokens,
        heads,
        width,
        nope,
        rank,
        q2d.dtype.itemsize,
        vmem_limit,
        info.num_sublanes,
    )
    return pl.pallas_call(
        _head_kernel,
        grid=(pl.cdiv(tokens, block),),
        in_specs=[
            pl.BlockSpec((block, q2d.shape[1]), lambda i: (i, 0)),
            pl.BlockSpec(
                w_uk_t.shape, lambda i: (0, 0, 0), pipeline_mode=pl.Buffered(1)
            ),
        ],
        out_specs=[
            pl.BlockSpec((block, heads, rank), lambda i: (i, 0, 0)),
            pl.BlockSpec((block, heads, pe_lanes), lambda i: (i, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, heads, rank), q2d.dtype),
            jax.ShapeDtypeStruct((tokens, heads, pe_lanes), q2d.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=vmem_limit,
        ),
    )(q2d, w_uk_t)


def absorb_q_full(q: jax.Array, w_uk_t: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`absorb_q(q.reshape(T, H, head_dim)[..., :nope], w_uk_t)` and the raw
    rope lanes, both read in one pass over q as the q_b projection wrote it
    (TPU_MLA_ABSORB_FULL_Q).

    From `MIN_TOKENS` on this is `absorb_q_head`: per head, the same
    (block, nope) @ (nope, R) product over a 128-aligned lane slice of the
    (block, H * head_dim) input block, with its token block sized from VMEM
    (`head_block_tokens`: 128 tokens at 64 heads x 256 lanes x rank 512 in
    bf16). Below it, XLA's einsum on the per-head view, as `absorb_q` takes.

    Args:
      q: `[T, H * head_dim]`, each head's nope channels first.
      w_uk_t: `[H, nope, R]`, `nope <= head_dim`.

    Returns:
      `[T, H, R]` in `q.dtype`, bit-identical to `absorb_q` on the slice, and
      `q.reshape(T, H, head_dim)[..., -HEAD_TAIL_LANES:]` (`[T, H, 128]`,
      un-roped: q_pe in its last `head_dim - nope` lanes) -- the lanes of the
      raw q head the TPU_MLA_DECODE_PROLOGUE kernel reads, without the
      `[T, H, head_dim]` relayout of q.
    """
    tokens, width = q.shape
    heads, nope, _ = w_uk_t.shape
    head_dim = width // heads
    if head_dim * heads != width or nope > head_dim or head_dim % 128:
        raise ValueError(
            f"q {q.shape} is not [T, {heads} * head_dim] with a 128-aligned "
            f"head_dim >= nope ({nope})"
        )
    if tokens < MIN_TOKENS:
        q3 = q.reshape(tokens, heads, head_dim)
        return absorb_q(q3[..., :nope], w_uk_t), q3[..., -HEAD_TAIL_LANES:]
    return absorb_q_head(q, w_uk_t)


def absorb_q(q_nope: jax.Array, w_uk_t: jax.Array) -> jax.Array:
    """`out[t, h] = q_nope[t, h] @ w_uk_t[h]`.

    Args:
      q_nope: `[T, H, nope]`.
      w_uk_t: `[H, nope, R]`.

    Returns:
      `[T, H, R]` in `q_nope.dtype`.
    """
    tokens, heads, nope = q_nope.shape
    rank = w_uk_t.shape[2]
    if tokens < MIN_TOKENS:
        out = jnp.einsum(
            "thd,hdr->thr", q_nope, w_uk_t, preferred_element_type=jnp.float32
        )
        return out.astype(q_nope.dtype)
    block = min(tokens, MAX_BLOCK_TOKENS)
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(tokens, block),),
        in_specs=[
            pl.BlockSpec((block, heads, nope), lambda i: (i, 0, 0)),
            # Read once: the index never changes.
            pl.BlockSpec(
                w_uk_t.shape, lambda i: (0, 0, 0), pipeline_mode=pl.Buffered(1)
            ),
        ],
        out_specs=pl.BlockSpec((block, heads, rank), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, heads, rank), q_nope.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=pltpu.get_tpu_info().vmem_capacity_bytes * 7 // 8,
        ),
    )(q_nope, w_uk_t)
