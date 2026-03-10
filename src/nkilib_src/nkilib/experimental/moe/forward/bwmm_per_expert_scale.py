# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BWMM kernel with per-expert FP8 quantization scale for MoE.

Implements two NKI kernels for blockwise matrix multiplication (BWMM):

  - ``bwmm_per_expert_scale_kernel``: applies a distinct scale vector per
    expert block, matching the per-expert quantization scheme used in
    modern MoE models (e.g. Qwen3-30B-A3B with 128 experts).

  - ``bwmm_single_scale_kernel``: applies a single shared scale vector to
    every block, serving as a latency baseline.

The two kernels have an identical compute path; the only difference is
where the scale tensor is indexed, which determines whether each DMA
load hits a different cache line (per-expert) or the same cached line
(single).

Kernel API (2D flattened tensors, pre-indexed outside the kernel)::

    input_flat     : [NB * BLOCK_SIZE, HIDDEN_DIM]        bfloat16
    weights_flat   : [NB * HIDDEN_DIM, INTERMEDIATE_DIM]  int8
                     (FP8 bit pattern; reinterpreted as float8_e4m3 inside)
    scales_flat    : [NB, INTERMEDIATE_DIM]               float32
                     (per-expert variant)  OR
                     [1,  INTERMEDIATE_DIM]               float32
                     (single-scale variant)
    Returns        : [NB * BLOCK_SIZE, INTERMEDIATE_DIM]  bfloat16

Python preprocessing (caller's responsibility)::

    emap          = block_expert_map          # [NB]  int32
    weights_flat  = weights_int8[emap].reshape(NB * H, I)
    scales_flat   = weight_scales[emap].squeeze(1)   # [NB, I]
    scale_single  = weight_scale_single.squeeze(0)   # [1,  I]
"""

import neuronxcc.nki as nki
import neuronxcc.nki.isa as nisa
import neuronxcc.nki.language as nl


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _broadcast_scale(scale_1: nl.ndarray, block_size: int, tile_n: int) -> nl.ndarray:
    """Broadcast a [1, tile_n] scale tile to [block_size, tile_n].

    Uses ``nisa.nc_stream_shuffle`` with a zero shuffle mask so every
    partition lane receives row 0 of the source tile.

    Args:
        scale_1: SBUF tile of shape ``[1, tile_n]``, dtype float32.
        block_size: Number of token rows in one block (partition dimension).
        tile_n: Width of the tile (free dimension).

    Returns:
        SBUF tile of shape ``[block_size, tile_n]``, dtype float32.
    """
    scale_bc = nl.ndarray((block_size, tile_n), dtype=nl.float32, buffer=nl.sbuf)
    shuffle_mask = [0] * 32
    num_banks = (block_size + 31) // 32
    for bank in range(num_banks):
        cur_npar = min(32, block_size - bank * 32)
        nisa.nc_stream_shuffle(
            scale_1[0:1, 0:tile_n],
            scale_bc[bank * 32 : bank * 32 + cur_npar, 0:tile_n],
            shuffle_mask,
        )
    return scale_bc


# ---------------------------------------------------------------------------
# Kernel 1: per-expert scale
# ---------------------------------------------------------------------------


@nki.jit
def bwmm_per_expert_scale_kernel(
    input_flat,  # [NB * BLOCK_SIZE, HIDDEN_DIM]       bfloat16
    weights_flat,  # [NB * HIDDEN_DIM, INTERMEDIATE_DIM] int8 (fp8 bits, pre-indexed)
    scales_flat,  # [NB, INTERMEDIATE_DIM]              float32
    num_blocks: int,
    block_size: int,
    hidden_dim: int,
    intermediate_dim: int,
):
    """BWMM with per-expert FP8 weight dequantization.

    Each block reads its quantization scale from a distinct row of
    ``scales_flat``, modelling the cache-miss overhead of per-expert
    scale look-ups.  Weights arrive as ``int8`` (same bit layout as
    ``float8_e4m3``) and are reinterpreted via ``.view(nl.float8_e4m3)``
    inside the kernel to work around the XLA compiler's lack of native
    F8E4M3FN support.

    Args:
        input_flat: Activation tensor pre-indexed and flattened to
            ``[num_blocks * block_size, hidden_dim]``, dtype bfloat16.
        weights_flat: FP8 weight tensor (stored as int8) pre-indexed
            and flattened to ``[num_blocks * hidden_dim,
            intermediate_dim]``.
        scales_flat: Per-expert dequantization scales of shape
            ``[num_blocks, intermediate_dim]``, dtype float32.
        num_blocks: Total number of token blocks (``NB``).
        block_size: Number of tokens per block (``B``); must be
            ≤ ``nl.tile_size.pmax`` (128).
        hidden_dim: Contraction dimension ``H``; must be a multiple of
            ``nl.tile_size.pmax`` (128).
        intermediate_dim: Output dimension ``I``; must be a multiple of
            ``nl.tile_size.gemm_moving_fmax`` (512).

    Returns:
        Output tensor of shape ``[num_blocks * block_size,
        intermediate_dim]``, dtype bfloat16, allocated in
        ``nl.shared_hbm``.
    """
    tile_k = nl.tile_size.pmax  # 128
    tile_n = nl.tile_size.gemm_moving_fmax  # 512
    num_k_tiles = hidden_dim // tile_k
    num_n_tiles = intermediate_dim // tile_n

    # Reinterpret int8 weights as float8_e4m3 (same bit pattern).
    weights_fp8 = weights_flat.view(nl.float8_e4m3)

    output_flat = nl.ndarray(
        (num_blocks * block_size, intermediate_dim),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
    )

    i_inp = nl.mgrid[0:block_size, 0:tile_k]
    i_w = nl.mgrid[0:tile_k, 0:tile_n]
    i_sc = nl.mgrid[0:1, 0:tile_n]
    i_out = nl.mgrid[0:block_size, 0:tile_n]

    for block_idx in nl.affine_range(num_blocks):
        for n_tile in nl.affine_range(num_n_tiles):
            # Load per-expert scale [1, tile_n].
            scale_1 = nl.load(
                scales_flat[block_idx + i_sc.p, n_tile * tile_n + i_sc.x],
                dtype=nl.float32,
            )
            scale_bc = _broadcast_scale(scale_1, block_size, tile_n)

            acc = nl.zeros((block_size, tile_n), dtype=nl.float32, buffer=nl.psum)

            for k_tile in nl.affine_range(num_k_tiles):
                inp_raw = nl.load(
                    input_flat[
                        block_idx * block_size + i_inp.p,
                        k_tile * tile_k + i_inp.x,
                    ],
                    dtype=nl.bfloat16,
                )
                inp_t = nl.copy(nisa.nc_transpose(inp_raw))

                w_fp8_tile = nl.load(
                    weights_fp8[
                        block_idx * hidden_dim + k_tile * tile_k + i_w.p,
                        n_tile * tile_n + i_w.x,
                    ],
                    dtype=nl.float8_e4m3,
                )
                w_bf16 = nl.copy(w_fp8_tile, dtype=nl.bfloat16)

                acc += nl.matmul(inp_t, w_bf16, transpose_x=True)

            acc_scaled = nl.copy(acc, dtype=nl.float32) * scale_bc
            nl.store(
                output_flat[
                    block_idx * block_size + i_out.p,
                    n_tile * tile_n + i_out.x,
                ],
                value=nl.copy(acc_scaled, dtype=nl.bfloat16),
            )

    return output_flat


# ---------------------------------------------------------------------------
# Kernel 2: single scale (latency baseline)
# ---------------------------------------------------------------------------


@nki.jit
def bwmm_single_scale_kernel(
    input_flat,  # [NB * BLOCK_SIZE, HIDDEN_DIM]       bfloat16
    weights_flat,  # [NB * HIDDEN_DIM, INTERMEDIATE_DIM] int8 (fp8 bits, pre-indexed)
    scale_single_flat,  # [1, INTERMEDIATE_DIM]               float32
    num_blocks: int,
    block_size: int,
    hidden_dim: int,
    intermediate_dim: int,
):
    """BWMM with a single shared scale for all expert blocks (baseline).

    Identical compute path to :func:`bwmm_per_expert_scale_kernel`.
    The scale is always loaded from row 0 of ``scale_single_flat``, so
    every block hits the same HBM address, maximising cache reuse and
    establishing a lower-bound latency reference.

    Args:
        input_flat: Activation tensor pre-indexed and flattened to
            ``[num_blocks * block_size, hidden_dim]``, dtype bfloat16.
        weights_flat: FP8 weight tensor (stored as int8) pre-indexed
            and flattened to ``[num_blocks * hidden_dim,
            intermediate_dim]``.
        scale_single_flat: Single shared dequantization scale of shape
            ``[1, intermediate_dim]``, dtype float32.
        num_blocks: Total number of token blocks.
        block_size: Number of tokens per block.
        hidden_dim: Contraction dimension ``H``.
        intermediate_dim: Output dimension ``I``.

    Returns:
        Output tensor of shape ``[num_blocks * block_size,
        intermediate_dim]``, dtype bfloat16, allocated in
        ``nl.shared_hbm``.
    """
    tile_k = nl.tile_size.pmax
    tile_n = nl.tile_size.gemm_moving_fmax
    num_k_tiles = hidden_dim // tile_k
    num_n_tiles = intermediate_dim // tile_n

    weights_fp8 = weights_flat.view(nl.float8_e4m3)

    output_flat = nl.ndarray(
        (num_blocks * block_size, intermediate_dim),
        dtype=nl.bfloat16,
        buffer=nl.shared_hbm,
    )

    i_inp = nl.mgrid[0:block_size, 0:tile_k]
    i_w = nl.mgrid[0:tile_k, 0:tile_n]
    i_sc = nl.mgrid[0:1, 0:tile_n]
    i_out = nl.mgrid[0:block_size, 0:tile_n]

    for block_idx in nl.affine_range(num_blocks):
        for n_tile in nl.affine_range(num_n_tiles):
            # Always load from row 0 — same address every block.
            scale_1 = nl.load(
                scale_single_flat[i_sc.p, n_tile * tile_n + i_sc.x],
                dtype=nl.float32,
            )
            scale_bc = _broadcast_scale(scale_1, block_size, tile_n)

            acc = nl.zeros((block_size, tile_n), dtype=nl.float32, buffer=nl.psum)

            for k_tile in nl.affine_range(num_k_tiles):
                inp_raw = nl.load(
                    input_flat[
                        block_idx * block_size + i_inp.p,
                        k_tile * tile_k + i_inp.x,
                    ],
                    dtype=nl.bfloat16,
                )
                inp_t = nl.copy(nisa.nc_transpose(inp_raw))

                w_fp8_tile = nl.load(
                    weights_fp8[
                        block_idx * hidden_dim + k_tile * tile_k + i_w.p,
                        n_tile * tile_n + i_w.x,
                    ],
                    dtype=nl.float8_e4m3,
                )
                w_bf16 = nl.copy(w_fp8_tile, dtype=nl.bfloat16)

                acc += nl.matmul(inp_t, w_bf16, transpose_x=True)

            acc_scaled = nl.copy(acc, dtype=nl.float32) * scale_bc
            nl.store(
                output_flat[
                    block_idx * block_size + i_out.p,
                    n_tile * tile_n + i_out.x,
                ],
                value=nl.copy(acc_scaled, dtype=nl.bfloat16),
            )

    return output_flat
