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

"""PyTorch CPU reference implementation for per-expert FP8 scale BWMM.

These functions implement the ground-truth computation used for
numerical accuracy validation of the NKI kernels in
:mod:`nkilib_src.nkilib.experimental.moe.forward.bwmm_per_expert_scale`.
"""

import torch


def reference_bwmm_per_expert_scale(
    input_bf16: torch.Tensor,
    weights_fp8: torch.Tensor,
    weight_scales: torch.Tensor,
    block_expert_map: torch.Tensor,
    input_scales: torch.Tensor = None,
) -> torch.Tensor:
    """Compute per-expert scale BWMM on CPU (reference implementation).

    For each block ``b``:

    1. Look up ``expert_id = block_expert_map[b]``.
    2. Dequantize: ``w_dequant = fp8_to_f32(weights[expert_id]) *
       weight_scales[expert_id]``.
    3. Compute: ``output[b] = (input[b] @ w_dequant).to(bfloat16)``.

    Args:
        input_bf16: Activations of shape
            ``[num_blocks, block_size, hidden_dim]``, dtype bfloat16.
        weights_fp8: Weight tensor of shape
            ``[num_experts, hidden_dim, intermediate_dim]``.  Accepted
            dtypes: bfloat16 (simulation) or float8_e4m3fn (device).
        weight_scales: Per-expert dequantization scales of shape
            ``[num_experts, 1, intermediate_dim]``, dtype float32.
        block_expert_map: Integer tensor of shape ``[num_blocks]``
            mapping each block to its expert index.
        input_scales: Optional per-block activation scales of shape
            ``[num_blocks, 1, 1]``, dtype float32.  When provided,
            activations are multiplied before the GEMM.

    Returns:
        Output tensor of shape ``[num_blocks, block_size,
        intermediate_dim]``, dtype bfloat16.
    """
    num_blocks, block_size, _ = input_bf16.shape
    intermediate_dim = weights_fp8.shape[2]
    output = torch.zeros((num_blocks, block_size, intermediate_dim), dtype=torch.bfloat16)

    for b in range(num_blocks):
        expert_id = int(block_expert_map[b])
        w = weights_fp8[expert_id].to(torch.float32)  # [H, I]
        s = weight_scales[expert_id].to(torch.float32)  # [1, I]
        w_dequant = (w * s).to(torch.bfloat16)

        inp = input_bf16[b].to(torch.float32)  # [B, H]
        if input_scales is not None:
            inp = inp * input_scales[b].to(torch.float32)

        output[b] = (inp @ w_dequant.to(torch.float32)).to(torch.bfloat16)

    return output


def reference_bwmm_single_scale(
    input_bf16: torch.Tensor,
    weights_fp8: torch.Tensor,
    weight_scale_single: torch.Tensor,
    block_expert_map: torch.Tensor,
    input_scales: torch.Tensor = None,
) -> torch.Tensor:
    """Compute single-scale BWMM on CPU (baseline reference).

    Identical to :func:`reference_bwmm_per_expert_scale` except that
    all expert blocks share the same scale vector
    ``weight_scale_single[0]``.

    Args:
        input_bf16: Activations of shape
            ``[num_blocks, block_size, hidden_dim]``, dtype bfloat16.
        weights_fp8: Weight tensor of shape
            ``[num_experts, hidden_dim, intermediate_dim]``.
        weight_scale_single: Shared dequantization scale of shape
            ``[1, 1, intermediate_dim]``, dtype float32.
        block_expert_map: Integer tensor of shape ``[num_blocks]``.
        input_scales: Optional per-block activation scales.

    Returns:
        Output tensor of shape ``[num_blocks, block_size,
        intermediate_dim]``, dtype bfloat16.
    """
    num_blocks, block_size, _ = input_bf16.shape
    intermediate_dim = weights_fp8.shape[2]
    output = torch.zeros((num_blocks, block_size, intermediate_dim), dtype=torch.bfloat16)
    s = weight_scale_single[0].to(torch.float32)  # [1, I]

    for b in range(num_blocks):
        expert_id = int(block_expert_map[b])
        w = weights_fp8[expert_id].to(torch.float32)
        w_dequant = (w * s).to(torch.bfloat16)

        inp = input_bf16[b].to(torch.float32)
        if input_scales is not None:
            inp = inp * input_scales[b].to(torch.float32)

        output[b] = (inp @ w_dequant.to(torch.float32)).to(torch.bfloat16)

    return output
