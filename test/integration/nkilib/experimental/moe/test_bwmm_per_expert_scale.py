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

"""Integration tests and latency benchmarks for bwmm_per_expert_scale kernels.

Tests:
  1. Numerical accuracy vs PyTorch CPU reference (baremetal correctness).
  2. Latency comparison: per-expert scale vs single scale across a range
     of input token counts (benchmark sweep).

Hardware requirements:
  - Trainium2 (trn2) instance with at least one NeuronCore.
  - ``aws-neuronx-tools`` installed (required by ``nki.benchmark``).

Usage::

    # Activate the Neuron virtual environment first, then run:
    UNSAFE_FP8FNCAST=1 pytest test_bwmm_per_expert_scale.py -v

    # Or run directly for full benchmark output:
    UNSAFE_FP8FNCAST=1 python test_bwmm_per_expert_scale.py \\
        --mode benchmark --config qwen3 --sweep-tokens
"""

from __future__ import annotations

import argparse
import math
import sys
import traceback
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

import neuronxcc.nki as nki
from torch_xla.core import xla_model as xm

from nkilib_src.nkilib.experimental.moe.forward.bwmm_per_expert_scale import (
    bwmm_per_expert_scale_kernel,
    bwmm_single_scale_kernel,
)
from test.integration.nkilib.experimental.moe.reference_pytorch_per_expert_scale import (
    reference_bwmm_per_expert_scale,
    reference_bwmm_single_scale,
)


# ---------------------------------------------------------------------------
# Model configurations
# ---------------------------------------------------------------------------

QWEN3_CONFIG: Dict[str, Any] = {
    "name": "Qwen3-30B-A3B",
    "num_experts": 128,
    "top_k": 8,
    "hidden_dim": 2048,
    "intermediate_dim": 8192,
    "block_size": 16,
}

DEBUG_CONFIG: Dict[str, Any] = {
    "name": "Debug-small",
    "num_experts": 8,
    "top_k": 2,
    "hidden_dim": 256,
    "intermediate_dim": 512,
    "block_size": 16,
}

# Token counts used in the benchmark sweep.
TOKEN_SWEEP: List[int] = [16, 32, 64, 128, 256, 512]


# ---------------------------------------------------------------------------
# Data generation helpers
# ---------------------------------------------------------------------------


def calc_num_blocks(num_tokens: int, top_k: int, block_size: int, num_experts: int) -> int:
    """Compute the dropless-MoE block count.

    Uses the formula::

        ceil(tokens * top_k / block_size) + (num_experts - 1)

    The ``num_experts - 1`` term accounts for inter-expert padding blocks.
    """
    return math.ceil(num_tokens * top_k / block_size) + (num_experts - 1)


def generate_test_data(
    config: Dict[str, Any],
    num_tokens: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate synthetic test data with a realistic expert distribution.

    Args:
        config: Model configuration dict with keys ``num_experts``,
            ``top_k``, ``hidden_dim``, ``intermediate_dim``,
            ``block_size``.
        num_tokens: Number of input tokens.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing all tensors needed by both the NKI
        kernels and the reference implementation.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    E = config["num_experts"]
    K = config["top_k"]
    H = config["hidden_dim"]
    I = config["intermediate_dim"]
    B = config["block_size"]
    NB = calc_num_blocks(num_tokens, K, B, E)

    # Sorted expert IDs simulate the typical dropless-MoE sorted layout.
    expert_ids = np.sort(np.random.choice(E, size=NB, replace=True))
    block_expert_map = torch.tensor(expert_ids, dtype=torch.int32)

    input_tensor = torch.randn((NB, B, H), dtype=torch.bfloat16) * 0.1
    weights_sim = torch.randn((E, H, I), dtype=torch.bfloat16) * 0.1
    weight_scales = torch.abs(torch.randn((E, 1, I), dtype=torch.float32)) * 0.01 + 0.001
    weight_scale_single = weight_scales.mean(dim=0, keepdim=True)  # [1, 1, I]

    return {
        "input_tensor": input_tensor,
        "weights_sim": weights_sim,
        "weight_scales": weight_scales,
        "weight_scale_single": weight_scale_single,
        "block_expert_map": block_expert_map,
        "num_blocks": NB,
        "config": config,
        "num_tokens": num_tokens,
    }


def make_fp8_weights(weights_sim: torch.Tensor) -> torch.Tensor:
    """Quantise a BF16 weight tensor to FP8 (float8_e4m3fn).

    Clamps to the float8_e4m3fn representable range (≈ [−448, 448]).
    Falls back to BF16 if FP8 is unavailable in the current build.

    Args:
        weights_sim: BF16 weight tensor of any shape.

    Returns:
        Tensor with the same shape, dtype float8_e4m3fn or bfloat16.
    """
    clamped = weights_sim.clamp(-448.0, 448.0)
    try:
        return clamped.to(torch.float8_e4m3fn)
    except Exception:
        return clamped.to(torch.bfloat16)


def prepare_kernel_inputs(
    data: Dict[str, Any],
    config: Dict[str, Any],
    weights_fp8: torch.Tensor,
) -> Dict[str, Any]:
    """Convert 3-D block tensors to the 2-D flat layout expected by the kernels.

    The NKI kernels require pre-indexed, flattened tensors so that all
    HBM accesses are contiguous (no dynamic gather inside the kernel).
    Weights are stored as ``int8`` (same bit pattern as ``float8_e4m3``)
    because the XLA compiler does not natively support ``F8E4M3FN``.

    Args:
        data: Output of :func:`generate_test_data`.
        config: Model configuration dict.
        weights_fp8: FP8 (or BF16 fallback) weight tensor of shape
            ``[num_experts, hidden_dim, intermediate_dim]``.

    Returns:
        Dictionary with keys ``input_flat``, ``weights_flat``,
        ``scales_flat``, ``scale_single_flat``, ``NB``, ``B``, ``H``,
        ``I``.
    """
    NB = data["num_blocks"]
    B = config["block_size"]
    H = config["hidden_dim"]
    I = config["intermediate_dim"]
    emap = data["block_expert_map"]  # [NB]

    input_flat = data["input_tensor"].reshape(NB * B, H).contiguous()

    # View as int8 before indexing — CPU FP8 tensors do not support
    # arbitrary indexing directly.
    weights_int8 = weights_fp8.view(torch.int8)
    weights_flat = weights_int8[emap].reshape(NB * H, I).contiguous()

    scales_flat = data["weight_scales"][emap].squeeze(1).contiguous()  # [NB, I]
    scale_single_flat = data["weight_scale_single"].squeeze(0).contiguous()  # [1,  I]

    return {
        "input_flat": input_flat,
        "weights_flat": weights_flat,
        "scales_flat": scales_flat,
        "scale_single_flat": scale_single_flat,
        "NB": NB,
        "B": B,
        "H": H,
        "I": I,
    }


# ---------------------------------------------------------------------------
# Pytest-based correctness tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [16, 64, 128])
def test_baremetal_correctness_debug(num_tokens: int) -> None:
    """Verify per-expert kernel output against PyTorch CPU reference.

    Runs ``bwmm_per_expert_scale_kernel`` on the Neuron device and
    checks that the result is numerically close to the CPU reference
    within FP8 quantisation error tolerances (rtol=5e-2, atol=1e-2).
    """
    config = DEBUG_CONFIG
    data = generate_test_data(config, num_tokens=num_tokens)
    kd = prepare_kernel_inputs(data, config, make_fp8_weights(data["weights_sim"]))

    device = xm.xla_device()
    input_xla = kd["input_flat"].to(device)
    weights_xla = kd["weights_flat"].to(device)
    scales_xla = kd["scales_flat"].to(device)

    kwargs = dict(
        num_blocks=kd["NB"],
        block_size=kd["B"],
        hidden_dim=kd["H"],
        intermediate_dim=kd["I"],
    )

    out_flat = bwmm_per_expert_scale_kernel(input_xla, weights_xla, scales_xla, **kwargs)
    out = out_flat.cpu().reshape(kd["NB"], kd["B"], kd["I"])

    ref = reference_bwmm_per_expert_scale(
        input_bf16=data["input_tensor"],
        weights_fp8=data["weights_sim"],
        weight_scales=data["weight_scales"],
        block_expert_map=data["block_expert_map"],
    )

    assert torch.allclose(ref.float(), out.float(), rtol=5e-2, atol=1e-2), (
        f"Kernel output differs from reference: max_err={torch.max(torch.abs(ref.float() - out.float())).item():.3e}"
    )


# ---------------------------------------------------------------------------
# Standalone benchmark (also usable as a script)
# ---------------------------------------------------------------------------


def _run_benchmark(
    config: Dict[str, Any],
    num_tokens: int,
    num_warmup: int = 10,
    num_iters: int = 100,
) -> Dict[str, float]:
    """Benchmark per-expert vs single-scale kernel latency.

    Uses ``nki.benchmark`` which expects numpy arrays as input and
    returns ``nc_latency`` (NeuronCore-side latency, excluding DMA
    host-device transfer).

    Args:
        config: Model configuration dict.
        num_tokens: Number of input tokens for this run.
        num_warmup: Warm-up iterations (excluded from statistics).
        num_iters: Measurement iterations.

    Returns:
        Dictionary with keys ``per_expert_p50``, ``per_expert_p99``,
        ``single_p50``, ``single_p99``, ``num_tokens``, ``num_blocks``.
    """
    data = generate_test_data(config, num_tokens=num_tokens)
    kd = prepare_kernel_inputs(data, config, make_fp8_weights(data["weights_sim"]))
    kwargs = dict(
        num_blocks=kd["NB"],
        block_size=kd["B"],
        hidden_dim=kd["H"],
        intermediate_dim=kd["I"],
    )

    # nki.benchmark requires numpy arrays (not XLA tensors).
    input_np = kd["input_flat"].float().numpy()
    weights_np = kd["weights_flat"].numpy()  # int8
    scales_np = kd["scales_flat"].numpy()  # float32
    scale_single_np = kd["scale_single_flat"].numpy()  # float32

    results: Dict[str, float] = {"num_tokens": num_tokens, "num_blocks": kd["NB"]}

    for label, kernel, scale_arr in [
        ("per_expert", bwmm_per_expert_scale_kernel, scales_np),
        ("single", bwmm_single_scale_kernel, scale_single_np),
    ]:
        try:
            bench_fn = nki.benchmark(warmup=num_warmup, iters=num_iters)(kernel)
            bench_fn(input_np, weights_np, scale_arr, **kwargs)
            metrics = bench_fn.benchmark_result.nc_latency
            results[f"{label}_p50"] = metrics.get_latency_percentile(50)
            results[f"{label}_p99"] = metrics.get_latency_percentile(99)
        except Exception as exc:
            print(f"  [WARN] {label} benchmark error: {exc}")
            traceback.print_exc()
            results[f"{label}_p50"] = float("nan")
            results[f"{label}_p99"] = float("nan")

    return results


def run_benchmark_sweep(
    config: Dict[str, Any],
    token_counts: List[int],
    num_warmup: int = 10,
    num_iters: int = 100,
) -> None:
    """Print a latency comparison table across multiple token counts.

    Args:
        config: Model configuration dict.
        token_counts: List of token counts to sweep.
        num_warmup: Warm-up iterations per kernel invocation.
        num_iters: Measurement iterations per kernel invocation.
    """
    sep = "=" * 90
    print(f"\n{sep}")
    print(
        f"[BENCHMARK] {config['name']}  |  warmup={num_warmup}  iters={num_iters}\n"
        f"  hidden={config['hidden_dim']}  intermediate={config['intermediate_dim']}"
        f"  experts={config['num_experts']}  top_k={config['top_k']}"
    )
    print(sep)
    print(
        f"  {'tokens':>6} | {'blocks':>6} | "
        f"{'per_expert p50':>14} | {'single p50':>10} | "
        f"{'per_expert p99':>14} | {'single p99':>10} | {'overhead%':>9}"
    )
    print(f"  {'-' * 6}-+-{'-' * 6}-+-{'-' * 14}-+-{'-' * 10}-+-{'-' * 14}-+-{'-' * 10}-+-{'-' * 9}")

    for nt in token_counts:
        r = _run_benchmark(config, nt, num_warmup=num_warmup, num_iters=num_iters)
        p50_pe = r["per_expert_p50"]
        p50_si = r["single_p50"]
        overhead = (p50_pe / p50_si - 1.0) * 100 if p50_si > 0 else float("nan")
        print(
            f"  {nt:>6} | {r['num_blocks']:>6} | "
            f"{p50_pe:>12.2f}µs | {p50_si:>8.2f}µs | "
            f"{r['per_expert_p99']:>12.2f}µs | {r['single_p99']:>8.2f}µs | "
            f"{overhead:>+8.2f}%"
        )

    print(sep)
    print("  Expected overhead: < 5%  (scale DMA is tiny compared to weight DMA)")


# ---------------------------------------------------------------------------
# Script entry-point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BWMM per-expert scale NKI kernel benchmark")
    parser.add_argument(
        "--mode",
        choices=["baremetal", "benchmark"],
        default="baremetal",
        help="baremetal: correctness check on device; benchmark: latency sweep",
    )
    parser.add_argument(
        "--config",
        choices=["debug", "qwen3"],
        default="debug",
        help="Model configuration",
    )
    parser.add_argument("--num-tokens", type=int, default=64)
    parser.add_argument(
        "--sweep-tokens",
        action="store_true",
        help=f"Sweep token counts: {TOKEN_SWEEP}",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    return parser


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()
    config = DEBUG_CONFIG if args.config == "debug" else QWEN3_CONFIG
    tokens = TOKEN_SWEEP if args.sweep_tokens else [args.num_tokens]

    print(f"Config : {config['name']}")
    print(f"Mode   : {args.mode}")
    print(f"Tokens : {tokens}")

    if args.mode == "baremetal":
        for nt in tokens:
            # Re-use the pytest test body directly.
            data = generate_test_data(config, num_tokens=nt)
            kd = prepare_kernel_inputs(data, config, make_fp8_weights(data["weights_sim"]))
            device = xm.xla_device()
            input_xla = kd["input_flat"].to(device)
            weights_xla = kd["weights_flat"].to(device)
            scales_xla = kd["scales_flat"].to(device)
            kwargs = dict(
                num_blocks=kd["NB"],
                block_size=kd["B"],
                hidden_dim=kd["H"],
                intermediate_dim=kd["I"],
            )
            try:
                out_flat = bwmm_per_expert_scale_kernel(input_xla, weights_xla, scales_xla, **kwargs)
                out = out_flat.cpu().reshape(kd["NB"], kd["B"], kd["I"])
                ref = reference_bwmm_per_expert_scale(
                    input_bf16=data["input_tensor"],
                    weights_fp8=data["weights_sim"],
                    weight_scales=data["weight_scales"],
                    block_expert_map=data["block_expert_map"],
                )
                max_err = torch.max(torch.abs(ref.float() - out.float())).item()
                mean_err = torch.mean(torch.abs(ref.float() - out.float())).item()
                close = torch.allclose(ref.float(), out.float(), rtol=5e-2, atol=1e-2)
                print(
                    f"[tokens={nt}] max_err={max_err:.3e}  mean_err={mean_err:.3e}  "
                    f"allclose={'PASS ✅' if close else 'FAIL ❌'}"
                )
            except Exception as exc:
                print(f"[tokens={nt}] FAILED: {exc}")
                traceback.print_exc()
                sys.exit(1)

    elif args.mode == "benchmark":
        run_benchmark_sweep(config, tokens, num_warmup=args.warmup, num_iters=args.iters)
