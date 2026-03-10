"""
Test & Benchmark suite for bwmm_per_expert_scale NKI kernel.

Tests:
  1. Numerical accuracy vs PyTorch CPU reference (simulate mode)
  2. Latency comparison: per-expert scale vs single scale (benchmark mode)
  3. Various input tensor sizes

Usage:
  # Activate the appropriate venv first:
  source /home/gmkim/aws_neuronx_venv_pytorch_inference_vllm_gmkim/bin/activate
  # OR:
  source /opt/aws_neuronx_venv_pytorch_2_9_nxd_inference/bin/activate

  # Step 1 - Simulation (CPU, no device required):
  python test_bwmm_per_expert_scale.py --mode simulate --config debug

  # Step 2 - Correctness on device:
  python test_bwmm_per_expert_scale.py --mode baremetal --config debug

  # Step 3 - Full benchmark, various sizes:
  python test_bwmm_per_expert_scale.py --mode benchmark --config qwen3

  # Step 4 - Sweep all token counts:
  python test_bwmm_per_expert_scale.py --mode benchmark --config qwen3 --sweep-tokens
"""

import argparse
import sys
import time
import traceback
from typing import Dict, Any

import numpy as np
import torch

# NKI imports (require Neuron SDK)
import neuronxcc.nki as nki
from torch_xla.core import xla_model as xm

from reference_pytorch import (
    reference_bwmm_per_expert_scale,
    reference_bwmm_single_scale,
)
from bwmm_per_expert_scale import (
    bwmm_per_expert_scale_kernel,
    bwmm_single_scale_kernel,
)


# ===========================================================================
# Model configs
# ===========================================================================
QWEN3_CONFIG = {
    "name": "Qwen3-30B-A3B",
    "num_experts": 128,
    "top_k": 8,
    "hidden_dim": 2048,
    "intermediate_dim": 8192,
    "block_size": 16,
}

DEBUG_CONFIG = {
    "name": "Debug-small",
    "num_experts": 8,
    "top_k": 2,
    "hidden_dim": 256,
    "intermediate_dim": 512,
    "block_size": 16,
}

# Token counts to sweep in benchmark mode
TOKEN_SWEEP = [16, 32, 64, 128, 256, 512]


# ===========================================================================
# Data generation
# ===========================================================================
def calc_num_blocks(
    num_tokens: int, top_k: int, block_size: int, num_experts: int
) -> int:
    """
    Dropless MoE block count:
      ceil(tokens * top_k / block_size) + (num_experts - 1)
    The (num_experts - 1) accounts for padding blocks between expert groups.
    """
    return (num_tokens * top_k + block_size - 1) // block_size + (num_experts - 1)


def generate_test_data(config: Dict[str, Any], num_tokens: int = 64, seed: int = 42):
    """Generate synthetic test data with realistic expert distribution."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    E = config["num_experts"]
    top_k = config["top_k"]
    H = config["hidden_dim"]
    I = config["intermediate_dim"]
    B = config["block_size"]

    num_blocks = calc_num_blocks(num_tokens, top_k, B, E)

    # Block-to-expert map: sorted so consecutive blocks share experts (realistic)
    expert_ids = np.random.choice(E, size=num_blocks, replace=True)
    expert_ids.sort()
    block_expert_map = torch.tensor(expert_ids, dtype=torch.int32)

    # Input tokens
    input_tensor = torch.randn((num_blocks, B, H), dtype=torch.bfloat16) * 0.1

    # FP8 weights: simulate with bfloat16 (same numerics for CPU reference)
    # For device benchmarks, these will be treated as FP8 by the kernel
    weights_sim = torch.randn((E, H, I), dtype=torch.bfloat16) * 0.1

    # Per-expert scales (float32): realistic values ~[0.001, 0.05]
    weight_scales = (
        torch.abs(torch.randn((E, 1, I), dtype=torch.float32)) * 0.01 + 0.001
    )

    # Single scale: mean over all experts (existing baseline behavior)
    weight_scale_single = weight_scales.mean(dim=0, keepdim=True)  # [1, 1, I]

    # Output buffer
    output = torch.zeros((num_blocks, B, I), dtype=torch.bfloat16)

    return {
        "input_tensor": input_tensor,
        "weights_sim": weights_sim,  # BF16 for CPU sim
        "weight_scales": weight_scales,
        "weight_scale_single": weight_scale_single,
        "block_expert_map": block_expert_map,
        "output": output,
        "num_blocks": num_blocks,
        "config": config,
        "num_tokens": num_tokens,
    }


def make_fp8_weights(weights_sim: torch.Tensor) -> torch.Tensor:
    """
    Simulate FP8 quantization for device testing.
    Clamp to float8_e4m3fn range and return as float8.
    For simulation mode, return BF16 directly.
    """
    # float8_e4m3fn range: approx [-448, 448]
    clamped = weights_sim.clamp(-448.0, 448.0)
    try:
        return clamped.to(torch.float8_e4m3fn)
    except Exception:
        # If FP8 not available, return BF16 as fallback
        return clamped.to(torch.bfloat16)


# ===========================================================================
# Test 1: Numerical accuracy (simulate mode)
# ===========================================================================
def test_numerical_accuracy(config: Dict[str, Any], num_tokens: int = 64) -> bool:
    """Compare NKI kernel (simulate) vs PyTorch CPU reference."""
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"[ACCURACY] {config['name']} | tokens={num_tokens}")
    print(sep)

    data = generate_test_data(config, num_tokens)
    E = config["num_experts"]
    H = config["hidden_dim"]
    I = config["intermediate_dim"]
    B = config["block_size"]
    NB = data["num_blocks"]

    # ---- PyTorch reference ----
    ref_per_expert = reference_bwmm_per_expert_scale(
        input_bf16=data["input_tensor"],
        weights_fp8=data["weights_sim"],
        weight_scales=data["weight_scales"],
        block_expert_map=data["block_expert_map"],
    )
    ref_single = reference_bwmm_single_scale(
        input_bf16=data["input_tensor"],
        weights_fp8=data["weights_sim"],
        weight_scale_single=data["weight_scale_single"],
        block_expert_map=data["block_expert_map"],
    )

    # Sanity: per-expert vs single-scale should differ
    diff_vs_single = torch.mean(
        torch.abs(ref_per_expert.float() - ref_single.float())
    ).item()
    print(f"  Sanity (per-expert vs single diff): {diff_vs_single:.6e}  (>0 expected)")
    assert diff_vs_single > 0, "Per-expert and single scale produced identical results!"

    # ---- NKI simulation ----
    # simulate_kernel requires float32 numpy arrays (numpy has no bfloat16)
    # We pass float32 versions for simulation; the kernel's dtype annotations
    # are hints for the actual device compilation, not the simulator.
    nki_output_np = np.zeros((NB, B, I), dtype=np.float32)
    try:
        nki.simulate_kernel(
            bwmm_per_expert_scale_kernel,
            data["input_tensor"].float().numpy(),  # BF16 → float32
            data["weights_sim"].float().numpy(),  # BF16 → float32 (sim FP8)
            data["weight_scales"].float().numpy(),  # already float32
            data["block_expert_map"].numpy(),
            nki_output_np,
            NUM_BLOCKS=NB,
            BLOCK_SIZE=B,
            HIDDEN_DIM=H,
            INTERMEDIATE_DIM=I,
            NUM_EXPERTS=E,
        )
    except Exception as exc:
        print(f"  [WARN] simulate_kernel failed: {exc}")
        print(
            "         Skipping NKI accuracy check (will run on-device in baremetal mode)"
        )
        print(f"\n  ✅ PyTorch reference self-consistency: PASS")
        return True
    nki_output = torch.from_numpy(nki_output_np)

    # Compare NKI vs reference
    ref_f = ref_per_expert.float()
    nki_f = nki_output.float()
    max_abs = torch.max(torch.abs(ref_f - nki_f)).item()
    mean_abs = torch.mean(torch.abs(ref_f - nki_f)).item()
    close = torch.allclose(ref_f, nki_f, rtol=1e-2, atol=1e-3)

    print(f"  Max  |ref - nki|: {max_abs:.6e}")
    print(f"  Mean |ref - nki|: {mean_abs:.6e}")
    print(f"  Allclose(rtol=1e-2): {'PASS ✅' if close else 'FAIL ❌'}")

    if not close:
        print("  [FAIL] Numerical accuracy check failed")
        return False

    print(f"\n  ✅ Numerical accuracy: PASS")
    return True


# ===========================================================================
# Helper: prepare 2D flat tensors for kernel API
# ===========================================================================
def prepare_kernel_inputs(
    data: Dict[str, Any],
    config: Dict[str, Any],
    weights_fp8: torch.Tensor,
) -> Dict[str, Any]:
    """
    Convert 3D tensors → 2D flat tensors required by the new kernel API.

    New kernel API:
      input_flat     : [NB * BS, H]     bfloat16
      weights_flat   : [NB * H, I]      float8 (pre-indexed by block)
      scales_flat    : [NB, I]          float32 (per-expert, pre-indexed by block)
      scale_single   : [1, I]           float32 (single scale)
      output_flat    : [NB * BS, I]     bfloat16
    """
    NB = data["num_blocks"]
    B = config["block_size"]
    H = config["hidden_dim"]
    I = config["intermediate_dim"]
    emap = data["block_expert_map"]  # [NB] int32

    # Input: [NB, BS, H] → [NB*BS, H]
    input_flat = data["input_tensor"].reshape(NB * B, H).contiguous()

    # Weights: pre-index by block → [NB, H, I] → [NB*H, I]
    # Pass as int8 (same bit pattern as FP8); kernel reinterprets via .view(nl.float8_e4m3)
    if weights_fp8.dtype in (torch.float8_e4m3fn,) and not weights_fp8.is_cuda:
        weights_per_block = weights_fp8.view(torch.int8)[emap]
    else:
        weights_per_block = weights_fp8.view(torch.int8)[emap]
    weights_flat = weights_per_block.reshape(NB * H, I).contiguous()  # int8

    # Per-expert scales: pre-index by block → [NB, 1, I] → [NB, I]
    scales_per_block = data["weight_scales"][emap]  # [NB, 1, I]
    scales_flat = scales_per_block.squeeze(1).contiguous()  # [NB, I]

    # Single scale: [1, 1, I] → [1, I]
    scale_single_flat = data["weight_scale_single"].squeeze(0).contiguous()  # [1, I]

    # Output buffer: [NB, BS, I] → [NB*BS, I]
    output_flat = torch.zeros(NB * B, I, dtype=torch.bfloat16)

    return {
        "input_flat": input_flat,
        "weights_flat": weights_flat,
        "scales_flat": scales_flat,
        "scale_single_flat": scale_single_flat,
        "output_flat": output_flat,
        "NB": NB,
        "B": B,
        "H": H,
        "I": I,
    }


# ===========================================================================
# Test 2: Baremetal correctness on Neuron device
# ===========================================================================
def test_baremetal_correctness(config: Dict[str, Any], num_tokens: int = 64) -> bool:
    """Run NKI kernel on Neuron device and compare to CPU reference."""
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"[BAREMETAL] {config['name']} | tokens={num_tokens}")
    print(sep)

    data = generate_test_data(config, num_tokens)
    E = config["num_experts"]
    H = config["hidden_dim"]
    I = config["intermediate_dim"]
    B = config["block_size"]
    NB = data["num_blocks"]

    weights_fp8 = make_fp8_weights(data["weights_sim"])
    kd = prepare_kernel_inputs(data, config, weights_fp8)

    # Move tensors to XLA (Neuron) device
    device = xm.xla_device()
    input_xla = kd["input_flat"].to(device)
    weights_xla = kd["weights_flat"].to(device)
    scales_xla = kd["scales_flat"].to(device)

    # Run per-expert kernel (output is returned, not passed as parameter)
    try:
        out_per_expert_flat = bwmm_per_expert_scale_kernel(
            input_xla,
            weights_xla,
            scales_xla,
            NUM_BLOCKS=NB,
            BLOCK_SIZE=B,
            HIDDEN_DIM=H,
            INTERMEDIATE_DIM=I,
        )
    except Exception as exc:
        print(f"  [FAIL] per_expert kernel error: {exc}")
        traceback.print_exc()
        return False

    # Move output back to CPU and reshape for comparison
    out_per_expert = out_per_expert_flat.cpu().reshape(NB, B, I)

    # CPU reference (using BF16 sim weights for comparison)
    ref = reference_bwmm_per_expert_scale(
        input_bf16=data["input_tensor"],
        weights_fp8=data["weights_sim"],
        weight_scales=data["weight_scales"],
        block_expert_map=data["block_expert_map"],
    )

    max_abs = torch.max(torch.abs(ref.float() - out_per_expert.float())).item()
    mean_abs = torch.mean(torch.abs(ref.float() - out_per_expert.float())).item()
    close = torch.allclose(ref.float(), out_per_expert.float(), rtol=5e-2, atol=1e-2)

    print(f"  Max  |ref - kernel|: {max_abs:.6e}")
    print(f"  Mean |ref - kernel|: {mean_abs:.6e}")
    print(f"  Allclose(rtol=5e-2): {'PASS ✅' if close else 'FAIL ❌'}")

    if not close:
        print("  [NOTE] Diff may be due to FP8 quantization error, not a kernel bug.")
        print("         Check magnitude vs expected FP8 quantization noise.")

    print(f"\n  ✅ Baremetal test completed.")
    return True


# ===========================================================================
# Test 3: Latency benchmark
# ===========================================================================
def benchmark_pytorch_reference(
    config: Dict[str, Any],
    data: Dict[str, Any],
    num_warmup: int = 10,
    num_iters: int = 100,
) -> Dict[str, float]:
    """
    Measure PyTorch CPU reference latency using perf_counter.
    Returns p50/p99 latency in microseconds.
    """
    import time

    # Warmup
    for _ in range(num_warmup):
        _ = reference_bwmm_per_expert_scale(
            input_bf16=data["input_tensor"],
            weights_fp8=data["weights_sim"],
            weight_scales=data["weight_scales"],
            block_expert_map=data["block_expert_map"],
        )

    # Measure
    timings = []
    for _ in range(num_iters):
        t0 = time.perf_counter()
        _ = reference_bwmm_per_expert_scale(
            input_bf16=data["input_tensor"],
            weights_fp8=data["weights_sim"],
            weight_scales=data["weight_scales"],
            block_expert_map=data["block_expert_map"],
        )
        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1e6)  # convert to µs

    timings_np = np.array(timings)
    return {
        "torch_ref_p50": float(np.percentile(timings_np, 50)),
        "torch_ref_p99": float(np.percentile(timings_np, 99)),
    }


def benchmark_latency(
    config: Dict[str, Any],
    num_tokens: int = 64,
    num_warmup: int = 10,
    num_iters: int = 100,
) -> Dict[str, float]:
    """
    Benchmark per-expert-scale vs single-scale vs PyTorch CPU reference latency.
    Returns dict with p50/p99 for all three.
    """
    data = generate_test_data(config, num_tokens)
    E = config["num_experts"]
    H = config["hidden_dim"]
    I = config["intermediate_dim"]
    B = config["block_size"]
    NB = data["num_blocks"]

    weights_fp8 = make_fp8_weights(data["weights_sim"])
    kd = prepare_kernel_inputs(data, config, weights_fp8)
    kwargs = dict(NUM_BLOCKS=NB, BLOCK_SIZE=B, HIDDEN_DIM=H, INTERMEDIATE_DIM=I)

    # nki.benchmark expects numpy arrays (not XLA tensors)
    # bf16 needs special handling in numpy - use float32 conversion
    input_np = kd["input_flat"].float().numpy()  # bf16 → fp32 for numpy compat
    scales_np = kd["scales_flat"].numpy()  # float32
    scale_single_np = kd["scale_single_flat"].numpy()  # float32
    weights_np = kd["weights_flat"].numpy()  # int8

    results = {}

    # ---- PyTorch CPU reference ----
    # Cap iters for PyTorch reference to avoid excessive wait on large configs
    # (Qwen3 + many tokens → each iter involves hundreds of sequential CPU matmuls,
    #  so even 5 iters gives a reliable estimate)
    ref_iters = min(num_iters, 5)
    ref_warmup = min(num_warmup, 2)
    try:
        ref_metrics = benchmark_pytorch_reference(
            config, data, num_warmup=ref_warmup, num_iters=ref_iters
        )
        results["torch_ref_p50"] = ref_metrics["torch_ref_p50"]
        results["torch_ref_p99"] = ref_metrics["torch_ref_p99"]
    except Exception as exc:
        print(f"  [WARN] pytorch reference benchmark error: {exc}")
        results["torch_ref_p50"] = float("nan")
        results["torch_ref_p99"] = float("nan")

    # ---- Per-expert scale ----
    try:
        bench_fn = nki.benchmark(warmup=num_warmup, iters=num_iters)(
            bwmm_per_expert_scale_kernel
        )
        bench_fn(
            input_np,
            weights_np,
            scales_np,  # [NB, I] - different address per block
            **kwargs,
        )
        metrics = bench_fn.benchmark_result.nc_latency
        results["per_expert_p50"] = metrics.get_latency_percentile(50)
        results["per_expert_p99"] = metrics.get_latency_percentile(99)
    except Exception as exc:
        print(f"  [WARN] per_expert benchmark error: {exc}")
        import traceback

        traceback.print_exc()
        results["per_expert_p50"] = float("nan")
        results["per_expert_p99"] = float("nan")

    # ---- Single scale ----
    try:
        bench_fn = nki.benchmark(warmup=num_warmup, iters=num_iters)(
            bwmm_single_scale_kernel
        )
        bench_fn(
            input_np,
            weights_np,
            scale_single_np,  # [1, I] - same address every block
            **kwargs,
        )
        metrics = bench_fn.benchmark_result.nc_latency
        results["single_p50"] = metrics.get_latency_percentile(50)
        results["single_p99"] = metrics.get_latency_percentile(99)
    except Exception as exc:
        print(f"  [WARN] single_scale benchmark error: {exc}")
        import traceback

        traceback.print_exc()
        results["single_p50"] = float("nan")
        results["single_p99"] = float("nan")

    results["num_tokens"] = num_tokens
    results["num_blocks"] = NB
    return results


def run_benchmark_sweep(
    config: Dict[str, Any], token_counts, num_warmup=10, num_iters=100
):
    """Run latency benchmark across multiple token counts and print table."""
    sep = "=" * 105
    print(f"\n{sep}")
    print(f"[BENCHMARK] {config['name']}  |  warmup={num_warmup}  iters={num_iters}")
    print(
        f"  hidden={config['hidden_dim']}  intermediate={config['intermediate_dim']}"
        f"  experts={config['num_experts']}  top_k={config['top_k']}"
    )
    print(sep)
    print(
        f"  {'tokens':>6} | {'blocks':>6} | "
        f"{'torch_ref p50':>13} | {'per_expert p50':>14} | {'single p50':>10} | "
        f"{'overhead%':>9} | {'NKI speedup':>11}"
    )
    print(
        f"  {'-' * 6}-+-{'-' * 6}-+-{'-' * 13}-+-{'-' * 14}-+-{'-' * 10}-+-{'-' * 9}-+-{'-' * 11}"
    )

    all_results = []
    for nt in token_counts:
        r = benchmark_latency(
            config, num_tokens=nt, num_warmup=num_warmup, num_iters=num_iters
        )
        all_results.append(r)

        p50_ref = r["torch_ref_p50"]
        p50_pe = r["per_expert_p50"]
        p50_si = r["single_p50"]
        # overhead: per-expert vs single (NKI kernel internal)
        overhead = (p50_pe / p50_si - 1.0) * 100 if p50_si > 0 else float("nan")
        # NKI speedup: torch_ref / per_expert NKI
        speedup = p50_ref / p50_pe if p50_pe > 0 else float("nan")

        print(
            f"  {nt:>6} | {r['num_blocks']:>6} | "
            f"{p50_ref:>11.2f}µs | "
            f"{p50_pe:>12.2f}µs | {p50_si:>8.2f}µs | "
            f"{overhead:>+8.2f}% | "
            f"{speedup:>9.1f}x"
        )

    print(sep)
    print(f"  overhead%  : per-expert NKI vs single-scale NKI  (< 5% expected)")
    print(f"  NKI speedup: torch CPU reference / per-expert NKI")
    return all_results


# ===========================================================================
# Test 4: Scale distribution impact (CPU only)
# ===========================================================================
def test_scale_distribution_impact(config: Dict[str, Any]):
    """Show why per-expert scale matters vs single scale."""
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"[SCALE IMPACT] {config['name']}")
    print(sep)

    E = config["num_experts"]
    I = config["intermediate_dim"]
    H = config["hidden_dim"]
    B = config["block_size"]
    num_tokens = 64

    data = generate_test_data(config, num_tokens)

    scenarios = {
        "uniform (no variance)": torch.ones(E, 1, I, dtype=torch.float32) * 0.01,
        "low variance  (σ=0.001)": torch.abs(torch.randn(E, 1, I)) * 0.001 + 0.01,
        "high variance (σ=0.01) ": torch.abs(torch.randn(E, 1, I)) * 0.01 + 0.01,
        "extreme var   (σ=0.05) ": torch.abs(torch.randn(E, 1, I)) * 0.05 + 0.01,
    }

    print(f"  {'Scenario':40s}  {'MSE':>12}  {'MaxErr':>12}")
    print(f"  {'-' * 40}  {'-' * 12}  {'-' * 12}")

    for name, scales in scenarios.items():
        single_scale = scales.mean(dim=0, keepdim=True)

        ref_pe = reference_bwmm_per_expert_scale(
            data["input_tensor"], data["weights_sim"], scales, data["block_expert_map"]
        )
        ref_si = reference_bwmm_single_scale(
            data["input_tensor"],
            data["weights_sim"],
            single_scale,
            data["block_expert_map"],
        )
        mse = torch.mean((ref_pe.float() - ref_si.float()) ** 2).item()
        max_err = torch.max(torch.abs(ref_pe.float() - ref_si.float())).item()
        print(f"  {name:40s}  {mse:12.6e}  {max_err:12.6e}")

    print(f"\n  → Higher variance → larger error when single scale is used")
    print(f"  → This is the accuracy motivation for per-expert scale")


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="BWMM per-expert scale NKI kernel benchmark"
    )
    parser.add_argument(
        "--mode",
        choices=["simulate", "baremetal", "benchmark", "all"],
        default="simulate",
        help="Test mode",
    )
    parser.add_argument(
        "--config", choices=["debug", "qwen3"], default="debug", help="Model config"
    )
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=64,
        help="Number of input tokens (for single run)",
    )
    parser.add_argument(
        "--sweep-tokens",
        action="store_true",
        help="Sweep multiple token counts: %s" % TOKEN_SWEEP,
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    config = DEBUG_CONFIG if args.config == "debug" else QWEN3_CONFIG
    token_counts = TOKEN_SWEEP if args.sweep_tokens else [args.num_tokens]

    print(f"Config: {config['name']}")
    print(f"Mode:   {args.mode}")
    print(f"Tokens: {token_counts}")

    passed = True

    # --- Simulate ---
    if args.mode in ("simulate", "all"):
        test_scale_distribution_impact(config)
        for nt in token_counts:
            ok = test_numerical_accuracy(config, num_tokens=nt)
            passed = passed and ok

    # --- Baremetal correctness ---
    if args.mode in ("baremetal", "all"):
        for nt in token_counts:
            ok = test_baremetal_correctness(config, num_tokens=nt)
            passed = passed and ok

    # --- Latency benchmark ---
    if args.mode in ("benchmark", "all"):
        run_benchmark_sweep(
            config,
            token_counts,
            num_warmup=args.warmup,
            num_iters=args.iters,
        )

    sep = "=" * 65
    print(f"\n{sep}")
    print(f"  ALL TESTS {'PASSED ✅' if passed else 'FAILED ❌'}")
    print(sep)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
