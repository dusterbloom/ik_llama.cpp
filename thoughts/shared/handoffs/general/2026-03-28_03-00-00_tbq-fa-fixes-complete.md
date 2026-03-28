---
date: "2026-03-28T03:00:00+01:00"
session_name: general
git_commit: 556b6da60
branch: feat/turboquant-cuda-kvcache
repository: ik_llama.cpp
topic: "TBQ Flash Attention Fixes — Complete + hs256 Support"
tags: [cuda, flash-attention, turboquant, kv-cache, bugfix, performance]
status: complete
last_updated: "2026-03-28"
type: completion_report
---

# Completion Report: TBQ Flash Attention Fixes

## Summary

Fixed 4 critical bugs in TBQ flash attention, added hs256 support, and validated on production models. TBQ FA now works correctly with near-zero quality loss.

## Commits (this session)

1. `36d7d60ca` — Norm correction + remove pre-quant 1/√128
2. `051af391c` — FA dequant with full inverse SRHT + correct K/V layout
3. `3db67128f` — V un-rotation at graph level (added)
4. `18f8846b4` — V un-rotation removed (FA dequant handles it)
5. `556b6da60` — hs256 TBQ template instances

Pushed to: https://github.com/dusterbloom/ik_llama.cpp/tree/feat/turboquant-cuda-kvcache

## Bugs Found & Fixed

### Bug 1: Pre-quant 1/√128 normalization destroyed centroid utilization
- **Problem**: Lloyd-Max centroids designed for N(0,1), but 1/√128 scaling gave variance 1/128. Only 2 of 16 centroids used.
- **Fix**: Remove 1/√128 from quant path. Add norm correction: stored_norm = ||x|| / ||centroids||.
- **Impact**: PPL 60,000 → 60 (non-FA path)

### Bug 2: FA dequant kernels produced rotated-domain values
- **Problem**: k_tbq4_dequant_f16 did centroid*norm (rotated domain). MMA kernel needs original-domain values.
- **Fix**: Apply full inverse SRHT (WHT butterfly + 1/√128 + Rademacher signs) in dequant kernel. Skip Q pre-rotation for prefill path.
- **Impact**: Required for FA correctness

### Bug 3: K_f16/V_f16 memory layout mismatch
- **Problem**: Dequant wrote head-major [h0t0,h0t1,...,h1t0,...] but MMA kernel expects token-major [h0t0,h1t0,...,h0t1,...].
- **Fix**: Changed output index from `head*(ne1*ne0)+row*ne0+tid` to `row*(ne0*gridDim.y)+head*ne0+tid`. Fixed K_f16/V_f16 stride setup to match.
- **Impact**: PPL 3.4M → 58.5 (FA path)

### Bug 4: Graph-level V un-rotation double-applied inverse
- **Problem**: FA dequant now applies full inverse SRHT. Graph-level ggml_mul_mat un-rotation was double-inverting.
- **Fix**: Removed graph-level un-rotation block from llama-build-context.cpp.
- **Impact**: PPL 2.77M → 60.29 (tbq4 K+V)

## Benchmark Results

### Qwen3.5-9B (head_dim=256, GQA 16:4)

| Config | PPL | Delta |
|---|---|---|
| f16 baseline | 8.1961 | — |
| tbq4 K + f16 V, FA=1 | 8.2046 | +0.10% |
| tbq4 K + tbq4 V, FA=1 | 8.2113 | +0.19% |
| tbq3 K + f16 V, FA=1 | 8.2115 | +0.19% |

### Qwen3.5-35B-A3B (head_dim=256, MoE 256/8)

| Config | PPL | Delta | Speed |
|---|---|---|---|
| f16 baseline | 6.6884 | — | 1.03 s/pass |
| tbq4 K + f16 V, FA=1 | 6.6965 | +0.12% | 0.94 s/pass |
| tbq3 K + f16 V, FA=1 | 6.7155 | +0.41% | 0.96 s/pass |
| tbq4 K + tbq4 V, FA=1 | 6.7146 | +0.39% | 3.01 s/pass |

### Qwen3-1.7B (head_dim=128, small model)

| Config | PPL | Notes |
|---|---|---|
| f16 baseline | 15.04 | |
| tbq4 K + f16 V, FA=1 | 58.53 | Small models amplify quant error |
| tbq4 K + f16 V, non-FA | 60.13 | |

## Architecture

### Prefill Path (current, working)
1. Dequant TBQ K/V → f16 with full inverse SRHT (original domain)
2. Set contiguous strides on K_f16/V_f16 matching native layout
3. Run standard MMA FA with unrotated Q
4. Free temp buffers

### Decode Path (native vec_dot, for future optimization)
1. FWHT kernel pre-rotates Q (stride-aware, reads via nb[] strides)
2. Q_rot strides reset to contiguous
3. Vec-f16 kernel with native TBQ centroid*norm dot product
4. Currently NOT used (all paths go through prefill dequant for correctness)

### Key Design Decision
The vLLM approach won: "dequantize to FP16 before Flash Attention" is simpler and correct. The rotated-domain dot product approach (pre-rotate Q, skip K dequant) is theoretically faster for decode but has multiple footguns (stride handling, layout assumptions, scaling factors). The decode vec_dot path exists but is disabled.

## Remaining Work

### 1. Nemotron-Cascade-2 Support
Model uses `nemotron_h_moe` architecture (hybrid Mamba-2 + Transformer). Not in ik_llama.cpp's arch registry. Upstream ggml-org/llama.cpp added it in PR #15507 (commit e8d99dd0b). Cherry-pick has conflicts in all 7 files — needs manual port.

Model path: `/mnt/f/models/nvidia_Nemotron-Cascade-2-30B-A3B-IQ4_XS.gguf` (17GB)

### 2. Decode Path Optimization
Re-enable native TBQ vec_dot for decode (ne[1]==1) to avoid full KV cache dequant every token. Requires fixing the stride-aware FWHT to work correctly with the current norm correction.

### 3. TBQ Quality on Small Models
PPL ~60 on 1.7B vs ~40 for q4_0. Consider: layer-adaptive quantization (spiritbuun's approach), QJL correction for turbo4, or skip TBQ on small models.

### 4. Larger Context Testing
Current tests use c=512. Test with c=8192+ to verify memory savings and long-context stability.

## Learnings

### Critical: Memory Layout Matters
The MMA kernel expects K in token-major (interleaved heads) layout. Mismatch produces garbage with no error. Always check native tensor layout via ggml_view_3d strides before creating f16 temp buffers.

### Q Tensor Contiguity
Graph-builder Q is permuted (non-contiguous). Any kernel reading Q data must use strides or copy to contiguous buffer first. The FWHT kernel was reading garbled data for 6+ hours before this was caught.

### Small vs Large Model Sensitivity
TBQ quantization noise is tolerable on 9B+ models (+0.1-0.4% PPL) but catastrophic on 1.7B (+300%). The SRHT spreads error uniformly, which small models can't absorb.
