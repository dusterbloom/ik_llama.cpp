//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "fattn-tile-f16.cuh"
#include "fattn-tile-f32.cuh"
#include "fattn-vec-f16-interface.cuh"
#include "fattn-vec-f32-interface.cuh"
#include "fattn-wmma-f16-interface.cuh"
#include "fattn-mma-f16-interface.cuh"
#include "fattn-new-mma.cuh"
#include "fattn.cuh"
#include "cpy.cuh"
#include "convert.cuh"

#include <cstdint>
#include <cstring>

#include "tbq-quant.cuh"

// TBQ FWHT rotation constants for pre-rotating Q before flash attention.
// K/V are stored in SRHT-rotated domain; Q must be rotated to match.
static __constant__ uint32_t d_tbq_rademacher_fattn[4] = {
    0xa3b1c6d9u, 0x7e4f2a85u, 0xd1936cf0u, 0x5b8e47a2u
};

#define FATTN_KQ_STRIDE 256

static inline bool mma_better_than_turing(const int cc) {
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) > CC_TURING;
}

// Forward Walsh-Hadamard Transform for TBQ Q pre-rotation.
// Applies Rademacher sign flips, then 128-point WHT, then normalizes.
// One thread block per 128-element group, 128 threads per block.
static __global__ void k_tbq_fwht_forward(
        const char * __restrict__ src, float * __restrict__ dst,
        const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const int64_t nb0, const int64_t nb1, const int64_t nb2) {
    // Each block handles one 128-element group (one head, one token)
    const int64_t group_idx = blockIdx.x;
    const int64_t total_groups = ne1 * ne2;  // n_tokens * n_heads
    if (group_idx >= total_groups) return;

    // Decompose group index into (token, head)
    const int64_t token_idx = group_idx % ne1;
    const int64_t head_idx  = group_idx / ne1;

    // Source offset using strides (in bytes)
    const int64_t src_offset = token_idx * nb1 + head_idx * nb2 + threadIdx.x * nb0;

    __shared__ float buf[128];

    // 1. Load with Rademacher sign flips (using strides)
    const int word = threadIdx.x / 32;
    const int bit  = threadIdx.x % 32;
    const float sign = (d_tbq_rademacher_fattn[word] >> bit) & 1 ? -1.0f : 1.0f;
    buf[threadIdx.x] = *((const float *)(src + src_offset)) * sign;
    __syncthreads();

    // 2. Parallel FWHT butterfly: 7 passes for 128 elements
    for (int h = 1; h < 128; h *= 2) {
        if (threadIdx.x < 64) {
            const int j = (threadIdx.x / h) * (2 * h) + (threadIdx.x % h);
            const float a = buf[j], b = buf[j + h];
            buf[j] = a + b;
            buf[j + h] = a - b;
        }
        __syncthreads();
    }

    // 3. Normalize by 1/sqrt(128): combined with stored_norm=norm/recon_norm (where recon_norm≈√128),
    //    this gives Q_rot·K_fa = (1/√128)·(norm/√128)·128·q·k/norm = q·k
    constexpr float inv_sqrt_128 = 0.08838834764831845f;  // 1/sqrt(128)
    const int64_t dst_offset = group_idx * 128 + threadIdx.x;
    dst[dst_offset] = buf[threadIdx.x] * inv_sqrt_128;
}

// Persistent Q rotation buffer per device
static float * d_tbq_q_rot_buf[GGML_CUDA_MAX_DEVICES] = {};
static size_t  d_tbq_q_rot_buf_size[GGML_CUDA_MAX_DEVICES] = {};

// Pre-rotate Q for TBQ flash attention. Returns rotated Q buffer, or nullptr if not TBQ.
static float * tbq_rotate_q_if_needed(const ggml_tensor * Q, const ggml_tensor * K, cudaStream_t stream) {
    const bool is_tbq_k = (K->type == GGML_TYPE_TBQ3_0 || K->type == GGML_TYPE_TBQ4_0);
    if (!is_tbq_k || Q->ne[0] % 128 != 0) return nullptr;

    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    const size_t q_size = Q->ne[0] * Q->ne[1] * Q->ne[2] * sizeof(float);
    if (q_size > d_tbq_q_rot_buf_size[device]) {
        if (d_tbq_q_rot_buf[device]) CUDA_CHECK(cudaFree(d_tbq_q_rot_buf[device]));
        CUDA_CHECK(cudaMalloc(&d_tbq_q_rot_buf[device], q_size));
        d_tbq_q_rot_buf_size[device] = q_size;
    }

    const int64_t n_groups = Q->ne[1] * Q->ne[2];  // n_tokens * n_heads
    k_tbq_fwht_forward<<<(int)n_groups, 128, 0, stream>>>(
        (const char *)Q->data, d_tbq_q_rot_buf[device],
        Q->ne[0], Q->ne[1], Q->ne[2],
        Q->nb[0], Q->nb[1], Q->nb[2]);

    return d_tbq_q_rot_buf[device];
}

// TBQ3 bulk dequant to f16 for prefill MMA path.
// Applies full inverse SRHT so output is in original (unrotated) domain.
// Inverse SRHT: WHT butterfly + 1/sqrt(128) normalization + Rademacher sign flips.
static __global__ void k_tbq3_dequant_f16(
        const char * __restrict__ src, half * __restrict__ dst,
        const int64_t ne0, const int64_t ne1,
        const size_t nb1, const size_t nb2) {
    const int64_t row  = blockIdx.x;
    const int64_t head = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid >= ne0) return;

    const char * src_row = src + head * nb2 + row * nb1;
    const int blk_idx  = tid / QK_TBQ3;
    const int j_in_blk = tid % QK_TBQ3;
    const block_tbq3_0 * blk = (const block_tbq3_0 *)src_row + blk_idx;

    const float norm = __half2float(blk->norm);

    // Unpack 3-bit index
    const int bit_ofs = j_in_blk * 3;
    const int byte_idx = bit_ofs / 8;
    const int bit_pos  = bit_ofs % 8;
    int idx = (blk->qs[byte_idx] >> bit_pos);
    if (bit_pos > 5) idx |= ((int)blk->qs[byte_idx + 1]) << (8 - bit_pos);
    idx &= 0x7;

    // Centroid lookup (hardcoded — same values as d_tbq3_centroids_fattn)
    const float centroids[8] = {
        -2.1519478649f, -1.3439114671f, -0.7560068854f, -0.2450947664f,
         0.2450947664f,  0.7560068854f,  1.3439114671f,  2.1519478649f
    };

    // Use shared memory for inverse Hadamard within each 128-element block.
    // smem is sized for up to 256 elements (handles head_dim==128 or 256).
    __shared__ float smem[256];
    const int smem_offset = blk_idx * QK_TBQ3;
    smem[smem_offset + j_in_blk] = centroids[idx];
    __syncthreads();

    // Inverse WHT using proven 128-thread pattern (same as hadamard_128_inplace)
    {
        int partner = j_in_blk ^ 1;
        float a = smem[smem_offset + j_in_blk], b = smem[smem_offset + partner];
        __syncthreads();
        if (j_in_blk < partner) {
            smem[smem_offset + j_in_blk] = a + b;
            smem[smem_offset + partner]   = a - b;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int step = 2; step < 128; step <<= 1) {
        int partner = j_in_blk ^ step;
        float a = smem[smem_offset + j_in_blk], b = smem[smem_offset + partner];
        __syncthreads();
        if (j_in_blk < partner) {
            smem[smem_offset + j_in_blk] = a + b;
            smem[smem_offset + partner]   = a - b;
        }
        __syncthreads();
    }
    smem[smem_offset + j_in_blk] *= 0.08838834764831845f;
    __syncthreads();

    // Inverse Rademacher sign flips (D is its own inverse since D^2 = I)
    const int word = j_in_blk / 32;
    const int bit  = j_in_blk % 32;
    const float sign = (d_tbq_rademacher_fattn[word] >> bit) & 1 ? -1.0f : 1.0f;

    const float val = smem[smem_offset + j_in_blk] * sign * norm;
    dst[row * (ne0 * gridDim.y) + head * ne0 + tid] = __float2half(val);
}

// TBQ4 bulk dequant to f16 for prefill MMA path.
// Applies full inverse SRHT so output is in original (unrotated) domain.
// Inverse SRHT: WHT butterfly + 1/sqrt(128) normalization + Rademacher sign flips.
static __global__ void k_tbq4_dequant_f16(
        const char * __restrict__ src, half * __restrict__ dst,
        const int64_t ne0, const int64_t ne1,
        const size_t nb1, const size_t nb2) {
    const int64_t row  = blockIdx.x;
    const int64_t head = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid >= ne0) return;

    const char * src_row = src + head * nb2 + row * nb1;
    const int blk_idx  = tid / QK_TBQ4;
    const int j_in_blk = tid % QK_TBQ4;
    const block_tbq4_0 * blk = (const block_tbq4_0 *)src_row + blk_idx;

    const float norm = __half2float(blk->norm);

    // Unpack 4-bit nibble
    const int byte_idx = j_in_blk / 2;
    const uint8_t packed = blk->qs[byte_idx];
    const int idx = (j_in_blk & 1) ? ((packed >> 4) & 0xf) : (packed & 0xf);

    // Centroid lookup
    const float centroids[16] = {
        -2.7643471169f, -2.1048021157f, -1.6544546703f, -1.2904430627f,
        -0.9718584055f, -0.6794737713f, -0.4023510241f, -0.1332771696f,
         0.1332771696f,  0.4023510241f,  0.6794737713f,  0.9718584055f,
         1.2904430627f,  1.6544546703f,  2.1048021157f,  2.7643471169f
    };

    // Use shared memory for inverse Hadamard within each 128-element block.
    // smem is sized for up to 256 elements (handles head_dim==128 or 256).
    __shared__ float smem[256];
    const int smem_offset = blk_idx * QK_TBQ4;
    smem[smem_offset + j_in_blk] = centroids[idx];
    __syncthreads();

    // Inverse WHT using proven 128-thread pattern (same as hadamard_128_inplace)
    {
        int partner = j_in_blk ^ 1;
        float a = smem[smem_offset + j_in_blk], b = smem[smem_offset + partner];
        __syncthreads();
        if (j_in_blk < partner) {
            smem[smem_offset + j_in_blk] = a + b;
            smem[smem_offset + partner]   = a - b;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int step = 2; step < 128; step <<= 1) {
        int partner = j_in_blk ^ step;
        float a = smem[smem_offset + j_in_blk], b = smem[smem_offset + partner];
        __syncthreads();
        if (j_in_blk < partner) {
            smem[smem_offset + j_in_blk] = a + b;
            smem[smem_offset + partner]   = a - b;
        }
        __syncthreads();
    }
    smem[smem_offset + j_in_blk] *= 0.08838834764831845f;
    __syncthreads();

    // Inverse Rademacher sign flips (D is its own inverse since D^2 = I)
    const int word = j_in_blk / 32;
    const int bit  = j_in_blk % 32;
    const float sign = (d_tbq_rademacher_fattn[word] >> bit) & 1 ? -1.0f : 1.0f;

    const float val = smem[smem_offset + j_in_blk] * sign * norm;
    dst[row * (ne0 * gridDim.y) + head * ne0 + tid] = __float2half(val);
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    ggml_cuda_set_device(ctx.device);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int32_t precision = KQV->op_params[3];
    const int32_t n_swa = KQV->op_params[4];

    ggml_tensor local_dst, Kl, Vl, Ml;
    if (n_swa > 0) {
        int ntokens = std::max(FATTN_KQ_STRIDE, int(Q->ne[1]));
        int nton = FATTN_KQ_STRIDE*((ntokens + n_swa + FATTN_KQ_STRIDE - 1)/FATTN_KQ_STRIDE);
        int first = K->ne[1] - nton;
        if (first > 0) {
            local_dst = *dst;
            Kl = *K; Kl.ne[1] = nton; Kl.data = (char *)K->data + K->nb[1]*first;
            Vl = *V; Vl.ne[1] = nton; Vl.data = (char *)V->data + V->nb[1]*first;
            Ml = *mask; Ml.ne[0] = nton; Ml.data = (char *)mask->data + mask->nb[0]*first;
            local_dst.src[1] = &Kl;
            local_dst.src[2] = &Vl;
            local_dst.src[3] = &Ml;
            local_dst.op_params[4] = 0;
            dst = &local_dst;
        }
    }

    // TBQ (TurboQuant): K/V in SRHT-rotated domain
    const bool tbq_kv = K->type == GGML_TYPE_TBQ3_0 || K->type == GGML_TYPE_TBQ4_0 ||
                        V->type == GGML_TYPE_TBQ3_0 || V->type == GGML_TYPE_TBQ4_0;
    if (tbq_kv) {
        cudaStream_t stream = ctx.stream();

        {
            // Dequant TBQ K/V to original domain f16 (full inverse SRHT),
            // then run standard MMA kernel with unrotated Q.
            half * k_fp16 = nullptr;
            half * v_fp16 = nullptr;
            ggml_tensor K_f16, V_f16;
            ggml_tensor * orig_k = dst->src[1];
            ggml_tensor * orig_v = dst->src[2];

            if (K->type == GGML_TYPE_TBQ3_0 || K->type == GGML_TYPE_TBQ4_0) {
                const size_t k_size = K->ne[0] * K->ne[1] * K->ne[2] * sizeof(half);
                CUDA_CHECK(cudaMallocAsync(&k_fp16, k_size, stream));
                dim3 grid_k(K->ne[1], K->ne[2]);
                if (K->type == GGML_TYPE_TBQ3_0) {
                    k_tbq3_dequant_f16<<<grid_k, K->ne[0], 0, stream>>>(
                        (const char *)K->data, k_fp16, K->ne[0], K->ne[1], K->nb[1], K->nb[2]);
                } else {
                    k_tbq4_dequant_f16<<<grid_k, K->ne[0], 0, stream>>>(
                        (const char *)K->data, k_fp16, K->ne[0], K->ne[1], K->nb[1], K->nb[2]);
                }
                K_f16 = *K;
                K_f16.type = GGML_TYPE_F16;
                K_f16.data = k_fp16;
                K_f16.nb[0] = sizeof(half);
                K_f16.nb[1] = K->ne[0] * K->ne[2] * sizeof(half);  // token stride = head_dim * n_heads
                K_f16.nb[2] = K->ne[0] * sizeof(half);              // head stride = head_dim
                K_f16.nb[3] = K->ne[0] * K->ne[1] * K->ne[2] * sizeof(half);
                dst->src[1] = &K_f16;
            }

            if (V->type == GGML_TYPE_TBQ3_0 || V->type == GGML_TYPE_TBQ4_0) {
                const size_t v_size = V->ne[0] * V->ne[1] * V->ne[2] * sizeof(half);
                CUDA_CHECK(cudaMallocAsync(&v_fp16, v_size, stream));
                dim3 grid_v(V->ne[1], V->ne[2]);
                if (V->type == GGML_TYPE_TBQ3_0) {
                    k_tbq3_dequant_f16<<<grid_v, V->ne[0], 0, stream>>>(
                        (const char *)V->data, v_fp16, V->ne[0], V->ne[1], V->nb[1], V->nb[2]);
                } else {
                    k_tbq4_dequant_f16<<<grid_v, V->ne[0], 0, stream>>>(
                        (const char *)V->data, v_fp16, V->ne[0], V->ne[1], V->nb[1], V->nb[2]);
                }
                V_f16 = *V;
                V_f16.type = GGML_TYPE_F16;
                V_f16.data = v_fp16;
                V_f16.nb[0] = sizeof(half);
                V_f16.nb[1] = V->ne[0] * V->ne[2] * sizeof(half);  // token stride = head_dim * n_heads
                V_f16.nb[2] = V->ne[0] * sizeof(half);              // head stride = head_dim
                V_f16.nb[3] = V->ne[0] * V->ne[1] * V->ne[2] * sizeof(half);
                dst->src[2] = &V_f16;
            }

            // K/V are now in original domain — use unrotated Q directly
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);

            dst->src[1] = orig_k;
            dst->src[2] = orig_v;
            if (k_fp16) CUDA_CHECK(cudaFreeAsync(k_fp16, stream));
            if (v_fp16) CUDA_CHECK(cudaFreeAsync(v_fp16, stream));
        }

        return;
    }

    // On AMD the tile kernels perform poorly, use the vec kernel instead:
    if (cc >= CC_OFFSET_AMD) {
        if (precision == GGML_PREC_DEFAULT && fast_fp16_available(cc)) {
            ggml_cuda_flash_attn_ext_vec_f16(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        }
        return;
    }

    if (!fast_fp16_available(cc)) {
        if (Q->ne[1] <= 8 || Q->ne[0] == 256) {
            ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_tile_f32(ctx, dst);
        }
        return;
    }

    if (!fp16_mma_available(cc)) {
        if (precision == GGML_PREC_DEFAULT) {
            if (Q->ne[1] <= 8 || Q->ne[0] == 256) {
                ggml_cuda_flash_attn_ext_vec_f16(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_tile_f16(ctx, dst);
            }
        } else {
            if (Q->ne[1] <= 8 || Q->ne[0] == 256) {
                ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_tile_f32(ctx, dst);
            }
        }
        return;
    }

    if (new_mma_available(cc) && K->ne[0] == 128 && V->ne[0] == 128 && Q->ne[0] == 128 && Q->ne[1] == 1 &&
            (Q->ne[2] / K->ne[2] == 12 || Q->ne[2] / K->ne[2] == 6 || Q->ne[2] / K->ne[2] == 10)) {
        ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
        return;
    }

    if (new_mma_available(cc) && K->ne[0] == 256 && V->ne[0] == 256 && Q->ne[0] == 256 && Q->ne[1] == 1 && Q->ne[2] / K->ne[2] == 6) {
        ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
        return;
    }

    const bool gqa_opt_applies = ((Q->ne[2] / K->ne[2]) % 2 == 0) && mask; // The mma-based kernels have GQA-specific optimizations
    // So, not sure why in mainline they thought that for CC_ADA_LOVELACE or when KV cache is not f16 the vector kernels are faster.
    // On my GPU (RTX-4080) MMA is efinitely faster for GQA, both for f16 and for quantized KV cache.
    //const bool mma_needs_data_conversion = K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16;
    //const bool mma_faster_for_bs1 = new_mma_available(cc) && gqa_opt_applies && cc < CC_ADA_LOVELACE && !mma_needs_data_conversion;
    const bool mma_faster_for_bs1 = new_mma_available(cc) && gqa_opt_applies && !(Q->ne[1] == 1 && n_swa > 0 && K->ne[0] == V->ne[0]);
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && K->ne[0] == V->ne[0] && Q->ne[0] % (2*WARP_SIZE) == 0;
    if (Q->ne[1] == 1 && can_use_vector_kernel && !mma_faster_for_bs1 && !ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
        ggml_cuda_flash_attn_ext_vec_f32(ctx, dst);
        return;
    }

    //
    // It turns out the new new MMA implementation is slower than the
    // previous MMA implementation.
    // Hence, we use it only for DeepSeek with MLA enabled, where head sizes are 576, 512,
    // so no other implementation works.
    //

    if (new_mma_available(cc) &&
            ((K->ne[0] == 576 && V->ne[0] == 512) ||
             (K->ne[0] == 320 && V->ne[0] == 256) ||
             (K->ne[0] == 192 && V->ne[0] == 128 && mma_better_than_turing(cc)))) {
        //printf("Using ggml_cuda_flash_attn_ext_mma_new\n");
        ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
        return;
    }

    //
    // We need this because I haven't adapted new MMA kernels to work for different
    // K and V head sizes.
    // We also need it if the new MMA is not available
    //
    if (!new_mma_available(cc) || K->ne[0] != V->ne[0]) {
        ggml_cuda_flash_attn_ext_wmma_f16(ctx, dst);
        return;
    }

    // As mentioned above, the new-new MMA is slower then the new MMA.
    ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
    //ggml_cuda_flash_attn_ext_mma_new(ctx, dst);
}

// Build a synthetic ggml_tensor on the stack that acts as a view into the
// KV cache at position kv_head.  The view has the same shape as cur (the
// unquantised source) but uses the cache type and strides, with its data
// pointer offset to row kv_head.
static void build_cache_view(ggml_tensor & view,
                              const ggml_tensor * cur,
                              const ggml_tensor * cache,
                              int32_t             kv_head) {
    // Zero-initialise so that fields not set below (grad, src, view_src, …)
    // are NULL/0 — ggml_cuda_cpy() only inspects type, ne, nb, and data.
    memset(&view, 0, sizeof(view));

    view.type = cache->type;

    // Shape: same as cur so that nelements(view) == nelements(cur).
    view.ne[0] = cur->ne[0];
    view.ne[1] = cur->ne[1];
    view.ne[2] = cur->ne[2];
    view.ne[3] = cur->ne[3];

    // Strides from the cache so that quantised block layout is respected.
    view.nb[0] = cache->nb[0];
    view.nb[1] = cache->nb[1];
    view.nb[2] = cache->nb[2];
    view.nb[3] = cache->nb[3];

    // Data pointer: advance by kv_head rows in the cache.
    view.data = (char *)cache->data + (size_t)kv_head * cache->nb[1];
}

// Fused KV-cache copy + flash attention.
//
// The fused node carries:
//   src[0] = q          (query tensor)
//   src[1] = k_cache    (full K cache, quantised)
//   src[2] = v_cache    (full V cache, quantised)
//   src[3] = mask
//   src[4] = sinks      (optional)
//   src[5] = k_cur      (current-token K, f32)
//   src[6] = v_cur      (current-token V, f32)
//   op_params[5] = kv_head
//
// Execution order (all on the same CUDA stream via ctx.stream()):
//   1. Copy k_cur  -> k_cache[kv_head … kv_head + n_tokens)
//   2. Copy v_cur  -> v_cache[kv_head … kv_head + n_tokens)
//   3. Regular flash attention over the updated cache
//
// Note: CUDA graph capture of this node is not supported — the two extra CPY
// kernel launches are unconditional and bypass the graph-indirection mechanism.
// This is acceptable for the "minimal fusion" goal; a future optimisation could
// fold the CPY into the FA kernel proper.
void ggml_cuda_flash_attn_ext_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor * k_cur   = dst->src[5];
    ggml_tensor * v_cur   = dst->src[6];
    ggml_tensor * k_cache = dst->src[1];
    ggml_tensor * v_cache = dst->src[2];

    GGML_ASSERT(k_cur   != nullptr && "fused FA: k_cur must not be NULL");
    GGML_ASSERT(v_cur   != nullptr && "fused FA: v_cur must not be NULL");
    GGML_ASSERT(k_cache != nullptr && "fused FA: k_cache must not be NULL");
    GGML_ASSERT(v_cache != nullptr && "fused FA: v_cache must not be NULL");

    int32_t kv_head;
    memcpy(&kv_head, &dst->op_params[5], sizeof(int32_t));

    // --- Step 1: copy k_cur (f32) into k_cache at row kv_head ---
    ggml_tensor k_dst_view;
    build_cache_view(k_dst_view, k_cur, k_cache, kv_head);
    // Bypass CUDA-graph indirection: these CPY ops are not registered as
    // graph nodes so we must not use the graph's dest_ptrs array.
    ggml_cuda_cpy(ctx, k_cur, &k_dst_view, /*disable_indirection=*/true);

    // --- Step 2: copy v_cur (f32) into v_cache at row kv_head ---
    ggml_tensor v_dst_view;
    build_cache_view(v_dst_view, v_cur, v_cache, kv_head);
    ggml_cuda_cpy(ctx, v_cur, &v_dst_view, /*disable_indirection=*/true);

    // --- Step 3: run flash attention over the (now updated) cache ---
    // The FA kernel reads from dst->src[1]/[2] which already point at
    // k_cache/v_cache, so it will see the freshly written rows.
    ggml_cuda_flash_attn_ext(ctx, dst);
}

bool ggml_cuda_fattn_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int32_t precision = KQV->op_params[3];
    const int32_t n_swa = KQV->op_params[4];

    // TBQ types: supported for head_size 128, vec-f16 decode + MMA prefill paths
    if (K->type == GGML_TYPE_TBQ3_0 || K->type == GGML_TYPE_TBQ4_0 ||
        V->type == GGML_TYPE_TBQ3_0 || V->type == GGML_TYPE_TBQ4_0) {
        return (Q->ne[0] == 128 || Q->ne[0] == 256) &&
               Q->ne[0] == K->ne[0] && Q->ne[0] == V->ne[0];
    }

    if (cc >= CC_OFFSET_AMD) {
        return precision == GGML_PREC_DEFAULT ? ggml_cuda_fattn_vec_f16_is_supported(ctx, dst)
                                              : ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
    }

    if (!fast_fp16_available(cc)) {
        if (Q->ne[1] <= 8 || Q->ne[0] == 256) {
            return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
        } else {
            return ggml_cuda_fattn_tile_f32_is_supported(ctx, dst);
        }
    }

    if (!fp16_mma_available(cc)) {
        if (precision == GGML_PREC_DEFAULT) {
            if (Q->ne[1] <= 8 || Q->ne[0] == 256) {
                return ggml_cuda_fattn_vec_f16_is_supported(ctx, dst);
            } else {
                return ggml_cuda_fattn_tile_f16_is_supported(ctx, dst);
            }
        } else {
            if (Q->ne[1] <= 8 || Q->ne[0] == 256) {
                return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
            } else {
                return ggml_cuda_fattn_tile_f32_is_supported(ctx, dst);
            }
        }
    }

    const bool gqa_opt_applies = ((Q->ne[2] / K->ne[2]) % 2 == 0) && mask; // The mma-based kernels have GQA-specific optimizations
    // So, not sure why in mainline they thought that for CC_ADA_LOVELACE or when KV cache is not f16 the vector kernels are faster.
    // On my GPU (RTX-4080) MMA is efinitely faster for GQA, both for f16 and for quantized KV cache.
    //const bool mma_needs_data_conversion = K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16;
    //const bool mma_faster_for_bs1 = new_mma_available(cc) && gqa_opt_applies && cc < CC_ADA_LOVELACE && !mma_needs_data_conversion;
    const bool mma_faster_for_bs1 = new_mma_available(cc) && gqa_opt_applies && !(Q->ne[1] == 1 && n_swa > 0 && K->ne[0] == V->ne[0]);
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && K->ne[0] == V->ne[0] && Q->ne[0] % (2*WARP_SIZE) == 0;
    if (Q->ne[1] == 1 && can_use_vector_kernel && !mma_faster_for_bs1 && !ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
        return ggml_cuda_fattn_vec_f32_is_supported(ctx, dst);
    }

    if (new_mma_available(cc) &&
            (Q->ne[0] == 576 || Q->ne[0] == 320 || (K->ne[0] == 192 && V->ne[0] == 128 && mma_better_than_turing(cc)))) {
        if (Q->ne[0] == 576 || Q->ne[0] == 320) {
            int gqa_ratio = Q->ne[2]/K->ne[2];
            return (gqa_ratio % 4) == 0;
        }
        return true;
    }

    if (!new_mma_available(cc) || K->ne[0] != V->ne[0]) {
        return ggml_cuda_fattn_wmma_f16_is_supported(ctx, dst);
    }

    return ggml_cuda_fattn_mma_f16_is_supported(ctx, dst);
}
