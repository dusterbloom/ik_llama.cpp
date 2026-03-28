#pragma once

#include "ggml-common.h"

template<typename src_t, typename dst_t>
static __device__ __forceinline__ void convert_flt(const src_t * src, dst_t * dst) {
    if constexpr (std::is_same_v<src_t, dst_t>) {
        *dst = *src;
    } else {
        *dst = float(*src);
    }
}

static __device__ __forceinline__ int best_index_int8(int n, const int8_t * val, float x) {
    if (x <= val[0]) return 0;
    if (x >= val[n-1]) return n-1;
    int ml = 0, mu = n-1;
    while (mu-ml > 1) {
        int mav = (ml+mu)/2;
        if (x < val[mav]) mu = mav; else ml = mav;
    }
    return x - val[mu-1] < val[mu] - x ? mu-1 : mu;
}

static __device__ void quantize_f32_q4_0_block(const float * __restrict__ x, block_q4_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -8;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK4_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 8.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 8.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q4_1_block(const float * __restrict__ x, block_q4_1 * __restrict__ y) {
    float vmin = FLT_MAX;
    float vmax = -FLT_MAX;

    for (int j = 0; j < QK4_1; ++j) {
        const float v = x[j];
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }

    const float d  = (vmax - vmin) / ((1 << 4) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = vmin;

    for (int j = 0; j < QK4_1/2; ++j) {
        const float x0 = (x[0       + j] - vmin)*id;
        const float x1 = (x[QK4_1/2 + j] - vmin)*id;

        const uint8_t xi0 = min(15, (int8_t)(x0 + 0.5f));
        const uint8_t xi1 = min(15, (int8_t)(x1 + 0.5f));

        y->qs[j]  = xi0;
        y->qs[j] |= xi1 << 4;
    }
}

static __device__ void quantize_f32_q5_0_block(const float * __restrict__ x, block_q5_0 * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK5_0; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    const float d  = vmax / -16;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_0/2; ++j) {
        const float x0 = x[0       + j]*id;
        const float x1 = x[QK5_0/2 + j]*id;

        const uint8_t xi0 = min(31, (int8_t)(x0 + 16.5f));
        const uint8_t xi1 = min(31, (int8_t)(x1 + 16.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_0/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q5_1_block(const float * __restrict__ x, block_q5_1 * __restrict__ y) {
    float min = x[0];
    float max = x[0];

    for (int j = 1; j < QK5_1; ++j) {
        const float v = x[j];
        min = v < min ? v : min;
        max = v > max ? v : max;
    }

    const float d  = (max - min) / 31;
    const float id = d ? 1.0f/d : 0.0f;

    y->dm.x = d;
    y->dm.y = min;

    uint32_t qh = 0;
    for (int j = 0; j < QK5_1/2; ++j) {
        const float x0 = (x[0       + j] - min)*id;
        const float x1 = (x[QK5_1/2 + j] - min)*id;

        const uint8_t xi0 = (uint8_t)(x0 + 0.5f);
        const uint8_t xi1 = (uint8_t)(x1 + 0.5f);

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
        qh |= ((xi1 & 0x10u) >> 4) << (j + QK5_1/2);
    }
    memcpy(y->qh, &qh, sizeof(qh));
}

static __device__ void quantize_f32_q8_0_block(const float * __restrict__ x, block_q8_0 * __restrict__ y) {
    float amax = 0.0f; // absolute max

    for (int j = 0; j < QK8_0; j++) {
        const float v = x[j];
        amax = fmaxf(amax, fabsf(v));
    }

    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;

    for (int j = 0; j < QK8_0; ++j) {
        const float x0 = x[j]*id;
        y->qs[j] = roundf(x0);
    }
}

static __device__ void quantize_f32_iq4_nl_block(const float * __restrict__ x, block_iq4_nl * __restrict__ y) {
    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK4_NL; ++j) {
        const float v = x[j];
        if (amax < fabsf(v)) {
            amax = fabsf(v);
            vmax = v;
        }
    }

    float d = vmax / kvalues_iq4nl[0];
    const float id = d ? 1.0f/d : 0.0f;

    float sumqx = 0, sumq2 = 0;
    for (int j = 0; j < QK4_NL/2; ++j) {
        const float x0 = x[0        + j]*id;
        const float x1 = x[QK4_NL/2 + j]*id;
        const uint8_t xi0 = best_index_int8(16, kvalues_iq4nl, x0);
        const uint8_t xi1 = best_index_int8(16, kvalues_iq4nl, x1);
        y->qs[j] = xi0 | (xi1 << 4);
        const float v0 = kvalues_iq4nl[xi0];
        const float v1 = kvalues_iq4nl[xi1];
        const float w0 = x[0        + j]*x[0        + j];
        const float w1 = x[QK4_NL/2 + j]*x[QK4_NL/2 + j];
        sumqx += w0*v0*x[j] + w1*v1*x[QK4_NL/2 + j];
        sumq2 += w0*v0*v0 + w1*v1*v1;
    }

    y->d = sumq2 > 0 ? sumqx/sumq2 : d;
}

static __device__ void quantize_f32_q6_0_block(const float * __restrict__ xi, block_q6_0 * __restrict__ y) {

    float amax = 0.0f;
    float vmax = 0.0f;

    for (int j = 0; j < QK6_0; ++j) {
        const float v  = xi[j];
        const float av = fabsf(xi[j]);
        if (amax < av) {
            amax = av;
            vmax = v;
        }
    }

    const float d  = vmax / -32;
    const float id = d ? 1.0f/d : 0.0f;

    y->d = d;
    memset(y->qh, 0, QK6_0/4);

    for (int j = 0; j < QK6_0/2; ++j) {
        const float x0 = xi[0       + j]*id;
        const float x1 = xi[QK4_0/2 + j]*id;

        const uint8_t xi0 = min(63, (int8_t)(x0 + 32.5f));
        const uint8_t xi1 = min(63, (int8_t)(x1 + 32.5f));

        y->qs[j]  = (xi0 & 0xf) | ((xi1 & 0xf) << 4);
        const uint8_t h = (xi0 >> 4) | ((xi1 >> 4) << 2);
        y->qh[j%(QK6_0/4)] |= (h << 4*(j/(QK6_0/4)));
    }
}

// Wrapper functions for cpy.cu compatibility
static __device__ void cpy_blck_f32_q4_0(const char * cxi, char * cdsti) {
    quantize_f32_q4_0_block((const float *)cxi, (block_q4_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q4_1(const char * cxi, char * cdsti) {
    quantize_f32_q4_1_block((const float *)cxi, (block_q4_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_0(const char * cxi, char * cdsti) {
    quantize_f32_q5_0_block((const float *)cxi, (block_q5_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q5_1(const char * cxi, char * cdsti) {
    quantize_f32_q5_1_block((const float *)cxi, (block_q5_1 *)cdsti);
}

static __device__ void cpy_blck_f32_q6_0(const char * cxi, char * cdsti) {
    quantize_f32_q6_0_block((const float *)cxi, (block_q6_0 *)cdsti);
}

static __device__ void cpy_blck_f32_q8_0(const char * cxi, char * cdsti) {
    quantize_f32_q8_0_block((const float *)cxi, (block_q8_0 *)cdsti);
}

static __device__ void cpy_blck_f32_iq4_nl(const char * cxi, char * cdsti) {
    quantize_f32_iq4_nl_block((const float *)cxi, (block_iq4_nl *)cdsti);
}

// TurboQuant: single-thread block quantize (SRHT + Lloyd-Max)
// Lloyd-Max codebook for N(0,1) - 3-bit
static __device__ const float d_tbq3_cpy_centroids[8] = {
    -2.1519478649f, -1.3439114671f, -0.7560068854f, -0.2450947664f,
     0.2450947664f,  0.7560068854f,  1.3439114671f,  2.1519478649f
};
static __device__ const float d_tbq3_cpy_boundaries[7] = {
    -1.7479296660f, -1.0499591762f, -0.5005508259f, 0.0f,
     0.5005508259f,  1.0499591762f,  1.7479296660f
};
static __device__ const float d_tbq4_cpy_centroids[16] = {
    -2.7643471169f, -2.1048021157f, -1.6544546703f, -1.2904430627f,
    -0.9718584055f, -0.6794737713f, -0.4023510241f, -0.1332771696f,
     0.1332771696f,  0.4023510241f,  0.6794737713f,  0.9718584055f,
     1.2904430627f,  1.6544546703f,  2.1048021157f,  2.7643471169f
};
static __device__ const float d_tbq4_cpy_boundaries[15] = {
    -2.4345746163f, -1.8796283930f, -1.4724488665f, -1.1311507341f,
    -0.8256660884f, -0.5409123977f, -0.2678140968f, 0.0f,
     0.2678140968f,  0.5409123977f,  0.8256660884f,  1.1311507341f,
     1.4724488665f,  1.8796283930f,  2.4345746163f
};
static __device__ const uint32_t d_tbq_cpy_rademacher[4] = {
    0xa3b1c6d9u, 0x7e4f2a85u, 0xd1936cf0u, 0x5b8e47a2u
};

static __device__ void cpy_blck_f32_tbq3_0(const char * cxi, char * cdsti) {
    const float * x = (const float *)cxi;
    block_tbq3_0 * y = (block_tbq3_0 *)cdsti;
    float tmp[128];

    // L2 norm
    float norm = 0.0f;
    for (int j = 0; j < 128; j++) norm += x[j] * x[j];
    norm = sqrtf(norm);
    if (norm < 1e-12f) norm = 1e-12f;

    // Normalize + sign flips
    for (int j = 0; j < 128; j++) {
        float sign = ((d_tbq_cpy_rademacher[j/32] >> (j%32)) & 1) ? -1.0f : 1.0f;
        tmp[j] = (x[j] / norm) * sign;
    }

    // Hadamard 128 (single-thread butterfly)
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i++) {
            int partner = i ^ step;
            if (i < partner) {
                float a = tmp[i], b = tmp[partner];
                tmp[i]       = a + b;
                tmp[partner] = a - b;
            }
        }
    }
    // NOTE: do NOT normalize by 1/sqrt(128) here; centroids are designed for N(0,1)
    // data, and the unnormalized SRHT output already has variance ~1 per element.

    // Lloyd-Max 3-bit quantize + pack
    uint8_t indices[128];
    for (int j = 0; j < 128; j++) {
        float v = tmp[j];
        int idx = 0;
        if (v > d_tbq3_cpy_boundaries[3]) {
            if (v > d_tbq3_cpy_boundaries[5]) idx = v > d_tbq3_cpy_boundaries[6] ? 7 : 6;
            else idx = v > d_tbq3_cpy_boundaries[4] ? 5 : 4;
        } else {
            if (v > d_tbq3_cpy_boundaries[1]) idx = v > d_tbq3_cpy_boundaries[2] ? 3 : 2;
            else idx = v > d_tbq3_cpy_boundaries[0] ? 1 : 0;
        }
        indices[j] = (uint8_t)idx;
    }

    // Pack 3-bit into 48 bytes
    for (int b = 0; b < 48; b++) y->qs[b] = 0;
    for (int j = 0; j < 128; j++) {
        int bit_offset = j * 3;
        int byte_idx = bit_offset / 8;
        int bit_pos  = bit_offset % 8;
        y->qs[byte_idx] |= (indices[j] << bit_pos) & 0xFF;
        if (bit_pos > 5) y->qs[byte_idx + 1] |= indices[j] >> (8 - bit_pos);
    }

    // Norm correction: compute L2 norm of quantized centroids
    float recon_sq = 0.0f;
    for (int j = 0; j < 128; j++) {
        int bit_offset = j * 3;
        int byte_idx = bit_offset / 8;
        int bit_pos  = bit_offset % 8;
        uint16_t raw = (uint16_t)y->qs[byte_idx];
        if (byte_idx + 1 < 48) raw |= (uint16_t)y->qs[byte_idx + 1] << 8;
        int idx = (raw >> bit_pos) & 0x7;
        float c = d_tbq3_cpy_centroids[idx];
        recon_sq += c * c;
    }
    float recon_norm = sqrtf(recon_sq);
    if (recon_norm < 1e-12f) recon_norm = 1e-12f;
    // stored_norm = ||x|| / ||centroids||; dequant is centroid * stored_norm,
    // so the reconstruction equals the original SRHT-domain values at correct scale.
    y->norm = __float2half(norm / recon_norm);
}

static __device__ void cpy_blck_f32_tbq4_0(const char * cxi, char * cdsti) {
    const float * x = (const float *)cxi;
    block_tbq4_0 * y = (block_tbq4_0 *)cdsti;
    float tmp[128];

    // L2 norm
    float norm = 0.0f;
    for (int j = 0; j < 128; j++) norm += x[j] * x[j];
    norm = sqrtf(norm);
    if (norm < 1e-12f) norm = 1e-12f;

    // Normalize + sign flips
    for (int j = 0; j < 128; j++) {
        float sign = ((d_tbq_cpy_rademacher[j/32] >> (j%32)) & 1) ? -1.0f : 1.0f;
        tmp[j] = (x[j] / norm) * sign;
    }

    // Hadamard 128 (single-thread butterfly)
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i++) {
            int partner = i ^ step;
            if (i < partner) {
                float a = tmp[i], b = tmp[partner];
                tmp[i]       = a + b;
                tmp[partner] = a - b;
            }
        }
    }
    // NOTE: do NOT normalize by 1/sqrt(128) here; centroids are designed for N(0,1)
    // data, and the unnormalized SRHT output already has variance ~1 per element.

    // Lloyd-Max 4-bit quantize + nibble pack
    for (int j = 0; j < 64; j++) {
        float v0 = tmp[j*2+0], v1 = tmp[j*2+1];
        int lo = 0, hi = 0;
        // Quantize v0
        if (v0 > d_tbq4_cpy_boundaries[7]) {
            if (v0 > d_tbq4_cpy_boundaries[11]) { if (v0 > d_tbq4_cpy_boundaries[13]) lo = v0 > d_tbq4_cpy_boundaries[14] ? 15 : 14; else lo = v0 > d_tbq4_cpy_boundaries[12] ? 13 : 12; }
            else { if (v0 > d_tbq4_cpy_boundaries[9]) lo = v0 > d_tbq4_cpy_boundaries[10] ? 11 : 10; else lo = v0 > d_tbq4_cpy_boundaries[8] ? 9 : 8; }
        } else {
            if (v0 > d_tbq4_cpy_boundaries[3]) { if (v0 > d_tbq4_cpy_boundaries[5]) lo = v0 > d_tbq4_cpy_boundaries[6] ? 7 : 6; else lo = v0 > d_tbq4_cpy_boundaries[4] ? 5 : 4; }
            else { if (v0 > d_tbq4_cpy_boundaries[1]) lo = v0 > d_tbq4_cpy_boundaries[2] ? 3 : 2; else lo = v0 > d_tbq4_cpy_boundaries[0] ? 1 : 0; }
        }
        // Quantize v1
        if (v1 > d_tbq4_cpy_boundaries[7]) {
            if (v1 > d_tbq4_cpy_boundaries[11]) { if (v1 > d_tbq4_cpy_boundaries[13]) hi = v1 > d_tbq4_cpy_boundaries[14] ? 15 : 14; else hi = v1 > d_tbq4_cpy_boundaries[12] ? 13 : 12; }
            else { if (v1 > d_tbq4_cpy_boundaries[9]) hi = v1 > d_tbq4_cpy_boundaries[10] ? 11 : 10; else hi = v1 > d_tbq4_cpy_boundaries[8] ? 9 : 8; }
        } else {
            if (v1 > d_tbq4_cpy_boundaries[3]) { if (v1 > d_tbq4_cpy_boundaries[5]) hi = v1 > d_tbq4_cpy_boundaries[6] ? 7 : 6; else hi = v1 > d_tbq4_cpy_boundaries[4] ? 5 : 4; }
            else { if (v1 > d_tbq4_cpy_boundaries[1]) hi = v1 > d_tbq4_cpy_boundaries[2] ? 3 : 2; else hi = v1 > d_tbq4_cpy_boundaries[0] ? 1 : 0; }
        }
        y->qs[j] = (uint8_t)((hi << 4) | (lo & 0xf));
    }

    // Norm correction: compute L2 norm of quantized centroids
    float recon_sq = 0.0f;
    for (int j = 0; j < 64; j++) {
        uint8_t packed = y->qs[j];
        float c0 = d_tbq4_cpy_centroids[packed & 0xf];
        float c1 = d_tbq4_cpy_centroids[(packed >> 4) & 0xf];
        recon_sq += c0 * c0 + c1 * c1;
    }
    float recon_norm = sqrtf(recon_sq);
    if (recon_norm < 1e-12f) recon_norm = 1e-12f;
    // stored_norm = ||x|| / ||centroids||; dequant is centroid * stored_norm,
    // so the reconstruction equals the original SRHT-domain values at correct scale.
    y->norm = __float2half(norm / recon_norm);
}

template<typename src_t, typename dst_t>
static __device__ void cpy_1_flt(const char * cxi, char * cdsti) {
    convert_flt((const src_t *)cxi, (dst_t *)cdsti);
}
