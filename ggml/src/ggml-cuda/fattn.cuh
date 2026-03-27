#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Fused flash attention + KV cache copy.
// Detected by dst->src[5] != nullptr (k_cur present).
// Runs CPY kernels for k_cur -> k_cache[kv_head] and v_cur -> v_cache[kv_head]
// on the same stream, then dispatches the regular FA kernel.
void ggml_cuda_flash_attn_ext_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_fattn_is_supported(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
