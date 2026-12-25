/*
 * holle_math_kernel.h — HOLLE Math Kernel (KVASIR Engine)
 * Copyright (c) 2026 Aggregat 4 (Chile). SPDX-License-Identifier: Apache-2.0.
 *
 * C ABI for `libholle_math_kernel.a` (Linux x86_64 / Windows x86_64 GNU).
 * Link from the KVASIR runtime or tests:
 *
 *   Linux:   gcc app.c target/release/libholle_math_kernel.a -lm -lpthread -o app
 *   Windows: x86_64-w64-mingw32-gcc app.c \
 *                target/x86_64-pc-windows-gnu/release/libholle_math_kernel.a \
 *                -lsynchronization -lm -o app.exe
 *
 * The Cargo archive for the x86_64-pc-windows-gnu target keeps the `.a`
 * suffix (`libholle_math_kernel.a`); MinGW links it directly.
 *
 * Threading: an engine handle owns persistent workers; do not call destroy
 * concurrently with a forward pass. A handle may be reused for many forwards.
 */
#ifndef HOLLE_MATH_KERNEL_H
#define HOLLE_MATH_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#  define HOLLE_CALL __cdecl
#else
#  define HOLLE_CALL
#endif

/* Compute tier identifiers (HolleCpuCaps.tier). */
#define HOLLE_TIER_SCALAR4X 0u
#define HOLLE_TIER_SSE42    1u
#define HOLLE_TIER_AVX2_FMA 2u

/* Model flags (HolleModelSpec.flags). */
#define HOLLE_FLAG_QKV_BIAS     (1u << 0) /* Qwen-style q/k/v projection biases */
#define HOLLE_FLAG_FFN_BIAS     (1u << 1) /* gate/up/down FFN biases           */
#define HOLLE_FLAG_LM_HEAD_BIAS (1u << 2) /* LM head output bias               */

/* Status / error codes (0 = success). */
#define HOLLE_OK                      0
#define HOLLE_ERR_NULL_ARG           -1
#define HOLLE_ERR_INVALID_SPEC      -10
#define HOLLE_ERR_INVALID_CONFIG    -11
#define HOLLE_ERR_UNSUPPORTED_TIER  -12
#define HOLLE_ERR_WEIGHTS_SIZE      -13
#define HOLLE_ERR_ALLOC             -14
#define HOLLE_ERR_INVALID_TOKEN     -15
#define HOLLE_ERR_EMPTY_INPUT       -16
#define HOLLE_ERR_SEQ_TOO_LONG      -17
#define HOLLE_ERR_OUTPUT_TOO_SMALL  -18
#define HOLLE_ERR_POOL              -19
#define HOLLE_ERR_CACHE_MAGIC       -20
#define HOLLE_ERR_CACHE_VERSION     -21
#define HOLLE_ERR_CACHE_TRUNCATED   -22
#define HOLLE_ERR_CACHE_SIZE        -23
#define HOLLE_ERR_CACHE_HEADER      -24
#define HOLLE_ERR_CACHE_CHECKSUM    -25
#define HOLLE_ERR_CACHE_SPEC        -26
#define HOLLE_ERR_CACHE_LAYOUT      -27
#define HOLLE_ERR_CACHE_ALIGNMENT   -28
#define HOLLE_ERR_IO_READ           -29
#define HOLLE_ERR_IO_WRITE          -30
#define HOLLE_ERR_CACHE_STATE       -31

/* Runtime hardware capabilities discovered through CPUID + XGETBV. */
typedef struct HolleCpuCaps {
    uint32_t tier;              /* HOLLE_TIER_*                                 */
    uint32_t nodes_per_cluster; /* 4, 8 or 16                                   */
    uint32_t l1d_bytes;         /* real L1 data cache size                      */
    uint32_t l2_bytes;          /* real L2 cache size                           */
    uint32_t physical_cores;    /* physical cores used by default               */
    uint32_t logical_cpus;      /* logical CPUs available to the process        */
    uint32_t features;          /* bit0 SSE4.2, bit1 AVX, bit2 AVX2, bit3 FMA   */
    uint32_t cache_line_bytes;  /* 64                                           */
} HolleCpuCaps;

/*
 * Guest architecture descriptor.
 *
 * Tensor shapes:
 *   H   = hidden_size = num_heads * head_dim
 *   KV  = num_kv_heads * head_dim        (GQA group = num_heads / num_kv_heads)
 *   I   = intermediate_size
 *   V   = vocab_size
 *   L   = num_layers
 *
 * Forward semantics (decoder-only, causal, pre-norm, RMSNorm, RoPE half-split,
 * SwiGLU, GQA):
 *   x_t          = token_embedding[token_ids[t]]
 *   repeat L times:
 *     xn         = RMSNorm(x, attn_norm, rms_eps)
 *     q          = xn * Wq^T + bq ; k = xn * Wk^T + bk ; v = xn * Wv^T + bv
 *     q, k       = RoPE(q, k) with theta = rope_theta, positions 0..n_tokens-1
 *     attn       = causal softmax(q k^T / sqrt(head_dim)) v  (GQA grouped)
 *     x          = x + attn * Wo^T
 *     xn2        = RMSNorm(x, ffn_norm, rms_eps)
 *     h          = SiLU(xn2 * Wg^T + bg) * (xn2 * Wu^T + bu)
 *     x          = x + h * Wd^T + bd
 *   logits[t]    = RMSNorm(x_t, final_norm) * lm_head^T + lm_bias
 * Biases marked optional above are enabled by the corresponding flags.
 */
typedef struct HolleModelSpec {
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t flags;
    float    rope_theta;
    float    rms_eps;
} HolleModelSpec;

/*
 * Flat weight blob order (all matrices row-major [out_features][in_features]:
 * y[o] = sum_i W[o*in_features + i] * x[i] + b[o]). Use
 * holle_liquid_model_weights_floats() to obtain the exact f32 count.
 *
 * Global prefix:
 *   token_embedding [V][H]
 *   final_norm      [H]
 *   lm_head         [V][H]
 *   lm_head_bias    [V]                    (if HOLLE_FLAG_LM_HEAD_BIAS)
 * For each layer l = 0..L-1:
 *   attn_norm       [H]
 *   ffn_norm        [H]
 *   wq              [H][H]
 *   bq              [H]                    (if HOLLE_FLAG_QKV_BIAS)
 *   wk              [KV][H]
 *   bk              [KV]                   (if HOLLE_FLAG_QKV_BIAS)
 *   wv              [KV][H]
 *   bv              [KV]                   (if HOLLE_FLAG_QKV_BIAS)
 *   wo              [H][H]
 *   wg              [I][H]
 *   bg              [I]                    (if HOLLE_FLAG_FFN_BIAS)
 *   wu              [I][H]
 *   bu              [I]                    (if HOLLE_FLAG_FFN_BIAS)
 *   wd              [H][I]
 *   bd              [H]                    (if HOLLE_FLAG_FFN_BIAS)
 */

/* Rydberg blocking configuration. base_threshold is relative to the local
 * SwiGLU hidden RMS; layer scale moves from conservative_scale on the first
 * and last layer to aggressive_scale on the deepest middle layer. */
typedef struct HolleRydbergConfig {
    uint32_t enabled;            /* 1 enabled, 0 dense baseline                  */
    float    base_threshold;     /* >= 0, e.g. 0.002 default, 0.25 aggressive   */
    float    conservative_scale; /* entry/exit layers, default 0.25              */
    float    aggressive_scale;   /* middle layers, default 4.0                   */
} HolleRydbergConfig;

/* Statistics of the last forward pass. */
typedef struct HolleForwardStats {
    uint32_t seq_len;
    uint32_t layers;
    uint64_t total_macs;               /* dense-equivalent MACs of the pass      */
    uint64_t rydberg_candidates;       /* SwiGLU base branches evaluated         */
    uint64_t rydberg_blocked;          /* base branches masked off               */
    uint64_t rydberg_renorm_events;    /* tetrahedra with apex renormalisation   */
    uint64_t rydberg_down_macs_saved;  /* down-projection MACs actually skipped  */
    float    rydberg_sparsity_ratio;   /* blocked / candidates                   */
    float    rydberg_ops_saved_ratio;  /* down_macs_saved / total_macs           */
    uint64_t elapsed_ns;               /* monotonic wall time inside forward     */
} HolleForwardStats;

typedef struct HolleStats {
    HolleCpuCaps       cpu;
    uint32_t           threads;          /* participants incl. caller            */
    uint32_t           rydberg_enabled;
    HolleForwardStats  last;
} HolleStats;

/* Opaque molded engine (packed tetrahedral arena + lock-free worker pool). */
typedef struct HolleEngine HolleEngine;
typedef struct HolleKvCache HolleKvCache;

/* --- Functions ---------------------------------------------------------- */

/* Fills runtime CPU capabilities. Returns HOLLE_OK. */
int32_t HOLLE_CALL holle_liquid_cpu_caps(HolleCpuCaps *out);

/* Number of f32 values expected in the weight blob for spec. */
int32_t HOLLE_CALL holle_liquid_model_weights_floats(const HolleModelSpec *spec,
                                                     uint64_t *out_floats);

/* Morphogenesis: detects CPU/cache, picks 4/8/16-node clusters, repacks the
 * blob, distributes visible + projection tensors into tetrahedra and starts
 * the persistent lock-free workers (physical cores by default). Returns NULL
 * on failure; *status is set. */
HolleEngine * HOLLE_CALL holle_liquid_mold(const HolleModelSpec *spec,
                                           const float *weights,
                                           int32_t *status);

/* Extended morphogenesis: threads == 0 selects the CPUID-detected physical
 * core count (e.g. 2 on i5-6200U instead of 4 SMT threads); threads > 0 is an
 * explicit participant count clamped to available logical CPUs. rydberg may be
 * NULL to use the default preset. */
HolleEngine * HOLLE_CALL holle_liquid_mold_ex(const HolleModelSpec *spec,
                                             const float *weights,
                                             uint32_t threads,
                                             const HolleRydbergConfig *rydberg,
                                             int32_t *status);

/* Reconfigures Rydberg blocking (for accuracy/speed experiments). */
int32_t HOLLE_CALL holle_liquid_set_rydberg(HolleEngine *engine,
                                            const HolleRydbergConfig *cfg);

HolleKvCache * HOLLE_CALL holle_kv_alloc(const HolleEngine *engine,
                                         uint32_t max_ctx,
                                         int32_t *status);
int32_t HOLLE_CALL holle_kv_reset(HolleKvCache *kv);
void HOLLE_CALL holle_kv_free(HolleKvCache *kv);
int32_t HOLLE_CALL holle_forward_step(HolleEngine *engine,
                                      HolleKvCache *kv,
                                      uint32_t token_id,
                                      uint32_t pos,
                                      float *logits_out,
                                      HolleStats *stats_out);

/* Runs a forward pass. logits_out must hold n_tokens * vocab_size floats.
 * stats_out may be NULL. Returns HOLLE_OK or a negative code. */
int32_t HOLLE_CALL holle_liquid_forward(HolleEngine *engine,
                                        const uint32_t *token_ids,
                                        uint32_t n_tokens,
                                        float *logits_out,
                                        HolleStats *stats_out);

/* Saves the molded mesh + packed weights as a page-aligned, CRC32-protected
 * `.holle_tetra` file. Returns HOLLE_OK or a negative code. */
int32_t HOLLE_CALL holle_save_tetra_cache(const HolleEngine *engine,
                                          const char *path);

/* Loads `.holle_tetra` zero-copy (one page-aligned read, no weight repacking).
 * `spec` must match the architecture stored in the cache. Returns NULL on
 * failure; *status is set. */
HolleEngine * HOLLE_CALL holle_load_tetra_cache(const HolleModelSpec *spec,
                                                const char *path,
                                                int32_t *status);

/* Extended cache load with explicit threads (0 = physical cores) and Rydberg
 * preset (NULL = default). The cache stores weights + topology, not the
 * preset, so callers can override Rydberg without re-molding. */
HolleEngine * HOLLE_CALL holle_load_tetra_cache_ex(const HolleModelSpec *spec,
                                                   const char *path,
                                                   uint32_t threads,
                                                   const HolleRydbergConfig *rydberg,
                                                   int32_t *status);

/* Fills capabilities + last-forward statistics. */
int32_t HOLLE_CALL holle_liquid_stats(const HolleEngine *engine,
                                      HolleStats *out);

/* Destroys an engine and joins its workers (NULL is a no-op). */
void HOLLE_CALL holle_liquid_destroy(HolleEngine *engine);

/* Returns the `.holle_tetra` format version (currently 1). */
uint32_t HOLLE_CALL holle_liquid_cache_version(void);

/* Writes the default Rydberg configuration (enabled, 0.002, 0.25, 4.0). */
int32_t HOLLE_CALL holle_liquid_default_rydberg(HolleRydbergConfig *out);

/* Writes the balanced Rydberg preset (enabled, 0.04, 0.25, 2.0):
 * synthetic compact/large harnesses measured rel_l2 < 1.5e-3. */
int32_t HOLLE_CALL holle_liquid_balanced_rydberg(HolleRydbergConfig *out);

#ifdef __cplusplus
}
#endif

#endif /* HOLLE_MATH_KERNEL_H */
