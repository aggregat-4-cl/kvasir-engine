/*
 * c_smoke.c — end-to-end C ABI smoke test for libholle_math_kernel.
 *
 * Build (Linux):
 *   gcc -O2 examples/c_smoke.c target/release/libholle_math_kernel.a -lm -lpthread -o c_smoke
 * Build (Windows cross, MinGW):
 *   x86_64-w64-mingw32-gcc -O2 examples/c_smoke.c \
 *       target/x86_64-pc-windows-gnu/release/holle_math_kernel.lib -o c_smoke.exe
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "holle_math_kernel.h"

static uint64_t rng_state = 0x1234abcd5678ef90ULL;
static uint32_t rng_u32(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (uint32_t)(z >> 32);
}
static float rng_sym(float scale) {
    float u = (float)(rng_u32() >> 8) / (float)(1u << 24);
    return (u * 2.0f - 1.0f) * scale;
}

int main(int argc, char **argv) {
    const char *cache_path = argc > 1 ? argv[1] : "/tmp/opencode/c_smoke.holle_tetra";
    HolleModelSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.hidden_size = 64;
    spec.intermediate_size = 128;
    spec.num_layers = 2;
    spec.num_heads = 4;
    spec.num_kv_heads = 2;
    spec.head_dim = 16;
    spec.vocab_size = 64;
    spec.max_seq_len = 16;
    spec.flags = HOLLE_FLAG_QKV_BIAS | HOLLE_FLAG_FFN_BIAS | HOLLE_FLAG_LM_HEAD_BIAS;
    spec.rope_theta = 10000.0f;
    spec.rms_eps = 1e-5f;

    HolleCpuCaps caps;
    if (holle_liquid_cpu_caps(&caps) != HOLLE_OK) {
        fprintf(stderr, "cpu_caps failed\n");
        return 1;
    }
    printf("tier=%u nodes=%u l1=%u l2=%u phys=%u logical=%u features=0x%x\n",
           caps.tier, caps.nodes_per_cluster, caps.l1d_bytes, caps.l2_bytes,
           caps.physical_cores, caps.logical_cpus, caps.features);
    if (caps.tier > HOLLE_TIER_AVX2_FMA || caps.nodes_per_cluster < 4 ||
        caps.nodes_per_cluster > 16 || caps.physical_cores == 0) {
        fprintf(stderr, "invalid cpu caps\n");
        return 1;
    }

    uint64_t n = 0;
    if (holle_liquid_model_weights_floats(&spec, &n) != HOLLE_OK || n == 0) {
        fprintf(stderr, "weights_floats failed\n");
        return 1;
    }
    float *weights = (float *)malloc((size_t)n * sizeof(float));
    if (!weights) return 1;
    for (uint64_t i = 0; i < n; ++i) weights[i] = rng_sym(0.08f);

    int32_t status = 0;
    HolleEngine *eng = holle_liquid_mold(&spec, weights, &status);
    if (!eng || status != HOLLE_OK) {
        fprintf(stderr, "mold failed status=%d\n", status);
        free(weights);
        return 1;
    }
    free(weights);

    const uint32_t tokens[3] = {1, 7, 42};
    const uint32_t nt = 3;
    const size_t out_n = (size_t)nt * spec.vocab_size;
    float *logits_a = (float *)malloc(out_n * sizeof(float));
    float *logits_b = (float *)malloc(out_n * sizeof(float));
    if (!logits_a || !logits_b) return 1;

    HolleStats stats;
    memset(&stats, 0, sizeof(stats));
    int32_t rc = holle_liquid_forward(eng, tokens, nt, logits_a, &stats);
    if (rc != HOLLE_OK) {
        fprintf(stderr, "forward failed rc=%d\n", rc);
        return 1;
    }
    for (size_t i = 0; i < out_n; ++i) {
        if (!isfinite(logits_a[i])) {
            fprintf(stderr, "non-finite logit at %zu\n", i);
            return 1;
        }
    }
    printf("forward: total_macs=%llu blocked=%llu candidates=%llu sparsity=%.4f ops_saved=%.4f elapsed_ns=%llu\n",
           (unsigned long long)stats.last.total_macs,
           (unsigned long long)stats.last.rydberg_blocked,
           (unsigned long long)stats.last.rydberg_candidates,
           (double)stats.last.rydberg_sparsity_ratio,
           (double)stats.last.rydberg_ops_saved_ratio,
           (unsigned long long)stats.last.elapsed_ns);
    if (stats.last.total_macs == 0 || stats.last.rydberg_sparsity_ratio < 0.0f ||
        stats.last.rydberg_sparsity_ratio > 1.0f) {
        fprintf(stderr, "bad stats\n");
        return 1;
    }

    if (holle_save_tetra_cache(eng, cache_path) != HOLLE_OK) {
        fprintf(stderr, "save cache failed\n");
        return 1;
    }
    HolleEngine *loaded = holle_load_tetra_cache(&spec, cache_path, &status);
    if (!loaded || status != HOLLE_OK) {
        fprintf(stderr, "load cache failed status=%d\n", status);
        return 1;
    }
    /* Re-apply default Rydberg config after loading (the cache stores weights). */
    HolleRydbergConfig rcfg;
    if (holle_liquid_default_rydberg(&rcfg) != HOLLE_OK ||
        holle_liquid_set_rydberg(loaded, &rcfg) != HOLLE_OK) {
        fprintf(stderr, "set_rydberg failed\n");
        return 1;
    }
    rc = holle_liquid_forward(loaded, tokens, nt, logits_b, NULL);
    if (rc != HOLLE_OK) {
        fprintf(stderr, "loaded forward failed rc=%d\n", rc);
        return 1;
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < out_n; ++i) {
        float d = fabsf(logits_a[i] - logits_b[i]);
        if (d > max_diff) max_diff = d;
    }
    printf("cache roundtrip: version=%u max_abs_diff=%.3e\n",
           holle_liquid_cache_version(), (double)max_diff);
    if (max_diff > 1e-6f || holle_liquid_cache_version() != 1) {
        fprintf(stderr, "cache roundtrip mismatch\n");
        return 1;
    }

    HolleStats stats2;
    if (holle_liquid_stats(loaded, &stats2) != HOLLE_OK || stats2.threads == 0) {
        fprintf(stderr, "stats failed\n");
        return 1;
    }
    printf("loaded stats: threads=%u rydberg_enabled=%u last_seq=%u\n",
           stats2.threads, stats2.rydberg_enabled, stats2.last.seq_len);

    holle_liquid_destroy(loaded);
    holle_liquid_destroy(eng);
    free(logits_a);
    free(logits_b);
    printf("C ABI smoke test OK\n");
    return 0;
}
