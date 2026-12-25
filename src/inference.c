/* inference.c — GGUF model loading, tetrahedral molding, cache reuse and
 * autoregressive generation on top of the HOLLE Math Kernel.
 * Copyright (c) 2026 Aggregat 4 (Chile). Apache-2.0.
 */
#define _GNU_SOURCE
#include "kvasir.h"

#include <math.h>
#include <stdarg.h>
#include <time.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

static void seterr(char *err, size_t errsz, const char *fmt, ...) {
    if (!err || errsz == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errsz, fmt, ap);
    va_end(ap);
}

static uint64_t now_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (uint64_t)((double)c.QuadPart * 1e9 / (double)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static int str_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    size_t nn = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nn && p[i]) {
            char a = p[i];
            char b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
            if (a != b) break;
            i++;
        }
        if (i == nn) return 1;
    }
    return 0;
}

int kvasir_preset_from_name(const char *name, HolleRydbergConfig *out) {
    if (!name || !out) return -1;
    if (strcmp(name, "default") == 0) {
        if (holle_liquid_default_rydberg(out) != 0) return -1;
        out->enabled = 1;
        return 0;
    }
    if (strcmp(name, "balanced") == 0) {
        if (holle_liquid_balanced_rydberg(out) != 0) return -1;
        out->enabled = 1;
        return 0;
    }
    if (strcmp(name, "aggressive") == 0) {
        out->enabled = 1;
        out->base_threshold = 0.25f;
        out->conservative_scale = 0.25f;
        out->aggressive_scale = 4.0f;
        return 0;
    }
    if (strcmp(name, "off") == 0 || strcmp(name, "disabled") == 0 ||
        strcmp(name, "none") == 0) {
        out->enabled = 0;
        out->base_threshold = 0.0f;
        out->conservative_scale = 1.0f;
        out->aggressive_scale = 1.0f;
        return 0;
    }
    return -1;
}

const char *kvasir_preset_name(int preset) {
    switch (preset) {
        case KV_RYDBERG_OFF: return "off";
        case KV_RYDBERG_DEFAULT: return "default";
        case KV_RYDBERG_BALANCED: return "balanced";
        case KV_RYDBERG_AGGRESSIVE: return "aggressive";
        default: return "unknown";
    }
}

static int meta_arch_u64(const GgufFile *g, uint64_t *out,
                         const char *arch, const char *suffix) {
    char key[256];
    if (arch && *arch) {
        snprintf(key, sizeof(key), "%s.%s", arch, suffix);
        if (gguf_kv_u64(g, key, out) == 0) return 0;
    }
    if (gguf_kv_u64(g, suffix, out) == 0) return 0;
    return -1;
}

static int meta_arch_f64(const GgufFile *g, double *out,
                         const char *arch, const char *suffix) {
    char key[256];
    if (arch && *arch) {
        snprintf(key, sizeof(key), "%s.%s", arch, suffix);
        if (gguf_kv_f64(g, key, out) == 0) return 0;
    }
    if (gguf_kv_f64(g, suffix, out) == 0) return 0;
    return -1;
}

typedef struct {
    const GgufFile *g;
    float *dst;
    size_t pos;
    size_t total;
    char *err;
    size_t errsz;
} BlobWriter;

static int write_tensor(BlobWriter *w, const char *name, uint64_t rows,
                        uint64_t cols, int is_matrix, int required) {
    uint64_t want;
    if (is_matrix) {
        if (rows && cols > UINT64_MAX / rows) {
            seterr(w->err, w->errsz, "model: dimension overflow for '%s'", name);
            return -1;
        }
        want = rows * cols;
    } else {
        want = cols;
    }
    if (want > SIZE_MAX - w->pos || w->pos + (size_t)want > w->total) {
        seterr(w->err, w->errsz, "model: blob overflow at '%s'", name);
        return -1;
    }
    const GgufTensor *t = gguf_find_tensor(w->g, name);
    if (!t) {
        if (required) {
            seterr(w->err, w->errsz, "model: required tensor '%s' is missing", name);
            return -1;
        }
        memset(w->dst + w->pos, 0, (size_t)want * sizeof(float));
        w->pos += (size_t)want;
        return 0;
    }
    if (t->n_elements != want) {
        seterr(w->err, w->errsz,
               "model: tensor '%s' has %llu elements, expected %llu",
               name, (unsigned long long)t->n_elements, (unsigned long long)want);
        return -1;
    }
    if (is_matrix) {
        if (t->n_dims != 2 || t->dims[0] != cols || t->dims[1] != rows) {
            seterr(w->err, w->errsz,
                   "model: tensor '%s' shape mismatch (expected [%llu, %llu])",
                   name, (unsigned long long)rows, (unsigned long long)cols);
            return -1;
        }
    }
    char derr[256];
    if (gguf_dequant_tensor(w->g, t, w->dst + w->pos, want, derr, sizeof(derr)) != 0) {
        seterr(w->err, w->errsz, "model: tensor '%s': %s", name, derr);
        return -1;
    }
    w->pos += (size_t)want;
    return 0;
}

int kvasir_model_load(KvasirModel *m, const char *model_path,
                      const LoadOptions *opt_in, char *err, size_t errsz) {
    memset(m, 0, sizeof(*m));
    m->arch_kind = 0;
    LoadOptions opt = opt_in ? *opt_in : (LoadOptions){0};
    if (!model_path || !*model_path) {
        seterr(err, errsz, "model: empty path");
        return -1;
    }

    double t_start = kv_now_ms();
    if (gguf_open(&m->gguf, model_path, err, errsz) != 0) return -1;
    m->weights_blob = NULL;

    GgufStr arch_s;
    if (gguf_kv_str(&m->gguf, "general.architecture", &arch_s) == 0) {
        m->arch_name = kv_strndup(arch_s.data ? arch_s.data : "", arch_s.len);
    } else {
        m->arch_name = kv_strdup("llama");
    }
    const char *arch = m->arch_name;

    uint64_t block_count = 0, emb = 0, ffn = 0, heads = 0, kv_heads = 0;
    uint64_t ctx_len = 0, vocab = 0;
    if (meta_arch_u64(&m->gguf, &block_count, arch, "block_count") != 0 ||
        meta_arch_u64(&m->gguf, &emb, arch, "embedding_length") != 0 ||
        meta_arch_u64(&m->gguf, &ffn, arch, "feed_forward_length") != 0 ||
        meta_arch_u64(&m->gguf, &heads, arch, "attention.head_count") != 0) {
        seterr(err, errsz, "model: missing %s architecture hyperparameters", arch);
        goto fail;
    }
    if (meta_arch_u64(&m->gguf, &kv_heads, arch, "attention.head_count_kv") != 0)
        kv_heads = heads;
    if (meta_arch_u64(&m->gguf, &ctx_len, arch, "context_length") != 0)
        ctx_len = 2048;
    if (ctx_len == 0) ctx_len = 2048;
    if (ctx_len > (1ULL << 20)) ctx_len = 1ULL << 20;

    double rope_theta = 10000.0, rms_eps = 1e-5;
    (void)meta_arch_f64(&m->gguf, &rope_theta, arch, "rope.freq_base");
    if (meta_arch_f64(&m->gguf, &rms_eps, arch, "attention.layer_norm_rms_epsilon") != 0)
        (void)meta_arch_f64(&m->gguf, &rms_eps, arch, "rms_eps");

    const GgufKV *tokkv = gguf_find_kv(&m->gguf, "tokenizer.ggml.tokens");
    if (!tokkv || tokkv->type != GGUF_TYPE_ARRAY || tokkv->count == 0) {
        seterr(err, errsz, "model: tokenizer.ggml.tokens missing");
        goto fail;
    }
    vocab = tokkv->count;
    if (vocab > UINT32_MAX || block_count > UINT32_MAX || emb > UINT32_MAX ||
        ffn > UINT32_MAX || heads > UINT32_MAX || kv_heads > UINT32_MAX) {
        seterr(err, errsz, "model: hyperparameters exceed 32-bit runtime limits");
        goto fail;
    }
    if (emb % heads != 0 || heads % kv_heads != 0) {
        seterr(err, errsz, "model: invalid attention head configuration");
        goto fail;
    }
    uint64_t head_dim = emb / heads;

    if (tokenizer_init(&m->tk, &m->gguf, err, errsz) != 0) goto fail;

    const GgufTensor *emb_t = gguf_find_tensor(&m->gguf, "token_embd.weight");
    if (!emb_t || emb_t->n_dims != 2 || emb_t->dims[0] != emb || emb_t->dims[1] != vocab) {
        seterr(err, errsz, "model: token_embd.weight shape does not match metadata");
        goto fail;
    }

    m->spec.hidden_size = (uint32_t)emb;
    m->spec.intermediate_size = (uint32_t)ffn;
    m->spec.num_layers = (uint32_t)block_count;
    m->spec.num_heads = (uint32_t)heads;
    m->spec.num_kv_heads = (uint32_t)kv_heads;
    m->spec.head_dim = (uint32_t)head_dim;
    m->spec.vocab_size = (uint32_t)vocab;
    m->spec.max_seq_len = (uint32_t)ctx_len;
    m->spec.rope_theta = (float)rope_theta;
    m->spec.rms_eps = (float)rms_eps;
    uint32_t flags = 0;
    char nm[128];
    for (uint64_t l = 0; l < block_count && !(flags & 1u); ++l) {
        snprintf(nm, sizeof(nm), "blk.%llu.attn_q.bias", (unsigned long long)l);
        if (gguf_find_tensor(&m->gguf, nm)) flags |= 1u;
    }
    for (uint64_t l = 0; l < block_count && !(flags & 2u); ++l) {
        snprintf(nm, sizeof(nm), "blk.%llu.ffn_gate.bias", (unsigned long long)l);
        if (gguf_find_tensor(&m->gguf, nm)) flags |= 2u;
        snprintf(nm, sizeof(nm), "blk.%llu.ffn_down.bias", (unsigned long long)l);
        if (gguf_find_tensor(&m->gguf, nm)) flags |= 2u;
    }
    if (gguf_find_tensor(&m->gguf, "output.bias")) flags |= 4u;
    m->spec.flags = flags;

    /* Auto-detect the chat template family. */
    const char *ct = NULL;
    size_t ctlen = 0;
    GgufStr cts;
    if (gguf_kv_str(&m->gguf, "tokenizer.chat_template", &cts) == 0) {
        ct = cts.data;
        ctlen = (size_t)cts.len;
        (void)ctlen;
    }
    uint32_t qwen_hint = (str_contains_ci(arch, "qwen") ||
                          str_contains_ci(arch, "chatml")) ? 1u : 0u;
    uint32_t im_hint = (ct && strstr(ct, "im_start")) ? 1u : 0u;
    /* Certified template selection (hipatia rt_card_template_kind). */
    m->arch_kind = (int)rt_card_template_kind(qwen_hint, im_hint);

    if (holle_liquid_cpu_caps(&m->caps) != 0) {
        memset(&m->caps, 0, sizeof(m->caps));
        m->caps.physical_cores = 2;
        m->caps.logical_cpus = 2;
    }
    /* Certified worker selection: physical cores by default, clamped [1, logical]. */
    opt.threads = rt_inference_choose_threads(opt.threads, m->caps.physical_cores,
                                              m->caps.logical_cpus);
    opt.rydberg_preset = (int)rt_inference_preset_normalize((uint32_t)opt.rydberg_preset);
    int32_t status = 0;
    const char *preset = kvasir_preset_name(opt.rydberg_preset);
    if (kvasir_preset_from_name(preset, &m->rydberg) != 0) {
        seterr(err, errsz, "model: unknown Rydberg preset '%s'", preset);
        goto fail;
    }
    /* Certified Rydberg enable policy (off => 0, all other presets => 1). */
    m->rydberg.enabled = rt_inference_rydberg_enabled((uint32_t)opt.rydberg_preset);
    m->ctx_limit = opt.ctx ? opt.ctx : 2048;
    if (m->ctx_limit > m->spec.max_seq_len) m->ctx_limit = m->spec.max_seq_len;
    if (m->ctx_limit < 2) m->ctx_limit = 2;
    m->cache_path = cache_path_for(model_path, opt.cache_dir);

    int64_t model_mtime = 0, cache_mtime = 0;
    int have_model_mtime = (kfile_mtime_ms(model_path, &model_mtime) == 0);
    if (!opt.no_cache && kfile_exists(m->cache_path) &&
        (!have_model_mtime || (kfile_mtime_ms(m->cache_path, &cache_mtime) == 0 &&
                               cache_mtime >= model_mtime))) {
        double t0 = kv_now_ms();
        HolleEngine *e = holle_load_tetra_cache_ex(&m->spec, m->cache_path,
                                                   opt.threads, &m->rydberg, &status);
        double dt = kv_now_ms() - t0;
        if (e) {
            m->engine = e;
            m->cache_hit = 1;
            {
                HolleStats st;
                if (holle_liquid_stats(e, &st) == 0) m->threads = st.threads;
                else m->threads = opt.threads;
            }
            m->cache_load_ms = dt;
            int32_t kv_status = 0;
            m->kv_cache = holle_kv_alloc(e, m->ctx_limit, &kv_status);
            if (!m->kv_cache) {
                seterr(err, errsz, "model: KV cache allocation failed (status %d)", (int)kv_status);
                holle_liquid_destroy(e);
                m->engine = NULL;
                goto fail;
            }
            m->load_ms = kv_now_ms() - t_start;
            if (opt.verbose) {
                fprintf(stderr,
                        "kvasir: loaded .holle_tetra cache in %.2f ms (%s)\n",
                        dt, m->cache_path);
            }
            return 0;
        }
        if (opt.verbose) {
            fprintf(stderr,
                    "kvasir: cache '%s' rejected (status %d); re-molding\n",
                    m->cache_path, (int)status);
        }
    }

    uint64_t nf = 0;
    if (holle_liquid_model_weights_floats(&m->spec, &nf) != 0 ||
        nf > SIZE_MAX / sizeof(float)) {
        seterr(err, errsz, "model: invalid kernel weight size");
        goto fail;
    }
    if (opt.verbose) {
        fprintf(stderr,
                "kvasir: dequantizing %llu floats (%llu tensors, types F32/F16/Q8_0/Q4_K/Q6_K)\n",
                (unsigned long long)nf, (unsigned long long)m->gguf.n_tensors);
    }
    double t_dq = kv_now_ms();
    float *blob = (float *)kv_malloc((size_t)nf * sizeof(float));
    m->weights_blob = blob;
    uint64_t H = emb, I = ffn, KV = kv_heads * head_dim, V = vocab, L = block_count;
    BlobWriter w = {&m->gguf, blob, 0, (size_t)nf, err, errsz};
    float *embed_base = blob;
    if (write_tensor(&w, "token_embd.weight", V, H, 1, 1) != 0) goto fail_weights;
    if (write_tensor(&w, "output_norm.weight", 1, H, 0, 1) != 0) goto fail_weights;
    {
        const GgufTensor *ot = gguf_find_tensor(&m->gguf, "output.weight");
        if (ot) {
            if (write_tensor(&w, "output.weight", V, H, 1, 1) != 0) goto fail_weights;
        } else {
            if (embed_base + V * H > blob + w.total || w.pos + V * H > w.total) {
                seterr(err, errsz, "model: tied lm_head overflow");
                goto fail_weights;
            }
            memcpy(blob + w.pos, embed_base, (size_t)(V * H) * sizeof(float));
            w.pos += (size_t)(V * H);
        }
    }
    if (flags & 4u) {
        if (write_tensor(&w, "output.bias", 1, V, 0, 0) != 0) goto fail_weights;
    }
    for (uint64_t l = 0; l < L; ++l) {
        char n[128];
#define TNAME(fmt) (snprintf(n, sizeof(n), fmt, (unsigned long long)l), n)
        if (write_tensor(&w, TNAME("blk.%llu.attn_norm.weight"), 1, H, 0, 1) != 0) goto fail_weights;
        if (write_tensor(&w, TNAME("blk.%llu.ffn_norm.weight"), 1, H, 0, 1) != 0) goto fail_weights;
        if (write_tensor(&w, TNAME("blk.%llu.attn_q.weight"), H, H, 1, 1) != 0) goto fail_weights;
        if (flags & 1u) {
            if (write_tensor(&w, TNAME("blk.%llu.attn_q.bias"), 1, H, 0, 0) != 0) goto fail_weights;
        }
        if (write_tensor(&w, TNAME("blk.%llu.attn_k.weight"), KV, H, 1, 1) != 0) goto fail_weights;
        if (flags & 1u) {
            if (write_tensor(&w, TNAME("blk.%llu.attn_k.bias"), 1, KV, 0, 0) != 0) goto fail_weights;
        }
        if (write_tensor(&w, TNAME("blk.%llu.attn_v.weight"), KV, H, 1, 1) != 0) goto fail_weights;
        if (flags & 1u) {
            if (write_tensor(&w, TNAME("blk.%llu.attn_v.bias"), 1, KV, 0, 0) != 0) goto fail_weights;
        }
        if (write_tensor(&w, TNAME("blk.%llu.attn_output.weight"), H, H, 1, 1) != 0) goto fail_weights;
        if (write_tensor(&w, TNAME("blk.%llu.ffn_gate.weight"), I, H, 1, 1) != 0) goto fail_weights;
        if (flags & 2u) {
            if (write_tensor(&w, TNAME("blk.%llu.ffn_gate.bias"), 1, I, 0, 0) != 0) goto fail_weights;
        }
        if (write_tensor(&w, TNAME("blk.%llu.ffn_up.weight"), I, H, 1, 1) != 0) goto fail_weights;
        if (flags & 2u) {
            if (write_tensor(&w, TNAME("blk.%llu.ffn_up.bias"), 1, I, 0, 0) != 0) goto fail_weights;
        }
        if (write_tensor(&w, TNAME("blk.%llu.ffn_down.weight"), H, I, 1, 1) != 0) goto fail_weights;
        if (flags & 2u) {
            if (write_tensor(&w, TNAME("blk.%llu.ffn_down.bias"), 1, H, 0, 0) != 0) goto fail_weights;
        }
#undef TNAME
        (void)l;
    }
    if (w.pos != w.total) {
        seterr(err, errsz, "model: weight blob size mismatch (%zu != %zu)", w.pos, w.total);
        goto fail_weights;
    }
    m->dequant_ms = kv_now_ms() - t_dq;
    m->weights_bytes = nf * sizeof(float);

    double t_mold = kv_now_ms();
    HolleEngine *e = holle_liquid_mold_ex(&m->spec, blob, opt.threads, &m->rydberg, &status);
    m->mold_ms = kv_now_ms() - t_mold;
    free(blob);
    m->weights_blob = NULL;
    if (!e) {
        seterr(err, errsz, "model: holle_liquid_mold_ex failed (status %d)", (int)status);
        goto fail;
    }
    m->engine = e;
    int32_t kv_status = 0;
    m->kv_cache = holle_kv_alloc(e, m->ctx_limit, &kv_status);
    if (!m->kv_cache) {
        seterr(err, errsz, "model: KV cache allocation failed (status %d)", (int)kv_status);
        holle_liquid_destroy(e);
        m->engine = NULL;
        goto fail;
    }
    {
        HolleStats st;
        if (holle_liquid_stats(e, &st) == 0) m->threads = st.threads;
        else m->threads = opt.threads;
    }

    if (!opt.no_cache) {
        double t_save = kv_now_ms();
        int32_t sc = holle_save_tetra_cache(m->engine, m->cache_path);
        if (opt.verbose) {
            if (sc == 0)
                fprintf(stderr, "kvasir: wrote %s in %.2f ms\n",
                        m->cache_path, kv_now_ms() - t_save);
            else
                fprintf(stderr, "kvasir: cache save failed (status %d) for %s\n",
                        (int)sc, m->cache_path);
        }
    }
    m->load_ms = kv_now_ms() - t_start;
    return 0;

fail_weights:
    free(m->weights_blob);
    m->weights_blob = NULL;
fail:
    kvasir_model_free(m);
    if (err && errsz && !err[0])
        seterr(err, errsz, "model load failed");
    return -1;
}

void kvasir_model_free(KvasirModel *m) {
    if (!m) return;
    if (m->kv_cache) holle_kv_free(m->kv_cache);
    m->kv_cache = NULL;
    if (m->engine) holle_liquid_destroy(m->engine);
    m->engine = NULL;
    free(m->weights_blob);
    m->weights_blob = NULL;
    tokenizer_free(&m->tk);
    gguf_close(&m->gguf);
    free(m->arch_name);
    free(m->cache_path);
    m->arch_name = NULL;
    m->cache_path = NULL;
}

/* ------------------------------------------------------------------ sampling */
typedef struct {
    float score;
    uint32_t id;
} Cand;

static uint64_t rng_next(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float rng_float(uint64_t *state) {
    return (float)((rng_next(state) >> 40) * (1.0 / 16777216.0));
}

static void heap_sift_down(Cand *h, size_t n, size_t i) {
    for (;;) {
        size_t l = i * 2 + 1, r = l + 1, smallest = i;
        if (l < n && (h[l].score < h[smallest].score ||
                      (h[l].score == h[smallest].score && h[l].id < h[smallest].id)))
            smallest = l;
        if (r < n && (h[r].score < h[smallest].score ||
                      (h[r].score == h[smallest].score && h[r].id < h[smallest].id)))
            smallest = r;
        if (smallest == i) break;
        Cand t = h[i];
        h[i] = h[smallest];
        h[smallest] = t;
        i = smallest;
    }
}

static void heap_sift_up(Cand *h, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h[p].score < h[i].score ||
            (h[p].score == h[i].score && h[p].id < h[i].id)) break;
        Cand t = h[p];
        h[p] = h[i];
        h[i] = t;
        i = p;
    }
}

static int cand_cmp_desc(const void *a, const void *b) {
    const Cand *x = (const Cand *)a;
    const Cand *y = (const Cand *)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    if (x->id < y->id) return -1;
    if (x->id > y->id) return 1;
    return 0;
}

static int sample_token(const float *logits, uint32_t vocab,
                        const uint32_t *history, size_t n_history,
                        const GenOptions *gen, uint64_t *rng_state,
                        uint32_t *out_id) {
    if (vocab == 0) return -1;
    float *work = NULL;
    /* Repetition penalty is applied on a scratch copy; greedy also uses it. */
    work = (float *)kv_malloc((size_t)vocab * sizeof(float));
    memcpy(work, logits, (size_t)vocab * sizeof(float));
    if (gen->repeat_penalty > 1.0f) {
        for (size_t i = 0; i < n_history; ++i) {
            uint32_t id = history[i];
            if (id >= vocab) continue;
            float v = work[id];
            if (v > 0) work[id] = v / gen->repeat_penalty;
            else work[id] = v * gen->repeat_penalty;
        }
    }
    if (gen->temp <= 1e-5f) {
        uint32_t best = 0;
        float bv = work[0];
        for (uint32_t i = 1; i < vocab; ++i) {
            if (work[i] > bv || (work[i] == bv && i < best)) {
                bv = work[i];
                best = i;
            }
        }
        *out_id = best;
        free(work);
        return 0;
    }
    float inv_t = 1.0f / gen->temp;
    for (uint32_t i = 0; i < vocab; ++i) work[i] *= inv_t;

    int top_k = gen->top_k;
    if (top_k <= 0 || (uint32_t)top_k > vocab) top_k = (int)vocab;
    Cand *cands = (Cand *)kv_malloc((size_t)top_k * sizeof(Cand));
    size_t nc = 0;
    if ((uint32_t)top_k == vocab) {
        for (uint32_t i = 0; i < vocab; ++i) {
            cands[i].score = work[i];
            cands[i].id = i;
        }
        nc = vocab;
    } else {
        /* Min-heap of the best top_k scores. */
        for (uint32_t i = 0; i < vocab; ++i) {
            Cand c = {work[i], i};
            if (nc < (size_t)top_k) {
                cands[nc] = c;
                heap_sift_up(cands, nc);
                nc++;
            } else if (c.score > cands[0].score ||
                       (c.score == cands[0].score && c.id < cands[0].id)) {
                cands[0] = c;
                heap_sift_down(cands, nc, 0);
            }
        }
    }
    qsort(cands, nc, sizeof(Cand), cand_cmp_desc);

    /* Softmax over the sorted shortlist and top-p truncation. */
    double max_score = (double)cands[0].score;
    double sum = 0.0;
    for (size_t i = 0; i < nc; ++i) {
        double w = exp((double)cands[i].score - max_score);
        cands[i].score = (float)w;
        sum += w;
    }
    float top_p = gen->top_p;
    if (!(top_p > 0.0f) || top_p > 1.0f) top_p = 1.0f;
    size_t keep = 0;
    double cum = 0.0;
    for (size_t i = 0; i < nc; ++i) {
        cum += (double)cands[i].score / sum;
        keep++;
        if (cum >= (double)top_p) break;
    }
    if (keep == 0) keep = 1;
    double mass = 0.0;
    for (size_t i = 0; i < keep; ++i) mass += (double)cands[i].score;
    double r = (double)rng_float(rng_state) * mass;
    size_t chosen = keep - 1;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += (double)cands[i].score;
        if (r < acc) {
            chosen = i;
            break;
        }
    }
    *out_id = cands[chosen].id;
    free(cands);
    free(work);
    return 0;
}

static int is_stop_token(const Tokenizer *tk, uint32_t id) {
    uint32_t eos_hit = ((int32_t)id == tk->eos_id) ? 1u : 0u;
    /* Certified stop composition (hipatia rt_inference_is_stop). */
    if (rt_inference_is_stop(eos_hit, 0u)) return 1;
    uint32_t len = 0;
    const char *s = tokenizer_token_text(tk, id, &len);
    if (!s) return 0;
    static const char *markers[] = {
        "<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>",
        "</s>", "<|end|>"
    };
    for (size_t i = 0; i < sizeof(markers) / sizeof(markers[0]); ++i) {
        size_t ml = strlen(markers[i]);
        if (len == ml && memcmp(s, markers[i], ml) == 0) {
            if (rt_inference_is_stop(eos_hit, 1u)) return 1;
        }
    }
    return 0;
}

int kvasir_generate_stream(KvasirModel *m, const Chat *chat, const Card *card,
                           const GenOptions *gen, const StrVec *stop_sequences,
                           ByteBuf *text_out, uint32_t *gen_tokens,
                           HolleStats *stats_out, KvasirStreamCb cb, void *ud,
                           char *err, size_t errsz) {
    if (!m || !m->engine || !chat || !gen || !text_out) {
        seterr(err, errsz, "generate: invalid arguments");
        return -1;
    }
    if (gen->max_tokens < 0 ||
        !rt_inference_budget_ok((uint32_t)gen->max_tokens)) {
        seterr(err, errsz, "generate: max_tokens exceeds certified budget");
        return -1;
    }
    bb_clear(text_out);
    if (gen_tokens) *gen_tokens = 0;

    ByteBuf prompt;
    bb_init(&prompt);
    chat_render(m->arch_kind ? "chatml" : "llama", chat, card, &prompt);
    if (m->tk.add_bos && m->tk.bos_id >= 0 && !m->arch_kind) {
        ByteBuf tmp;
        bb_init(&tmp);
        const char *bs = tokenizer_token_text(&m->tk, (uint32_t)m->tk.bos_id, NULL);
        if (bs) bb_append_str(&tmp, bs);
        bb_append(&tmp, prompt.data ? prompt.data : "", prompt.len);
        bb_free(&prompt);
        prompt = tmp;
    }
    IntVec toks;
    iv_init(&toks);
    if (tokenizer_encode(&m->tk, prompt.data ? prompt.data : "", prompt.len,
                         &toks, err, errsz) != 0) {
        bb_free(&prompt);
        iv_free(&toks);
        return -1;
    }
    bb_free(&prompt);
    if (toks.len == 0) {
        seterr(err, errsz, "generate: prompt encoded to zero tokens");
        iv_free(&toks);
        return -1;
    }
    size_t ctx_limit = m->ctx_limit;
    if (ctx_limit < 2) ctx_limit = 2;
    if (ctx_limit > 1000000000ULL) ctx_limit = 1000000000ULL;
    if (toks.len >= ctx_limit) {
        /* Certified left-truncation bound (hipatia rt_inference_ctx_drop). */
        uint64_t drop64 = rt_inference_ctx_drop((uint64_t)toks.len,
                                                (uint64_t)ctx_limit);
        if (drop64 > (uint64_t)toks.len) drop64 = toks.len;
        size_t drop = (size_t)drop64;
        memmove(toks.data, toks.data + drop, (toks.len - drop) * sizeof(uint32_t));
        toks.len -= drop;
    }

    uint64_t rng_state = gen->use_seed ? gen->seed : 0x9e3779b97f4a7c15ULL;
    if (!gen->use_seed) {
        rng_state ^= (uint64_t)time(NULL) * 0x100000001b3ULL;
        rng_state ^= (uint64_t)(uintptr_t)m ^ ((uint64_t)now_ns() << 1);
        if (rng_state == 0) rng_state = 0x123456789abcdefULL;
    }

    uint64_t nf = 0;
    (void)holle_liquid_model_weights_floats(&m->spec, &nf);
    uint32_t vocab = m->spec.vocab_size;
    if (vocab == 0 || vocab > 1000000000u) {
        seterr(err, errsz, "generate: vocabulary size outside certified range");
        iv_free(&toks);
        return -1;
    }
    float *logits = (float *)kv_malloc((size_t)vocab * sizeof(float));
    if (!logits) {
        seterr(err, errsz, "generate: logits allocation failed");
        iv_free(&toks);
        return -1;
    }
    uint32_t ngen = 0;
    int rc = 0;
    double t_gen0 = kv_now_ms();

    if (!m->kv_cache) {
        int32_t kv_status = 0;
        m->kv_cache = holle_kv_alloc(m->engine, m->ctx_limit, &kv_status);
        if (!m->kv_cache) {
            seterr(err, errsz, "generate: KV cache allocation failed (status %d)", (int)kv_status);
            free(logits);
            iv_free(&toks);
            return -1;
        }
    } else if (holle_kv_reset(m->kv_cache) != 0) {
        seterr(err, errsz, "generate: KV cache reset failed");
        free(logits);
        iv_free(&toks);
        return -1;
    }

    HolleStats st;
    memset(&st, 0, sizeof(st));

    /* Prefill: process prompt/history once, O(1) KV writes per token. */
    for (size_t pos = 0; pos < toks.len; ++pos) {
        if (!rt_kv_pos_valid((uint64_t)pos, (uint64_t)ctx_limit)) {
            seterr(err, errsz, "generate: prompt position outside certified KV context");
            rc = -1;
            break;
        }
        uint64_t need64 = rt_inference_logits_need((uint64_t)vocab,
                                                   (uint64_t)vocab);
        if (!rt_kv_slice_fits(0, (uint64_t)vocab, need64)) {
            seterr(err, errsz, "generate: logits slice outside allocated buffer");
            rc = -1;
            break;
        }
        int32_t fs = holle_forward_step(m->engine, m->kv_cache,
                                        toks.data[pos], (uint32_t)pos,
                                        logits, &st);
        if (fs != 0) {
            seterr(err, errsz, "generate: KV prefill failed (status %d)", (int)fs);
            rc = -1;
            break;
        }
    }

    if (rc == 0) {
        for (int step = 0; step < gen->max_tokens; ++step) {
            if (!rt_kv_pos_valid((uint64_t)toks.len, (uint64_t)ctx_limit)) break;
                /* The prefill already produced logits for the last prompt token.
               At generation steps, add the sampled token at toks.len and
               use its logits to choose the following token. */

            uint64_t need64 = rt_inference_logits_need((uint64_t)vocab,
                                                       (uint64_t)vocab);
            if (!rt_kv_slice_fits(0, (uint64_t)vocab, need64)) {
                seterr(err, errsz, "generate: logits slice outside allocated buffer");
                rc = -1;
                break;
            }
        
        uint32_t next = 0;
        if (sample_token(logits, vocab, toks.data, toks.len, gen, &rng_state, &next) != 0) {
            seterr(err, errsz, "generate: sampling failed");
            rc = -1;
            break;
        }
        if (is_stop_token(&m->tk, next)) break;

        if ((uint64_t)toks.len + 1 > (uint64_t)ctx_limit) {
            seterr(err, errsz, "generate: token position exceeds context");
            rc = -1;
            break;
        }
        iv_push(&toks, next);
        uint32_t next_pos = (uint32_t)(toks.len - 1);
        if (!rt_kv_pos_valid((uint64_t)next_pos, (uint64_t)ctx_limit)) {
            seterr(err, errsz, "generate: generated position outside certified KV context");
            rc = -1;
            break;
        }
        int32_t nfs = holle_forward_step(m->engine, m->kv_cache,
                                         next, next_pos, logits, &st);
        if (nfs != 0) {
            seterr(err, errsz, "generate: KV generation step failed (status %d)", (int)nfs);
            rc = -1;
            break;
        }
        if (stats_out) *stats_out = st;

        ngen++;
        size_t before = text_out->len;
        ByteBuf piece;
        bb_init(&piece);
        if (tokenizer_decode_bytes(&m->tk, next, &piece, 0) == 0) {
            bb_append(text_out, piece.data ? piece.data : "", piece.len);
        }
        bb_free(&piece);

        int stopped = 0;
        if (stop_sequences) {
            for (size_t i = 0; i < stop_sequences->len && !stopped; ++i) {
                const char *ss = stop_sequences->items[i];
                size_t sl = strlen(ss);
                if (sl == 0 || !text_out->data) continue;
                char *hit = strstr(text_out->data, ss);
                if (hit) {
                    text_out->len = (size_t)(hit - text_out->data);
                    text_out->data[text_out->len] = '\0';
                    stopped = 1;
                }
            }
        }
        if (card) {
            for (size_t i = 0; i < card->stop_sequences.len && !stopped; ++i) {
                const char *ss = card->stop_sequences.items[i];
                size_t sl = strlen(ss);
                if (sl == 0 || !text_out->data) continue;
                char *hit = strstr(text_out->data, ss);
                if (hit) {
                    text_out->len = (size_t)(hit - text_out->data);
                    text_out->data[text_out->len] = '\0';
                    stopped = 1;
                }
            }
        }
        if (cb) {
            KvasirStepInfo info;
            info.tokens = ngen;
            info.elapsed_ms = kv_now_ms() - t_gen0;
            info.tok_s = info.elapsed_ms > 0.001
                             ? (double)ngen * 1000.0 / info.elapsed_ms : 0.0;
            info.sparsity = st.last.rydberg_sparsity_ratio;
            info.ops_saved = st.last.rydberg_ops_saved_ratio;
            info.forward_ms = (double)st.last.elapsed_ns / 1e6;
            size_t newlen = text_out->len > before ? text_out->len - before : 0;
            const char *newbytes = newlen ? (text_out->data + before) : "";
            if (cb(newbytes, newlen, &info, ud) != 0) stopped = 1;
        }
        if (stopped) break;
        }
    }
    if (gen_tokens) *gen_tokens = ngen;
    if (stats_out && rc == 0) {
        (void)holle_liquid_stats(m->engine, stats_out);
    }
    free(logits);
    iv_free(&toks);
    return rc;
}

int kvasir_generate(KvasirModel *m, const Chat *chat, const Card *card,
                    const GenOptions *gen, const StrVec *stop_sequences,
                    ByteBuf *text_out, uint32_t *gen_tokens,
                    HolleStats *stats_out, char *err, size_t errsz) {
    return kvasir_generate_stream(m, chat, card, gen, stop_sequences, text_out,
                                  gen_tokens, stats_out, NULL, NULL, err, errsz);
}
