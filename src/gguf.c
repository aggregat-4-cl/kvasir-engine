/* gguf.c — bounded GGUF v2/v3 parser, zero-copy mmap and dequantization. */
#include "kvasir.h"

#include <math.h>

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
    char *err;
    size_t errsz;
    int failed;
} Cursor;

static void set_err(Cursor *c, const char *msg) {
    if (!c->failed) {
        c->failed = 1;
        snprintf(c->err, c->errsz, "%s", msg);
    }
}

static int cur_need(Cursor *c, size_t n) {
    if (c->failed) return 0;
    if (n > c->len - c->pos) {
        set_err(c, "unexpected end of file");
        return 0;
    }
    return 1;
}

static uint8_t rd_u8(const uint8_t *p) { return p[0]; }
static uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
static uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}
static float rd_f32(const uint8_t *p) {
    uint32_t u = rd_u32(p);
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static double rd_f64(const uint8_t *p) {
    uint64_t u = rd_u64(p);
    double d;
    memcpy(&d, &u, 8);
    return d;
}

static int cur_bytes(Cursor *c, size_t n, const uint8_t **out) {
    if (!cur_need(c, n)) return 0;
    if (out) *out = c->buf + c->pos;
    c->pos += n;
    return 1;
}

static int cur_u32(Cursor *c, uint32_t *out) {
    const uint8_t *p;
    if (!cur_bytes(c, 4, &p)) return 0;
    *out = rd_u32(p);
    return 1;
}

static int cur_u64(Cursor *c, uint64_t *out) {
    const uint8_t *p;
    if (!cur_bytes(c, 8, &p)) return 0;
    *out = rd_u64(p);
    return 1;
}

static int cur_str(Cursor *c, GgufStr *out) {
    uint64_t n;
    const uint8_t *p;
    if (!cur_u64(c, &n)) return 0;
    if (n > (uint64_t)SIZE_MAX || !cur_bytes(c, (size_t)n, &p)) {
        set_err(c, "invalid string length");
        return 0;
    }
    out->data = (const char *)p;
    out->len = n;
    return 1;
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL: return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16: return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default: return 0;
    }
}

static int parse_array(Cursor *c, GgufKV *kv) {
    uint32_t et;
    uint64_t count;
    if (!cur_u32(c, &et) || !cur_u64(c, &count)) return 0;
    kv->elem_type = et;
    kv->count = count;
    if (count > (uint64_t)1 << 32) {
        set_err(c, "array count too large");
        return 0;
    }
    if (et == GGUF_TYPE_STRING) {
        GgufStr *arr = (GgufStr *)kv_calloc((size_t)count, sizeof(GgufStr));
        kv->strs = arr;
        for (uint64_t i = 0; i < count; ++i) {
            if (!cur_str(c, &arr[i])) return 0;
        }
        return 1;
    }
    size_t es = scalar_size(et);
    if (es == 0) {
        set_err(c, "unsupported GGUF array element type");
        return 0;
    }
    if (count > (uint64_t)SIZE_MAX / es) {
        set_err(c, "array byte size overflow");
        return 0;
    }
    size_t bytes = (size_t)count * es;
    const uint8_t *p;
    if (!cur_bytes(c, bytes, &p)) return 0;
    kv->raw = p;
    kv->raw_len = bytes;
    return 1;
}

static int parse_scalar(Cursor *c, uint32_t type, GgufKV *kv) {
    size_t sz = scalar_size(type);
    const uint8_t *p;
    if (!sz || !cur_bytes(c, sz, &p)) {
        set_err(c, "unsupported or truncated GGUF scalar");
        return 0;
    }
    switch (type) {
        case GGUF_TYPE_UINT8: kv->u = rd_u8(p); break;
        case GGUF_TYPE_INT8: kv->i = (int8_t)rd_u8(p); break;
        case GGUF_TYPE_UINT16: kv->u = rd_u16(p); break;
        case GGUF_TYPE_INT16: kv->i = (int16_t)rd_u16(p); break;
        case GGUF_TYPE_UINT32: kv->u = rd_u32(p); break;
        case GGUF_TYPE_INT32: kv->i = (int32_t)rd_u32(p); break;
        case GGUF_TYPE_FLOAT32: kv->f = rd_f32(p); break;
        case GGUF_TYPE_BOOL: kv->u = rd_u8(p) != 0; break;
        case GGUF_TYPE_UINT64: kv->u = rd_u64(p); break;
        case GGUF_TYPE_INT64: kv->i = (int64_t)rd_u64(p); break;
        case GGUF_TYPE_FLOAT64: kv->f = rd_f64(p); break;
        default: return 0;
    }
    return 1;
}

const char *ggml_type_name(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32: return "F32";
        case GGML_TYPE_F16: return "F16";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        default: return "unknown";
    }
}

static int ggml_block_info(uint32_t t, uint64_t *elems, uint64_t *bytes) {
    /* Certified by hipatia: rt_gguf_block_elems / rt_gguf_block_bytes. */
    uint64_t be = rt_gguf_block_elems(t);
    uint64_t bb = rt_gguf_block_bytes(t);
    if (be == 0 || bb == 0) return -1;
    *elems = be;
    *bytes = bb;
    return 0;
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    uint64_t r = v % a;
    if (r == 0) return v;
    return v + (a - r);
}

int gguf_open(GgufFile *g, const char *path, char *err, size_t errsz) {
    memset(g, 0, sizeof(*g));
    g->map.fd = -1;
    char emsg[256];
    if (kfile_map_readonly(path, &g->map, emsg, sizeof(emsg)) != 0) {
        snprintf(err, errsz, "gguf: %s", emsg);
        return -1;
    }
    Cursor c = {g->map.data, g->map.size, 0, err, errsz, 0};
    const uint8_t *hdr;
    if (!cur_bytes(&c, 24, &hdr)) goto fail;
    uint32_t magic = rd_u32(hdr);
    g->version = rd_u32(hdr + 4);
    g->n_tensors = rd_u64(hdr + 8);
    g->n_kv = rd_u64(hdr + 16);
    /* Certified header policy: magic 0x46554747, version 2..3, bounded counts. */
    if (!rt_gguf_header_ok(magic, g->version, g->n_tensors, g->n_kv)) {
        if (magic != 0x46554747u)
            set_err(&c, "gguf: bad magic (expected 0x46554747, hipatia rt_gguf_header_ok)");
        else if (g->version < 2 || g->version > 3)
            set_err(&c, "gguf: unsupported version (expected 2 or 3)");
        else
            set_err(&c, "gguf: unreasonable metadata/tensor counts");
        goto fail;
    }
    g->kv = (GgufKV *)kv_calloc((size_t)g->n_kv, sizeof(GgufKV));
    for (uint64_t i = 0; i < g->n_kv; ++i) {
        GgufStr key;
        if (!cur_str(&c, &key)) goto fail;
        if (memchr(key.data, '\0', key.len)) {
            set_err(&c, "gguf: NUL in metadata key");
            goto fail;
        }
        g->kv[i].key = kv_strndup(key.data, key.len);
        uint32_t type;
        if (!cur_u32(&c, &type)) goto fail;
        g->kv[i].type = type;
        if (type == GGUF_TYPE_STRING) {
            if (!cur_str(&c, &g->kv[i].str)) goto fail;
        } else if (type == GGUF_TYPE_ARRAY) {
            if (!parse_array(&c, &g->kv[i])) goto fail;
        } else {
            if (!parse_scalar(&c, type, &g->kv[i])) goto fail;
        }
    }
    g->tensors = (GgufTensor *)kv_calloc((size_t)g->n_tensors, sizeof(GgufTensor));
    for (uint64_t i = 0; i < g->n_tensors; ++i) {
        GgufTensor *t = &g->tensors[i];
        GgufStr name;
        if (!cur_str(&c, &name)) goto fail;
        if (memchr(name.data, '\0', name.len)) {
            set_err(&c, "gguf: NUL in tensor name");
            goto fail;
        }
        t->name = kv_strndup(name.data, name.len);
        if (!cur_u32(&c, &t->n_dims)) goto fail;
        if (t->n_dims == 0 || t->n_dims > 4) {
            set_err(&c, "gguf: invalid tensor rank");
            goto fail;
        }
        uint64_t prod = 1;
        for (uint32_t d = 0; d < t->n_dims; ++d) {
            if (!cur_u64(&c, &t->dims[d])) goto fail;
            if (t->dims[d] == 0) {
                set_err(&c, "gguf: zero tensor dimension");
                goto fail;
            }
            if (prod > UINT64_MAX / t->dims[d]) {
                set_err(&c, "gguf: tensor dimension overflow");
                goto fail;
            }
            prod *= t->dims[d];
        }
        if (!cur_u32(&c, &t->ggml_type) || !cur_u64(&c, &t->offset)) goto fail;
        t->n_elements = prod;
        t->row_len = t->dims[0];
        t->n_rows = prod / t->dims[0];
    }

    g->alignment = 32;
    const GgufKV *akv = gguf_find_kv(g, "general.alignment");
    if (akv) {
        uint64_t a = akv->u;
        if (akv->type == GGUF_TYPE_UINT32 || akv->type == GGUF_TYPE_UINT64 ||
            akv->type == GGUF_TYPE_INT32 || akv->type == GGUF_TYPE_INT64) {
            if (a == 0 || a > (1u << 20) || (a & (a - 1)) != 0) {
                set_err(&c, "gguf: invalid general.alignment");
                goto fail;
            }
            g->alignment = a;
        }
    }
    g->data_offset = align_up_u64((uint64_t)c.pos, g->alignment);
    if (g->data_offset > (uint64_t)g->map.size) {
        set_err(&c, "gguf: tensor data starts past end of file");
        goto fail;
    }
    if (!rt_gguf_aligned(g->data_offset, g->alignment)) {
        set_err(&c, "gguf: data section alignment rejected by hipatia");
        goto fail;
    }
    for (uint64_t i = 0; i < g->n_tensors; ++i) {
        GgufTensor *t = &g->tensors[i];
        uint64_t be, bb;
        if (ggml_block_info(t->ggml_type, &be, &bb) != 0) {
            snprintf(err, errsz, "gguf: tensor '%s' uses unsupported type %u",
                     t->name, t->ggml_type);
            goto fail;
        }
        if (t->n_elements % be != 0 || t->row_len % be != 0) {
            snprintf(err, errsz, "gguf: tensor '%s' shape not aligned to %s blocks",
                     t->name, ggml_type_name(t->ggml_type));
            goto fail;
        }
        uint64_t nblocks = t->n_elements / be;
        if (nblocks > 1000000000ULL || bb > 1024ULL) {
            snprintf(err, errsz, "gguf: tensor '%s' block count exceeds certified bound",
                     t->name);
            goto fail;
        }
        /* Certified product: rt_gguf_tensor_bytes(nblocks, bb). */
        t->size_bytes = rt_gguf_tensor_bytes(nblocks, bb);
        if (t->offset > UINT64_MAX - g->data_offset) {
            snprintf(err, errsz, "gguf: tensor '%s' offset overflow", t->name);
            goto fail;
        }
        t->abs_offset = g->data_offset + t->offset;
        /* Certified extent guard: [abs_offset, abs_offset + size) inside mmap. */
        if (!rt_gguf_extent_fits(t->abs_offset, t->size_bytes,
                                 (uint64_t)g->map.size)) {
            snprintf(err, errsz,
                     "gguf: tensor '%s' [%llu, +%llu) exceeds mapped file size %zu",
                     t->name, (unsigned long long)t->abs_offset,
                     (unsigned long long)t->size_bytes, g->map.size);
            goto fail;
        }
    }
    return 0;

fail:
    gguf_close(g);
    return -1;
}

void gguf_close(GgufFile *g) {
    if (!g) return;
    if (g->kv) {
        for (uint64_t i = 0; i < g->n_kv; ++i) {
            free(g->kv[i].key);
            free(g->kv[i].strs);
        }
        free(g->kv);
    }
    if (g->tensors) {
        for (uint64_t i = 0; i < g->n_tensors; ++i) free(g->tensors[i].name);
        free(g->tensors);
    }
    if (g->map.data) kfile_unmap(&g->map);
    memset(g, 0, sizeof(*g));
    g->map.fd = -1;
}

const GgufKV *gguf_find_kv(const GgufFile *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; ++i) {
        if (strcmp(g->kv[i].key, key) == 0) return &g->kv[i];
    }
    return NULL;
}

const GgufTensor *gguf_find_tensor(const GgufFile *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; ++i) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

int gguf_kv_u64(const GgufFile *g, const char *key, uint64_t *out) {
    const GgufKV *kv = gguf_find_kv(g, key);
    if (!kv) return -1;
    switch (kv->type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_BOOL: *out = kv->u; return 0;
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_INT16:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_INT64:
            if (kv->i < 0) return -1;
            *out = (uint64_t)kv->i;
            return 0;
        default: return -1;
    }
}

int gguf_kv_f64(const GgufFile *g, const char *key, double *out) {
    const GgufKV *kv = gguf_find_kv(g, key);
    if (!kv) return -1;
    if (kv->type == GGUF_TYPE_FLOAT32 || kv->type == GGUF_TYPE_FLOAT64) {
        *out = kv->f;
        return 0;
    }
    if (kv->type == GGUF_TYPE_UINT32 || kv->type == GGUF_TYPE_UINT64) {
        *out = (double)kv->u;
        return 0;
    }
    if (kv->type == GGUF_TYPE_INT32 || kv->type == GGUF_TYPE_INT64) {
        *out = (double)kv->i;
        return 0;
    }
    return -1;
}

int gguf_kv_str(const GgufFile *g, const char *key, GgufStr *out) {
    const GgufKV *kv = gguf_find_kv(g, key);
    if (!kv || kv->type != GGUF_TYPE_STRING) return -1;
    *out = kv->str;
    return 0;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void dequant_q8_0(const uint8_t *src, uint64_t nblocks, float *dst) {
    for (uint64_t b = 0; b < nblocks; ++b) {
        const uint8_t *p = src + b * 34;
        float d = f16_to_f32(rd_u16(p));
        const int8_t *qs = (const int8_t *)(p + 2);
        float *out = dst + b * 32;
        for (int i = 0; i < 32; ++i) out[i] = d * (float)qs[i];
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void dequant_q4_k(const uint8_t *src, uint64_t nblocks, float *dst) {
    for (uint64_t b = 0; b < nblocks; ++b) {
        const uint8_t *p = src + b * 144;
        float d_all = f16_to_f32(rd_u16(p));
        float m_all = f16_to_f32(rd_u16(p + 2));
        const uint8_t *scales = p + 4;
        const uint8_t *qs = p + 16;
        float *out = dst + b * 256;
        for (int j = 0; j < 8; j += 2) {
            uint8_t sc, m;
            get_scale_min_k4(j, scales, &sc, &m);
            float d1 = d_all * (float)sc;
            float m1 = m_all * (float)m;
            get_scale_min_k4(j + 1, scales, &sc, &m);
            float d2 = d_all * (float)sc;
            float m2 = m_all * (float)m;
            for (int l = 0; l < 32; ++l)
                out[l] = d1 * (float)(qs[l] & 0x0f) - m1;
            for (int l = 0; l < 32; ++l)
                out[32 + l] = d2 * (float)(qs[l] >> 4) - m2;
            out += 64;
            qs += 32;
        }
    }
}

static void dequant_q6_k(const uint8_t *src, uint64_t nblocks, float *dst) {
    for (uint64_t b = 0; b < nblocks; ++b) {
        const uint8_t *p = src + b * 210;
        const uint8_t *ql = p;
        const uint8_t *qh = p + 128;
        const int8_t *sc = (const int8_t *)(p + 192);
        float d = f16_to_f32(rd_u16(p + 208));
        float *out = dst + b * 256;
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l + 0] = d * (float)sc[is + 0] * (float)q1;
                out[l + 32] = d * (float)sc[is + 2] * (float)q2;
                out[l + 64] = d * (float)sc[is + 4] * (float)q3;
                out[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

int gguf_dequant_tensor(const GgufFile *g, const GgufTensor *t, float *out,
                        uint64_t out_count, char *err, size_t errsz) {
    if (out_count != t->n_elements) {
        snprintf(err, errsz, "dequant: output size mismatch for '%s'", t->name);
        return -1;
    }
    /* Defense-in-depth certified bounds check before touching mmap bytes. */
    if (!rt_gguf_extent_fits(t->abs_offset, t->size_bytes, (uint64_t)g->map.size)) {
        snprintf(err, errsz, "dequant: tensor '%s' fails certified extent guard",
                 t->name);
        return -1;
    }
    const uint8_t *src = g->map.data + t->abs_offset;
    switch (t->ggml_type) {
        case GGML_TYPE_F32:
            for (uint64_t i = 0; i < out_count; ++i) out[i] = rd_f32(src + i * 4);
            break;
        case GGML_TYPE_F16:
            for (uint64_t i = 0; i < out_count; ++i) out[i] = f16_to_f32(rd_u16(src + i * 2));
            break;
        case GGML_TYPE_Q8_0:
            dequant_q8_0(src, out_count / 32, out);
            break;
        case GGML_TYPE_Q4_K:
            dequant_q4_k(src, out_count / 256, out);
            break;
        case GGML_TYPE_Q6_K:
            dequant_q6_k(src, out_count / 256, out);
            break;
        default:
            snprintf(err, errsz, "dequant: unsupported type %u for '%s'",
                     t->ggml_type, t->name);
            return -1;
    }
    return 0;
}
