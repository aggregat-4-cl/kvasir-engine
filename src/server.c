/* server.c — Othila AIOS HTTP/API server for KVASIR ENGINE v1.1 — KV-Cache & Rydberg Precision.
 * Serves the embedded HUD, official logos, OpenAI-compatible /v1 endpoints
 * with token-by-token SSE generation, telemetry, proof status and live
 * model/card/rydberg control.
 * Copyright (c) 2026 Aggregat 4 (Chile). Apache-2.0.
 */
#define _POSIX_C_SOURCE 200809L
#include "kvasir.h"
#include "proof_summary.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <time.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
typedef SOCKET kv_sock;
typedef int kv_socklen;
#  define KV_INVALID_SOCKET INVALID_SOCKET
static void kv_sock_close(kv_sock s) { if (s != INVALID_SOCKET) closesocket(s); }
#else
#  include <unistd.h>
#  include <dirent.h>
#  include <strings.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <sys/socket.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <arpa/inet.h>
#  include <pthread.h>
typedef int kv_sock;
typedef socklen_t kv_socklen;
#  define KV_INVALID_SOCKET (-1)
static void kv_sock_close(kv_sock s) { if (s >= 0) close(s); }
#endif

#ifndef PATH_MAX
#  define PATH_MAX 4096
#endif

#define MAX_BODY (4u * 1024u * 1024u)
#define HIST_MAX 30

extern const unsigned char kvasir_logo_png[];
extern const unsigned int kvasir_logo_png_len;
extern const unsigned char othila_logo_png[];
extern const unsigned int othila_logo_png_len;

static const char *const PROOF_NAMES[] = KV_PROOF_MOD_NAMES;
static const int PROOF_FUNCS[] = KV_PROOF_MOD_FUNCS;
static const char *const PROOF_MOD_STATUS[] = KV_PROOF_MOD_STATUS;

/* ------------------------------------------------------------- shared state */
typedef struct {
    KvasirModel *model;
    KvasirModel *model_owned;
    Card *card;
    Card *card_owned;
    int have_card;
    char model_path[PATH_MAX];
    char card_path[PATH_MAX];
    int port;
    int rydberg_preset;
    volatile int abort_flag;
    uint64_t req_seq;
    uint64_t gen_seq;

    /* Protected by g_tel_mu */
    int generating;
    double last_tok_s;
    double last_mem_gbps;
    double last_sparsity;
    double last_ops_saved;
    double last_ms;
    double last_forward_ms;
    uint32_t last_tokens;
    double speed_hist[HIST_MAX];
    int hist_len;
    uint64_t total_tokens;

    /* Metadata snapshot for lock-free telemetry/models/card reads */
    char snap_model_path[PATH_MAX];
    char snap_card_path[PATH_MAX];
    char snap_card_name[256];
    char snap_arch[64];
    char snap_simd[16];
    char snap_rydberg[24];
    char *snap_card_json;
    int snap_cache_hit;
    int snap_has_card;
    double snap_load_ms;
    double snap_mold_ms;
    double snap_cache_load_ms;
    uint64_t snap_weights_bytes;
    uint32_t snap_ctx_limit;
    uint32_t snap_max_seq;
    uint32_t snap_threads;
    uint32_t snap_phys;
    uint32_t snap_logical;
    uint32_t snap_nodes;
    uint32_t snap_layers;
    uint32_t snap_hidden;
    uint32_t snap_vocab;
    uint32_t snap_heads;
    uint32_t snap_kv_heads;
    uint32_t cfg_ctx;
    uint32_t cfg_threads;
} ServerState;

static ServerState g_srv;

#if defined(_WIN32)
static CRITICAL_SECTION g_gen_mu;
static CRITICAL_SECTION g_tel_mu;
static void gen_lock(void) { EnterCriticalSection(&g_gen_mu); }
static void gen_unlock(void) { LeaveCriticalSection(&g_gen_mu); }
static void tel_lock(void) { EnterCriticalSection(&g_tel_mu); }
static void tel_unlock(void) { LeaveCriticalSection(&g_tel_mu); }
static void server_mu_init(void) {
    InitializeCriticalSection(&g_gen_mu);
    InitializeCriticalSection(&g_tel_mu);
}
#else
static pthread_mutex_t g_gen_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_tel_mu = PTHREAD_MUTEX_INITIALIZER;
static void gen_lock(void) { pthread_mutex_lock(&g_gen_mu); }
static void gen_unlock(void) { pthread_mutex_unlock(&g_gen_mu); }
static void tel_lock(void) { pthread_mutex_lock(&g_tel_mu); }
static void tel_unlock(void) { pthread_mutex_unlock(&g_tel_mu); }
static void server_mu_init(void) {}
#endif

/* ---------------------------------------------------------------- low level */
static int sock_recv_some(kv_sock fd, void *buf, size_t n) {
    if (n == 0) return 0;
#if defined(_WIN32)
    int k = recv(fd, (char *)buf, (int)(n > 65536 ? 65536 : n), 0);
    if (k < 0 && WSAGetLastError() == WSAEWOULDBLOCK) { Sleep(1); return 0; }
    return k;
#else
    ssize_t k;
    do { k = recv(fd, buf, n, 0); } while (k < 0 && errno == EINTR);
    return (int)k;
#endif
}

static int sock_send_all(kv_sock fd, const void *data, size_t len) {
    const char *p = (const char *)data;
    while (len > 0) {
#if defined(_WIN32)
        int chunk = (int)(len > 65536 ? 65536 : len);
        int k = send(fd, p, chunk, 0);
#else
        ssize_t k = send(fd, p, len, MSG_NOSIGNAL);
#endif
        if (k <= 0) {
#if defined(_WIN32)
            if (k < 0 && WSAGetLastError() == WSAEWOULDBLOCK) { Sleep(1); continue; }
#else
            if (k < 0 && errno == EINTR) continue;
#endif
            return -1;
        }
        p += k;
        len -= (size_t)k;
    }
    return 0;
}

static long now_epoch(void) { return (long)time(NULL); }

static void json_escape(ByteBuf *out, const char *s, size_t len) {
    if (!s) return;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': bb_append_str(out, "\\\""); break;
            case '\\': bb_append_str(out, "\\\\"); break;
            case '\b': bb_append_str(out, "\\b"); break;
            case '\f': bb_append_str(out, "\\f"); break;
            case '\n': bb_append_str(out, "\\n"); break;
            case '\r': bb_append_str(out, "\\r"); break;
            case '\t': bb_append_str(out, "\\t"); break;
            default:
                if (c < 0x20) {
                    char tmp[8];
                    snprintf(tmp, sizeof(tmp), "\\u%04x", (unsigned)c);
                    bb_append_str(out, tmp);
                } else {
                    bb_append_byte(out, c);
                }
                break;
        }
    }
}

static void json_append_string(ByteBuf *b, const char *s) {
    bb_append_byte(b, '"');
    if (s) json_escape(b, s, strlen(s));
    bb_append_byte(b, '"');
}

static void http_send(kv_sock fd, int code, const char *reason,
                      const char *ctype, const void *body, size_t len) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
                     "HTTP/1.1 %d %s\r\n"
                     "Content-Type: %s\r\n"
                     "Content-Length: %zu\r\n"
                     "Access-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: Content-Type\r\n"
                     "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                     "Cache-Control: no-store\r\n"
                     "Connection: close\r\n\r\n",
                     code, reason, ctype, len);
    if (n < 0) return;
    if (sock_send_all(fd, hdr, (size_t)n) != 0) return;
    if (len > 0) sock_send_all(fd, body, len);
}

static void http_send_error(kv_sock fd, int code, const char *reason,
                            const char *msg) {
    ByteBuf b;
    bb_init(&b);
    bb_append_str(&b, "{\"error\":{\"message\":");
    json_append_string(&b, msg ? msg : reason);
    bb_append_str(&b, ",\"type\":\"kvasir_error\"}}");
    http_send(fd, code, reason, "application/json", b.data, b.len);
    bb_free(&b);
}

static void http_send_json(kv_sock fd, int code, const char *reason, ByteBuf *b) {
    http_send(fd, code, reason, "application/json", b->data ? b->data : "{}",
              b->data ? b->len : 2);
}

/* ------------------------------------------------------------- telemetry */
static const char *simd_tier_name(uint32_t tier) {
    if (tier == 2) return "AVX2+FMA";
    if (tier == 1) return "SSE4.2";
    return "SCALAR-4X";
}

static char *build_card_json(const Card *c) {
    ByteBuf b;
    bb_init(&b);
    if (!c) {
        bb_append_str(&b, "{\"active\":false}");
        return b.data;
    }
    bb_append_str(&b, "{\"active\":true,\"name\":");
    json_append_string(&b, c->name ? c->name : "");
    bb_append_str(&b, ",\"system_prompt\":");
    json_append_string(&b, c->system_prompt ? c->system_prompt : "");
    bb_append_str(&b, ",\"personality\":");
    json_append_string(&b, c->personality ? c->personality : "");
    bb_append_str(&b, ",\"rules\":[");
    for (size_t i = 0; i < c->rules.len; ++i) {
        if (i) bb_append_byte(&b, ',');
        json_append_string(&b, c->rules.items[i]);
    }
    bb_append_str(&b, "],\"stop_sequences\":[");
    for (size_t i = 0; i < c->stop_sequences.len; ++i) {
        if (i) bb_append_byte(&b, ',');
        json_append_string(&b, c->stop_sequences.items[i]);
    }
    bb_append_str(&b, "],\"examples\":[");
    for (size_t i = 0; i < c->n_examples; ++i) {
        if (i) bb_append_byte(&b, ',');
        bb_append_str(&b, "{\"user\":");
        json_append_string(&b, c->examples[i].user ? c->examples[i].user : "");
        bb_append_str(&b, ",\"assistant\":");
        json_append_string(&b, c->examples[i].assistant ? c->examples[i].assistant : "");
        bb_append_byte(&b, '}');
    }
    bb_append_str(&b, "]}");
    return b.data;
}

/* Publish immutable metadata snapshot for /v1/telemetry, /v1/models, /v1/card.
 * Caller holds gen_lock (or is single-threaded during startup). */
static void publish_meta(const KvasirModel *m, const Card *card,
                         const char *model_path, const char *card_path) {
    char *card_json = build_card_json(card);
    tel_lock();
    if (g_srv.snap_card_json) free(g_srv.snap_card_json);
    g_srv.snap_card_json = card_json;
    g_srv.snap_has_card = card ? 1 : 0;
    snprintf(g_srv.snap_model_path, sizeof(g_srv.snap_model_path), "%s",
             model_path ? model_path : "");
    snprintf(g_srv.snap_card_path, sizeof(g_srv.snap_card_path), "%s",
             card_path ? card_path : "");
    snprintf(g_srv.snap_card_name, sizeof(g_srv.snap_card_name), "%s",
             (card && card->name) ? card->name : "");
    snprintf(g_srv.snap_rydberg, sizeof(g_srv.snap_rydberg), "%s",
             kvasir_preset_name(g_srv.rydberg_preset));
    if (m) {
        snprintf(g_srv.snap_arch, sizeof(g_srv.snap_arch), "%s",
                 m->arch_name ? m->arch_name : "");
        snprintf(g_srv.snap_simd, sizeof(g_srv.snap_simd), "%s",
                 simd_tier_name(m->caps.tier));
        g_srv.snap_cache_hit = m->cache_hit;
        g_srv.snap_load_ms = m->load_ms;
        g_srv.snap_mold_ms = m->mold_ms;
        g_srv.snap_cache_load_ms = m->cache_load_ms;
        g_srv.snap_weights_bytes = m->weights_bytes;
        g_srv.snap_ctx_limit = m->ctx_limit;
        g_srv.snap_max_seq = m->spec.max_seq_len;
        g_srv.snap_threads = m->threads;
        g_srv.snap_phys = m->caps.physical_cores;
        g_srv.snap_logical = m->caps.logical_cpus;
        g_srv.snap_nodes = m->caps.nodes_per_cluster;
        g_srv.snap_layers = m->spec.num_layers;
        g_srv.snap_hidden = m->spec.hidden_size;
        g_srv.snap_vocab = m->spec.vocab_size;
        g_srv.snap_heads = m->spec.num_heads;
        g_srv.snap_kv_heads = m->spec.num_kv_heads;
    }
    tel_unlock();
}

static void tel_gen_start(void) {
    tel_lock();
    g_srv.generating = 1;
    g_srv.last_tok_s = 0.0;
    g_srv.last_mem_gbps = 0.0;
    g_srv.last_sparsity = 0.0;
    g_srv.last_ops_saved = 0.0;
    g_srv.last_ms = 0.0;
    g_srv.last_forward_ms = 0.0;
    g_srv.last_tokens = 0;
    g_srv.hist_len = 0;
    tel_unlock();
}

static void tel_update(const KvasirStepInfo *info, uint64_t weights_bytes) {
    if (!info) return;
    double bw = info->tok_s * ((double)weights_bytes / 1e9);
    tel_lock();
    g_srv.last_tok_s = info->tok_s;
    g_srv.last_mem_gbps = bw;
    g_srv.last_sparsity = (double)info->sparsity;
    g_srv.last_ops_saved = (double)info->ops_saved;
    g_srv.last_ms = info->elapsed_ms;
    g_srv.last_forward_ms = info->forward_ms;
    g_srv.last_tokens = info->tokens;
    if (g_srv.hist_len >= HIST_MAX) {
        for (int i = 1; i < HIST_MAX; ++i) g_srv.speed_hist[i - 1] = g_srv.speed_hist[i];
        g_srv.speed_hist[HIST_MAX - 1] = info->tok_s;
    } else {
        g_srv.speed_hist[g_srv.hist_len++] = info->tok_s;
    }
    tel_unlock();
}

static void tel_gen_end(void) {
    tel_lock();
    g_srv.generating = 0;
    g_srv.total_tokens += g_srv.last_tokens;
    tel_unlock();
}

static void build_proofs_json(ByteBuf *b) {
    bb_append_str(b, "{\"compiler\":");
    json_append_string(b, KV_PROOF_COMPILER);
    bb_append_str(b, ",\"status\":");
    json_append_string(b, KV_PROOF_STATUS);
    bb_append_str(b, ",\"logic\":");
    json_append_string(b, KV_PROOF_LOGIC);
    char tmp[128];
    snprintf(tmp, sizeof(tmp), ",\"module_count\":%d,\"functions\":%d,\"modules\":[",
             (int)KV_PROOF_MODULES, (int)KV_PROOF_FUNCTIONS);
    bb_append_str(b, tmp);
    for (int i = 0; i < (int)KV_PROOF_MODULES; ++i) {
        if (i) bb_append_byte(b, ',');
        bb_append_str(b, "{\"name\":");
        json_append_string(b, PROOF_NAMES[i]);
        snprintf(tmp, sizeof(tmp), ",\"functions\":%d,\"status\":", PROOF_FUNCS[i]);
        bb_append_str(b, tmp);
        json_append_string(b, PROOF_MOD_STATUS[i]);
        bb_append_byte(b, '}');
    }
    bb_append_str(b, "]}");
}

static void build_telemetry_json(ByteBuf *b) {
    char model_path[PATH_MAX], card_path[PATH_MAX], card_name[256];
    char arch[64], simd[16], rydberg[24];
    double hist[HIST_MAX];
    int hist_len, generating, cache_hit, has_card;
    double tok_s, mem_gbps, sparsity, ops_saved, load_ms, mold_ms, cache_load_ms;
    uint64_t weights_bytes, total_tokens;
    uint32_t ctx_limit, max_seq, threads, phys, logical, nodes, layers, hidden, vocab;
    uint32_t generated;
    double last_ms, fwd_ms;

    tel_lock();
    snprintf(model_path, sizeof(model_path), "%s", g_srv.snap_model_path);
    snprintf(card_path, sizeof(card_path), "%s", g_srv.snap_card_path);
    snprintf(card_name, sizeof(card_name), "%s", g_srv.snap_card_name);
    snprintf(arch, sizeof(arch), "%s", g_srv.snap_arch);
    snprintf(simd, sizeof(simd), "%s", g_srv.snap_simd);
    snprintf(rydberg, sizeof(rydberg), "%s", g_srv.snap_rydberg);
    hist_len = g_srv.hist_len;
    for (int i = 0; i < hist_len; ++i) hist[i] = g_srv.speed_hist[i];
    generating = g_srv.generating;
    cache_hit = g_srv.snap_cache_hit;
    has_card = g_srv.snap_has_card;
    tok_s = g_srv.last_tok_s;
    mem_gbps = g_srv.last_mem_gbps;
    sparsity = g_srv.last_sparsity;
    ops_saved = g_srv.last_ops_saved;
    load_ms = g_srv.snap_load_ms;
    mold_ms = g_srv.snap_mold_ms;
    cache_load_ms = g_srv.snap_cache_load_ms;
    weights_bytes = g_srv.snap_weights_bytes;
    total_tokens = g_srv.total_tokens;
    ctx_limit = g_srv.snap_ctx_limit;
    max_seq = g_srv.snap_max_seq;
    threads = g_srv.snap_threads;
    phys = g_srv.snap_phys;
    logical = g_srv.snap_logical;
    nodes = g_srv.snap_nodes;
    layers = g_srv.snap_layers;
    hidden = g_srv.snap_hidden;
    vocab = g_srv.snap_vocab;
    generated = g_srv.last_tokens;
    last_ms = g_srv.last_ms;
    fwd_ms = g_srv.last_forward_ms;
    tel_unlock();

    char tmp[512];
    bb_append_str(b, "{\"status\":\"ready\",\"version\":\"1.0.0\",\"generating\":");
    bb_append_str(b, generating ? "true" : "false");
    bb_append_str(b, ",\"model_path\":");
    json_append_string(b, model_path);
    bb_append_str(b, ",\"card_path\":");
    json_append_string(b, card_path);
    bb_append_str(b, ",\"card_name\":");
    json_append_string(b, card_name);
    bb_append_str(b, ",\"has_card\":");
    bb_append_str(b, has_card ? "true" : "false");
    bb_append_str(b, ",\"arch\":");
    json_append_string(b, arch);
    bb_append_str(b, ",\"cache_hit\":");
    bb_append_str(b, cache_hit ? "true" : "false");
    bb_append_str(b, ",\"rydberg_preset\":");
    json_append_string(b, rydberg);
    bb_append_str(b, ",\"simd_tier\":");
    json_append_string(b, simd);
    snprintf(tmp, sizeof(tmp),
             ",\"tok_s\":%.4f,\"memory_gbps\":%.4f,\"sparsity\":%.6f,"
             "\"rydberg_sparsity\":%.6f,\"ops_saved\":%.6f,"
             "\"threads\":%u,\"physical_cores\":%u,\"logical_cpus\":%u,"
             "\"nodes_per_cluster\":%u,\"ctx_limit\":%u,\"max_seq_len\":%u,"
             "\"layers\":%u,\"hidden_size\":%u,\"vocab_size\":%u,",
             tok_s, mem_gbps, sparsity, sparsity, ops_saved,
             threads, phys, logical, nodes, ctx_limit, max_seq,
             layers, hidden, vocab);
    bb_append_str(b, tmp);
    snprintf(tmp, sizeof(tmp),
             "\"generated_tokens\":%u,\"total_tokens\":%llu,"
             "\"elapsed_ms\":%.3f,\"last_forward_ms\":%.4f,"
             "\"load_ms\":%.3f,\"mold_ms\":%.3f,\"cache_load_ms\":%.3f,"
             "\"weights_bytes\":%llu,\"speed_history\":[",
             generated, (unsigned long long)total_tokens, last_ms, fwd_ms,
             load_ms, mold_ms, cache_load_ms, (unsigned long long)weights_bytes);
    bb_append_str(b, tmp);
    for (int i = 0; i < hist_len; ++i) {
        if (i) bb_append_byte(b, ',');
        snprintf(tmp, sizeof(tmp), "%.4f", hist[i]);
        bb_append_str(b, tmp);
    }
    bb_append_str(b, "],\"proofs\":{\"verified\":true,\"compiler\":");
    json_append_string(b, KV_PROOF_COMPILER);
    bb_append_str(b, ",\"status\":");
    json_append_string(b, KV_PROOF_STATUS);
    snprintf(tmp, sizeof(tmp), ",\"modules\":%d,\"functions\":%d",
             (int)KV_PROOF_MODULES, (int)KV_PROOF_FUNCTIONS);
    bb_append_str(b, tmp);
    bb_append_str(b, "}}");
}

static void build_models_json(ByteBuf *b) {
    char arch[64], model_path[PATH_MAX];
    uint32_t layers, hidden, vocab, heads, kv_heads;
    tel_lock();
    snprintf(arch, sizeof(arch), "%s", g_srv.snap_arch);
    snprintf(model_path, sizeof(model_path), "%s", g_srv.snap_model_path);
    layers = g_srv.snap_layers;
    hidden = g_srv.snap_hidden;
    vocab = g_srv.snap_vocab;
    heads = g_srv.snap_heads;
    kv_heads = g_srv.snap_kv_heads;
    tel_unlock();
    char tmp[512];
    bb_append_str(b, "{\"object\":\"list\",\"data\":[{\"id\":\"kvasir-engine\","
                    "\"object\":\"model\",\"created\":1766707200,"
                    "\"owned_by\":\"aggregat-4\",\"root\":\"kvasir-engine\","
                    "\"parent\":null,\"meta\":{\"arch\":");
    json_append_string(b, arch);
    bb_append_str(b, ",\"model_path\":");
    json_append_string(b, model_path);
    snprintf(tmp, sizeof(tmp),
             ",\"layers\":%u,\"hidden_size\":%u,\"vocab_size\":%u,"
             "\"heads\":%u,\"kv_heads\":%u,\"runtime\":\"kvasir-engine 1.0.0\"}}]}",
             layers, hidden, vocab, heads, kv_heads);
    bb_append_str(b, tmp);
}

/* -------------------------------------------------------------- JSON parser */
typedef struct {
    const char *s;
    size_t len;
    size_t pos;
    char *err;
    size_t errsz;
    int failed;
} JP;

static void jp_fail(JP *p, const char *msg) {
    if (!p->failed) {
        p->failed = 1;
        snprintf(p->err, p->errsz, "json: %s at byte %zu", msg, p->pos);
    }
}

static void jp_ws(JP *p) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->pos++;
        else break;
    }
}

static int jp_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void jp_utf8(ByteBuf *b, uint32_t cp) {
    if (cp <= 0x7F) {
        bb_append_byte(b, (uint8_t)cp);
    } else if (cp <= 0x7FF) {
        bb_append_byte(b, (uint8_t)(0xC0 | (cp >> 6)));
        bb_append_byte(b, (uint8_t)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        bb_append_byte(b, (uint8_t)(0xE0 | (cp >> 12)));
        bb_append_byte(b, (uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        bb_append_byte(b, (uint8_t)(0x80 | (cp & 0x3F)));
    } else {
        bb_append_byte(b, (uint8_t)(0xF0 | (cp >> 18)));
        bb_append_byte(b, (uint8_t)(0x80 | ((cp >> 12) & 0x3F)));
        bb_append_byte(b, (uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        bb_append_byte(b, (uint8_t)(0x80 | (cp & 0x3F)));
    }
}

static uint32_t jp_u4(JP *p) {
    if (p->pos + 4 > p->len) { jp_fail(p, "truncated unicode escape"); return 0; }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int h = jp_hex(p->s[p->pos + (size_t)i]);
        if (h < 0) { jp_fail(p, "invalid unicode escape"); return 0; }
        v = (v << 4) | (uint32_t)h;
    }
    p->pos += 4;
    return v;
}

static char *jp_string(JP *p) {
    jp_ws(p);
    if (p->pos >= p->len || p->s[p->pos] != '"') {
        jp_fail(p, "expected string");
        return NULL;
    }
    p->pos++;
    ByteBuf b;
    bb_init(&b);
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->s[p->pos++];
        if (c == '"') {
            if (!b.data) bb_append(&b, "", 0);
            return b.data;
        }
        if (c == '\\') {
            if (p->pos >= p->len) { jp_fail(p, "unterminated escape"); break; }
            char e = p->s[p->pos++];
            switch (e) {
                case '"': bb_append_byte(&b, '"'); break;
                case '\\': bb_append_byte(&b, '\\'); break;
                case '/': bb_append_byte(&b, '/'); break;
                case 'b': bb_append_byte(&b, '\b'); break;
                case 'f': bb_append_byte(&b, '\f'); break;
                case 'n': bb_append_byte(&b, '\n'); break;
                case 'r': bb_append_byte(&b, '\r'); break;
                case 't': bb_append_byte(&b, '\t'); break;
                case 'u': {
                    uint32_t cp = jp_u4(p);
                    if (p->failed) break;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p->pos + 2 <= p->len && p->s[p->pos] == '\\' &&
                            p->s[p->pos + 1] == 'u') {
                            p->pos += 2;
                            uint32_t lo = jp_u4(p);
                            if (p->failed) break;
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else {
                                jp_utf8(&b, 0xFFFD);
                                cp = lo;
                            }
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    jp_utf8(&b, cp);
                    break;
                }
                default:
                    jp_fail(p, "invalid escape");
                    break;
            }
            if (p->failed) break;
        } else if (c < 0x20) {
            jp_fail(p, "control character in string");
            break;
        } else {
            bb_append_byte(&b, c);
        }
    }
    if (!p->failed) jp_fail(p, "unterminated string");
    bb_free(&b);
    return NULL;
}

static int jp_skip(JP *p, int depth);

static int jp_skip_array(JP *p, int depth) {
    p->pos++;
    jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') { p->pos++; return 0; }
    for (;;) {
        if (jp_skip(p, depth + 1) != 0) return -1;
        jp_ws(p);
        if (p->pos >= p->len) { jp_fail(p, "unterminated array"); return -1; }
        char c = p->s[p->pos++];
        if (c == ']') return 0;
        if (c != ',') { jp_fail(p, "expected ',' or ']'"); return -1; }
    }
}

static int jp_skip_object(JP *p, int depth) {
    p->pos++;
    jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '}') { p->pos++; return 0; }
    for (;;) {
        char *k = jp_string(p);
        if (!k) return -1;
        free(k);
        jp_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') {
            jp_fail(p, "expected ':'");
            return -1;
        }
        p->pos++;
        if (jp_skip(p, depth + 1) != 0) return -1;
        jp_ws(p);
        if (p->pos >= p->len) { jp_fail(p, "unterminated object"); return -1; }
        char c = p->s[p->pos++];
        if (c == '}') return 0;
        if (c != ',') { jp_fail(p, "expected ',' or '}'"); return -1; }
    }
}

static int jp_skip(JP *p, int depth) {
    if (depth > 64) { jp_fail(p, "nesting too deep"); return -1; }
    jp_ws(p);
    if (p->pos >= p->len) { jp_fail(p, "expected value"); return -1; }
    char c = p->s[p->pos];
    if (c == '"') {
        char *s = jp_string(p);
        if (!s) return -1;
        free(s);
        return 0;
    }
    if (c == '{') return jp_skip_object(p, depth);
    if (c == '[') return jp_skip_array(p, depth);
    if (c == 't' && p->pos + 4 <= p->len && memcmp(p->s + p->pos, "true", 4) == 0) {
        p->pos += 4; return 0;
    }
    if (c == 'f' && p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
        p->pos += 5; return 0;
    }
    if (c == 'n' && p->pos + 4 <= p->len && memcmp(p->s + p->pos, "null", 4) == 0) {
        p->pos += 4; return 0;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        double v;
        char *end = NULL;
        errno = 0;
        v = strtod(p->s + p->pos, &end);
        if (!end || end == p->s + p->pos) { jp_fail(p, "invalid number"); return -1; }
        (void)v;
        p->pos = (size_t)(end - p->s);
        return 0;
    }
    jp_fail(p, "invalid value");
    return -1;
}

static int jp_number(JP *p, double *out) {
    jp_ws(p);
    if (p->pos >= p->len) { jp_fail(p, "expected number"); return -1; }
    char *end = NULL;
    errno = 0;
    double v = strtod(p->s + p->pos, &end);
    if (errno != 0 || !end || end == p->s + p->pos) {
        jp_fail(p, "invalid number");
        return -1;
    }
    p->pos = (size_t)(end - p->s);
    *out = v;
    return 0;
}

static int jp_bool(JP *p, int *out) {
    jp_ws(p);
    if (p->pos + 4 <= p->len && memcmp(p->s + p->pos, "true", 4) == 0) {
        p->pos += 4; *out = 1; return 0;
    }
    if (p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
        p->pos += 5; *out = 0; return 0;
    }
    jp_fail(p, "expected boolean");
    return -1;
}

typedef struct {
    Chat chat;
    int stream;
    int has_temp, has_top_p, has_max_tokens, has_seed;
    double temperature;
    double top_p;
    double repeat_penalty;
    double seed;
    int max_tokens;
    int top_k;
    int ctx;
    int threads;
    char *rydberg;
    char *model_path;
    char *card_path;
    char *path;           /* /v1/models/load {"path": ...} */
    char *url;             /* /v1/models/download {"url": ...} */
} ApiReq;

static void api_req_free(ApiReq *r) {
    if (!r) return;
    chat_free(&r->chat);
    free(r->rydberg);
    free(r->model_path);
    free(r->card_path);
    free(r->path);
    free(r->url);
    r->rydberg = r->model_path = r->card_path = r->path = r->url = NULL;
}

static void api_req_init(ApiReq *r) {
    memset(r, 0, sizeof(*r));
    chat_init(&r->chat);
    r->stream = 0;
    r->temperature = 0.7;
    r->top_p = 0.9;
    r->repeat_penalty = 1.1;
    r->max_tokens = 512;
    r->top_k = 40;
    r->ctx = 0;
    r->threads = 0;
}

static int parse_messages(JP *p, Chat *chat) {
    jp_ws(p);
    if (p->pos >= p->len || p->s[p->pos] != '[') {
        jp_fail(p, "messages must be an array");
        return -1;
    }
    p->pos++;
    jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') { p->pos++; return 0; }
    for (;;) {
        jp_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != '{') {
            jp_fail(p, "message must be an object");
            return -1;
        }
        p->pos++;
        jp_ws(p);
        char *role = NULL, *content = NULL;
        if (p->pos < p->len && p->s[p->pos] == '}') {
            p->pos++;
        } else {
            for (;;) {
                char *key = jp_string(p);
                if (!key) { free(role); free(content); return -1; }
                jp_ws(p);
                if (p->pos >= p->len || p->s[p->pos] != ':') {
                    free(key); free(role); free(content);
                    jp_fail(p, "expected ':'");
                    return -1;
                }
                p->pos++;
                if (strcmp(key, "role") == 0) {
                    free(role);
                    role = jp_string(p);
                    if (!role) { free(key); free(content); return -1; }
                } else if (strcmp(key, "content") == 0) {
                    jp_ws(p);
                    if (p->pos < p->len && p->s[p->pos] == '"') {
                        free(content);
                        content = jp_string(p);
                        if (!content) { free(key); free(role); return -1; }
                    } else if (jp_skip(p, 1) != 0) {
                        free(key); free(role); free(content);
                        return -1;
                    }
                } else if (jp_skip(p, 1) != 0) {
                    free(key); free(role); free(content);
                    return -1;
                }
                free(key);
                jp_ws(p);
                if (p->pos >= p->len) {
                    free(role); free(content);
                    jp_fail(p, "unterminated message object");
                    return -1;
                }
                char c = p->s[p->pos++];
                if (c == '}') break;
                if (c != ',') {
                    free(role); free(content);
                    jp_fail(p, "expected ',' or '}'");
                    return -1;
                }
            }
        }
        const char *r = role ? role : "user";
        if (strcmp(r, "user") != 0 && strcmp(r, "assistant") != 0 &&
            strcmp(r, "system") != 0) {
            r = "user";
        }
        chat_add(chat, r, content ? content : "");
        free(role);
        free(content);
        jp_ws(p);
        if (p->pos >= p->len) { jp_fail(p, "unterminated messages array"); return -1; }
        char c = p->s[p->pos++];
        if (c == ']') return 0;
        if (c != ',') { jp_fail(p, "expected ',' or ']'"); return -1; }
    }
}

static int parse_api_request(const char *body, size_t len, ApiReq *req,
                             char *err, size_t errsz) {
    api_req_init(req);
    JP p = {body, len, 0, err, errsz, 0};
    jp_ws(&p);
    if (p.pos >= p.len || p.s[p.pos] != '{') {
        snprintf(err, errsz, "json: top-level object required");
        return -1;
    }
    p.pos++;
    jp_ws(&p);
    if (p.pos < p.len && p.s[p.pos] == '}') {
        p.pos++;
    } else {
        for (;;) {
            char *key = jp_string(&p);
            if (!key) return -1;
            jp_ws(&p);
            if (p.pos >= p.len || p.s[p.pos] != ':') {
                free(key);
                jp_fail(&p, "expected ':'");
                return -1;
            }
            p.pos++;
            int rc = 0;
            double num = 0.0;
            if (strcmp(key, "messages") == 0) {
                rc = parse_messages(&p, &req->chat);
            } else if (strcmp(key, "stream") == 0) {
                rc = jp_bool(&p, &req->stream);
            } else if (strcmp(key, "temperature") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) { req->temperature = num; req->has_temp = 1; }
            } else if (strcmp(key, "top_p") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) { req->top_p = num; req->has_top_p = 1; }
            } else if (strcmp(key, "repeat_penalty") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) req->repeat_penalty = num;
            } else if (strcmp(key, "max_tokens") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) { req->max_tokens = (int)num; req->has_max_tokens = 1; }
            } else if (strcmp(key, "top_k") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) req->top_k = (int)num;
            } else if (strcmp(key, "seed") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) { req->seed = num; req->has_seed = 1; }
            } else if (strcmp(key, "ctx") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) req->ctx = (int)num;
            } else if (strcmp(key, "threads") == 0) {
                rc = jp_number(&p, &num);
                if (rc == 0) req->threads = (int)num;
            } else if (strcmp(key, "rydberg") == 0) {
                free(req->rydberg);
                req->rydberg = jp_string(&p);
                if (!req->rydberg) rc = -1;
            } else if (strcmp(key, "model_path") == 0) {
                free(req->model_path);
                req->model_path = jp_string(&p);
                if (!req->model_path) rc = -1;
            } else if (strcmp(key, "card_path") == 0) {
                free(req->card_path);
                req->card_path = jp_string(&p);
                if (!req->card_path) rc = -1;
            } else if (strcmp(key, "path") == 0) {
                free(req->path);
                req->path = jp_string(&p);
                if (!req->path) rc = -1;
            } else if (strcmp(key, "url") == 0) {
                free(req->url);
                req->url = jp_string(&p);
                if (!req->url) rc = -1;
            } else {
                rc = jp_skip(&p, 1);
            }
            free(key);
            if (rc != 0) return -1;
            jp_ws(&p);
            if (p.pos >= p.len) { jp_fail(&p, "unterminated object"); return -1; }
            char c = p.s[p.pos++];
            if (c == '}') break;
            if (c != ',') { jp_fail(&p, "expected ',' or '}'"); return -1; }
        }
    }
    jp_ws(&p);
    if (p.pos != p.len) {
        jp_fail(&p, "trailing characters");
        return -1;
    }
    if (p.failed) return -1;
    return 0;
}

/* --------------------------------------------------------------- HTTP read */
static int ci_prefix(const char *s, const char *pre) {
    while (*pre) {
        char a = *s++, b = *pre++;
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if (a != b) return 0;
    }
    return 1;
}

static int header_content_length(const char *hdr, size_t hdr_len, size_t *out) {
    const char *p = hdr;
    const char *end = hdr + hdr_len;
    while (p < end) {
        const char *line_end = p;
        while (line_end < end && *line_end != '\r' && *line_end != '\n') line_end++;
        const char *colon = p;
        while (colon < line_end && *colon != ':') colon++;
        if (colon < line_end) {
            size_t nlen = (size_t)(colon - p);
            char name[64];
            if (nlen == 14 && ci_prefix(p, "Content-Length")) {
                const char *v = colon + 1;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                size_t val = 0;
                int any = 0;
                while (v < line_end && *v >= '0' && *v <= '9') {
                    any = 1;
                    val = val * 10 + (size_t)(*v - '0');
                    if (val > MAX_BODY) return -1;
                    v++;
                }
                if (!any) return -1;
                *out = val;
                return 0;
            }
            (void)name;
        }
        p = line_end;
        while (p < end && (*p == '\r' || *p == '\n')) p++;
    }
    *out = 0;
    return 0;
}

/* Returns 0 on success (method/path/body allocated), negative on error. */
static int read_http_request(kv_sock fd, char **method_out, char **path_out,
                             char **body_out, size_t *body_len_out) {
    size_t cap = 65536, len = 0;
    char *buf = (char *)kv_malloc(cap);
    size_t hdr_end = 0;
    while (hdr_end == 0) {
        if (len + 4096 + 1 > cap) {
            if (cap > 1024 * 1024) { free(buf); return -2; }
            cap *= 2;
            buf = (char *)kv_realloc(buf, cap);
        }
        int n = sock_recv_some(fd, buf + len, cap - len - 1);
        if (n <= 0) { free(buf); return -1; }
        len += (size_t)n;
        buf[len] = '\0';
        char *p = strstr(buf, "\r\n\r\n");
        if (p) hdr_end = (size_t)(p - buf) + 4;
        else {
            p = strstr(buf, "\n\n");
            if (p) hdr_end = (size_t)(p - buf) + 2;
        }
        if (!hdr_end && len > 65536) { free(buf); return -2; }
    }
    char *hdr = (char *)kv_malloc(hdr_end + 1);
    memcpy(hdr, buf, hdr_end);
    hdr[hdr_end] = '\0';

    char *sp1 = strchr(hdr, ' ');
    if (!sp1) { free(hdr); free(buf); return -2; }
    *method_out = kv_strndup(hdr, (size_t)(sp1 - hdr));
    char *pstart = sp1 + 1;
    while (*pstart == ' ') pstart++;
    char *sp2 = pstart;
    while (*sp2 && *sp2 != ' ' && *sp2 != '\r' && *sp2 != '\n') sp2++;
    *path_out = kv_strndup(pstart, (size_t)(sp2 - pstart));
    char *q = strchr(*path_out, '?');
    if (q) *q = '\0';

    size_t content_length = 0;
    if (header_content_length(hdr, hdr_end, &content_length) != 0) {
        free(hdr); free(buf);
        return -3;
    }
    free(hdr);
    size_t total = hdr_end + content_length;
    if (total > MAX_BODY + 65536) { free(buf); return -3; }
    if (cap < total + 1) buf = (char *)kv_realloc(buf, total + 1);
    while (len < total) {
        int n = sock_recv_some(fd, buf + len, total - len);
        if (n <= 0) { free(buf); return -1; }
        len += (size_t)n;
    }
    buf[total] = '\0';
    char *body = (char *)kv_malloc(content_length + 1);
    if (content_length) memcpy(body, buf + hdr_end, content_length);
    body[content_length] = '\0';
    *body_out = body;
    *body_len_out = content_length;
    free(buf);
    return 0;
}

/* ------------------------------------------------------- SSE + stream ctx */
static int utf8_seq_len(unsigned char b) {
    if (b < 0x80) return 1;
    if (b >= 0xC2 && b <= 0xDF) return 2;
    if (b >= 0xE0 && b <= 0xEF) return 3;
    if (b >= 0xF0 && b <= 0xF4) return 4;
    return 0;
}

static void utf8_emit_replacement(ByteBuf *out) {
    bb_append_byte(out, 0xEF);
    bb_append_byte(out, 0xBF);
    bb_append_byte(out, 0xBD);
}

/* Returns a heap copy of `in` where every byte sequence is valid UTF-8:
 * incomplete or malformed sequences become U+FFFD, exactly like the SSE
 * path, so both response modes emit identical, well-formed JSON. */
static void utf8_feed(ByteBuf *out, unsigned char pend[4], size_t *pend_len,
                      const unsigned char *in, size_t n);
static char *utf8_sanitize(const char *in, size_t len, size_t *out_len) {
    ByteBuf b;
    bb_init(&b);
    unsigned char pend[4];
    size_t pend_len = 0;
    if (in && len) utf8_feed(&b, pend, &pend_len, (const unsigned char *)in, len);
    if (pend_len > 0) utf8_emit_replacement(&b);
    if (!b.data) bb_append(&b, "", 0);
    if (out_len) *out_len = b.len;
    return b.data;
}

/* Feeds raw bytes, emitting only complete valid UTF-8 sequences. Incomplete
 * tail bytes stay in pend[0..pend_len) until the next token or final flush. */
static void utf8_feed(ByteBuf *out, unsigned char pend[4], size_t *pend_len,
                      const unsigned char *in, size_t n) {
    size_t i = 0;
    while (i < n) {
        unsigned char b = in[i];
        if (*pend_len == 0) {
            int need = utf8_seq_len(b);
            if (need <= 1) {
                if (need == 1) bb_append_byte(out, b);
                else utf8_emit_replacement(out);
                i++;
            } else {
                pend[0] = b;
                *pend_len = 1;
                i++;
            }
        } else {
            int need = utf8_seq_len(pend[0]);
            int ok = ((b & 0xC0) == 0x80);
            if (ok && *pend_len == 1) {
                unsigned char lead = pend[0];
                if (lead == 0xE0 && (b < 0xA0 || b > 0xBF)) ok = 0;
                else if (lead == 0xED && (b < 0x80 || b > 0x9F)) ok = 0;
                else if (lead == 0xF0 && (b < 0x90 || b > 0xBF)) ok = 0;
                else if (lead == 0xF4 && (b < 0x80 || b > 0x8F)) ok = 0;
            }
            if (!ok) {
                utf8_emit_replacement(out);
                *pend_len = 0;
                /* reprocess b as a fresh lead byte */
                continue;
            }
            pend[(*pend_len)++] = b;
            i++;
            if ((int)*pend_len == need) {
                bb_append(out, pend, *pend_len);
                *pend_len = 0;
            }
        }
    }
}

typedef struct {
    kv_sock fd;
    char id[64];
    long created;
    uint64_t weights_bytes;
    unsigned char pend[4];
    size_t pend_len;
    int write_failed;
    int aborted;
    KvasirStepInfo last_info;
    int have_info;
} StreamCtx;

static void sse_metrics_json(ByteBuf *b, const KvasirStepInfo *info,
                             uint64_t weights_bytes) {
    double bw = info ? info->tok_s * ((double)weights_bytes / 1e9) : 0.0;
    char tmp[320];
    snprintf(tmp, sizeof(tmp),
             "\"tok_s\":%.4f,\"tokens\":%u,\"sparsity\":%.6f,\"ops_saved\":%.6f,"
             "\"elapsed_ms\":%.3f,\"forward_ms\":%.3f,\"bandwidth_gbps\":%.4f",
             info ? info->tok_s : 0.0, info ? info->tokens : 0u,
             info ? (double)info->sparsity : 0.0,
             info ? (double)info->ops_saved : 0.0,
             info ? info->elapsed_ms : 0.0,
             info ? info->forward_ms : 0.0, bw);
    bb_append_str(b, tmp);
}

static int sse_send_delta(StreamCtx *c, const char *content, size_t clen,
                          const KvasirStepInfo *info) {
    ByteBuf b;
    bb_init(&b);
    char tmp[256];
    bb_append_str(&b, "data: {\"id\":\"");
    bb_append_str(&b, c->id);
    snprintf(tmp, sizeof(tmp),
             "\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
             "\"model\":\"kvasir-engine\",\"choices\":[{\"index\":0,"
             "\"delta\":{\"content\":\"", c->created);
    bb_append_str(&b, tmp);
    if (content && clen) json_escape(&b, content, clen);
    bb_append_str(&b, "\"},\"finish_reason\":null}],\"kvasir_metrics\":{");
    sse_metrics_json(&b, info, c->weights_bytes);
    bb_append_str(&b, "}}\n\n");
    int rc = sock_send_all(c->fd, b.data, b.len);
    bb_free(&b);
    if (rc != 0) c->write_failed = 1;
    return rc;
}

static int sse_send_final(StreamCtx *c, const KvasirStepInfo *info) {
    ByteBuf b;
    bb_init(&b);
    char tmp[256];
    bb_append_str(&b, "data: {\"id\":\"");
    bb_append_str(&b, c->id);
    snprintf(tmp, sizeof(tmp),
             "\",\"object\":\"chat.completion.chunk\",\"created\":%ld,"
             "\"model\":\"kvasir-engine\",\"choices\":[{\"index\":0,"
             "\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":%u,"
             "\"total_tokens\":%u},\"kvasir_metrics\":{",
             c->created, info ? info->tokens : 0u, info ? info->tokens : 0u);
    bb_append_str(&b, tmp);
    sse_metrics_json(&b, info, c->weights_bytes);
    bb_append_str(&b, "}}\n\ndata: [DONE]\n\n");
    int rc = sock_send_all(c->fd, b.data, b.len);
    bb_free(&b);
    return rc;
}

static int stream_cb(const char *bytes, size_t len, const KvasirStepInfo *info,
                     void *ud) {
    StreamCtx *c = (StreamCtx *)ud;
    if (g_srv.abort_flag) { c->aborted = 1; return 1; }
    if (c->write_failed) return 1;
    tel_update(info, c->weights_bytes);
    if (info) { c->last_info = *info; c->have_info = 1; }
    ByteBuf complete;
    bb_init(&complete);
    if (len && bytes) {
        utf8_feed(&complete, c->pend, &c->pend_len, (const unsigned char *)bytes, len);
    }
    int rc = sse_send_delta(c, complete.data ? complete.data : "",
                            complete.len, info);
    bb_free(&complete);
    if (rc != 0) return 1;
    return 0;
}

/* ------------------------------------------------------------ rydberg map */
static int rydberg_id_from_name(const char *name) {
    if (!name) return -1;
    if (strcmp(name, "off") == 0 || strcmp(name, "disabled") == 0 ||
        strcmp(name, "none") == 0) return KV_RYDBERG_OFF;
    if (strcmp(name, "default") == 0) return KV_RYDBERG_DEFAULT;
    if (strcmp(name, "balanced") == 0) return KV_RYDBERG_BALANCED;
    if (strcmp(name, "aggressive") == 0) return KV_RYDBERG_AGGRESSIVE;
    return -1;
}

/* --------------------------------------------------------------- handlers */
static void handle_chat(kv_sock fd, const char *body, size_t body_len) {
    char err[512];
    err[0] = '\0';
    ApiReq req;
    if (parse_api_request(body, body_len, &req, err, sizeof(err)) != 0) {
        http_send_error(fd, 400, "Bad Request", err);
        return;
    }
    if (req.chat.len == 0) {
        http_send_error(fd, 400, "Bad Request", "messages: at least one message is required");
        api_req_free(&req);
        return;
    }

    GenOptions gen;
    memset(&gen, 0, sizeof(gen));
    gen.temp = req.has_temp ? (float)req.temperature : 0.7f;
    gen.top_p = req.has_top_p ? (float)req.top_p : 0.9f;
    gen.top_k = req.top_k;
    gen.repeat_penalty = (float)req.repeat_penalty;
    gen.max_tokens = req.has_max_tokens ? req.max_tokens : 512;
    gen.use_seed = req.has_seed;
    gen.seed = (uint64_t)req.seed;
    if (gen.temp < 0.0f) gen.temp = 0.0f;
    if (gen.temp > 4.0f) gen.temp = 4.0f;
    if (gen.top_p <= 0.0f || gen.top_p > 1.0f) gen.top_p = 0.9f;
    if (gen.top_k < 0) gen.top_k = 0;
    if (gen.repeat_penalty < 0.0f) gen.repeat_penalty = 1.0f;
    if (gen.max_tokens < 0) gen.max_tokens = 0;
    if (gen.max_tokens > 1000000) gen.max_tokens = 1000000;

    int preset_override = -1;
    if (req.rydberg) {
        preset_override = rydberg_id_from_name(req.rydberg);
        if (preset_override < 0) {
            http_send_error(fd, 400, "Bad Request", "unknown rydberg preset");
            api_req_free(&req);
            return;
        }
    }

    gen_lock();
    KvasirModel *m = g_srv.model;
    if (!m || !m->engine) {
        gen_unlock();
        http_send_error(fd, 503, "Service Unavailable", "model not loaded");
        api_req_free(&req);
        return;
    }
    if (preset_override >= 0) {
        HolleRydbergConfig cfg;
        const char *pname = kvasir_preset_name(preset_override);
        if (kvasir_preset_from_name(pname, &cfg) != 0) {
            gen_unlock();
            http_send_error(fd, 400, "Bad Request", "invalid rydberg preset");
            api_req_free(&req);
            return;
        }
        cfg.enabled = rt_inference_rydberg_enabled((uint32_t)preset_override);
        if (holle_liquid_set_rydberg(m->engine, &cfg) != 0) {
            gen_unlock();
            http_send_error(fd, 500, "Internal Server Error", "failed to apply rydberg preset");
            api_req_free(&req);
            return;
        }
        m->rydberg = cfg;
        g_srv.rydberg_preset = preset_override;
    }
    uint32_t saved_ctx = m->ctx_limit;
    if (req.ctx > 0) {
        uint32_t nc = (uint32_t)req.ctx;
        if (nc > m->spec.max_seq_len) nc = m->spec.max_seq_len;
        if (nc < 2) nc = 2;
        m->ctx_limit = nc;
    }
    Card *card = g_srv.have_card ? g_srv.card : NULL;
    publish_meta(m, card, g_srv.model_path, g_srv.card_path);

    g_srv.abort_flag = 0;
    g_srv.gen_seq++;
    uint64_t seq = g_srv.gen_seq;
    tel_gen_start();

    char gen_err[512];
    gen_err[0] = '\0';
    uint32_t ngen = 0;
    int rc = 0;

    if (req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (sock_send_all(fd, sse_hdr, strlen(sse_hdr)) != 0) {
            g_srv.abort_flag = 1;
        }
        StreamCtx sc;
        memset(&sc, 0, sizeof(sc));
        sc.fd = fd;
        snprintf(sc.id, sizeof(sc.id), "chatcmpl-kvasir-%llu-%ld",
                 (unsigned long long)seq, now_epoch());
        sc.created = now_epoch();
        sc.weights_bytes = m->weights_bytes;
        ByteBuf out;
        bb_init(&out);
        HolleStats st;
        memset(&st, 0, sizeof(st));
        rc = kvasir_generate_stream(m, &req.chat, card, &gen, NULL, &out, &ngen,
                                    &st, stream_cb, &sc, gen_err, sizeof(gen_err));
        if (!sc.have_info) {
            KvasirStepInfo zero;
            memset(&zero, 0, sizeof(zero));
            if (rc == 0 && ngen > 0) {
                zero.tokens = ngen;
                zero.sparsity = st.last.rydberg_sparsity_ratio;
                zero.ops_saved = st.last.rydberg_ops_saved_ratio;
                zero.tok_s = 0.0;
            }
            sc.last_info = zero;
        }
        if (!sc.write_failed && !sc.aborted) {
            ByteBuf tail;
            bb_init(&tail);
            if (sc.pend_len > 0) {
                utf8_emit_replacement(&tail);
                sc.pend_len = 0;
                if (tail.len) sse_send_delta(&sc, tail.data, tail.len, &sc.last_info);
            }
            if (rc != 0 && !sc.write_failed) {
                ByteBuf eb;
                bb_init(&eb);
                bb_append_str(&eb, "data: {\"error\":{\"message\":");
                json_append_string(&eb, gen_err[0] ? gen_err : "generation failed");
                bb_append_str(&eb, "}}\n\n");
                sock_send_all(fd, eb.data, eb.len);
                bb_free(&eb);
            } else if (!sc.write_failed) {
                sse_send_final(&sc, &sc.last_info);
            }
            bb_free(&tail);
        }
        bb_free(&out);
    } else {
        ByteBuf out;
        bb_init(&out);
        HolleStats st;
        memset(&st, 0, sizeof(st));
        double t0 = kv_now_ms();
        rc = kvasir_generate_stream(m, &req.chat, card, &gen, NULL, &out, &ngen,
                                    &st, NULL, NULL, gen_err, sizeof(gen_err));
        double elapsed = kv_now_ms() - t0;
        KvasirStepInfo info;
        memset(&info, 0, sizeof(info));
        info.tokens = ngen;
        info.elapsed_ms = elapsed;
        info.tok_s = elapsed > 0.001 ? (double)ngen * 1000.0 / elapsed : 0.0;
        info.sparsity = st.last.rydberg_sparsity_ratio;
        info.ops_saved = st.last.rydberg_ops_saved_ratio;
        info.forward_ms = (double)st.last.elapsed_ns / 1e6;
        tel_update(&info, m->weights_bytes);
        if (rc != 0) {
            http_send_error(fd, 500, "Internal Server Error",
                            gen_err[0] ? gen_err : "generation failed");
        } else {
            ByteBuf jb;
            bb_init(&jb);
            char tmp[256];
            bb_append_str(&jb, "{\"id\":\"");
            snprintf(tmp, sizeof(tmp), "chatcmpl-kvasir-%llu-%ld",
                     (unsigned long long)seq, now_epoch());
            bb_append_str(&jb, tmp);
            snprintf(tmp, sizeof(tmp),
                     "\",\"object\":\"chat.completion\",\"created\":%ld,"
                     "\"model\":\"kvasir-engine\",\"choices\":[{\"index\":0,"
                     "\"message\":{\"role\":\"assistant\",\"content\":\"",
                     now_epoch());
            bb_append_str(&jb, tmp);
            size_t clean_len = 0;
            char *clean = utf8_sanitize(out.data ? out.data : "", out.len,
                                        &clean_len);
            json_escape(&jb, clean, clean_len);
            free(clean);
            snprintf(tmp, sizeof(tmp),
                     "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":0,"
                     "\"completion_tokens\":%u,\"total_tokens\":%u},"
                     "\"kvasir_metrics\":{", ngen, ngen);
            bb_append_str(&jb, tmp);
            sse_metrics_json(&jb, &info, m->weights_bytes);
            bb_append_str(&jb, "}}");
            http_send_json(fd, 200, "OK", &jb);
            bb_free(&jb);
        }
        bb_free(&out);
    }
    (void)rc;
    tel_gen_end();
    m->ctx_limit = saved_ctx;
    publish_meta(m, card, g_srv.model_path, g_srv.card_path);
    gen_unlock();
    api_req_free(&req);
}

/* ------------------------------------------------- model load/unload core */
/* Loads `path` as the active server model, replacing (and freeing) any
 * previous one. Takes gen_lock internally. use_preset < 0 keeps the current
 * server preset. Returns 0 and fills *out on success. */
static int server_load_model(const char *path, uint32_t threads, uint32_t ctx,
                             int use_preset, KvasirModel **out,
                             char *err, size_t errsz) {
    gen_lock();
    if (use_preset < 0) use_preset = g_srv.rydberg_preset;
    if (use_preset < 0) use_preset = KV_RYDBERG_DEFAULT;
    LoadOptions opt;
    memset(&opt, 0, sizeof(opt));
    opt.threads = threads;
    opt.rydberg_preset = use_preset;
    opt.ctx = ctx;
    opt.cache_dir = NULL;
    opt.no_cache = 0;
    opt.verbose = 0;
    KvasirModel *nm = (KvasirModel *)kv_calloc(1, sizeof(KvasirModel));
    char lerr[512];
    lerr[0] = '\0';
    if (kvasir_model_load(nm, path, &opt, lerr, sizeof(lerr)) != 0) {
        free(nm);
        gen_unlock();
        snprintf(err, errsz, "%s", lerr[0] ? lerr : "model load failed");
        return -1;
    }
    if (g_srv.model_owned) {
        kvasir_model_free(g_srv.model_owned);
        free(g_srv.model_owned);
    }
    g_srv.model = nm;
    g_srv.model_owned = nm;
    g_srv.rydberg_preset = use_preset;
    snprintf(g_srv.model_path, sizeof(g_srv.model_path), "%s", path);
    g_srv.cfg_ctx = nm->ctx_limit;
    g_srv.cfg_threads = nm->threads;
    Card *card = g_srv.have_card ? g_srv.card : NULL;
    publish_meta(nm, card, g_srv.model_path, g_srv.card_path);
    tel_lock();
    g_srv.snap_ctx_limit = nm->ctx_limit;
    tel_unlock();
    gen_unlock();
    if (out) *out = nm;
    return 0;
}

static void send_model_loaded_json(kv_sock fd, const KvasirModel *nm,
                                   const char *path) {
    ByteBuf jb;
    bb_init(&jb);
    char tmp[256];
    bb_append_str(&jb, "{\"status\":\"ok\",\"model_path\":");
    json_append_string(&jb, path);
    snprintf(tmp, sizeof(tmp),
             ",\"cache_hit\":%s,\"threads\":%u,\"ctx_limit\":%u,"
             "\"load_ms\":%.3f,\"mold_ms\":%.3f,\"cache_load_ms\":%.3f,"
             "\"layers\":%u,\"hidden_size\":%u,\"vocab_size\":%u}",
             nm->cache_hit ? "true" : "false", nm->threads, nm->ctx_limit,
             nm->load_ms, nm->mold_ms, nm->cache_load_ms,
             nm->spec.num_layers, nm->spec.hidden_size, nm->spec.vocab_size);
    bb_append_str(&jb, tmp);
    http_send_json(fd, 200, "OK", &jb);
    bb_free(&jb);
}

/* POST /v1/load (legacy field name model_path) and POST /v1/models/load
 * (field name path; model_path accepted as fallback). Both hot-swap the
 * active model, freeing the previous one. */
static void handle_load_model(kv_sock fd, const char *body, size_t body_len) {
    char err[512];
    err[0] = '\0';
    ApiReq req;
    if (parse_api_request(body, body_len, &req, err, sizeof(err)) != 0) {
        http_send_error(fd, 400, "Bad Request", err);
        return;
    }
    const char *path = (req.path && req.path[0]) ? req.path
                     : ((req.model_path && req.model_path[0]) ? req.model_path : NULL);
    if (!path) {
        http_send_error(fd, 400, "Bad Request", "path is required");
        api_req_free(&req);
        return;
    }
    int preset = rydberg_id_from_name(req.rydberg);
    if (req.rydberg && preset < 0) {
        http_send_error(fd, 400, "Bad Request", "unknown rydberg preset");
        api_req_free(&req);
        return;
    }
    KvasirModel *nm = NULL;
    char lerr[512];
    lerr[0] = '\0';
    if (server_load_model(path,
                          req.threads > 0 ? (uint32_t)req.threads : 0,
                          req.ctx > 0 ? (uint32_t)req.ctx : 0,
                          preset, &nm, lerr, sizeof(lerr)) != 0) {
        http_send_error(fd, 500, "Internal Server Error", lerr);
        api_req_free(&req);
        return;
    }
    send_model_loaded_json(fd, nm, path);
    api_req_free(&req);
}

/* ------------------------------------------- GET /v1/models/local */
typedef struct {
    char *path;
    uint64_t bytes;
    int64_t mtime_ms;
} LocalModel;

static int lm_cmp(const void *a, const void *b) {
    const LocalModel *x = (const LocalModel *)a;
    const LocalModel *y = (const LocalModel *)b;
    if (x->mtime_ms != y->mtime_ms) return x->mtime_ms < y->mtime_ms ? 1 : -1;
    return strcmp(x->path, y->path);
}

static int path_endswith_gguf(const char *name) {
    size_t n = strlen(name);
    return n >= 5 && strcasecmp(name + n - 5, ".gguf") == 0;
}

static void scan_gguf_dir(const char *dir, LocalModel *out, size_t *count,
                         size_t cap) {
    if (!dir || !*dir) return;
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (*count >= cap) break;
        if (e->d_name[0] == '.') continue;
        if (!path_endswith_gguf(e->d_name)) continue;
        char full[PATH_MAX];
        snprintf(full, sizeof(full), "%s/%s", dir, e->d_name);
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        uint64_t bytes = st.st_size > 0 ? (uint64_t)st.st_size : 0;
        int64_t mt = 0;
        kfile_mtime_ms(full, &mt);
        out[*count].path = kv_strdup(full);
        out[*count].bytes = bytes;
        out[*count].mtime_ms = mt;
        (*count)++;
    }
    closedir(d);
}

static void handle_models_local(kv_sock fd) {
    LocalModel models[192];
    size_t count = 0;
    memset(models, 0, sizeof(models));
    scan_gguf_dir("./models", models, &count, 128);
    const char *home = getenv("HOME");
    if (home && *home) {
        char dir[PATH_MAX];
        snprintf(dir, sizeof(dir), "%s/ia_local/Modelos", home);
        scan_gguf_dir(dir, models, &count, 160);
    }
    scan_gguf_dir(".", models, &count, 192);
    qsort(models, count, sizeof(LocalModel), lm_cmp);

    ByteBuf jb;
    bb_init(&jb);
    char tmp[512];
    bb_append_str(&jb, "{\"models\":[");
    for (size_t i = 0; i < count; ++i) {
        if (i) bb_append_byte(&jb, ',');
        bb_append_str(&jb, "{\"path\":");
        json_append_string(&jb, models[i].path);
        snprintf(tmp, sizeof(tmp), ",\"bytes\":%llu,\"modified_ms\":%lld}",
                 (unsigned long long)models[i].bytes,
                 (long long)models[i].mtime_ms);
        bb_append_str(&jb, tmp);
        free(models[i].path);
    }
    snprintf(tmp, sizeof(tmp), "],\"count\":%zu}", count);
    bb_append_str(&jb, tmp);
    http_send_json(fd, 200, "OK", &jb);
    bb_free(&jb);
}

/* ---------------------------------------- POST /v1/models/download */
typedef struct { char dummy; } DlWatch;

#if defined(_WIN32)
static DWORD WINAPI dl_watch_thread(LPVOID arg)
#else
static void *dl_watch_thread(void *arg)
#endif
{
    (void)arg;
    for (;;) {
        KvasirDownloadState st;
        kv_download_poll(&st);
        if (st.state >= 2) {
            if (st.state == 2) {
                char lerr[512];
                lerr[0] = '\0';
                if (server_load_model(st.dest, 0, 0, -1, NULL, lerr,
                                       sizeof(lerr)) == 0) {
                    kv_download_mark_loaded();
                    printf("kvasir-server: downloaded model loaded: %s\n", st.dest);
                    fflush(stdout);
                } else {
                    fprintf(stderr, "kvasir-server: auto-load failed: %s\n", lerr);
                    fflush(stderr);
                }
            }
            break;
        }
#if defined(_WIN32)
        Sleep(400);
#else
        struct timespec ts = {0, 400 * 1000 * 1000};
        nanosleep(&ts, NULL);
#endif
    }
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

static void handle_models_download(kv_sock fd, const char *body, size_t body_len) {
    char err[512];
    err[0] = '\0';
    ApiReq req;
    if (parse_api_request(body, body_len, &req, err, sizeof(err)) != 0) {
        http_send_error(fd, 400, "Bad Request", err);
        return;
    }
    if (!req.url || !req.url[0]) {
        http_send_error(fd, 400, "Bad Request", "url is required");
        api_req_free(&req);
        return;
    }
    char derr[512];
    derr[0] = '\0';
    if (kv_download_start(req.url, "./models", derr, sizeof(derr)) != 0) {
        http_send_error(fd, 409, "Conflict", derr);
        api_req_free(&req);
        return;
    }
#if defined(_WIN32)
    HANDLE th = CreateThread(NULL, 0, dl_watch_thread, NULL, 0, NULL);
    if (th) CloseHandle(th);
#else
    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    if (pthread_create(&th, &attr, dl_watch_thread, NULL) != 0) {
        /* The download still runs; the client can POST /v1/models/load with
         * the destination reported by /v1/models/download/status. */
        fprintf(stderr, "kvasir-server: watcher thread spawn failed\n");
    }
    pthread_attr_destroy(&attr);
#endif
    ByteBuf jb;
    bb_init(&jb);
    bb_append_str(&jb, "{\"status\":\"ok\",\"url\":");
    json_append_string(&jb, req.url);
    KvasirDownloadState st;
    kv_download_poll(&st);
    bb_append_str(&jb, ",\"dest\":");
    json_append_string(&jb, st.dest);
    bb_append_str(&jb, "}");
    http_send_json(fd, 200, "OK", &jb);
    bb_free(&jb);
    api_req_free(&req);
}

/* ------------------------------- GET /v1/models/download/status */
static void handle_download_status(kv_sock fd) {
    KvasirDownloadState st;
    kv_download_poll(&st);
    ByteBuf jb;
    bb_init(&jb);
    char tmp[512];
    const char *state = st.state == 0 ? "idle"
                      : st.state == 1 ? "downloading"
                      : st.state == 2 ? "done" : "failed";
    bb_append_str(&jb, "{\"state\":");
    json_append_string(&jb, state);
    bb_append_str(&jb, ",\"url\":");
    json_append_string(&jb, st.url);
    bb_append_str(&jb, ",\"dest\":");
    json_append_string(&jb, st.dest);
    double percent = 0.0;
    if (st.bytes_total > 0) percent = 100.0 * (double)st.bytes_done / (double)st.bytes_total;
    if (percent > 100.0) percent = 100.0;
    snprintf(tmp, sizeof(tmp),
             ",\"bytes_done\":%llu,\"bytes_total\":%llu,\"percent\":%.2f,"
             "\"model_loaded\":%s,\"error\":",
             (unsigned long long)st.bytes_done,
             (unsigned long long)st.bytes_total, percent,
             st.model_loaded ? "true" : "false");
    bb_append_str(&jb, tmp);
    json_append_string(&jb, st.error);
    bb_append_str(&jb, "}");
    http_send_json(fd, 200, "OK", &jb);
    bb_free(&jb);
}

static void handle_load_card(kv_sock fd, const char *body, size_t body_len) {
    char err[512];
    err[0] = '\0';
    ApiReq req;
    if (parse_api_request(body, body_len, &req, err, sizeof(err)) != 0) {
        http_send_error(fd, 400, "Bad Request", err);
        return;
    }
    if (!req.card_path || !req.card_path[0]) {
        http_send_error(fd, 400, "Bad Request", "card_path is required");
        api_req_free(&req);
        return;
    }
    gen_lock();
    Card *nc = (Card *)kv_malloc(sizeof(Card));
    char cerr[512];
    cerr[0] = '\0';
    if (card_load_file(req.card_path, nc, cerr, sizeof(cerr)) != 0) {
        free(nc);
        gen_unlock();
        http_send_error(fd, 400, "Bad Request", cerr[0] ? cerr : "card load failed");
        api_req_free(&req);
        return;
    }
    if (g_srv.card_owned) {
        card_free(g_srv.card_owned);
        free(g_srv.card_owned);
    }
    g_srv.card = nc;
    g_srv.card_owned = nc;
    g_srv.have_card = 1;
    snprintf(g_srv.card_path, sizeof(g_srv.card_path), "%s", req.card_path);
    publish_meta(g_srv.model, nc, g_srv.model_path, g_srv.card_path);
    gen_unlock();

    ByteBuf jb;
    bb_init(&jb);
    bb_append_str(&jb, "{\"status\":\"ok\",\"card_name\":");
    json_append_string(&jb, nc->name ? nc->name : "");
    bb_append_str(&jb, ",\"card_path\":");
    json_append_string(&jb, req.card_path);
    bb_append_str(&jb, "}");
    http_send_json(fd, 200, "OK", &jb);
    bb_free(&jb);
    api_req_free(&req);
}

static void handle_rydberg(kv_sock fd, const char *body, size_t body_len) {
    char err[512];
    err[0] = '\0';
    ApiReq req;
    if (parse_api_request(body, body_len, &req, err, sizeof(err)) != 0) {
        http_send_error(fd, 400, "Bad Request", err);
        return;
    }
    int preset = rydberg_id_from_name(req.rydberg);
    if (preset < 0) {
        http_send_error(fd, 400, "Bad Request", "unknown rydberg preset");
        api_req_free(&req);
        return;
    }
    gen_lock();
    KvasirModel *m = g_srv.model;
    if (!m || !m->engine) {
        gen_unlock();
        http_send_error(fd, 503, "Service Unavailable", "model not loaded");
        api_req_free(&req);
        return;
    }
    HolleRydbergConfig cfg;
    if (kvasir_preset_from_name(kvasir_preset_name(preset), &cfg) != 0) {
        gen_unlock();
        http_send_error(fd, 500, "Internal Server Error", "preset lookup failed");
        api_req_free(&req);
        return;
    }
    cfg.enabled = rt_inference_rydberg_enabled((uint32_t)preset);
    if (holle_liquid_set_rydberg(m->engine, &cfg) != 0) {
        gen_unlock();
        http_send_error(fd, 500, "Internal Server Error", "holle_liquid_set_rydberg failed");
        api_req_free(&req);
        return;
    }
    m->rydberg = cfg;
    g_srv.rydberg_preset = preset;
    Card *card = g_srv.have_card ? g_srv.card : NULL;
    publish_meta(m, card, g_srv.model_path, g_srv.card_path);
    gen_unlock();

    ByteBuf jb;
    bb_init(&jb);
    bb_append_str(&jb, "{\"status\":\"ok\",\"rydberg_preset\":");
    json_append_string(&jb, kvasir_preset_name(preset));
    bb_append_str(&jb, ",\"enabled\":");
    bb_append_str(&jb, cfg.enabled ? "true" : "false");
    bb_append_str(&jb, "}");
    http_send_json(fd, 200, "OK", &jb);
    bb_free(&jb);
    api_req_free(&req);
}

static void handle_client(kv_sock fd) {
    char *method = NULL, *path = NULL, *body = NULL;
    size_t body_len = 0;
    int rr = read_http_request(fd, &method, &path, &body, &body_len);
    if (rr != 0) {
        if (rr == -3) http_send_error(fd, 413, "Payload Too Large", "request too large");
        else if (rr == -2) http_send_error(fd, 400, "Bad Request", "malformed HTTP request");
        free(method); free(path); free(body);
        return;
    }
    if (strcmp(method, "OPTIONS") == 0) {
        http_send(fd, 204, "No Content", "text/plain", "", 0);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        const char *html = kvasir_ui_html();
        http_send(fd, 200, "OK", "text/html; charset=utf-8", html, strlen(html));
    } else if (strcmp(method, "GET") == 0 &&
               strcmp(path, "/assets/kvasir-logo.png") == 0) {
        http_send(fd, 200, "OK", "image/png", kvasir_logo_png, kvasir_logo_png_len);
    } else if (strcmp(method, "GET") == 0 &&
               strcmp(path, "/assets/othila-logo.png") == 0) {
        http_send(fd, 200, "OK", "image/png", othila_logo_png, othila_logo_png_len);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        ByteBuf b;
        bb_init(&b);
        build_models_json(&b);
        http_send_json(fd, 200, "OK", &b);
        bb_free(&b);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/telemetry") == 0) {
        ByteBuf b;
        bb_init(&b);
        build_telemetry_json(&b);
        http_send_json(fd, 200, "OK", &b);
        bb_free(&b);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/proofs") == 0) {
        ByteBuf b;
        bb_init(&b);
        build_proofs_json(&b);
        http_send_json(fd, 200, "OK", &b);
        bb_free(&b);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/card") == 0) {
        tel_lock();
        char *cj = g_srv.snap_card_json ? kv_strdup(g_srv.snap_card_json)
                                        : kv_strdup("{\"active\":false}");
        tel_unlock();
        http_send(fd, 200, "OK", "application/json", cj, strlen(cj));
        free(cj);
    } else if (strcmp(method, "POST") == 0 &&
               strcmp(path, "/v1/chat/completions") == 0) {
        handle_chat(fd, body, body_len);
    } else if (strcmp(method, "GET") == 0 &&
               strcmp(path, "/v1/models/local") == 0) {
        handle_models_local(fd);
    } else if (strcmp(method, "POST") == 0 &&
               strcmp(path, "/v1/models/load") == 0) {
        handle_load_model(fd, body, body_len);
    } else if (strcmp(method, "POST") == 0 &&
               strcmp(path, "/v1/models/download") == 0) {
        handle_models_download(fd, body, body_len);
    } else if (strcmp(method, "GET") == 0 &&
               strcmp(path, "/v1/models/download/status") == 0) {
        handle_download_status(fd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/load") == 0) {
        handle_load_model(fd, body, body_len);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/load_card") == 0) {
        handle_load_card(fd, body, body_len);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/rydberg") == 0) {
        handle_rydberg(fd, body, body_len);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/abort") == 0) {
        g_srv.abort_flag = 1;
        const char *ok = "{\"status\":\"ok\",\"aborted\":true}";
        http_send(fd, 200, "OK", "application/json", ok, strlen(ok));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/favicon.ico") == 0) {
        http_send(fd, 204, "No Content", "image/png", "", 0);
    } else {
        http_send_error(fd, 404, "Not Found", "endpoint not found");
    }
    free(method);
    free(path);
    free(body);
}

/* --------------------------------------------------------------- conn loop */
typedef struct { kv_sock fd; } ConnArg;

#if defined(_WIN32)
static DWORD WINAPI conn_thread(LPVOID arg)
#else
static void *conn_thread(void *arg)
#endif
{
    ConnArg *ca = (ConnArg *)arg;
    kv_sock fd = ca->fd;
    free(ca);
    handle_client(fd);
    kv_sock_close(fd);
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

void kvasir_serve(KvasirModel *m, const Card *card, const char *model_path,
                  const char *card_path, const LoadOptions *opt, int port) {
    memset(&g_srv, 0, sizeof(g_srv));
    server_mu_init();
    g_srv.model = m;
    g_srv.card = (Card *)card;
    g_srv.have_card = card ? 1 : 0;
    g_srv.port = port;
    g_srv.rydberg_preset = opt ? opt->rydberg_preset : KV_RYDBERG_DEFAULT;
    g_srv.cfg_ctx = m ? m->ctx_limit : 2048;
    g_srv.cfg_threads = m ? m->threads : 0;
    snprintf(g_srv.model_path, sizeof(g_srv.model_path), "%s", model_path ? model_path : "");
    snprintf(g_srv.card_path, sizeof(g_srv.card_path), "%s", card_path ? card_path : "");
    publish_meta(m, card, g_srv.model_path, g_srv.card_path);

#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "kvasir-server: WSAStartup failed\n");
        return;
    }
#else
    signal(SIGPIPE, SIG_IGN);
#endif

    kv_sock srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == KV_INVALID_SOCKET) {
        perror("socket");
        return;
    }
    int one = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)port);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        kv_sock_close(srv);
        return;
    }
    if (listen(srv, 32) != 0) {
        perror("listen");
        kv_sock_close(srv);
        return;
    }
    printf("KVASIR ENGINE v1.1 — KV-Cache & Rydberg Precision // OTHILA AIOS listening on http://127.0.0.1:%d\n", port);
    printf("  HUD      : http://127.0.0.1:%d/\n", port);
    printf("  API      : http://127.0.0.1:%d/v1/chat/completions\n", port);
    printf("  Proofs   : %d/%d modules %s (%d functions)\n",
           (int)KV_PROOF_MODULES, (int)KV_PROOF_MODULES, KV_PROOF_STATUS,
           (int)KV_PROOF_FUNCTIONS);
    fflush(stdout);

    for (;;) {
        kv_sock cli = accept(srv, NULL, NULL);
        if (cli == KV_INVALID_SOCKET) {
#if defined(_WIN32)
            Sleep(1);
#else
            if (errno == EINTR) continue;
#endif
            continue;
        }
        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay, sizeof(nodelay));
        ConnArg *ca = (ConnArg *)kv_malloc(sizeof(ConnArg));
        ca->fd = cli;
#if defined(_WIN32)
        HANDLE th = CreateThread(NULL, 0, conn_thread, ca, 0, NULL);
        if (th) CloseHandle(th);
        else { kv_sock_close(cli); free(ca); }
#else
        pthread_t th;
        if (pthread_create(&th, NULL, conn_thread, ca) == 0) {
            pthread_detach(th);
        } else {
            kv_sock_close(cli);
            free(ca);
        }
#endif
    }
}
