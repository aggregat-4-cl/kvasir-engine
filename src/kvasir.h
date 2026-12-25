/*
 * kvasir-engine runtime — portable C11 backend coupled to the HOLLE Math
 * Kernel. Copyright (c) 2026 Aggregat 4 (Chile). Apache-2.0.
 *
 * The Rattle specifications under rattle-runtime/src/ describe the verified
 * contracts of these loaders; this header is the shared runtime ABI used by
 * the Linux and Windows builds.
 */
#ifndef KVASIR_H
#define KVASIR_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define KV_EXPORT
#else
#  define KV_EXPORT
#endif

#ifndef PATH_MAX
#  define PATH_MAX 4096
#endif

/* ------------------------------------------------------------------ util.c */
void *kv_malloc(size_t n);
void *kv_calloc(size_t n, size_t size);
void *kv_realloc(void *p, size_t n);
char *kv_strdup(const char *s);
char *kv_strndup(const char *s, size_t n);
void kv_die_oom(void);

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} ByteBuf;

typedef struct {
    uint32_t *data;
    size_t len;
    size_t cap;
} IntVec;

typedef struct {
    char **items;
    size_t len;
    size_t cap;
} StrVec;

void bb_init(ByteBuf *b);
void bb_free(ByteBuf *b);
void bb_reserve(ByteBuf *b, size_t extra);
void bb_append(ByteBuf *b, const void *p, size_t n);
void bb_append_str(ByteBuf *b, const char *s);
void bb_append_byte(ByteBuf *b, uint8_t c);
void bb_clear(ByteBuf *b);

void iv_init(IntVec *v);
void iv_free(IntVec *v);
void iv_push(IntVec *v, uint32_t x);
void iv_clear(IntVec *v);

void sv_init(StrVec *v);
void sv_free(StrVec *v);
void sv_push(StrVec *v, const char *s);
void sv_push_owned(StrVec *v, char *s);

double kv_now_ms(void);

typedef struct {
    const uint8_t *data;
    size_t size;
    void *os_handle;   /* HANDLE on Windows, unused on POSIX */
    void *os_mapping;  /* HANDLE on Windows, unused on POSIX */
    int fd;
} KFileMap;

int kfile_map_readonly(const char *path, KFileMap *out, char *err, size_t errsz);
void kfile_unmap(KFileMap *m);
int kfile_exists(const char *path);
int kfile_mtime_ms(const char *path, int64_t *out);
int kfile_write_all(const char *path, const void *data, size_t len);
char *kfile_read_all(const char *path, size_t *out_len, char *err, size_t errsz);
int kdir_create(const char *path);
char *path_dirname(const char *path);
char *path_basename(const char *path);
char *path_join(const char *a, const char *b);
char *cache_path_for(const char *model_path, const char *cache_dir);

/* ----------------------------------------------------------------- gguf.c */
typedef struct {
    const char *data;
    uint64_t len;
} GgufStr;

enum {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12
};

enum {
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q5_1 = 7,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q6_K = 14
};

typedef struct {
    char *key;
    uint32_t type;
    uint32_t elem_type;   /* arrays only */
    uint64_t count;       /* array length */
    uint64_t u;
    int64_t i;
    double f;
    GgufStr str;
    GgufStr *strs;        /* array of strings (owned) */
    const uint8_t *raw;   /* numeric array payload in mapped file */
    size_t raw_len;
} GgufKV;

typedef struct {
    char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t offset;      /* relative to data section */
    uint64_t abs_offset;  /* validated absolute file offset */
    uint64_t n_elements;
    uint64_t n_rows;      /* product of dims[1..] */
    uint64_t row_len;     /* dims[0] */
    uint64_t size_bytes;
} GgufTensor;

typedef struct {
    KFileMap map;
    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
    uint64_t alignment;
    uint64_t data_offset;
    GgufKV *kv;
    GgufTensor *tensors;
} GgufFile;

int gguf_open(GgufFile *g, const char *path, char *err, size_t errsz);
void gguf_close(GgufFile *g);
const GgufKV *gguf_find_kv(const GgufFile *g, const char *key);
const GgufTensor *gguf_find_tensor(const GgufFile *g, const char *name);
int gguf_kv_u64(const GgufFile *g, const char *key, uint64_t *out);
int gguf_kv_f64(const GgufFile *g, const char *key, double *out);
int gguf_kv_str(const GgufFile *g, const char *key, GgufStr *out);
int gguf_dequant_tensor(const GgufFile *g, const GgufTensor *t, float *out,
                        uint64_t out_count, char *err, size_t errsz);
const char *ggml_type_name(uint32_t t);

/* ------------------------------------------------------------ tokenizer.c */
typedef struct {
    char *text;
    uint32_t len;
    float score;
    uint32_t type;
    int32_t special;      /* >=0: special token string, -1: normal */
} KvToken;

typedef struct {
    uint64_t key;         /* ((uint64_t)a << 32) | b for pair map, else hash */
    uint32_t val;         /* token id or merged token id */
    uint32_t rank;        /* merge rank */
    uint32_t used;
} KvMapEntry;

typedef struct {
    KvToken *tokens;
    uint32_t n_tokens;
    char **merges;
    uint32_t n_merges;
    int32_t bos_id;
    int32_t eos_id;
    int32_t unk_id;
    int add_bos;
    int byte_level;       /* GPT-2/Qwen/Llama-3 byte-level alphabet */
    KvMapEntry *tok_map;
    size_t tok_cap;
    KvMapEntry *pair_map;
    size_t pair_cap;
    uint32_t *special_ids;
    char **special_texts;
    uint32_t *special_lens;
    uint32_t n_special;
    uint32_t special_max_bytes;
} Tokenizer;

int tokenizer_init(Tokenizer *tk, const GgufFile *g, char *err, size_t errsz);
void tokenizer_free(Tokenizer *tk);
int tokenizer_encode(const Tokenizer *tk, const char *text, size_t len,
                     IntVec *out, char *err, size_t errsz);
int tokenizer_decode_bytes(const Tokenizer *tk, uint32_t id, ByteBuf *out,
                           int include_special);
int tokenizer_decode(const Tokenizer *tk, const uint32_t *ids, size_t n,
                     ByteBuf *out, int include_special);
uint32_t tokenizer_vocab_size(const Tokenizer *tk);
const char *tokenizer_token_text(const Tokenizer *tk, uint32_t id, uint32_t *len);

/* --------------------------------------------------------------- card.c */
typedef struct {
    char *name;
    char *system_prompt;
    char *personality;
    StrVec rules;
    StrVec stop_sequences;
    struct {
        char *user;
        char *assistant;
    } *examples;
    size_t n_examples;
    size_t cap_examples;
} Card;

int card_load_file(const char *path, Card *card, char *err, size_t errsz);
int card_load_string(const char *json, Card *card, char *err, size_t errsz);
void card_free(Card *card);
char *card_system_message(const Card *card);

typedef struct {
    char *role;
    char *content;
} ChatMsg;

typedef struct {
    ChatMsg *items;
    size_t len;
    size_t cap;
} Chat;

void chat_init(Chat *c);
void chat_free(Chat *c);
void chat_add(Chat *c, const char *role, const char *content);
void chat_pop(Chat *c);
int chat_render(const char *arch, const Chat *c, const Card *card, ByteBuf *out);

/* ---------------------------------------------------------- inference.c */
/* Mirror of include/holle_math_kernel.h so the CLI compiles cleanly on both
 * targets. */
#ifdef _WIN32
#  define HOLLE_CALL __cdecl
#else
#  define HOLLE_CALL
#endif

typedef struct {
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t flags;
    float rope_theta;
    float rms_eps;
} HolleModelSpec;

typedef struct {
    uint32_t enabled;
    float base_threshold;
    float conservative_scale;
    float aggressive_scale;
} HolleRydbergConfig;

typedef struct {
    uint32_t tier;
    uint32_t nodes_per_cluster;
    uint32_t l1d_bytes;
    uint32_t l2_bytes;
    uint32_t physical_cores;
    uint32_t logical_cpus;
    uint32_t features;
    uint32_t cache_line_bytes;
} HolleCpuCaps;

typedef struct {
    uint32_t seq_len;
    uint32_t layers;
    uint64_t total_macs;
    uint64_t rydberg_candidates;
    uint64_t rydberg_blocked;
    uint64_t rydberg_renorm_events;
    uint64_t rydberg_down_macs_saved;
    float rydberg_sparsity_ratio;
    float rydberg_ops_saved_ratio;
    uint64_t elapsed_ns;
} HolleForwardStats;

typedef struct {
    HolleCpuCaps cpu;
    uint32_t threads;
    uint32_t rydberg_enabled;
    HolleForwardStats last;
} HolleStats;

typedef struct HolleEngine HolleEngine;
typedef struct HolleKvCache HolleKvCache;

int32_t HOLLE_CALL holle_liquid_cpu_caps(HolleCpuCaps *out);
int32_t HOLLE_CALL holle_liquid_model_weights_floats(const HolleModelSpec *spec,
                                                     uint64_t *out_floats);
HolleEngine * HOLLE_CALL holle_liquid_mold_ex(const HolleModelSpec *spec,
                                              const float *weights,
                                              uint32_t threads,
                                              const HolleRydbergConfig *rydberg,
                                              int32_t *status);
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
int32_t HOLLE_CALL holle_liquid_forward(HolleEngine *engine,
                                        const uint32_t *token_ids,
                                        uint32_t n_tokens,
                                        float *logits_out,
                                        HolleStats *stats_out);
int32_t HOLLE_CALL holle_save_tetra_cache(const HolleEngine *engine,
                                          const char *path);
HolleEngine * HOLLE_CALL holle_load_tetra_cache_ex(const HolleModelSpec *spec,
                                                   const char *path,
                                                   uint32_t threads,
                                                   const HolleRydbergConfig *rydberg,
                                                   int32_t *status);
int32_t HOLLE_CALL holle_liquid_stats(const HolleEngine *engine,
                                      HolleStats *out);
void HOLLE_CALL holle_liquid_destroy(HolleEngine *engine);
uint32_t HOLLE_CALL holle_liquid_cache_version(void);
int32_t HOLLE_CALL holle_liquid_default_rydberg(HolleRydbergConfig *out);
int32_t HOLLE_CALL holle_liquid_balanced_rydberg(HolleRydbergConfig *out);

enum {
    KV_RYDBERG_OFF = 0,
    KV_RYDBERG_DEFAULT = 1,
    KV_RYDBERG_BALANCED = 2,
    KV_RYDBERG_AGGRESSIVE = 3
};

typedef struct {
    uint32_t threads;          /* 0 = physical cores from CPUID */
    int rydberg_preset;        /* KV_RYDBERG_* */
    char *cache_dir;           /* NULL/"" = next to the model */
    uint32_t ctx;              /* 0 = min(model max, 2048) */
    int no_cache;
    int verbose;
} LoadOptions;

typedef struct {
    GgufFile gguf;
    Tokenizer tk;
    HolleModelSpec spec;
    HolleRydbergConfig rydberg;
    HolleCpuCaps caps;
    HolleEngine *engine;
    HolleKvCache *kv_cache;
    uint32_t threads;          /* actual worker count after clamping */
    char *arch_name;
    char *cache_path;
    int cache_hit;
    int arch_kind;             /* 0 llama, 1 qwen / chatml */
    uint32_t ctx_limit;
    double load_ms;
    double cache_load_ms;
    double mold_ms;
    double dequant_ms;
    uint64_t weights_bytes;
    float *weights_blob;        /* freed after mold */
} KvasirModel;

int kvasir_model_load(KvasirModel *m, const char *model_path,
                      const LoadOptions *opt, char *err, size_t errsz);
void kvasir_model_free(KvasirModel *m);
int kvasir_preset_from_name(const char *name, HolleRydbergConfig *out);
const char *kvasir_preset_name(int preset);

typedef struct {
    float temp;
    float top_p;
    int top_k;
    float repeat_penalty;
    int max_tokens;
    uint64_t seed;
    int use_seed;
} GenOptions;

int kvasir_generate(KvasirModel *m, const Chat *chat, const Card *card,
                    const GenOptions *gen, const StrVec *stop_sequences,
                    ByteBuf *text_out, uint32_t *gen_tokens,
                    HolleStats *stats_out, char *err, size_t errsz);

/* ------------------------------------------- Rattle certified runtime (.o)
 * Compiled by hipatia 1.0.0 with --emit-proof from the Rattle modules in
 * rattle-runtime/src and linked into the final binary; proofs live in proofs. */
uint64_t rt_gguf_block_elems(uint32_t ty);
uint64_t rt_gguf_block_bytes(uint32_t ty);
uint64_t rt_gguf_tensor_bytes(uint64_t blocks, uint64_t block_bytes);
int rt_gguf_extent_fits(uint64_t start, uint64_t size, uint64_t file_size);
int rt_gguf_header_ok(uint32_t magic, uint32_t version, uint64_t tensor_count, uint64_t kv_count);
int rt_gguf_aligned(uint64_t value, uint64_t alignment);

int rt_token_id_valid(uint32_t id, uint32_t vocab);
int rt_token_bpe_better(uint32_t rank_a, uint32_t rank_b);
int rt_token_special_better(uint32_t len, uint32_t best_len);
uint64_t rt_token_ctx_keep(uint64_t prompt_len, uint64_t ctx_limit);
uint64_t rt_token_ctx_drop(uint64_t prompt_len, uint64_t ctx_limit);
int rt_token_vocab_ok(uint32_t vocab);

uint32_t rt_card_template_kind(uint32_t qwen_hint, uint32_t im_start_hint);
int rt_card_count_ok(uint64_t count, uint64_t limit);
int rt_card_depth_ok(uint32_t depth);
int rt_card_depth_within(uint32_t depth);
int rt_card_system_within(uint64_t rules, uint64_t stops);

uint32_t rt_inference_choose_threads(uint32_t requested, uint32_t physical, uint32_t logical);
uint64_t rt_inference_logits_need(uint64_t tokens, uint64_t vocab);
uint64_t rt_inference_ctx_drop(uint64_t prompt_len, uint64_t ctx_limit);
uint32_t rt_inference_preset_normalize(uint32_t preset);
uint32_t rt_inference_rydberg_enabled(uint32_t preset);
int rt_inference_is_stop(uint32_t eos_hit, uint32_t marker_hit);
int rt_inference_budget_ok(uint32_t max_tokens);
int rt_kv_pos_valid(uint64_t pos, uint64_t max_ctx);
int rt_kv_slice_fits(uint64_t offset, uint64_t bytes, uint64_t cap);

/* ------------------------------------------------------- streaming generate */
typedef struct {
    uint32_t tokens;       /* tokens generated so far                     */
    double elapsed_ms;     /* wall time since generation started          */
    double tok_s;          /* tokens * 1000 / elapsed_ms                  */
    float sparsity;        /* last forward Rydberg sparsity ratio         */
    float ops_saved;       /* last forward Rydberg ops-saved ratio        */
    double forward_ms;     /* last forward kernel elapsed milliseconds    */
} KvasirStepInfo;

typedef int (*KvasirStreamCb)(const char *bytes, size_t len,
                              const KvasirStepInfo *info, void *ud);

int kvasir_generate_stream(KvasirModel *m, const Chat *chat, const Card *card,
                           const GenOptions *gen, const StrVec *stop_sequences,
                           ByteBuf *text_out, uint32_t *gen_tokens,
                           HolleStats *stats_out, KvasirStreamCb cb, void *ud,
                           char *err, size_t errsz);

/* -------------------------------------------------------- download.c */
typedef struct {
    int state;             /* 0 idle, 1 downloading, 2 done, 3 failed */
    char url[512];
    char dest[4096];
    uint64_t bytes_done;
    uint64_t bytes_total;
    int model_loaded;      /* 1 after the caller auto-loaded the download */
    char error[256];
} KvasirDownloadState;

int kv_download_start(const char *url, const char *dest_dir,
                      char *err, size_t errsz);
int kv_download_poll(KvasirDownloadState *out);
void kv_download_mark_loaded(void);
void kv_download_reset(void);

/* ---------------------------------------------------------- server.c */
void kvasir_serve(KvasirModel *m, const Card *card, const char *model_path,
                  const char *card_path, const LoadOptions *opt, int port);

/* --------------------------------------------------------------- ui.c */
const char *kvasir_ui_html(void);

#endif /* KVASIR_H */
