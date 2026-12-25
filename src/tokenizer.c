/* tokenizer.c — GGUF BPE tokenizer (byte-level GPT-2/Qwen/Llama-3 style plus
 * SentencePiece fallback), streaming-safe token decode. */
#include "kvasir.h"

#include <ctype.h>

static uint64_t hash_bytes(const void *p, size_t n) {
    const uint8_t *s = (const uint8_t *)p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= s[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static uint64_t hash_pair(uint32_t a, uint32_t b) {
    uint64_t x = ((uint64_t)a << 32) | (uint64_t)b;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static int map_init(KvMapEntry **tab, size_t *cap, size_t want) {
    size_t c = 16;
    while (c < want * 2) c <<= 1;
    *tab = (KvMapEntry *)kv_calloc(c, sizeof(KvMapEntry));
    *cap = c;
    return 0;
}

static int tok_lookup(const Tokenizer *tk, const char *s, uint32_t len) {
    if (!tk->tok_map || tk->tok_cap == 0) return -1;
    uint64_t h = hash_bytes(s, len);
    size_t mask = tk->tok_cap - 1;
    size_t i = (size_t)h & mask;
    for (size_t probe = 0; probe < tk->tok_cap; ++probe) {
        const KvMapEntry *e = &tk->tok_map[i];
        if (!e->used) return -1;
        if (e->key == h) {
            const KvToken *t = &tk->tokens[e->val];
            if (t->len == len && memcmp(t->text, s, len) == 0) return (int)e->val;
        }
        i = (i + 1) & mask;
    }
    return -1;
}

static int pair_lookup(const Tokenizer *tk, uint32_t a, uint32_t b,
                       uint32_t *merged, uint32_t *rank) {
    if (!tk->pair_map || tk->pair_cap == 0) return 0;
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint64_t h = hash_pair(a, b);
    size_t mask = tk->pair_cap - 1;
    size_t i = (size_t)h & mask;
    for (size_t probe = 0; probe < tk->pair_cap; ++probe) {
        const KvMapEntry *e = &tk->pair_map[i];
        if (!e->used) return 0;
        if (e->key == key) {
            if (merged) *merged = e->val;
            if (rank) *rank = e->rank;
            return 1;
        }
        i = (i + 1) & mask;
    }
    return 0;
}

static void pair_insert(Tokenizer *tk, uint32_t a, uint32_t b,
                        uint32_t merged, uint32_t rank) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint64_t h = hash_pair(a, b);
    size_t mask = tk->pair_cap - 1;
    size_t i = (size_t)h & mask;
    for (size_t probe = 0; probe < tk->pair_cap; ++probe) {
        KvMapEntry *e = &tk->pair_map[i];
        if (!e->used) {
            e->used = 1;
            e->key = key;
            e->val = merged;
            e->rank = rank;
            return;
        }
        if (e->key == key) {
            if (rank < e->rank) {
                e->val = merged;
                e->rank = rank;
            }
            return;
        }
        i = (i + 1) & mask;
    }
}

static void tok_insert(Tokenizer *tk, uint32_t id) {
    const KvToken *t = &tk->tokens[id];
    uint64_t h = hash_bytes(t->text, t->len);
    size_t mask = tk->tok_cap - 1;
    size_t i = (size_t)h & mask;
    for (size_t probe = 0; probe < tk->tok_cap; ++probe) {
        KvMapEntry *e = &tk->tok_map[i];
        if (!e->used) {
            e->used = 1;
            e->key = h;
            e->val = id;
            return;
        }
        if (e->key == h) {
            const KvToken *o = &tk->tokens[e->val];
            if (o->len == t->len && memcmp(o->text, t->text, t->len) == 0) return;
        }
        i = (i + 1) & mask;
    }
}

static int token_is_special_text(const char *s, uint32_t len) {
    if (len >= 3 && ((s[0] == '<' && s[len - 1] == '>') ||
                     (s[0] == '[' && s[len - 1] == ']'))) return 1;
    if ((len == 3 && memcmp(s, "<s>", 3) == 0) ||
        (len == 4 && memcmp(s, "</s>", 4) == 0) ||
        (len == 5 && memcmp(s, "<unk>", 5) == 0) ||
        (len == 5 && memcmp(s, "<pad>", 5) == 0)) return 1;
    return 0;
}

static int gstr_prefix(const GgufStr *s, const char *prefix) {
    size_t n = strlen(prefix);
    return s->len >= n && memcmp(s->data ? s->data : "", prefix, n) == 0;
}

static void build_byte_tables(uint8_t *byte_to_cp_lo, uint16_t *byte_to_cp,
                              int16_t *cp_to_byte) {
    uint8_t bs[256];
    int nbs = 0;
    for (int b = 33; b <= 126; ++b) bs[nbs++] = (uint8_t)b;
    for (int b = 161; b <= 172; ++b) bs[nbs++] = (uint8_t)b;
    for (int b = 174; b <= 255; ++b) bs[nbs++] = (uint8_t)b;
    for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
    for (int i = 0; i < nbs; ++i) {
        byte_to_cp[bs[i]] = bs[i];
        byte_to_cp_lo[bs[i]] = 1;
        cp_to_byte[bs[i]] = (int16_t)bs[i];
    }
    int extra = 0;
    uint8_t seen[256];
    memset(seen, 0, sizeof(seen));
    for (int i = 0; i < nbs; ++i) seen[bs[i]] = 1;
    for (int b = 0; b < 256; ++b) {
        if (!seen[b]) {
            uint16_t cp = (uint16_t)(256 + extra);
            byte_to_cp[b] = cp;
            byte_to_cp_lo[b] = 0;
            cp_to_byte[cp] = (int16_t)b;
            extra++;
        }
    }
}

static size_t cp_to_utf8(uint32_t cp, char out[4]) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    return 4;
}

static uint32_t utf8_next_cp(const uint8_t *s, size_t len, size_t *pos) {
    uint8_t c = s[*pos];
    if (c < 0x80) { (*pos)++; return c; }
    uint32_t cp;
    size_t need;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; need = 1; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; need = 2; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; need = 3; }
    else { (*pos)++; return c; }
    if (*pos + need >= len + 0 && *pos + need > len - 1) {
        /* truncated: consume one byte */
        (*pos)++;
        return c;
    }
    for (size_t i = 1; i <= need; ++i) {
        uint8_t cc = s[*pos + i];
        if ((cc & 0xC0) != 0x80) {
            (*pos)++;
            return c;
        }
        cp = (cp << 6) | (cc & 0x3F);
    }
    *pos += need + 1;
    return cp;
}

int tokenizer_init(Tokenizer *tk, const GgufFile *g, char *err, size_t errsz) {
    memset(tk, 0, sizeof(*tk));
    tk->bos_id = -1;
    tk->eos_id = -1;
    tk->unk_id = -1;

    const GgufKV *toks = gguf_find_kv(g, "tokenizer.ggml.tokens");
    if (!toks || toks->type != GGUF_TYPE_ARRAY || toks->elem_type != GGUF_TYPE_STRING ||
        toks->count == 0) {
        snprintf(err, errsz, "tokenizer: tokenizer.ggml.tokens missing or empty");
        return -1;
    }
    if (toks->count > 10u * 1024u * 1024u) {
        snprintf(err, errsz, "tokenizer: vocabulary too large");
        return -1;
    }
    tk->n_tokens = (uint32_t)toks->count;
    tk->tokens = (KvToken *)kv_calloc(tk->n_tokens, sizeof(KvToken));
    const GgufKV *types = gguf_find_kv(g, "tokenizer.ggml.token_type");
    const GgufKV *scores = gguf_find_kv(g, "tokenizer.ggml.scores");
    const GgufKV *model = gguf_find_kv(g, "tokenizer.ggml.model");
    tk->byte_level = 1;
    if (model && model->type == GGUF_TYPE_STRING) {
        if (gstr_prefix(&model->str, "llama") || gstr_prefix(&model->str, "spm")) {
            /* SentencePiece models use scores and byte fallback; most GGUF
             * Llama-3/Qwen files report model "gpt2". */
            tk->byte_level = 0;
        }
    }
    int have_types = types && types->type == GGUF_TYPE_ARRAY &&
                     (types->elem_type == GGUF_TYPE_INT32 || types->elem_type == GGUF_TYPE_UINT32) &&
                     types->count == tk->n_tokens && types->raw;
    int have_scores = scores && scores->type == GGUF_TYPE_ARRAY &&
                      scores->elem_type == GGUF_TYPE_FLOAT32 && scores->count == tk->n_tokens &&
                      scores->raw;
    tk->n_special = 0;
    tk->special_max_bytes = 0;
    for (uint32_t i = 0; i < tk->n_tokens; ++i) {
        GgufStr s = toks->strs[i];
        KvToken *t = &tk->tokens[i];
        t->text = kv_strndup(s.data ? s.data : "", s.len);
        t->len = (uint32_t)s.len;
        t->score = have_scores ? 0.0f : 0.0f;
        if (have_scores) {
            uint32_t bits = (uint32_t)scores->raw[i * 4] |
                            ((uint32_t)scores->raw[i * 4 + 1] << 8) |
                            ((uint32_t)scores->raw[i * 4 + 2] << 16) |
                            ((uint32_t)scores->raw[i * 4 + 3] << 24);
            memcpy(&t->score, &bits, 4);
        }
        uint32_t tt = 1;
        if (have_types) {
            tt = (uint32_t)types->raw[i * 4] | ((uint32_t)types->raw[i * 4 + 1] << 8) |
                 ((uint32_t)types->raw[i * 4 + 2] << 16) |
                 ((uint32_t)types->raw[i * 4 + 3] << 24);
        }
        t->type = tt;
        int special = (tt == 3 || tt == 4) || token_is_special_text(t->text, t->len);
        /* `[INST]`-style markers are not always typed in older GGUFs. */
        if (tt == 2) tk->unk_id = (int32_t)i;
        t->special = special ? (int32_t)i : -1;
        if (special) tk->n_special++;
        if (special && t->len > tk->special_max_bytes) tk->special_max_bytes = t->len;
    }
    map_init(&tk->tok_map, &tk->tok_cap, tk->n_tokens);
    for (uint32_t i = 0; i < tk->n_tokens; ++i) tok_insert(tk, i);

    /* Special token list for atomic matching during encode. */
    if (tk->n_special) {
        tk->special_ids = (uint32_t *)kv_malloc(sizeof(uint32_t) * tk->n_special);
        tk->special_texts = (char **)kv_malloc(sizeof(char *) * tk->n_special);
        tk->special_lens = (uint32_t *)kv_malloc(sizeof(uint32_t) * tk->n_special);
        uint32_t k = 0;
        for (uint32_t i = 0; i < tk->n_tokens; ++i) {
            if (tk->tokens[i].special >= 0) {
                tk->special_ids[k] = i;
                tk->special_texts[k] = tk->tokens[i].text;
                tk->special_lens[k] = tk->tokens[i].len;
                k++;
            }
        }
        tk->n_special = k;
    }

    const GgufKV *merges = gguf_find_kv(g, "tokenizer.ggml.merges");
    if (merges && merges->type == GGUF_TYPE_ARRAY && merges->elem_type == GGUF_TYPE_STRING) {
        if (merges->count > (uint64_t)1 << 24) {
            snprintf(err, errsz, "tokenizer: merges array too large");
            tokenizer_free(tk);
            return -1;
        }
        tk->n_merges = (uint32_t)merges->count;
        tk->merges = (char **)kv_calloc(tk->n_merges, sizeof(char *));
        map_init(&tk->pair_map, &tk->pair_cap, (size_t)tk->n_merges + 16);
        for (uint32_t i = 0; i < tk->n_merges; ++i) {
            GgufStr ms = merges->strs[i];
            tk->merges[i] = kv_strndup(ms.data ? ms.data : "", ms.len);
            /* A merge is "left right" separated by one ASCII space. */
            const char *sp = NULL;
            for (uint32_t j = 0; j < ms.len; ++j) {
                if (ms.data[j] == ' ') { sp = ms.data + j; break; }
            }
            if (sp) {
                size_t la = (size_t)(sp - ms.data);
                const char *rb = sp + 1;
                size_t lb = ms.len - la - 1;
                int ia = tok_lookup(tk, ms.data, (uint32_t)la);
                int ib = tok_lookup(tk, rb, (uint32_t)lb);
                char *joined = (char *)kv_malloc(la + lb + 1);
                memcpy(joined, ms.data, la);
                memcpy(joined + la, rb, lb);
                joined[la + lb] = '\0';
                int im = tok_lookup(tk, joined, (uint32_t)(la + lb));
                free(joined);
                if (ia >= 0 && ib >= 0 && im >= 0) {
                    pair_insert(tk, (uint32_t)ia, (uint32_t)ib, (uint32_t)im, i);
                }
            }
        }
    }

    uint64_t u;
    if (gguf_kv_u64(g, "tokenizer.ggml.bos_token_id", &u) == 0 && u < tk->n_tokens)
        tk->bos_id = (int32_t)u;
    if (gguf_kv_u64(g, "tokenizer.ggml.eos_token_id", &u) == 0 && u < tk->n_tokens)
        tk->eos_id = (int32_t)u;
    if (gguf_kv_u64(g, "tokenizer.ggml.unknown_token_id", &u) == 0 && u < tk->n_tokens)
        tk->unk_id = (int32_t)u;
    if (gguf_kv_u64(g, "tokenizer.ggml.add_bos_token", &u) == 0)
        tk->add_bos = (int)(u != 0);
    if (tk->eos_id < 0) {
        for (uint32_t i = 0; i < tk->n_tokens; ++i) {
            uint32_t l = tk->tokens[i].len;
            const char *t = tk->tokens[i].text;
            if ((l == 10 && memcmp(t, "<|im_end|>", 10) == 0) ||
                (l == 10 && memcmp(t, "<|eot_id|>", 10) == 0) ||
                (l == 13 && memcmp(t, "<|endoftext|>", 13) == 0) ||
                (l == 4 && memcmp(t, "</s>", 4) == 0)) {
                tk->eos_id = (int32_t)i;
                break;
            }
        }
    }
    return 0;
}

void tokenizer_free(Tokenizer *tk) {
    if (!tk) return;
    if (tk->tokens) {
        for (uint32_t i = 0; i < tk->n_tokens; ++i) free(tk->tokens[i].text);
        free(tk->tokens);
    }
    if (tk->merges) {
        for (uint32_t i = 0; i < tk->n_merges; ++i) free(tk->merges[i]);
        free(tk->merges);
    }
    free(tk->tok_map);
    free(tk->pair_map);
    free(tk->special_ids);
    free(tk->special_texts);
    free(tk->special_lens);
    memset(tk, 0, sizeof(*tk));
    tk->bos_id = tk->eos_id = tk->unk_id = -1;
}

uint32_t tokenizer_vocab_size(const Tokenizer *tk) { return tk->n_tokens; }

const char *tokenizer_token_text(const Tokenizer *tk, uint32_t id, uint32_t *len) {
    /* Certified vocabulary-id guard (hipatia rt_token_id_valid). */
    if (!rt_token_id_valid(id, tk->n_tokens)) return NULL;
    if (len) *len = tk->tokens[id].len;
    return tk->tokens[id].text;
}

/* Encode one pre-tokenized chunk through byte-level BPE merges. */
static int encode_chunk(const Tokenizer *tk, const char *chunk, size_t len, IntVec *out) {
    if (len == 0) return 0;
    /* Symbol strings for each byte: UTF-8 encoding of the mapped codepoint. */
    uint16_t byte_cp[256];
    int16_t cp_to_byte[512];
    uint8_t dummy[256];
    build_byte_tables(dummy, byte_cp, cp_to_byte);
    uint32_t *ids = (uint32_t *)kv_malloc(sizeof(uint32_t) * (len + 2));
    size_t n = 0;
    for (size_t i = 0; i < len; ++i) {
        char sb[4];
        size_t sl = cp_to_utf8(byte_cp[(uint8_t)chunk[i]], sb);
        int id = tok_lookup(tk, sb, (uint32_t)sl);
        if (id < 0) {
            if (tk->unk_id >= 0) {
                ids[n++] = (uint32_t)tk->unk_id;
                continue;
            }
            free(ids);
            return -1;
        }
        ids[n++] = (uint32_t)id;
    }
    /* Greedy lowest-rank pair merging. */
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_pos = (size_t)-1;
        uint32_t best_merged = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t merged, rank;
            if (pair_lookup(tk, ids[i], ids[i + 1], &merged, &rank)) {
                /* Certified greedy ordering (hipatia rt_token_bpe_better). */
                if (rt_token_bpe_better(rank, best_rank)) {
                    best_rank = rank;
                    best_pos = i;
                    best_merged = merged;
                }
            }
        }
        if (best_pos == (size_t)-1) break;
        ids[best_pos] = best_merged;
        for (size_t i = best_pos + 1; i + 1 < n; ++i) ids[i] = ids[i + 1];
        n--;
    }
    for (size_t i = 0; i < n; ++i) iv_push(out, ids[i]);
    free(ids);
    return 0;
}

static int is_ascii_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static int byte_class(unsigned char c) {
    if (is_ascii_space(c)) return 0;
    if (c >= 0x80) return 1; /* UTF-8 continuation/lead treated as letters */
    if (isalpha(c)) return 1;
    if (isdigit(c)) return 2;
    return 3;
}

/* Approximate GPT-2/Qwen pre-tokenization without a regex engine: a single
 * leading space attaches to the following word; then runs of letters, digits
 * or punctuation form separate chunks. */
static int encode_plain(const Tokenizer *tk, const char *s, size_t len, IntVec *out) {
    size_t i = 0;
    while (i < len) {
        size_t start = i;
        unsigned char c = (unsigned char)s[i];
        if (is_ascii_space(c)) {
            if (c == '\n' || c == '\r' || c == '\t') {
                if (encode_chunk(tk, s + i, 1, out) != 0) return -1;
                i++;
                continue;
            }
            /* space attaches to next non-space class run */
            start = i++;
            if (i >= len) {
                if (encode_chunk(tk, s + start, 1, out) != 0) return -1;
                break;
            }
            c = (unsigned char)s[i];
            if (is_ascii_space(c)) {
                if (encode_chunk(tk, s + start, 1, out) != 0) return -1;
                continue;
            }
        } else {
            start = i;
        }
        int cls = byte_class((unsigned char)s[i]);
        i++;
        while (i < len) {
            unsigned char d = (unsigned char)s[i];
            if (is_ascii_space(d) || byte_class(d) != cls) break;
            i++;
        }
        if (encode_chunk(tk, s + start, i - start, out) != 0) return -1;
    }
    return 0;
}

int tokenizer_encode(const Tokenizer *tk, const char *text, size_t len,
                     IntVec *out, char *err, size_t errsz) {
    if (!tk || !text) return -1;
    size_t i = 0, seg_start = 0;
    while (i < len) {
        int best = -1;
        uint32_t best_len = 0;
        if (tk->special_max_bytes && i + 2 <= len &&
            (text[i] == '<' || text[i] == '[')) {
            for (uint32_t k = 0; k < tk->n_special; ++k) {
                uint32_t sl = tk->special_lens[k];
                /* Certified longest-special-token match (hipatia rt_token_special_better). */
                if (rt_token_special_better(sl, best_len) &&
                    i + sl <= len && memcmp(text + i, tk->special_texts[k], sl) == 0) {
                    best = (int)k;
                    best_len = sl;
                }
            }
        }
        if (best >= 0) {
            if (i > seg_start && encode_plain(tk, text + seg_start, i - seg_start, out) != 0) {
                snprintf(err, errsz, "tokenizer: cannot encode input bytes");
                return -1;
            }
            iv_push(out, tk->special_ids[best]);
            i += best_len;
            seg_start = i;
        } else {
            i++;
        }
    }
    if (len > seg_start && encode_plain(tk, text + seg_start, len - seg_start, out) != 0) {
        snprintf(err, errsz, "tokenizer: cannot encode input bytes");
        return -1;
    }
    return 0;
}

static void decode_token_into(const Tokenizer *tk, const KvToken *t, ByteBuf *out,
                              int include_special) {
    if (t->type == 3 || t->type == 4) {
        if (include_special) bb_append(out, t->text, t->len);
        return;
    }
    /* SentencePiece byte-fallback token: "<0xNN>". */
    if (t->len == 6 && memcmp(t->text, "<0x", 3) == 0 && t->text[5] == '>') {
        int hi = t->text[3], lo = t->text[4];
        int hv = (hi >= '0' && hi <= '9') ? hi - '0' : (hi >= 'A' && hi <= 'F') ? hi - 'A' + 10 : (hi >= 'a' && hi <= 'f') ? hi - 'a' + 10 : -1;
        int lv = (lo >= '0' && lo <= '9') ? lo - '0' : (lo >= 'A' && lo <= 'F') ? lo - 'A' + 10 : (lo >= 'a' && lo <= 'f') ? lo - 'a' + 10 : -1;
        if (hv >= 0 && lv >= 0) {
            bb_append_byte(out, (uint8_t)((hv << 4) | lv));
            return;
        }
    }
    if (tk->byte_level) {
        static int tables_ready = 0;
        static uint16_t b2cp[256];
        static int16_t cp2b[4096];
        if (!tables_ready) {
            uint8_t dummy[256];
            build_byte_tables(dummy, b2cp, cp2b);
            tables_ready = 1;
        }
        size_t pos = 0;
        const uint8_t *s = (const uint8_t *)t->text;
        while (pos < t->len) {
            size_t before = pos;
            uint32_t cp = utf8_next_cp(s, t->len, &pos);
            if (cp < 4096 && cp2b[cp] >= 0) {
                bb_append_byte(out, (uint8_t)cp2b[cp]);
            } else {
                bb_append(out, s + before, pos - before);
            }
        }
    } else {
        size_t pos = 0;
        const uint8_t *s = (const uint8_t *)t->text;
        while (pos < t->len) {
            size_t before = pos;
            uint32_t cp = utf8_next_cp(s, t->len, &pos);
            if (cp == 0x2581) { /* SentencePiece ▁ */
                bb_append_byte(out, ' ');
            } else {
                bb_append(out, s + before, pos - before);
            }
        }
    }
}

int tokenizer_decode_bytes(const Tokenizer *tk, uint32_t id, ByteBuf *out,
                           int include_special) {
    if (id >= tk->n_tokens) return -1;
    decode_token_into(tk, &tk->tokens[id], out, include_special);
    return 0;
}

int tokenizer_decode(const Tokenizer *tk, const uint32_t *ids, size_t n,
                     ByteBuf *out, int include_special) {
    for (size_t i = 0; i < n; ++i) {
        if (tokenizer_decode_bytes(tk, ids[i], out, include_special) != 0) return -1;
    }
    return 0;
}
