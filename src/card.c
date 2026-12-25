/* card.c — identity-card JSON loader and chat template renderer.
 * Copyright (c) 2026 Aggregat 4 (Chile). Apache-2.0.
 */
#include "kvasir.h"

#include <ctype.h>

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
        snprintf(p->err, p->errsz, "card JSON: %s at byte %zu", msg, p->pos);
    }
}

static void jp_ws(JP *p) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->pos++;
        else break;
    }
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int read_u4(JP *p, uint32_t *out) {
    if (p->pos + 4 > p->len) {
        jp_fail(p, "truncated unicode escape");
        return -1;
    }
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        int h = hexval(p->s[p->pos + (size_t)i]);
        if (h < 0) {
            jp_fail(p, "invalid unicode escape");
            return -1;
        }
        v = (v << 4) | (uint32_t)h;
    }
    p->pos += 4;
    *out = v;
    return 0;
}

static void append_utf8_cp(ByteBuf *b, uint32_t cp) {
    if (cp < 0x80) {
        bb_append_byte(b, (uint8_t)cp);
    } else if (cp < 0x800) {
        bb_append_byte(b, (uint8_t)(0xC0 | (cp >> 6)));
        bb_append_byte(b, (uint8_t)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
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
            if (!b.data) {
                bb_reserve(&b, 0);
                b.data[0] = '\0';
            }
            return b.data;
        }
        if (c == '\\') {
            if (p->pos >= p->len) {
                jp_fail(p, "truncated escape");
                bb_free(&b);
                return NULL;
            }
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
                    uint32_t cp;
                    if (read_u4(p, &cp) != 0) {
                        bb_free(&b);
                        return NULL;
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p->pos + 2 <= p->len && p->s[p->pos] == '\\' &&
                            p->s[p->pos + 1] == 'u') {
                            p->pos += 2;
                            uint32_t lo;
                            if (read_u4(p, &lo) != 0) {
                                bb_free(&b);
                                return NULL;
                            }
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else {
                                cp = 0xFFFD;
                            }
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    append_utf8_cp(&b, cp);
                    break;
                }
                default:
                    jp_fail(p, "invalid escape");
                    bb_free(&b);
                    return NULL;
            }
        } else if (c < 0x20) {
            jp_fail(p, "control character in string");
            bb_free(&b);
            return NULL;
        } else {
            bb_append_byte(&b, c);
        }
    }
    jp_fail(p, "unterminated string");
    bb_free(&b);
    return NULL;
}

static int jp_skip_value(JP *p, int depth);

static int jp_skip_array(JP *p, int depth) {
    p->pos++; /* [ */
    jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        return 0;
    }
    for (;;) {
        if (jp_skip_value(p, depth + 1) != 0) return -1;
        jp_ws(p);
        if (p->pos >= p->len) {
            jp_fail(p, "unterminated array");
            return -1;
        }
        char c = p->s[p->pos++];
        if (c == ']') return 0;
        if (c != ',') {
            jp_fail(p, "expected ',' or ']'");
            return -1;
        }
    }
}

static int jp_skip_object(JP *p, int depth) {
    p->pos++; /* { */
    jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '}') {
        p->pos++;
        return 0;
    }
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
        if (jp_skip_value(p, depth + 1) != 0) return -1;
        jp_ws(p);
        if (p->pos >= p->len) {
            jp_fail(p, "unterminated object");
            return -1;
        }
        char c = p->s[p->pos++];
        if (c == '}') return 0;
        if (c != ',') {
            jp_fail(p, "expected ',' or '}'");
            return -1;
        }
    }
}

static int jp_skip_value(JP *p, int depth) {
    /* Certified JSON nesting guard (hipatia rt_card_depth_ok, MAX 128). */
    if (depth < 0 || !rt_card_depth_ok((uint32_t)depth)) {
        jp_fail(p, "nesting too deep");
        return -1;
    }
    jp_ws(p);
    if (p->pos >= p->len) {
        jp_fail(p, "expected value");
        return -1;
    }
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
        p->pos += 4;
        return 0;
    }
    if (c == 'f' && p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
        p->pos += 5;
        return 0;
    }
    if (c == 'n' && p->pos + 4 <= p->len && memcmp(p->s + p->pos, "null", 4) == 0) {
        p->pos += 4;
        return 0;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        size_t start = p->pos;
        if (c == '-') p->pos++;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
        if (p->pos < p->len && p->s[p->pos] == '.') {
            p->pos++;
            while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
        }
        if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
            p->pos++;
            if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) p->pos++;
            while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
        }
        if (p->pos == start) {
            jp_fail(p, "invalid number");
            return -1;
        }
        return 0;
    }
    jp_fail(p, "invalid value");
    return -1;
}

static int jp_string_array(JP *p, StrVec *out) {
    jp_ws(p);
    if (p->pos >= p->len || p->s[p->pos] != '[') {
        jp_fail(p, "expected string array");
        return -1;
    }
    p->pos++;
    jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        return 0;
    }
    for (;;) {
        char *s = jp_string(p);
        if (!s) return -1;
        /* Certified array budget (hipatia rt_card_count_ok, MAX 1024). */
        if (!rt_card_count_ok((uint64_t)out->len + 1u, 1024u)) {
            free(s);
            jp_fail(p, "string array exceeds certified 1024-entry limit");
            return -1;
        }
        sv_push_owned(out, s);
        jp_ws(p);
        if (p->pos >= p->len) {
            jp_fail(p, "unterminated array");
            return -1;
        }
        char c = p->s[p->pos++];
        if (c == ']') return 0;
        if (c != ',') {
            jp_fail(p, "expected ',' or ']'");
            return -1;
        }
    }
}

static int jp_string_field(JP *p, char **dst) {
    char *s = jp_string(p);
    if (!s) return -1;
    free(*dst);
    *dst = s;
    return 0;
}

static int jp_example_obj(JP *p, Card *card) {
    char *user = NULL;
    char *assistant = NULL;
    p->pos++; /* { */
    jp_ws(p);
    int first = 1;
    if (p->pos < p->len && p->s[p->pos] == '}') {
        p->pos++;
        return 0;
    }
    for (;;) {
        if (!first) {
            /* comma consumed by caller below */
        }
        first = 0;
        jp_ws(p);
        if (p->pos < p->len && p->s[p->pos] == '}') {
            p->pos++;
            break;
        }
        char *key = jp_string(p);
        if (!key) goto fail;
        jp_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') {
            free(key);
            jp_fail(p, "expected ':'");
            goto fail;
        }
        p->pos++;
        jp_ws(p);
        if (strcmp(key, "user") == 0 || strcmp(key, "prompt") == 0 ||
            strcmp(key, "input") == 0) {
            free(key);
            if (jp_string_field(p, &user) != 0) goto fail;
        } else if (strcmp(key, "assistant") == 0 || strcmp(key, "response") == 0 ||
                   strcmp(key, "output") == 0) {
            free(key);
            if (jp_string_field(p, &assistant) != 0) goto fail;
        } else {
            free(key);
            if (jp_skip_value(p, 1) != 0) goto fail;
        }
        jp_ws(p);
        if (p->pos >= p->len) {
            jp_fail(p, "unterminated example object");
            goto fail;
        }
        if (p->s[p->pos] == ',') {
            p->pos++;
            continue;
        }
        if (p->s[p->pos] == '}') {
            p->pos++;
            break;
        }
        jp_fail(p, "expected ',' or '}'");
        goto fail;
    }
    if (user || assistant) {
        if (!rt_card_count_ok((uint64_t)card->n_examples + 1u, 1024u)) {
            jp_fail(p, "examples exceed certified 1024-entry limit");
            goto fail;
        }
        if (card->n_examples == card->cap_examples) {
            size_t cap = card->cap_examples ? card->cap_examples * 2 : 4;
            card->examples = (void *)kv_realloc(card->examples, cap * sizeof(*card->examples));
            card->cap_examples = cap;
        }
        card->examples[card->n_examples].user = user ? user : kv_strdup("");
        card->examples[card->n_examples].assistant = assistant ? assistant : kv_strdup("");
        card->n_examples++;
    } else {
        free(user);
        free(assistant);
    }
    return 0;
fail:
    free(user);
    free(assistant);
    return -1;
}

static int jp_examples(JP *p, Card *card) {
    jp_ws(p);
    if (p->pos >= p->len || p->s[p->pos] != '[') {
        jp_fail(p, "expected examples array");
        return -1;
    }
    p->pos++;
    jp_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        return 0;
    }
    for (;;) {
        jp_ws(p);
        if (p->pos >= p->len) {
            jp_fail(p, "unterminated examples array");
            return -1;
        }
        if (p->s[p->pos] == '{') {
            if (jp_example_obj(p, card) != 0) return -1;
        } else {
            /* Support ["user turn", "assistant turn"] pairs. */
            char *u = jp_string(p);
            if (!u) return -1;
            jp_ws(p);
            char *a = NULL;
            if (p->pos < p->len && p->s[p->pos] == ',') {
                p->pos++;
                a = jp_string(p);
                if (!a) {
                    free(u);
                    return -1;
                }
            }
            if (card->n_examples == card->cap_examples) {
                size_t cap = card->cap_examples ? card->cap_examples * 2 : 4;
                card->examples = (void *)kv_realloc(card->examples, cap * sizeof(*card->examples));
                card->cap_examples = cap;
            }
            card->examples[card->n_examples].user = u;
            card->examples[card->n_examples].assistant = a ? a : kv_strdup("");
            card->n_examples++;
        }
        jp_ws(p);
        if (p->pos >= p->len) {
            jp_fail(p, "unterminated examples array");
            return -1;
        }
        char c = p->s[p->pos++];
        if (c == ']') return 0;
        if (c != ',') {
            jp_fail(p, "expected ',' or ']'");
            return -1;
        }
    }
}

static int card_parse(const char *json, size_t len, Card *card, char *err, size_t errsz) {
    /* Skip an optional UTF-8 BOM. */
    if (len >= 3 && (unsigned char)json[0] == 0xEF &&
        (unsigned char)json[1] == 0xBB && (unsigned char)json[2] == 0xBF) {
        json += 3;
        len -= 3;
    }
    JP p = {json, len, 0, err, errsz, 0};
    jp_ws(&p);
    if (p.pos >= p.len || p.s[p.pos] != '{') {
        jp_fail(&p, "top-level value must be an object");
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
            jp_ws(&p);
            int rc = 0;
            if (strcmp(key, "name") == 0) {
                rc = jp_string_field(&p, &card->name);
            } else if (strcmp(key, "system_prompt") == 0 ||
                       strcmp(key, "system") == 0) {
                rc = jp_string_field(&p, &card->system_prompt);
            } else if (strcmp(key, "personality") == 0) {
                rc = jp_string_field(&p, &card->personality);
            } else if (strcmp(key, "rules") == 0) {
                rc = jp_string_array(&p, &card->rules);
            } else if (strcmp(key, "stop_sequences") == 0) {
                rc = jp_string_array(&p, &card->stop_sequences);
            } else if (strcmp(key, "examples") == 0) {
                rc = jp_examples(&p, card);
            } else {
                rc = jp_skip_value(&p, 1);
            }
            free(key);
            if (rc != 0) return -1;
            jp_ws(&p);
            if (p.pos >= p.len) {
                jp_fail(&p, "unterminated top-level object");
                return -1;
            }
            char c = p.s[p.pos++];
            if (c == '}') break;
            if (c != ',') {
                jp_fail(&p, "expected ',' or '}'");
                return -1;
            }
        }
    }
    jp_ws(&p);
    if (p.pos != p.len) {
        jp_fail(&p, "trailing characters after JSON object");
        return -1;
    }
    /* Certified identity-card budgets (hipatia rt_card_system_within). */
    if (!rt_card_system_within((uint64_t)card->rules.len,
                               (uint64_t)card->stop_sequences.len) ||
        !rt_card_count_ok((uint64_t)card->n_examples, 1024u)) {
        jp_fail(&p, "identity card exceeds certified limits");
        return -1;
    }
    return 0;
}

int card_load_string(const char *json, Card *card, char *err, size_t errsz) {
    memset(card, 0, sizeof(*card));
    if (!json) {
        snprintf(err, errsz, "card: NULL JSON");
        return -1;
    }
    if (card_parse(json, strlen(json), card, err, errsz) != 0) {
        card_free(card);
        return -1;
    }
    return 0;
}

int card_load_file(const char *path, Card *card, char *err, size_t errsz) {
    memset(card, 0, sizeof(*card));
    size_t len = 0;
    char emsg[256];
    char *json = kfile_read_all(path, &len, emsg, sizeof(emsg));
    if (!json) {
        snprintf(err, errsz, "card: %s", emsg);
        return -1;
    }
    int rc = card_parse(json, len, card, err, errsz);
    free(json);
    if (rc != 0) {
        card_free(card);
        return -1;
    }
    return 0;
}

void card_free(Card *card) {
    if (!card) return;
    free(card->name);
    free(card->system_prompt);
    free(card->personality);
    sv_free(&card->rules);
    sv_free(&card->stop_sequences);
    for (size_t i = 0; i < card->n_examples; ++i) {
        free(card->examples[i].user);
        free(card->examples[i].assistant);
    }
    free(card->examples);
    memset(card, 0, sizeof(*card));
}

char *card_system_message(const Card *card) {
    if (!card) return kv_strdup("");
    ByteBuf b;
    bb_init(&b);
    if (card->system_prompt && card->system_prompt[0]) {
        bb_append_str(&b, card->system_prompt);
    }
    if (card->personality && card->personality[0]) {
        if (b.len) bb_append_str(&b, "\n\n");
        bb_append_str(&b, "Personality: ");
        bb_append_str(&b, card->personality);
    }
    if (card->rules.len) {
        if (b.len) bb_append_str(&b, "\n\n");
        bb_append_str(&b, "Rules:");
        for (size_t i = 0; i < card->rules.len; ++i) {
            bb_append_str(&b, "\n- ");
            bb_append_str(&b, card->rules.items[i]);
        }
    }
    if (b.len == 0 && card->name && card->name[0]) {
        bb_append_str(&b, "You are ");
        bb_append_str(&b, card->name);
        bb_append_str(&b, ".");
    }
    if (!b.data) {
        bb_reserve(&b, 0);
        b.data[0] = '\0';
    }
    return b.data;
}

void chat_init(Chat *c) {
    c->items = NULL;
    c->len = c->cap = 0;
}

void chat_free(Chat *c) {
    if (!c) return;
    for (size_t i = 0; i < c->len; ++i) {
        free(c->items[i].role);
        free(c->items[i].content);
    }
    free(c->items);
    c->items = NULL;
    c->len = c->cap = 0;
}

void chat_add(Chat *c, const char *role, const char *content) {
    if (c->len == c->cap) {
        size_t cap = c->cap ? c->cap * 2 : 8;
        c->items = (ChatMsg *)kv_realloc(c->items, cap * sizeof(ChatMsg));
        c->cap = cap;
    }
    c->items[c->len].role = kv_strdup(role ? role : "user");
    c->items[c->len].content = kv_strdup(content ? content : "");
    c->len++;
}

void chat_pop(Chat *c) {
    if (!c || c->len == 0) return;
    c->len--;
    free(c->items[c->len].role);
    free(c->items[c->len].content);
}

int chat_render(const char *arch, const Chat *c, const Card *card, ByteBuf *out) {
    int chatml = 0;
    if (arch) {
        if (strstr(arch, "qwen") || strstr(arch, "Qwen") ||
            strstr(arch, "chatml") || strstr(arch, "ChatML")) chatml = 1;
    }
    char *sys = card ? card_system_message(card) : NULL;
    if (chatml) {
        if (sys && sys[0]) {
            bb_append_str(out, "<|im_start|>system\n");
            bb_append_str(out, sys);
            bb_append_str(out, "<|im_end|>\n");
        }
        if (card) {
            for (size_t i = 0; i < card->n_examples; ++i) {
                bb_append_str(out, "<|im_start|>user\n");
                bb_append_str(out, card->examples[i].user);
                bb_append_str(out, "<|im_end|>\n<|im_start|>assistant\n");
                bb_append_str(out, card->examples[i].assistant);
                bb_append_str(out, "<|im_end|>\n");
            }
        }
        for (size_t i = 0; i < c->len; ++i) {
            bb_append_str(out, "<|im_start|>");
            bb_append_str(out, c->items[i].role);
            bb_append_str(out, "\n");
            bb_append_str(out, c->items[i].content);
            bb_append_str(out, "<|im_end|>\n");
        }
        bb_append_str(out, "<|im_start|>assistant\n");
    } else {
        bb_append_str(out, "<|begin_of_text|>");
        if (sys && sys[0]) {
            bb_append_str(out, "<|start_header_id|>system<|end_header_id|>\n\n");
            bb_append_str(out, sys);
            bb_append_str(out, "<|eot_id|>");
        }
        if (card) {
            for (size_t i = 0; i < card->n_examples; ++i) {
                bb_append_str(out, "<|start_header_id|>user<|end_header_id|>\n\n");
                bb_append_str(out, card->examples[i].user);
                bb_append_str(out, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
                bb_append_str(out, card->examples[i].assistant);
                bb_append_str(out, "<|eot_id|>");
            }
        }
        for (size_t i = 0; i < c->len; ++i) {
            bb_append_str(out, "<|start_header_id|>");
            bb_append_str(out, c->items[i].role);
            bb_append_str(out, "<|end_header_id|>\n\n");
            bb_append_str(out, c->items[i].content);
            bb_append_str(out, "<|eot_id|>");
        }
        bb_append_str(out, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    free(sys);
    return 0;
}
