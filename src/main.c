/* main.c — kvasir-engine CLI (Linux + Windows).
 * Copyright (c) 2026 Aggregat 4 (Chile). Apache-2.0.
 */
#define _POSIX_C_SOURCE 200809L
#include "kvasir.h"
#include "proof_summary.h"

#include <errno.h>
#include <math.h>

#if defined(_WIN32)
#  include <windows.h>
#  define kv_msleep(ms) Sleep((DWORD)(ms))
#else
#  include <time.h>
static void kv_msleep(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    nanosleep(&ts, NULL);
}
#endif

#define KVASIR_VERSION "1.1 — KV-Cache & Rydberg Precision"

static void print_help(FILE *f) {
    fprintf(f,
"kvasir-engine %s — HOLLE Math Kernel + Rattle contract layer\n"
"Aggregat 4 (Chile) — Apache-2.0\n"
"\n"
"Usage:\n"
"  kvasir-engine --model MODEL.gguf [--card CARD.json]\n"
"                (--prompt \"TEXT\" | --interactive | --serve | --bench) [options]\n"
"\n"
"Model and context:\n"
"  --model PATH          GGUF v2/v3 model (mmap, zero-copy loader); optional:\n"
"                        without it the HUD starts and waits for the user\n"
"                        to load or download a model from the interface\n"
"  --card PATH           JSON identity card (name, system_prompt/personality,\n"
"                        rules, examples, stop_sequences)\n"
"  --prompt TEXT         run one prompt and exit\n"
"  --interactive         multi-turn REPL (commands: /exit /quit /clear /reset\n"
"                        /load <ruta.gguf> /download <url.gguf>)\n"
"  --ctx N               context window in tokens (default 2048, clamped to model)\n"
"  --threads N           worker threads (default: CPUID physical cores; 0 = auto)\n"
"  --rydberg PRESET      off | default | balanced | aggressive (default: default)\n"
"  --cache-dir DIR       directory for adjacent .holle_tetra cache\n"
"  --no-cache            disable .holle_tetra cache read/write\n"
"  --serve               start Othila UI & OpenAI API server\n"
"  --port N              server port (default: 8080)\n"
"  --bench               official hardware + kernel diagnostics table\n"
"\n"
"Sampling:\n"
"  --temp F              temperature, 0 = greedy (default 0.7)\n"
"  --top-p F             nucleus sampling probability (default 0.9)\n"
"  --top-k N             top-k shortlist, 0 = all (default 40)\n"
"  --repeat-penalty F    repetition penalty (default 1.1)\n"
"  --max-tokens N        maximum tokens to generate (default 128)\n"
"  --seed N              deterministic RNG seed (optional)\n"
"\n"
"Misc:\n"
"  --verbose             show load/cache/template diagnostics on stderr\n"
"  --version             print version and cache format\n"
"  --help                show this help\n"
"\n"
"Examples:\n"
"  kvasir-engine --model qwen2.5-1.5b-instruct-q4_k_m.gguf \\\n"
"      --card jarvis_card.json --prompt \"Hola Kvasir\" \\\n"
"      --max-tokens 64 --rydberg balanced\n"
"  kvasir-engine --model model.gguf --interactive --threads 2\n",
            KVASIR_VERSION);
}

static int parse_i64(const char *s, long long *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (errno != 0 || !end || *end != '\0') return -1;
    *out = v;
    return 0;
}

static int parse_f64(const char *s, double *out) {
    if (!s || !*s) return -1;
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || !end || *end != '\0' || !isfinite(v)) return -1;
    *out = v;
    return 0;
}

static void print_card_summary(const Card *card, const char *path) {
    if (!card) return;
    const char *name = card->name && card->name[0] ? card->name : "(unnamed)";
    size_t syslen = 0;
    char *sys = card_system_message(card);
    if (sys) syslen = strlen(sys);
    free(sys);
    fprintf(stderr,
            "card: %s (name=%s system_chars=%zu rules=%zu examples=%zu stops=%zu)\n",
            path ? path : "(inline)", name, syslen, card->rules.len,
            card->n_examples, card->stop_sequences.len);
}

static void print_generation_report(KvasirModel *m, const GenOptions *gen,
                                    uint32_t ngen, double ms,
                                    const HolleStats *stats) {
    double tps = ms > 0.001 ? (double)ngen * 1000.0 / ms : 0.0;
    fprintf(stderr,
            "generated: %u tokens in %.2f ms (%.2f tok/s) temp=%.2f top_p=%.2f top_k=%d repeat=%.2f\n",
            ngen, ms, tps, (double)gen->temp, (double)gen->top_p,
            gen->top_k, (double)gen->repeat_penalty);
    if (stats) {
        fprintf(stderr,
                "kernel: threads=%u rydberg=%s sparsity=%.4f ops_saved=%.4f last_forward=%.3f ms\n",
                stats->threads, stats->rydberg_enabled ? "on" : "off",
                (double)stats->last.rydberg_sparsity_ratio,
                (double)stats->last.rydberg_ops_saved_ratio,
                (double)stats->last.elapsed_ns / 1e6);
    }
    (void)m;
}

typedef struct {
    int live;
    int write_stdout;
} TurnPrint;

static int turn_stream_cb(const char *bytes, size_t len, const KvasirStepInfo *info,
                          void *ud) {
    TurnPrint *tp = (TurnPrint *)ud;
    if (tp->write_stdout && len && bytes) {
        fwrite(bytes, 1, len, stdout);
        fflush(stdout);
    }
    if (tp->live && info) {
        char bar[320];
        int n = snprintf(bar, sizeof(bar),
            "\r\x1b[38;2;0;229;255m[KVASIR LIVE]\x1b[0m "
            "%5.2f tok/s | %4u tok | sparsity %5.2f%% | fwd %6.2f ms\x1b[K",
            info->tok_s, info->tokens, (double)info->sparsity * 100.0,
            info->forward_ms);
        if (n > 0) {
            fwrite(bar, 1, (size_t)n, stderr);
            fflush(stderr);
        }
    }
    return 0;
}

static int run_turn(KvasirModel *m, const Card *card, Chat *chat,
                    const GenOptions *gen, uint32_t *gen_count_out,
                    double *ms_out, HolleStats *stats_out,
                    int verbose, int live, char *err, size_t errsz) {
    if (verbose) {
        ByteBuf r;
        bb_init(&r);
        chat_render(m->arch_kind ? "chatml" : "llama", chat, card, &r);
        fprintf(stderr, "prompt[%zu bytes, template=%s]:\n%s\n", r.len,
                m->arch_kind ? "chatml" : "llama", r.data ? r.data : "");
        bb_free(&r);
    }
    ByteBuf out;
    bb_init(&out);
    uint32_t ngen = 0;
    HolleStats st;
    memset(&st, 0, sizeof(st));
    TurnPrint tp;
    tp.live = live;
    tp.write_stdout = live ? 1 : 0;
    double t0 = kv_now_ms();
    int rc = kvasir_generate_stream(m, chat, card, gen, NULL, &out, &ngen, &st,
                                    turn_stream_cb, &tp, err, errsz);
    double dt = kv_now_ms() - t0;
    if (rc != 0) {
        if (live) fputc('\n', stderr);
        bb_free(&out);
        return -1;
    }
    if (live) {
        fputc('\n', stderr);
        fputc('\n', stdout);
        fflush(stdout);
    } else {
        fwrite(out.data ? out.data : "", 1, out.len, stdout);
        fflush(stdout);
        fputc('\n', stdout);
        fflush(stdout);
    }
    print_generation_report(m, gen, ngen, dt, &st);
    if (gen_count_out) *gen_count_out = ngen;
    if (ms_out) *ms_out = dt;
    if (stats_out) *stats_out = st;
    bb_free(&out);
    return 0;
}

static void bench_rule(void) {
    printf("+--------------------------------------------------------------------+\n");
}

static void bench_row(const char *label, const char *value) {
    printf("| %-28s : %-35s |\n", label, value);
}

static const char *bench_simd(uint32_t tier) {
    if (tier == 2) return "AVX2+FMA (tier 2)";
    if (tier == 1) return "SSE4.2 (tier 1)";
    return "SCALAR-4X (tier 0)";
}

static int run_bench(KvasirModel *m, const LoadOptions *opt, const GenOptions *gen_in,
                     int no_cache) {
    HolleCpuCaps caps;
    memset(&caps, 0, sizeof(caps));
    (void)holle_liquid_cpu_caps(&caps);
    char buf[256];
    bench_rule();
    snprintf(buf, sizeof(buf), "KVASIR ENGINE v%s // OFFICIAL HARDWARE DIAGNOSTICS", KVASIR_VERSION);
    printf("| %-66s |\n", buf);
    bench_rule();
    bench_row("SIMD tier", bench_simd(caps.tier));
    snprintf(buf, sizeof(buf), "%u physical / %u logical", caps.physical_cores,
             caps.logical_cpus);
    bench_row("CPU cores", buf);
    snprintf(buf, sizeof(buf), "%u-node clusters", caps.nodes_per_cluster);
    bench_row("Liquid-tetrahedral mesh", buf);
    snprintf(buf, sizeof(buf), "%u KiB L1D / %u KiB L2",
             caps.l1d_bytes / 1024u, caps.l2_bytes / 1024u);
    bench_row("Cache hierarchy", buf);
    snprintf(buf, sizeof(buf), "%u bytes", caps.cache_line_bytes);
    bench_row("Cache line", buf);
    snprintf(buf, sizeof(buf), "%s", kvasir_preset_name(opt->rydberg_preset));
    bench_row("Rydberg preset", buf);
    snprintf(buf, sizeof(buf), "v%u", (unsigned)holle_liquid_cache_version());
    bench_row("Holle cache format", buf);
    snprintf(buf, sizeof(buf), "%d/%d modules // %d fns // VERIFIED",
             (int)KV_PROOF_MODULES, (int)KV_PROOF_MODULES,
             (int)KV_PROOF_FUNCTIONS);
    bench_row("Rattle/Hipatia certification", buf);
    bench_row("Proof compiler", KV_PROOF_COMPILER);
    bench_rule();
    if (!m) {
        printf("No --model supplied: hardware-only diagnostics.\n");
        return 0;
    }
    printf("| %-66s |\n", "MODEL & KERNEL BENCHMARK");
    bench_rule();
    snprintf(buf, sizeof(buf), "%s", m->arch_name ? m->arch_name : "?");
    bench_row("Architecture", buf);
    snprintf(buf, sizeof(buf), "L=%u H=%u V=%u heads=%u/%u ctx=%u",
             m->spec.num_layers, m->spec.hidden_size, m->spec.vocab_size,
             m->spec.num_heads, m->spec.num_kv_heads, m->ctx_limit);
    bench_row("Model geometry", buf);
    snprintf(buf, sizeof(buf), "%.2f MB (%llu bytes)", (double)m->weights_bytes / 1e6,
             (unsigned long long)m->weights_bytes);
    bench_row("Molded weights", buf);
    snprintf(buf, sizeof(buf), "%s (load %.2f ms, mold %.2f ms)",
             m->cache_hit ? "HIT" : (no_cache ? "DISABLED" : "MISS"),
             m->load_ms, m->cache_hit ? m->cache_load_ms : m->mold_ms);
    bench_row("Tetra cache", buf);
    snprintf(buf, sizeof(buf), "%u workers", m->threads);
    bench_row("Threads", buf);

    GenOptions gen = *gen_in;
    if (gen.max_tokens <= 0 || gen.max_tokens > 64) gen.max_tokens = 32;
    gen.use_seed = 1;
    gen.seed = 42;
    gen.temp = 0.0f;
    Chat chat;
    chat_init(&chat);
    chat_add(&chat, "user", "Hola Kvasir, responde brevemente.");
    ByteBuf out;
    bb_init(&out);
    uint32_t ngen = 0;
    HolleStats st;
    memset(&st, 0, sizeof(st));
    char err[512];
    err[0] = '\0';
    double t0 = kv_now_ms();
    int rc = kvasir_generate(m, &chat, NULL, &gen, NULL, &out, &ngen, &st, err,
                             sizeof(err));
    double dt = kv_now_ms() - t0;
    chat_free(&chat);
    if (rc != 0) {
        fprintf(stderr, "bench: %s\n", err[0] ? err : "generation failed");
        bb_free(&out);
        return 1;
    }
    double tps = dt > 0.001 ? (double)ngen * 1000.0 / dt : 0.0;
    double gbps = tps * ((double)m->weights_bytes / 1e9);
    snprintf(buf, sizeof(buf), "%u tokens in %.2f ms", ngen, dt);
    bench_row("Generation", buf);
    snprintf(buf, sizeof(buf), "%.2f tok/s", tps);
    bench_row("Decode throughput", buf);
    snprintf(buf, sizeof(buf), "%.2f GB/s", gbps);
    bench_row("Effective memory bandwidth", buf);
    snprintf(buf, sizeof(buf), "%.2f%% (ops saved %.2f%%)",
             (double)st.last.rydberg_sparsity_ratio * 100.0,
             (double)st.last.rydberg_ops_saved_ratio * 100.0);
    bench_row("Rydberg sparsity", buf);
    snprintf(buf, sizeof(buf), "%.3f ms", (double)st.last.elapsed_ns / 1e6);
    bench_row("Last forward pass", buf);
    bench_rule();
    bb_free(&out);
    return 0;
}

static char *trim_newline(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = '\0';
    return s;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *card_path = NULL;
    const char *prompt = NULL;
    const char *cache_dir = NULL;
    const char *rydberg_name = "default";
    int interactive = 0;
    int verbose = 0;
    int no_cache = 0;
    int serve = 0;
    int bench = 0;
    int port = 8080;
    int show_help = 0, show_version = 0;

    HolleCpuCaps caps;
    memset(&caps, 0, sizeof(caps));
    if (holle_liquid_cpu_caps(&caps) != 0) caps.physical_cores = 2;
    if (caps.physical_cores == 0) caps.physical_cores = 2;

    LoadOptions opt;
    memset(&opt, 0, sizeof(opt));
    opt.threads = caps.physical_cores;
    opt.rydberg_preset = KV_RYDBERG_DEFAULT;
    opt.ctx = 2048;

    GenOptions gen;
    memset(&gen, 0, sizeof(gen));
    gen.temp = 0.7f;
    gen.top_p = 0.9f;
    gen.top_k = 40;
    gen.repeat_penalty = 1.1f;
    gen.max_tokens = 128;

    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        const char *v = NULL;
#define NEED_VAL() do { \
            if (i + 1 >= argc) { \
                fprintf(stderr, "kvasir-engine: %s requires a value\n", a); \
                return 2; \
            } \
            v = argv[++i]; \
        } while (0)
        if (strcmp(a, "--model") == 0 || strcmp(a, "-m") == 0) {
            NEED_VAL();
            model_path = v;
        } else if (strcmp(a, "--card") == 0 || strcmp(a, "-c") == 0) {
            NEED_VAL();
            card_path = v;
        } else if (strcmp(a, "--prompt") == 0 || strcmp(a, "-p") == 0) {
            NEED_VAL();
            prompt = v;
        } else if (strcmp(a, "--interactive") == 0 || strcmp(a, "-i") == 0) {
            interactive = 1;
        } else if (strcmp(a, "--temp") == 0) {
            NEED_VAL();
            double d;
            if (parse_f64(v, &d) != 0 || d < 0.0) {
                fprintf(stderr, "kvasir-engine: invalid --temp '%s'\n", v);
                return 2;
            }
            gen.temp = (float)d;
        } else if (strcmp(a, "--top-p") == 0) {
            NEED_VAL();
            double d;
            if (parse_f64(v, &d) != 0 || d <= 0.0 || d > 1.0) {
                fprintf(stderr, "kvasir-engine: invalid --top-p '%s' (0,1]\n", v);
                return 2;
            }
            gen.top_p = (float)d;
        } else if (strcmp(a, "--top-k") == 0) {
            NEED_VAL();
            long long n;
            if (parse_i64(v, &n) != 0 || n < 0 || n > 100000000LL) {
                fprintf(stderr, "kvasir-engine: invalid --top-k '%s'\n", v);
                return 2;
            }
            gen.top_k = (int)n;
        } else if (strcmp(a, "--repeat-penalty") == 0) {
            NEED_VAL();
            double d;
            if (parse_f64(v, &d) != 0 || d < 0.0) {
                fprintf(stderr, "kvasir-engine: invalid --repeat-penalty '%s'\n", v);
                return 2;
            }
            gen.repeat_penalty = (float)d;
        } else if (strcmp(a, "--max-tokens") == 0 || strcmp(a, "--max_tokens") == 0) {
            NEED_VAL();
            long long n;
            if (parse_i64(v, &n) != 0 || n < 0 || n > 1000000LL) {
                fprintf(stderr, "kvasir-engine: invalid --max-tokens '%s'\n", v);
                return 2;
            }
            gen.max_tokens = (int)n;
        } else if (strcmp(a, "--ctx") == 0) {
            NEED_VAL();
            long long n;
            if (parse_i64(v, &n) != 0 || n < 2 || n > (1LL << 20)) {
                fprintf(stderr, "kvasir-engine: invalid --ctx '%s'\n", v);
                return 2;
            }
            opt.ctx = (uint32_t)n;
        } else if (strcmp(a, "--threads") == 0 || strcmp(a, "-t") == 0) {
            NEED_VAL();
            long long n;
            if (parse_i64(v, &n) != 0 || n < 0 || n > 1024) {
                fprintf(stderr, "kvasir-engine: invalid --threads '%s'\n", v);
                return 2;
            }
            opt.threads = n == 0 ? caps.physical_cores : (uint32_t)n;
        } else if (strcmp(a, "--rydberg") == 0) {
            NEED_VAL();
            HolleRydbergConfig rc;
            if (kvasir_preset_from_name(v, &rc) != 0) {
                fprintf(stderr,
                        "kvasir-engine: unknown --rydberg '%s' (off|default|balanced|aggressive)\n",
                        v);
                return 2;
            }
            rydberg_name = v;
            if (strcmp(v, "off") == 0 || strcmp(v, "disabled") == 0 || strcmp(v, "none") == 0)
                opt.rydberg_preset = KV_RYDBERG_OFF;
            else if (strcmp(v, "default") == 0)
                opt.rydberg_preset = KV_RYDBERG_DEFAULT;
            else if (strcmp(v, "balanced") == 0)
                opt.rydberg_preset = KV_RYDBERG_BALANCED;
            else
                opt.rydberg_preset = KV_RYDBERG_AGGRESSIVE;
            rydberg_name = kvasir_preset_name(opt.rydberg_preset);
        } else if (strcmp(a, "--cache-dir") == 0 || strcmp(a, "--cache_dir") == 0) {
            NEED_VAL();
            cache_dir = v;
        } else if (strcmp(a, "--no-cache") == 0) {
            no_cache = 1;
        } else if (strcmp(a, "--serve") == 0 || strcmp(a, "--ui") == 0) {
            serve = 1;
        } else if (strcmp(a, "--bench") == 0) {
            bench = 1;
        } else if (strcmp(a, "--port") == 0) {
            NEED_VAL();
            long long n;
            if (parse_i64(v, &n) != 0 || n < 1 || n > 65535) {
                fprintf(stderr, "kvasir-engine: invalid --port '%s'\n", v);
                return 2;
            }
            port = (int)n;
        } else if (strcmp(a, "--seed") == 0) {
            NEED_VAL();
            long long n;
            if (parse_i64(v, &n) != 0 || n < 0) {
                fprintf(stderr, "kvasir-engine: invalid --seed '%s'\n", v);
                return 2;
            }
            gen.use_seed = 1;
            gen.seed = (uint64_t)n;
        } else if (strcmp(a, "--verbose") == 0 || strcmp(a, "-v") == 0) {
            verbose = 1;
        } else if (strcmp(a, "--version") == 0 || strcmp(a, "-V") == 0) {
            show_version = 1;
        } else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            show_help = 1;
        } else {
            fprintf(stderr, "kvasir-engine: unknown option '%s' (try --help)\n", a);
            return 2;
        }
#undef NEED_VAL
    }

    if (show_help) {
        print_help(stdout);
        return 0;
    }
    if (show_version) {
        printf("kvasir-engine %s (HOLLE Math Kernel + Rattle contract layer; cache v%u)\n"
               "Copyright (c) 2026 Aggregat 4 (Chile). Apache-2.0.\n",
               KVASIR_VERSION, (unsigned)holle_liquid_cache_version());
        return 0;
    }
    if (bench && !model_path) {
        return run_bench(NULL, &opt, &gen, no_cache);
    }
    if (!model_path && !bench) {
        /* v1.0.0: sin --model arranca el HUD y espera a que el usuario
         * cargue (offline) o descargue (online) un modelo .gguf. */
        serve = 1;
        fprintf(stderr,
                "kvasir-engine: no --model given; starting Othila HUD to load or download a model\n");
    }
    if (!prompt && !interactive && !serve && !bench) {
        fprintf(stderr, "kvasir-engine: provide --prompt \"TEXT\", --interactive, --serve or --bench\n");
        return 2;
    }

    opt.cache_dir = (char *)cache_dir;
    opt.no_cache = no_cache;
    opt.verbose = verbose;
    if (opt.threads == 0) opt.threads = caps.physical_cores;

    Card card;
    int have_card = 0;
    char err[512];
    err[0] = '\0';
    if (card_path) {
        if (card_load_file(card_path, &card, err, sizeof(err)) != 0) {
            fprintf(stderr, "kvasir-engine: %s\n", err);
            return 1;
        }
        have_card = 1;
    }

    fprintf(stderr,
            "kvasir-engine %s (Aggregat 4 (Chile)) | cpu tier=%u physical=%u logical=%u L1=%uB L2=%uB nodes=%u\n",
            KVASIR_VERSION, caps.tier, caps.physical_cores, caps.logical_cpus,
            caps.l1d_bytes, caps.l2_bytes, caps.nodes_per_cluster);

    KvasirModel model;
    memset(&model, 0, sizeof(model));
    int have_model = 0;
    if (model_path) {
        err[0] = '\0';
        if (kvasir_model_load(&model, model_path, &opt, err, sizeof(err)) != 0) {
            fprintf(stderr, "kvasir-engine: %s\n", err);
            if (have_card) card_free(&card);
            return 1;
        }
        have_model = 1;
        fprintf(stderr,
                "model: %s arch=%s layers=%u H=%u I=%u heads=%u/%u head_dim=%u V=%u ctx_model=%u ctx_use=%u flags=0x%x threads=%u rydberg=%s\n",
                model_path, model.arch_name, model.spec.num_layers,
                model.spec.hidden_size, model.spec.intermediate_size,
                model.spec.num_heads, model.spec.num_kv_heads, model.spec.head_dim,
                model.spec.vocab_size, model.spec.max_seq_len, model.ctx_limit,
                model.spec.flags, model.threads, rydberg_name);
        if (model.cache_hit) {
            fprintf(stderr, "cache: HIT (%s, %.2f ms)\n",
                    model.cache_path, model.cache_load_ms);
        } else if (no_cache) {
            fprintf(stderr,
                    "cache: DISABLED (--no-cache; total_load=%.2f ms dequant=%.2f ms mold=%.2f ms)\n",
                    model.load_ms, model.dequant_ms, model.mold_ms);
        } else {
            fprintf(stderr,
                    "cache: MISS (molded + wrote cache) (%s, total_load=%.2f ms dequant=%.2f ms mold=%.2f ms)\n",
                    model.cache_path, model.load_ms,
                    model.dequant_ms, model.mold_ms);
        }
        fprintf(stderr, "template: %s\n", model.arch_kind ? "Qwen ChatML" : "Llama 3 (<|begin_of_text|>)");
    }
    if (have_card) {
        print_card_summary(&card, card_path);
    } else {
        fprintf(stderr, "card: (none)\n");
    }

    if (bench) {
        int brc = run_bench(&model, &opt, &gen, no_cache);
        if (have_model) kvasir_model_free(&model);
        if (have_card) card_free(&card);
        return brc;
    }

    if (serve) {
        kvasir_serve(have_model ? &model : NULL, have_card ? &card : NULL,
                     model_path, card_path, &opt, port);
        if (have_model) kvasir_model_free(&model);
        if (have_card) card_free(&card);
        return 0;
    }

    int exit_code = 0;
    if (prompt && !have_model) {
        fprintf(stderr, "kvasir-engine: no model loaded; use /load or /download\n");
        exit_code = 1;
    }
    if (prompt && have_model) {
        Chat chat;
        chat_init(&chat);
        chat_add(&chat, "user", prompt);
        chat_add(&chat, "assistant", ""); /* placeholder removed below */
        chat_pop(&chat);
        if (run_turn(&model, have_card ? &card : NULL, &chat, &gen,
                     NULL, NULL, NULL, verbose, 0, err, sizeof(err)) != 0) {
            fprintf(stderr, "kvasir-engine: %s\n", err);
            exit_code = 1;
        }
        chat_free(&chat);
    }

    if (interactive && exit_code == 0) {
        Chat chat;
        chat_init(&chat);
        char line[16384];
        fprintf(stderr,
                "interactive mode — /exit /quit /clear /reset /load <ruta.gguf> /download <url.gguf> /help\n");
        while (1) {
            printf("\x1b[38;2;0;229;255m" "kvasir:>" "\x1b[0m ");
            fflush(stdout);
            if (!fgets(line, sizeof(line), stdin)) break;
            trim_newline(line);
            if (strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) break;
            if (strcmp(line, "/clear") == 0 || strcmp(line, "/reset") == 0) {
                chat_free(&chat);
                chat_init(&chat);
                fprintf(stderr, "history cleared\n");
                continue;
            }
            if (strcmp(line, "/help") == 0) {
                fprintf(stderr,
                        "commands: /exit /quit /clear /reset /help\n"
                        "          /load <ruta.gguf>      carga un modelo local en caliente\n"
                        "          /download <url.gguf>   descarga a ./models/ y lo carga\n");
                continue;
            }
            if (strncmp(line, "/load ", 6) == 0) {
                const char *mp = line + 6;
                while (*mp == ' ') mp++;
                if (have_model) {
                    kvasir_model_free(&model);
                    memset(&model, 0, sizeof(model));
                    have_model = 0;
                }
                err[0] = '\0';
                if (kvasir_model_load(&model, mp, &opt, err, sizeof(err)) != 0) {
                    fprintf(stderr, "kvasir-engine: %s\n", err);
                    continue;
                }
                have_model = 1;
                fprintf(stderr, "model loaded: %s arch=%s threads=%u ctx=%u\n",
                        mp, model.arch_name, model.threads, model.ctx_limit);
                continue;
            }
            if (strcmp(line, "/load") == 0) {
                fprintf(stderr, "uso: /load <ruta.gguf>\n");
                continue;
            }
            if (strncmp(line, "/download ", 10) == 0) {
                const char *url = line + 10;
                while (*url == ' ') url++;
                char derr[512];
                derr[0] = '\0';
                if (kv_download_start(url, "./models", derr, sizeof(derr)) != 0) {
                    fprintf(stderr, "kvasir-engine: %s\n", derr);
                    continue;
                }
                KvasirDownloadState st;
                for (;;) {
                    kv_download_poll(&st);
                    double pct = st.bytes_total > 0
                        ? 100.0 * (double)st.bytes_done / (double)st.bytes_total
                        : 0.0;
                    fprintf(stderr,
                            "\r\x1b[38;2;0;229;255m[DOWNLOAD]\x1b[0m %5.1f%% (%.2f / %.2f MB)\x1b[K",
                            pct, (double)st.bytes_done / 1e6,
                            (double)st.bytes_total / 1e6);
                    fflush(stderr);
                    if (st.state >= 2) break;
                    kv_msleep(300);
                }
                fputc('\n', stderr);
                if (st.state != 2) {
                    fprintf(stderr, "download failed: %s\n",
                            st.error[0] ? st.error : "unknown error");
                    continue;
                }
                if (have_model) {
                    kvasir_model_free(&model);
                    memset(&model, 0, sizeof(model));
                    have_model = 0;
                }
                err[0] = '\0';
                if (kvasir_model_load(&model, st.dest, &opt, err, sizeof(err)) != 0) {
                    fprintf(stderr, "kvasir-engine: %s\n", err);
                    continue;
                }
                have_model = 1;
                kv_download_mark_loaded();
                fprintf(stderr, "model loaded: %s arch=%s threads=%u ctx=%u\n",
                        st.dest, model.arch_name, model.threads, model.ctx_limit);
                continue;
            }
            if (strcmp(line, "/download") == 0) {
                fprintf(stderr, "uso: /download <url.gguf>\n");
                continue;
            }
            if (line[0] == '\0') continue;
            if (!have_model) {
                fprintf(stderr,
                        "kvasir-engine: no model loaded — use /load <ruta.gguf> or /download <url.gguf>\n");
                continue;
            }
            chat_add(&chat, "user", line);
            err[0] = '\0';
            if (run_turn(&model, have_card ? &card : NULL, &chat, &gen,
                         NULL, NULL, NULL, verbose, 1, err, sizeof(err)) != 0) {
                fprintf(stderr, "kvasir-engine: %s\n", err);
                chat_pop(&chat);
                exit_code = 1;
            }
        }
        chat_free(&chat);
    }

    if (have_model) kvasir_model_free(&model);
    if (have_card) card_free(&card);
    return exit_code;
}
