/* download.c — async .gguf downloader for KVASIR ENGINE v1.1 (online load).
 *
 * Downloads a model URL into a local directory using the system fetcher
 * (curl, then wget, on Linux; curl.exe / PowerShell on native Windows) while
 * a monitor thread stat()s the growing file to expose live progress through
 * kv_download_poll(). The production Windows artifact is the packed Linux
 * ELF from rattle-elf2exe, so the POSIX path is what runs there too; the
 * native _WIN32 branch is kept for a conventional MinGW build.
 *
 * Copyright (c) 2026 Aggregat 4 (Chile). Apache-2.0.
 */
#define _POSIX_C_SOURCE 200809L
#include "kvasir.h"

#include <ctype.h>
#include <errno.h>
#include <strings.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <direct.h>
typedef CRITICAL_SECTION kv_dl_mu;
static void dl_mu_init(kv_dl_mu *m) { InitializeCriticalSection(m); }
static void dl_lock(kv_dl_mu *m) { EnterCriticalSection(m); }
static void dl_unlock(kv_dl_mu *m) { LeaveCriticalSection(m); }
typedef HANDLE kv_dl_thread;
#else
#  include <unistd.h>
#  include <pthread.h>
#  include <dirent.h>
typedef pthread_mutex_t kv_dl_mu;
static void dl_mu_init(kv_dl_mu *m) { pthread_mutex_init(m, NULL); }
static void dl_lock(kv_dl_mu *m) { pthread_mutex_lock(m); }
static void dl_unlock(kv_dl_mu *m) { pthread_mutex_unlock(m); }
typedef pthread_t kv_dl_thread;
#endif

#ifndef PATH_MAX
#  define PATH_MAX 4096
#endif

/* ------------------------------------------------------------- state */
typedef struct {
    int state;              /* 0 idle, 1 downloading, 2 done, 3 failed */
    char url[512];
    char dest[PATH_MAX];
    uint64_t bytes_done;
    uint64_t bytes_total;
    int model_loaded;       /* set by the caller after a successful load */
    char error[256];
} KvasirDlInternal;

static KvasirDlInternal g_dl;
static kv_dl_mu g_dl_mu;
static int g_dl_mu_ready = 0;
static volatile int g_dl_active_threads = 0;

static void dl_state_lock(void) {
    if (!g_dl_mu_ready) {
        dl_mu_init(&g_dl_mu);
        g_dl_mu_ready = 1;
    }
    dl_lock(&g_dl_mu);
}

static uint64_t file_size_now(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    if (st.st_size < 0) return 0;
    return (uint64_t)st.st_size;
}

/* URL must be an http(s) URL and must not carry shell metacharacters
 * (it is embedded into a quoted command line). */
static int url_acceptable(const char *url) {
    if (!url || !*url) return 0;
    if (strncmp(url, "http://", 7) != 0 && strncmp(url, "https://", 8) != 0)
        return 0;
    static const char *bad = "'\"`\\$;|&<>()\n\r";
    for (const char *p = url; *p; ++p) {
        if (strchr(bad, *p)) return 0;
        if ((unsigned char)*p < 0x20) return 0;
    }
    if (strlen(url) >= sizeof(g_dl.url)) return 0;
    return 1;
}

/* Safe basename for the destination file: keep [A-Za-z0-9._-], default to
 * "model.gguf". A query string or fragment is stripped first. */
static void url_filename(const char *url, char *out, size_t outsz) {
    const char *p = url + strlen(url);
    while (p > url && *p != '/' && *p != '?') p--;
    if (*p == '/') p++;
    const char *end = p;
    while (*end && *end != '?' && *end != '#') end++;
    size_t n = 0;
    size_t j = 0;
    for (const char *q = p; q < end && n + 1 < outsz; ++q, ++n) {
        char c = *q;
        if (isalnum((unsigned char)c) || c == '.' || c == '-' || c == '_')
            out[j++] = c;
        else if (j == 0 || out[j - 1] != '_')
            out[j++] = '_';
    }
    while (j > 0 && out[j - 1] == '_') j--;
    out[j] = '\0';
    if (j == 0) snprintf(out, outsz, "model.gguf");
    const char *ext = strrchr(out, '.');
    if (!ext || strcmp(ext, ".gguf") != 0) {
        if (j + 6 < outsz) strcat(out, ".gguf");
        else snprintf(out, outsz, "model.gguf");
    }
}

/* Head request via the system fetcher to learn Content-Length. Best effort:
 * on failure the progress bar falls back to showing downloaded bytes. */
static uint64_t probe_content_length(const char *url) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "curl -sIL --max-time 20 '%s' 2>/dev/null", url);
    FILE *fp = popen(cmd, "r");
    if (!fp) return 0;
    char line[512];
    uint64_t total = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (strncasecmp(line, "Content-Length:", 15) == 0) {
            unsigned long long v = strtoull(line + 15, NULL, 10);
            if (v > 0) total = (uint64_t)v;
        }
    }
    pclose(fp);
    return total;
}

typedef struct { char cmd[1024]; char dest[PATH_MAX]; } DlJob;

/* Worker: runs the fetcher synchronously and finalises the state. */
static int run_fetcher(const char *url, const char *dest, char *err, size_t errsz) {
    char cmd[PATH_MAX + 640];
    if (strlen(url) + strlen(dest) + 96 >= sizeof(cmd)) {
        snprintf(err, errsz, "url or destination path too long");
        return -1;
    }
    /* curl first: silent, follow redirects, retry transient errors. */
    snprintf(cmd, sizeof(cmd),
             "curl -L --fail --retry 2 --connect-timeout 20 -sS -o '%s' '%s' 2>&1",
             dest, url);
    int rc = system(cmd);
    if (rc == 127) {
        /* curl not present: fall back to wget. */
        snprintf(cmd, sizeof(cmd),
                 "wget -q --tries=2 --timeout=20 -O '%s' '%s' 2>&1",
                 dest, url);
        rc = system(cmd);
        if (rc == 127) {
            snprintf(err, errsz, "no curl/wget available on this host");
            return -1;
        }
    }
    if (rc != 0) {
        int code = rc / 256;
        if (code == 0 && rc != 0) code = rc;
        snprintf(err, errsz, "fetcher exited with status %d (rc=%d)", code, rc);
        return -1;
    }
    if (file_size_now(dest) == 0) {
        snprintf(err, errsz, "download produced an empty file");
        return -1;
    }
    return 0;
}

#if defined(_WIN32)
static DWORD WINAPI dl_worker(LPVOID arg)
#else
static void *dl_worker(void *arg)
#endif
{
    DlJob *job = (DlJob *)arg;
    char err[256];
    err[0] = '\0';
    int failed = run_fetcher(job->cmd, job->dest, err, sizeof(err));
    dl_state_lock();
    g_dl.bytes_done = file_size_now(job->dest);
    if (failed) {
        g_dl.state = 3;
        snprintf(g_dl.error, sizeof(g_dl.error), "%s", err);
        remove(job->dest);
    } else {
        g_dl.state = 2;
        g_dl.error[0] = '\0';
    }
    dl_unlock(&g_dl_mu);
    free(job);
    g_dl_active_threads--;
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

#if defined(_WIN32)
static DWORD WINAPI dl_monitor(LPVOID arg)
#else
static void *dl_monitor(void *arg)
#endif
{
    char *dest = (char *)arg;
    for (;;) {
        int done;
        dl_state_lock();
        done = (g_dl.state >= 2);
        if (!done) g_dl.bytes_done = file_size_now(dest);
        dl_unlock(&g_dl_mu);
        if (done) break;
#if defined(_WIN32)
        Sleep(300);
#else
        struct timespec ts = {0, 300 * 1000 * 1000};
        nanosleep(&ts, NULL);
#endif
    }
    free(dest);
    g_dl_active_threads--;
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

#if defined(_WIN32)
static int spawn_thread(LPTHREAD_START_ROUTINE fn, void *arg) {
    HANDLE th = CreateThread(NULL, 0, fn, arg, 0, NULL);
    if (!th) return -1;
    CloseHandle(th);
    return 0;
}
#else
typedef void *(*kv_thread_fn)(void *);
static int spawn_thread(kv_thread_fn fn, void *arg) {
    pthread_t th;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    int rc = pthread_create(&th, &attr, fn, arg);
    pthread_attr_destroy(&attr);
    return rc == 0 ? 0 : -1;
}
#endif

int kv_download_start(const char *url, const char *dest_dir, char *err, size_t errsz) {
    if (!url_acceptable(url)) {
        snprintf(err, errsz,
                 "url must be http(s)://... without quotes or shell metacharacters");
        return -1;
    }
    dl_state_lock();
    if (g_dl.state == 1) {
        dl_unlock(&g_dl_mu);
        snprintf(err, errsz, "a download is already in progress");
        return -1;
    }
    const char *dir = (dest_dir && *dest_dir) ? dest_dir : ".";
    kdir_create((char *)dir);
    char fname[256];
    url_filename(url, fname, sizeof(fname));
    DlJob *job = (DlJob *)kv_malloc(sizeof(DlJob));
    snprintf(job->dest, sizeof(job->dest), "%s/%s", dir, fname);
    /* Reuse the same job->cmd slot for the URL; run_fetcher builds commands. */
    snprintf(job->cmd, sizeof(job->cmd), "%s", url);

    g_dl.state = 1;
    g_dl.bytes_done = 0;
    g_dl.bytes_total = 0;
    g_dl.model_loaded = 0;
    g_dl.error[0] = '\0';
    snprintf(g_dl.url, sizeof(g_dl.url), "%s", url);
    snprintf(g_dl.dest, sizeof(g_dl.dest), "%s", job->dest);
    dl_unlock(&g_dl_mu);

    {
        uint64_t total = probe_content_length(url);
        dl_state_lock();
        if (g_dl.state == 1) g_dl.bytes_total = total;
        dl_unlock(&g_dl_mu);
    }

    char *dest_copy = kv_strdup(job->dest);
    g_dl_active_threads += 2;
    if (spawn_thread(dl_worker, job) != 0 ||
        spawn_thread(dl_monitor, dest_copy) != 0) {
        g_dl_active_threads = 0;
        dl_state_lock();
        g_dl.state = 3;
        snprintf(g_dl.error, sizeof(g_dl.error), "failed to spawn download threads");
        dl_unlock(&g_dl_mu);
        free(job);
        free(dest_copy);
        snprintf(err, errsz, "failed to spawn download threads");
        return -1;
    }
    return 0;
}

int kv_download_poll(KvasirDownloadState *out) {
    if (!out) return -1;
    dl_state_lock();
    out->state = g_dl.state;
    out->bytes_done = g_dl.bytes_done;
    out->bytes_total = g_dl.bytes_total;
    out->model_loaded = g_dl.model_loaded;
    snprintf(out->url, sizeof(out->url), "%s", g_dl.url);
    snprintf(out->dest, sizeof(out->dest), "%s", g_dl.dest);
    snprintf(out->error, sizeof(out->error), "%s", g_dl.error);
    dl_unlock(&g_dl_mu);
    return 0;
}

void kv_download_mark_loaded(void) {
    dl_state_lock();
    g_dl.model_loaded = 1;
    dl_unlock(&g_dl_mu);
}

void kv_download_reset(void) {
    dl_state_lock();
    g_dl.state = 0;
    g_dl.bytes_done = 0;
    g_dl.bytes_total = 0;
    g_dl.model_loaded = 0;
    g_dl.url[0] = '\0';
    g_dl.dest[0] = '\0';
    g_dl.error[0] = '\0';
    dl_unlock(&g_dl_mu);
}
