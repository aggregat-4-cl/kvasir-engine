/* util.c — portable helpers for kvasir-engine (Linux + Windows). */
#define _GNU_SOURCE
#include "kvasir.h"

#include <errno.h>
#include <sys/stat.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <direct.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/time.h>
#  include <time.h>
#  include <unistd.h>
#endif

void kv_die_oom(void) {
    fputs("kvasir-engine: out of memory\n", stderr);
    exit(2);
}

void *kv_malloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) kv_die_oom();
    return p;
}

void *kv_calloc(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size ? size : 1);
    if (!p) kv_die_oom();
    return p;
}

void *kv_realloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) kv_die_oom();
    return q;
}

char *kv_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *p = (char *)kv_malloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

char *kv_strndup(const char *s, size_t n) {
    char *p = (char *)kv_malloc(n + 1);
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

void bb_init(ByteBuf *b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

void bb_free(ByteBuf *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

void bb_reserve(ByteBuf *b, size_t extra) {
    if (extra > (size_t)-1 - b->len - 1) kv_die_oom();
    size_t need = b->len + extra + 1;
    if (need <= b->cap) return;
    size_t cap = b->cap ? b->cap : 128;
    while (cap < need) {
        if (cap > ((size_t)-1) / 2) {
            cap = need;
            break;
        }
        cap *= 2;
    }
    b->data = (char *)kv_realloc(b->data, cap);
    b->cap = cap;
}

void bb_append(ByteBuf *b, const void *p, size_t n) {
    bb_reserve(b, n);
    if (n) memcpy(b->data + b->len, p, n);
    b->len += n;
    b->data[b->len] = '\0';
}

void bb_append_str(ByteBuf *b, const char *s) {
    if (s) bb_append(b, s, strlen(s));
}

void bb_append_byte(ByteBuf *b, uint8_t c) {
    bb_reserve(b, 1);
    b->data[b->len++] = (char)c;
    b->data[b->len] = '\0';
}

void bb_clear(ByteBuf *b) {
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

void iv_init(IntVec *v) {
    v->data = NULL;
    v->len = v->cap = 0;
}

void iv_free(IntVec *v) {
    free(v->data);
    v->data = NULL;
    v->len = v->cap = 0;
}

void iv_push(IntVec *v, uint32_t x) {
    if (v->len == v->cap) {
        size_t cap = v->cap ? v->cap * 2 : 64;
        v->data = (uint32_t *)kv_realloc(v->data, cap * sizeof(uint32_t));
        v->cap = cap;
    }
    v->data[v->len++] = x;
}

void iv_clear(IntVec *v) {
    v->len = 0;
}

void sv_init(StrVec *v) {
    v->items = NULL;
    v->len = v->cap = 0;
}

void sv_free(StrVec *v) {
    for (size_t i = 0; i < v->len; ++i) free(v->items[i]);
    free(v->items);
    v->items = NULL;
    v->len = v->cap = 0;
}

void sv_push(StrVec *v, const char *s) {
    sv_push_owned(v, kv_strdup(s ? s : ""));
}

void sv_push_owned(StrVec *v, char *s) {
    if (v->len == v->cap) {
        size_t cap = v->cap ? v->cap * 2 : 8;
        v->items = (char **)kv_realloc(v->items, cap * sizeof(char *));
        v->cap = cap;
    }
    v->items[v->len++] = s;
}

double kv_now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER c;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#endif
}

int kfile_map_readonly(const char *path, KFileMap *out, char *err, size_t errsz) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;
#if defined(_WIN32)
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) {
        snprintf(err, errsz, "cannot open '%s' (win32 error %lu)", path,
                 (unsigned long)GetLastError());
        return -1;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hf, &sz) || sz.QuadPart <= 0) {
        snprintf(err, errsz, "file '%s' is empty or unreadable", path);
        CloseHandle(hf);
        return -1;
    }
    if ((uint64_t)sz.QuadPart > (uint64_t)(SIZE_MAX)) {
        snprintf(err, errsz, "file '%s' is too large", path);
        CloseHandle(hf);
        return -1;
    }
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) {
        snprintf(err, errsz, "CreateFileMapping failed for '%s' (win32 error %lu)",
                 path, (unsigned long)GetLastError());
        CloseHandle(hf);
        return -1;
    }
    void *base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        snprintf(err, errsz, "MapViewOfFile failed for '%s' (win32 error %lu)",
                 path, (unsigned long)GetLastError());
        CloseHandle(hm);
        CloseHandle(hf);
        return -1;
    }
    out->os_handle = (void *)hf;
    out->os_mapping = (void *)hm;
    out->data = (const uint8_t *)base;
    out->size = (size_t)sz.QuadPart;
    return 0;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(err, errsz, "cannot open '%s': %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        snprintf(err, errsz, "fstat failed for '%s': %s", path, strerror(errno));
        close(fd);
        return -1;
    }
    if (st.st_size <= 0) {
        snprintf(err, errsz, "file '%s' is empty", path);
        close(fd);
        return -1;
    }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        snprintf(err, errsz, "mmap failed for '%s': %s", path, strerror(errno));
        close(fd);
        return -1;
    }
    out->fd = fd;
    out->data = (const uint8_t *)base;
    out->size = (size_t)st.st_size;
    return 0;
#endif
}

void kfile_unmap(KFileMap *m) {
    if (!m) return;
#if defined(_WIN32)
    if (m->data) UnmapViewOfFile((LPCVOID)m->data);
    if (m->os_mapping) CloseHandle((HANDLE)m->os_mapping);
    if (m->os_handle) CloseHandle((HANDLE)m->os_handle);
#else
    if (m->data && m->size) munmap((void *)m->data, m->size);
    if (m->fd >= 0) close(m->fd);
#endif
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

int kfile_exists(const char *path) {
#if defined(_WIN32)
    DWORD a = GetFileAttributesA(path);
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

int kfile_mtime_ms(const char *path, int64_t *out) {
#if defined(_WIN32)
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &d)) return -1;
    ULARGE_INTEGER t;
    t.LowPart = d.ftLastWriteTime.dwLowDateTime;
    t.HighPart = d.ftLastWriteTime.dwHighDateTime;
    /* 100 ns intervals since 1601 -> ms since Unix epoch. */
    *out = (int64_t)(t.QuadPart / 10000ULL) - 11644473600000LL;
    return 0;
#else
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    *out = (int64_t)st.st_mtime * 1000LL + (int64_t)(st.st_mtim.tv_nsec / 1000000L);
    return 0;
#endif
}

int kfile_write_all(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t n = fwrite(data, 1, len, f);
    int rc = fclose(f);
    return (n == len && rc == 0) ? 0 : -1;
}

char *kfile_read_all(const char *path, size_t *out_len, char *err, size_t errsz) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errsz, "cannot open '%s'", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        snprintf(err, errsz, "cannot seek '%s'", path);
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0) {
        snprintf(err, errsz, "cannot size '%s'", path);
        fclose(f);
        return NULL;
    }
    rewind(f);
    char *buf = (char *)kv_malloc((size_t)sz + 1);
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        snprintf(err, errsz, "short read on '%s'", path);
        free(buf);
        return NULL;
    }
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

int kdir_create(const char *path) {
    if (!path || !*path) return 0;
    char *tmp = kv_strdup(path);
    size_t n = strlen(tmp);
    while (n > 1 && (tmp[n - 1] == '/' || tmp[n - 1] == '\\')) tmp[--n] = '\0';
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = '\0';
#if defined(_WIN32)
            _mkdir(tmp);
#else
            mkdir(tmp, 0775);
#endif
            *p = saved;
        }
    }
#if defined(_WIN32)
    int rc = _mkdir(tmp);
#else
    int rc = mkdir(tmp, 0775);
#endif
    int ok = (rc == 0 || errno == EEXIST);
    free(tmp);
    return ok ? 0 : -1;
}

char *path_dirname(const char *path) {
    const char *slash = NULL;
    for (const char *p = path; *p; ++p)
        if (*p == '/' || *p == '\\') slash = p;
    if (!slash) return kv_strdup(".");
    if (slash == path) return kv_strdup("/");
    return kv_strndup(path, (size_t)(slash - path));
}

char *path_basename(const char *path) {
    const char *slash = NULL;
    for (const char *p = path; *p; ++p)
        if (*p == '/' || *p == '\\') slash = p;
    return kv_strdup(slash ? slash + 1 : path);
}

char *path_join(const char *a, const char *b) {
    if (!a || !*a) return kv_strdup(b);
    size_t la = strlen(a), lb = strlen(b);
    int sep = !(a[la - 1] == '/' || a[la - 1] == '\\');
    char *out = (char *)kv_malloc(la + (size_t)sep + lb + 1);
    memcpy(out, a, la);
    size_t off = la;
    if (sep) out[off++] = '/';
    memcpy(out + off, b, lb + 1);
    return out;
}

char *cache_path_for(const char *model_path, const char *cache_dir) {
    char *base = path_basename(model_path);
    size_t n = strlen(base);
    if (n >= 5) {
        const char *tail = base + n - 5;
        if (tail[0] == '.' && (tail[1] == 'g' || tail[1] == 'G') &&
            (tail[2] == 'g' || tail[2] == 'G') &&
            (tail[3] == 'u' || tail[3] == 'U') &&
            (tail[4] == 'f' || tail[4] == 'F')) {
            base[n - 5] = '\0';
        }
    }
    size_t bn = strlen(base);
    char *name = (char *)kv_malloc(bn + 16);
    memcpy(name, base, bn);
    memcpy(name + bn, ".holle_tetra", 13);
    free(base);
    char *out;
    if (cache_dir && *cache_dir) {
        kdir_create(cache_dir);
        out = path_join(cache_dir, name);
    } else {
        char *dir = path_dirname(model_path);
        out = path_join(dir, name);
        free(dir);
    }
    free(name);
    return out;
}
