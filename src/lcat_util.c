#include "lcat_internal.h"

#include <stdarg.h>
#include <math.h>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <sys/wait.h>
#endif

char *lcat_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

char *lcat_strndup(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1);
    if (p) { memcpy(p, s, n); p[n] = '\0'; }
    return p;
}

void lcat_free(void *p) { free(p); }

char *lcat_path_join(const char *a, const char *b) {
    if (!a || !b) return NULL;
    size_t la = strlen(a), lb = strlen(b);
    while (la > 1 && (a[la - 1] == '/' || a[la - 1] == '\\')) la--;
    int need_sep = (la > 0 && a[la - 1] != '/' && a[la - 1] != '\\');
    char *out = (char *)malloc(la + (need_sep ? 1 : 0) + lb + 1);
    if (!out) return NULL;
    memcpy(out, a, la);
    size_t pos = la;
    if (need_sep) out[pos++] = LCAT_PATH_SEP;
    memcpy(out + pos, b, lb);
    out[pos + lb] = '\0';
    return out;
}

int lcat_file_exists(const char *p) {
    if (!p) return 0;
#ifdef _WIN32
    /* MSVC's stat() can fail with EOVERFLOW on >2 GB files; this project's
     * weights routinely exceed that. GetFileAttributesA has no such limit. */
    DWORD attr = GetFileAttributesA(p);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode);
#endif
}

int lcat_dir_exists(const char *p) {
    if (!p) return 0;
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(p);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat st;
    return stat(p, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

void lcat_ensure_dir(const char *p) {
    if (!p || lcat_dir_exists(p)) return;
    LCAT_MKDIR(p);
}

unsigned char *lcat_read_file(const char *path, size_t *size) {
    if (size) *size = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return NULL; }
    rewind(f);
    unsigned char *buf = (unsigned char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = 0;
    if (size) *size = got;
    return buf;
}

uint64_t lcat_read_u64le(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | (uint64_t)p[i];
    return v;
}

void lcat_set_error(lcatrt_handle *h, const char *fmt, ...) {
    if (!h) return;
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    snprintf(h->last_error, sizeof(h->last_error), "%s", buf);
    if (h->verbose) fprintf(stderr, "lcatrt: error: %s\n", buf);
}

char *lcat_owned_string(const char *s) { return lcat_strdup(s ? s : ""); }

char *lcat_json_print(cJSON *root) {
    if (!root) return lcat_strdup("{}");
    char *s = cJSON_PrintUnformatted(root);
    char *out = lcat_strdup(s ? s : "{}");
    if (s) free(s);
    return out;
}

const char *lcat_json_str(cJSON *obj, const char *name, const char *fallback) {
    if (!obj) return fallback;
    cJSON *v = cJSON_GetObjectItemCaseSensitive(obj, name);
    return (v && cJSON_IsString(v) && v->valuestring) ? v->valuestring : fallback;
}

int lcat_json_int(cJSON *obj, const char *name, int fallback) {
    if (!obj) return fallback;
    cJSON *v = cJSON_GetObjectItemCaseSensitive(obj, name);
    return (v && cJSON_IsNumber(v)) ? (int)v->valuedouble : fallback;
}

double lcat_json_double(cJSON *obj, const char *name, double fallback) {
    if (!obj) return fallback;
    cJSON *v = cJSON_GetObjectItemCaseSensitive(obj, name);
    return (v && cJSON_IsNumber(v)) ? v->valuedouble : fallback;
}

int lcat_json_bool(cJSON *obj, const char *name, int fallback) {
    if (!obj) return fallback;
    cJSON *v = cJSON_GetObjectItemCaseSensitive(obj, name);
    if (!v) return fallback;
    if (cJSON_IsBool(v)) return cJSON_IsTrue(v) ? 1 : 0;
    if (cJSON_IsNumber(v)) return v->valuedouble != 0;
    return fallback;
}

char *lcat_shell_quote(const char *path) {
    if (!path) return lcat_strdup("\"\"");
#ifdef _WIN32
    /* MinGW popen() spawns cmd.exe. Forward-slash absolute paths work
     * unquoted; wrapping them in quotes makes cmd.exe reject them ("文件名、
     * 目录名或卷标语法不正确"). Only quote when the path actually contains a
     * space, and then switch to backslashes which cmd.exe accepts quoted. */
    if (!strchr(path, ' ')) return lcat_strdup(path);
    size_t n = strlen(path);
    char *out = (char *)malloc(n * 2 + 3);
    if (!out) return NULL;
    size_t k = 0;
    out[k++] = '"';
    for (size_t i = 0; i < n; ++i) out[k++] = (path[i] == '/') ? '\\' : path[i];
    out[k++] = '"';
    out[k] = '\0';
    return out;
#else
    /* POSIX: single-quote and escape embedded single quotes. */
    size_t n = strlen(path);
    char *out = (char *)malloc(n * 4 + 3);
    if (!out) return NULL;
    size_t k = 0;
    out[k++] = '\'';
    for (size_t i = 0; i < n; ++i) {
        if (path[i] == '\'') { out[k++] = '\''; out[k++] = '\\'; out[k++] = '\''; out[k++] = '\''; }
        else out[k++] = path[i];
    }
    out[k++] = '\'';
    out[k] = '\0';
    return out;
#endif
}

int lcat_run_capture(const char *cmd, char **out) {
    if (out) *out = NULL;
    FILE *pipe = LCAT_POPEN(cmd, "r");
    if (!pipe) return -1;
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) { LCAT_PCLOSE(pipe); return -1; }
    char line[1024];
    while (fgets(line, sizeof(line), pipe)) {
        size_t l = strlen(line);
        if (len + l + 1 > cap) {
            cap = (len + l + 1) * 2;
            char *tmp = (char *)realloc(buf, cap);
            if (!tmp) { free(buf); LCAT_PCLOSE(pipe); return -1; }
            buf = tmp;
        }
        memcpy(buf + len, line, l);
        len += l;
        buf[len] = 0;
    }
    int rc = LCAT_PCLOSE(pipe);
#ifndef _WIN32
    if (WIFEXITED(rc)) rc = WEXITSTATUS(rc);
#endif
    if (out) *out = buf; else free(buf);
    return rc;
}

int lcat_try_busy(lcatrt_handle *h) {
    if (!h) return 0;
    if (h->busy) return 0;
    h->busy = 1;
    h->cancelled = 0;
    return 1;
}

void lcat_clear_busy(lcatrt_handle *h) {
    if (!h) return;
    h->busy = 0;
}
