/* Host tensor reader + CPU reference operators (M1). See lcat_tensor.h. */
#include "lcat_tensor.h"
#include "cJSON.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
#  include <windows.h>
#  ifdef _MSC_VER
#    define LCAT_FSEEK64(f, off) _fseeki64((f), (off), SEEK_SET)
#  else
#    define LCAT_FSEEK64(f, off) fseeko64((f), (off), SEEK_SET)
#  endif
#else
#  include <fcntl.h>
#  include <pthread.h>
#  include <unistd.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  define LCAT_FSEEK64(f, off) fseeko((f), (off), SEEK_SET)
#endif

/* F8: opt-out switch for A/B benchmarking (1 = force the legacy read path). */
static int st_mmap_disabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *v = getenv("LCAT_ST_NO_MMAP");
        cached = (v && strcmp(v, "1") == 0) ? 1 : 0;
    }
    return cached;
}

/* Map the whole safetensors file read-only. Failures are non-fatal: the caller
 * keeps the portable fread/pread path. 64-bit offsets are required. */
static void st_map_file(lcat_st_header *h) {
    if (!h || !h->path || h->file_size == 0 || h->file_size > (uint64_t)SIZE_MAX) return;
    if (st_mmap_disabled()) return;
    size_t size = (size_t)h->file_size;
#ifdef _WIN32
    HANDLE file = CreateFileA(h->path, GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
                              NULL);
    if (file == INVALID_HANDLE_VALUE) return;
    HANDLE map = CreateFileMappingA(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!map) { CloseHandle(file); return; }
    void *view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(map);
    CloseHandle(file);
    if (view) { h->map_base = (unsigned char *)view; h->map_size = h->file_size; }
#else
    int fd = open(h->path, O_RDONLY);
    if (fd < 0) return;
    void *view = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (view != MAP_FAILED) {
        madvise(view, size, MADV_SEQUENTIAL);
        h->map_base = (unsigned char *)view;
        h->map_size = h->file_size;
    }
#endif
}

static void st_unmap_file(lcat_st_header *h) {
    if (!h || !h->map_base) return;
#ifdef _WIN32
    UnmapViewOfFile(h->map_base);
#else
    munmap(h->map_base, (size_t)h->map_size);
#endif
    h->map_base = NULL;
    h->map_size = 0;
}

/* M8v: ask the OS to fault the mapped weights in asynchronously.
 *
 * The 12.9 GB DiT file is mapped read-only and paged in on first touch, so the
 * first forward of every segment pays ~16 s of *synchronous* disk reads: the
 * layer loop blocks on whichever page it needs next.  Segment 1 pays it a
 * second time because the VAE decode in between peaks at 14.3 GB of host RAM
 * and evicts the pages again.
 *
 * PrefetchVirtualMemory (Win8+) and madvise(MADV_WILLNEED) only *queue* the
 * reads and return immediately, so the paging overlaps with the rest of the
 * setup and the first blocks instead of stopping the loop.  Purely a hint: a
 * failure costs nothing and the output cannot change. */
void lcat_st_prefetch(const lcat_st_header *h) {
    if (!h || !h->map_base || h->map_size < (1u << 20)) return;
    if (getenv("LCAT_ST_PREFETCH") &&
        !strcmp(getenv("LCAT_ST_PREFETCH"), "0")) return;
#ifdef _WIN32
    /* Resolved at runtime: the declaration needs _WIN32_WINNT >= 0x0602 and
     * this build does not pin that.  Absent on Win7, where this is a no-op. */
    typedef BOOL (WINAPI *pfn_prefetch)(HANDLE, ULONG_PTR,
                                        PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static pfn_prefetch fn = NULL;
    static int probed = 0;
    if (!probed) {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (k32) fn = (pfn_prefetch)(void *)GetProcAddress(k32, "PrefetchVirtualMemory");
        probed = 1;
    }
    if (!fn) return;
    /* WIN32_MEMORY_RANGE_ENTRY is {PVOID VirtualAddress; SIZE_T NumberOfBytes}. */
    struct { void *addr; SIZE_T bytes; } range;
    range.addr = h->map_base;
    range.bytes = (SIZE_T)h->map_size;
    fn(GetCurrentProcess(), 1, (PWIN32_MEMORY_RANGE_ENTRY)&range, 0);
#else
    madvise((void *)h->map_base, (size_t)h->map_size, MADV_WILLNEED);
#endif
}

static uint64_t u64le(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | (uint64_t)p[i];
    return v;
}

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = (uint32_t)(h & 0x03ffu);
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            /* F16 subnormal: value = mant * 2^-24.  After normalising the
             * leading 1 into bit 10 (shift left by `shift`), the F32 biased
             * exponent is 113 - shift, NOT 127 - shift.  Using 127 inflated
             * every subnormal by 2^14 (e.g. 0x0197 became 0.397 instead of
             * 2.43e-05), which corrupted layer_norm weights at fixed columns
             * in all 24 UMT5 blocks and compounded through the residual
             * stream (G6b). */
            int shift = 0;
            while (!(mant & 0x0400u)) { mant <<= 1; shift++; }
            mant &= 0x03ffu;
            bits = sign | (((uint32_t)(113 - shift)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float bf16_to_float(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

size_t lcat_st_dtype_size(lcat_t_dtype dt) {
    switch (dt) {
        case LCAT_T_DTYPE_BOOL: case LCAT_T_DTYPE_I8: case LCAT_T_DTYPE_U8:
        case LCAT_T_DTYPE_F8_E4M3: case LCAT_T_DTYPE_F8_E5M2: return 1;
        case LCAT_T_DTYPE_I16: case LCAT_T_DTYPE_U16: case LCAT_T_DTYPE_F16:
        case LCAT_T_DTYPE_BF16: return 2;
        case LCAT_T_DTYPE_I32: case LCAT_T_DTYPE_U32: case LCAT_T_DTYPE_F32: return 4;
        case LCAT_T_DTYPE_I64: case LCAT_T_DTYPE_U64: case LCAT_T_DTYPE_F64: return 8;
        default: return 0;
    }
}

const char *lcat_st_dtype_name(lcat_t_dtype dt) {
    switch (dt) {
        case LCAT_T_DTYPE_BOOL: return "BOOL";
        case LCAT_T_DTYPE_I8: return "I8";
        case LCAT_T_DTYPE_U8: return "U8";
        case LCAT_T_DTYPE_I16: return "I16";
        case LCAT_T_DTYPE_U16: return "U16";
        case LCAT_T_DTYPE_F16: return "F16";
        case LCAT_T_DTYPE_BF16: return "BF16";
        case LCAT_T_DTYPE_I32: return "I32";
        case LCAT_T_DTYPE_U32: return "U32";
        case LCAT_T_DTYPE_F32: return "F32";
        case LCAT_T_DTYPE_I64: return "I64";
        case LCAT_T_DTYPE_U64: return "U64";
        case LCAT_T_DTYPE_F64: return "F64";
        default: return "UNKNOWN";
    }
}

static lcat_t_dtype dtype_from_name(const char *s) {
    if (!s) return LCAT_T_DTYPE_UNKNOWN;
    if (!strcmp(s, "BOOL")) return LCAT_T_DTYPE_BOOL;
    if (!strcmp(s, "I8")) return LCAT_T_DTYPE_I8;
    if (!strcmp(s, "U8")) return LCAT_T_DTYPE_U8;
    if (!strcmp(s, "I16")) return LCAT_T_DTYPE_I16;
    if (!strcmp(s, "U16")) return LCAT_T_DTYPE_U16;
    if (!strcmp(s, "F16")) return LCAT_T_DTYPE_F16;
    if (!strcmp(s, "BF16")) return LCAT_T_DTYPE_BF16;
    if (!strcmp(s, "I32")) return LCAT_T_DTYPE_I32;
    if (!strcmp(s, "U32")) return LCAT_T_DTYPE_U32;
    if (!strcmp(s, "F32")) return LCAT_T_DTYPE_F32;
    if (!strcmp(s, "I64")) return LCAT_T_DTYPE_I64;
    if (!strcmp(s, "U64")) return LCAT_T_DTYPE_U64;
    if (!strcmp(s, "F64")) return LCAT_T_DTYPE_F64;
    if (!strcmp(s, "F8_E4M3")) return LCAT_T_DTYPE_F8_E4M3;
    if (!strcmp(s, "F8_E5M2")) return LCAT_T_DTYPE_F8_E5M2;
    return LCAT_T_DTYPE_UNKNOWN;
}

/* Read the first 8+header_size+data bytes needs only the header here. */
int lcat_st_open(const char *path, lcat_st_header *out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!path || !out) return 0;
    memset(out, 0, sizeof(*out));

    FILE *f = fopen(path, "rb");
    if (!f) {
        if (error && error_size) snprintf(error, error_size, "cannot open %s", path);
        return 0;
    }
    unsigned char prefix[8];
    if (fread(prefix, 1, 8, f) != 8) {
        fclose(f);
        if (error && error_size) snprintf(error, error_size, "%s: file too short", path);
        return 0;
    }
    uint64_t hlen = u64le(prefix);
    if (hlen == 0 || hlen > (64u << 20)) {
        fclose(f);
        if (error && error_size) snprintf(error, error_size, "%s: invalid header size %llu", path, (unsigned long long)hlen);
        return 0;
    }
    char *json = (char *)malloc((size_t)hlen + 1);
    if (!json || fread(json, 1, (size_t)hlen, f) != hlen) {
        free(json); fclose(f);
        if (error && error_size) snprintf(error, error_size, "%s: cannot read header", path);
        return 0;
    }
    json[hlen] = 0;
    fclose(f);

    cJSON *root = cJSON_Parse(json);
    free(json);
    if (!root || !cJSON_IsObject(root)) {
        cJSON_Delete(root);
        if (error && error_size) snprintf(error, error_size, "%s: invalid safetensors JSON", path);
        return 0;
    }

    int count = cJSON_GetArraySize(root);
    if (count < 0) count = 0;
    out->tensors = (lcat_st_tensor *)calloc((size_t)count, sizeof(lcat_st_tensor));
    out->path = (char *)malloc(strlen(path) + 1);
    if (!out->tensors || !out->path) {
        cJSON_Delete(root); lcat_st_close(out);
        if (error && error_size) snprintf(error, error_size, "out of memory");
        return 0;
    }
    strcpy(out->path, path);
    out->header_size = hlen;
    out->data_offset = 8 + hlen;

    /* File size via OS (64-bit safe on Win through GetFileAttributesExA). */
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA fad;
    if (GetFileAttributesExA(path, GetFileExInfoStandard, &fad)) {
        ULARGE_INTEGER sz; sz.LowPart = fad.nFileSizeLow; sz.HighPart = fad.nFileSizeHigh;
        out->file_size = (uint64_t)sz.QuadPart;
    }
#else
    { FILE *sf = fopen(path, "rb"); if (sf) { fseek(sf, 0, SEEK_END); long n = ftell(sf); if (n > 0) out->file_size = (uint64_t)n; fclose(sf); } }
#endif

    size_t n = 0;
    cJSON *it = root->child;
    while (it) {
        if (strcmp(it->string, "__metadata__") != 0 && cJSON_IsObject(it)) {
            cJSON *dt = cJSON_GetObjectItemCaseSensitive(it, "dtype");
            cJSON *sh = cJSON_GetObjectItemCaseSensitive(it, "shape");
            cJSON *of = cJSON_GetObjectItemCaseSensitive(it, "data_offsets");
            if (dt && cJSON_IsString(dt) && sh && cJSON_IsArray(sh) && of && cJSON_IsArray(of) &&
                cJSON_GetArraySize(of) == 2) {
                lcat_st_tensor *t = &out->tensors[n];
                t->name = (char *)malloc(strlen(it->string) + 1);
                if (t->name) {
                    strcpy(t->name, it->string);
                    t->dtype = dtype_from_name(dt->valuestring);
                    cJSON *sv = sh->child;
                    while (sv && t->ndim < 8) {
                        if (cJSON_IsNumber(sv)) t->shape[t->ndim++] = (uint64_t)sv->valuedouble;
                        sv = sv->next;
                    }
                    t->data_begin = (uint64_t)cJSON_GetArrayItem(of, 0)->valuedouble;
                    t->data_end = (uint64_t)cJSON_GetArrayItem(of, 1)->valuedouble;
                    n++;
                }
            }
        }
        it = it->next;
    }
    cJSON_Delete(root);
    out->tensor_count = n;
    st_map_file(out);  /* best-effort; legacy fread/pread stays as fallback */
    return 1;
}

void lcat_st_close(lcat_st_header *h) {
    if (!h) return;
    st_unmap_file(h);
    for (size_t i = 0; i < h->tensor_count; ++i) free(h->tensors[i].name);
    free(h->tensors);
    free(h->path);
    memset(h, 0, sizeof(*h));
}

const lcat_st_tensor *lcat_st_find(const lcat_st_header *h, const char *name) {
    if (!h || !name) return NULL;
    for (size_t i = 0; i < h->tensor_count; ++i)
        if (h->tensors[i].name && !strcmp(h->tensors[i].name, name)) return &h->tensors[i];
    return NULL;
}

int lcat_st_tensor_ptr(const lcat_st_header *h, const char *name,
                       const void **out_ptr, size_t *out_bytes) {
    if (!h || !name || !out_ptr || !out_bytes || !h->map_base) return 0;
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->data_end < t->data_begin) return 0;
    uint64_t begin = h->data_offset + t->data_begin;
    uint64_t end = h->data_offset + t->data_end;
    if (end > h->map_size) return 0;
    *out_ptr = h->map_base + begin;
    *out_bytes = (size_t)(end - begin);
    return 1;
}

uint64_t lcat_st_elements(const lcat_st_tensor *t) {
    uint64_t n = 1;
    if (!t) return 0;
    for (int i = 0; i < t->ndim; ++i) n *= t->shape[i];
    return n;
}

/* --- ConvRot (ported exactly from h3_safetensors.c, MIT) ---------------- */
void lcat_convrot_hadamard_256(float *block) {
    static const int strides[] = {1, 4, 16, 64};
    for (size_t pass = 0; pass < 4; ++pass) {
        int stride = strides[pass];
        int groups = 256 / (4 * stride);
        for (int group = 0; group < groups; ++group) {
            float *base = block + (size_t)group * 4 * stride;
            for (int lane = 0; lane < stride; ++lane) {
                float x0 = base[lane], x1 = base[stride + lane];
                float x2 = base[2 * stride + lane], x3 = base[3 * stride + lane];
                float sum = (x0 + x1) + (x2 + x3);
                base[lane] = sum - 2.0f * x3;
                base[stride + lane] = sum - 2.0f * x2;
                base[2 * stride + lane] = sum - 2.0f * x1;
                base[3 * stride + lane] = sum - 2.0f * x0;
            }
        }
    }
}

/* G8: ConvRot Hadamard costs ~16 scalar ops per element and used to dominate
 * UMT5 encoding (5.3 GB int8 -> 21 GB F32).  Rows are independent, so split
 * them across worker threads.  LCAT_DEQUANT_THREADS=1 keeps the legacy single
 * thread path for A/B; the butterfly arithmetic itself is unchanged. */
typedef struct {
    const int8_t *q;
    const float *scales;
    uint64_t columns;
    float *out;
    uint64_t begin, end;
} lcat_dequant_range;

static void lcat_dequant_run(const lcat_dequant_range *r) {
    for (uint64_t row = r->begin; row < r->end; ++row) {
        float factor = r->scales[row] * 0.0625f;   /* fold 1/16 exactly once */
        const int8_t *src = r->q + row * r->columns;
        float *dst = r->out + row * r->columns;
        for (uint64_t i = 0; i < r->columns; ++i) dst[i] = (float)src[i] * factor;
        for (uint64_t g = 0; g < r->columns; g += 256)
            lcat_convrot_hadamard_256(dst + g);
    }
}

#ifdef _WIN32
static DWORD WINAPI lcat_dequant_worker(LPVOID arg) {
    lcat_dequant_run((const lcat_dequant_range *)arg);
    return 0;
}
#else
static void *lcat_dequant_worker(void *arg) {
    lcat_dequant_run((const lcat_dequant_range *)arg);
    return NULL;
}
#endif

int lcat_convrot_dequantize(const int8_t *q, const float *scales,
                            uint64_t rows, uint64_t columns, float *out) {
    if (!q || !scales || !out || !rows || !columns || (columns % 256)) return 0;
    int threads = 16;
    const char *env_threads = getenv("LCAT_DEQUANT_THREADS");
    if (env_threads && *env_threads) {
        int wanted = atoi(env_threads);
        if (wanted > 0) threads = wanted;
    }
    if (threads > 64) threads = 64;
    if ((uint64_t)threads > rows) threads = (int)rows;

    if (threads <= 1) {
        lcat_dequant_range r = { q, scales, columns, out, 0, rows };
        lcat_dequant_run(&r);
        return 1;
    }

#ifdef _WIN32
    HANDLE handles[64];
    lcat_dequant_range ranges[64];
    int started = 0, failed = -1;
    uint64_t step = rows / (uint64_t)threads;
    uint64_t extra = rows % (uint64_t)threads;
    uint64_t at = 0;
    for (int i = 0; i < threads; ++i) {
        uint64_t count = step + (i < (int)extra ? 1u : 0u);
        ranges[i].q = q; ranges[i].scales = scales; ranges[i].columns = columns;
        ranges[i].out = out; ranges[i].begin = at; ranges[i].end = at + count;
        at += count;
        handles[i] = CreateThread(NULL, 0, lcat_dequant_worker, &ranges[i], 0, NULL);
        if (!handles[i]) { failed = i; break; }
        ++started;
    }
    if (started == 0) {
        lcat_dequant_range r = { q, scales, columns, out, 0, rows };
        lcat_dequant_run(&r);
        return 1;
    }
    if (failed >= 0) {
        lcat_dequant_range r = { q, scales, columns, out, ranges[failed].begin, rows };
        lcat_dequant_run(&r);
    }
    WaitForMultipleObjects((DWORD)started, handles, TRUE, INFINITE);
    for (int i = 0; i < started; ++i) CloseHandle(handles[i]);
#else
    pthread_t handles[64];
    lcat_dequant_range ranges[64];
    int started = 0, failed = -1;
    uint64_t step = rows / (uint64_t)threads;
    uint64_t extra = rows % (uint64_t)threads;
    uint64_t at = 0;
    for (int i = 0; i < threads; ++i) {
        uint64_t count = step + (i < (int)extra ? 1u : 0u);
        ranges[i].q = q; ranges[i].scales = scales; ranges[i].columns = columns;
        ranges[i].out = out; ranges[i].begin = at; ranges[i].end = at + count;
        at += count;
        if (pthread_create(&handles[i], NULL, lcat_dequant_worker, &ranges[i]) != 0) {
            failed = i; break;
        }
        ++started;
    }
    if (started == 0) {
        lcat_dequant_range r = { q, scales, columns, out, 0, rows };
        lcat_dequant_run(&r);
        return 1;
    }
    if (failed >= 0) {
        lcat_dequant_range r = { q, scales, columns, out, ranges[failed].begin, rows };
        lcat_dequant_run(&r);
    }
    for (int i = 0; i < started; ++i) pthread_join(handles[i], NULL);
#endif
    return 1;
}

/* Read raw bytes at an absolute offset in the safetensors data block. */
static int read_data_range(const lcat_st_header *h, uint64_t data_offset,
                           void *buf, size_t bytes) {
    if (!h || !buf || !h->path) return 0;
    uint64_t off = h->data_offset + data_offset;
    if (off + (uint64_t)bytes > h->file_size) return 0;
    if (h->map_base && off <= h->map_size && (uint64_t)bytes <= h->map_size - off) {
        memcpy(buf, h->map_base + (size_t)off, bytes);
        return 1;
    }
#ifdef _WIN32
    FILE *f = fopen(h->path, "rb");
    if (!f) return 0;
    if (LCAT_FSEEK64(f, (int64_t)off) != 0) { fclose(f); return 0; }
    size_t got = fread(buf, 1, bytes, f);
    fclose(f);
    return got == bytes;
#else
    int fd = open(h->path, O_RDONLY);
    if (fd < 0) return 0;
    ssize_t got = pread(fd, buf, bytes, (off_t)off);
    close(fd);
    return got == (ssize_t)bytes;
#endif
}

/* Read raw bytes of a tensor into a caller buffer. */
static int read_tensor_bytes(const lcat_st_header *h, const lcat_st_tensor *t,
                             void *buf, size_t bytes) {
    if (!t) return 0;
    return read_data_range(h, t->data_begin, buf, bytes);
}

int lcat_st_read_bytes(const lcat_st_header *h, const char *name,
                       uint8_t **out, size_t *out_size,
                       char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    *out = NULL; *out_size = 0;
    if (!h || !name || !out || !out_size) return 0;
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t) {
        if (error && error_size) snprintf(error, error_size, "tensor '%s' not found", name);
        return 0;
    }
    uint64_t n = lcat_st_elements(t);
    size_t bytes = (size_t)n * lcat_st_dtype_size(t->dtype);
    if (!n || !bytes || bytes != t->data_end - t->data_begin) {
        if (error && error_size) snprintf(error, error_size, "'%s': invalid byte range", name);
        return 0;
    }
    uint8_t *buf = (uint8_t *)malloc(bytes);
    if (!buf) {
        if (error && error_size) snprintf(error, error_size, "'%s': out of memory", name);
        return 0;
    }
    if (!read_tensor_bytes(h, t, buf, bytes)) {
        free(buf);
        if (error && error_size) snprintf(error, error_size, "'%s': raw read failed", name);
        return 0;
    }
    *out = buf; *out_size = bytes;
    return 1;
}

int lcat_st_read_convrot_rows(const lcat_st_header *h, const char *name,
                              uint64_t row_start, uint64_t row_count,
                              lcat_f32_tensor *out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    memset(out, 0, sizeof(*out));
    if (!h || !name || !out || !row_count) return 0;
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) {
        if (error && error_size) snprintf(error, error_size, "'%s': not an I8 matrix", name);
        return 0;
    }
    uint64_t rows = t->shape[0], cols = t->shape[1];
    if (row_start >= rows || row_start + row_count > rows || !cols || (cols % 256)) {
        if (error && error_size) snprintf(error, error_size, "'%s': invalid row range", name);
        return 0;
    }
    char sname[512];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
    const lcat_st_tensor *st = lcat_st_find(h, sname);
    if (!st || st->dtype != LCAT_T_DTYPE_F32 || lcat_st_elements(st) != rows) {
        if (error && error_size) snprintf(error, error_size, "'%s': missing F32 '%s'", name, sname);
        return 0;
    }
    size_t qbytes = (size_t)(row_count * cols);
    int8_t *q = (int8_t *)malloc(qbytes);
    float *sc = (float *)malloc((size_t)row_count * sizeof(float));
    out->data = (float *)malloc(qbytes * sizeof(float));
    if (!q || !sc || !out->data) {
        free(q); free(sc); lcat_f32_free(out);
        if (error && error_size) snprintf(error, error_size, "'%s': out of memory", name);
        return 0;
    }
    int ok = read_data_range(h, t->data_begin + row_start * cols, q, qbytes) &&
             read_data_range(h, st->data_begin + row_start * sizeof(float),
                             sc, (size_t)row_count * sizeof(float));
    if (ok) ok = lcat_convrot_dequantize(q, sc, row_count, cols, out->data);
    free(q); free(sc);
    if (!ok) {
        lcat_f32_free(out);
        if (error && error_size) snprintf(error, error_size, "'%s': row dequantisation failed", name);
        return 0;
    }
    out->ndim = 2; out->shape[0] = (int64_t)row_count; out->shape[1] = (int64_t)cols;
    return 1;
}

/* Raw ConvRot payload + scale sidecar, no dequantisation.  Same validation as
 * lcat_st_read_convrot_rows, minus the butterfly: the caller decides where the
 * 16-op-per-element transform runs. */
int lcat_st_read_convrot_raw(const lcat_st_header *h, const char *name,
                             int8_t **q, float **scales,
                             uint64_t *rows_out, uint64_t *cols_out,
                             char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!q || !scales || !rows_out || !cols_out) return 0;
    *q = NULL; *scales = NULL; *rows_out = 0; *cols_out = 0;
    if (!h || !name) return 0;
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t || t->dtype != LCAT_T_DTYPE_I8 || t->ndim != 2) {
        if (error && error_size) snprintf(error, error_size, "'%s': not an I8 matrix", name);
        return 0;
    }
    uint64_t rows = t->shape[0], cols = t->shape[1];
    if (!rows || !cols || (cols % 256)) {
        if (error && error_size) snprintf(error, error_size, "'%s': bad ConvRot shape", name);
        return 0;
    }
    char sname[512];
    size_t nl = strlen(name);
    if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
    snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, name);
    const lcat_st_tensor *st = lcat_st_find(h, sname);
    if (!st || st->dtype != LCAT_T_DTYPE_F32 || lcat_st_elements(st) != rows) {
        if (error && error_size) snprintf(error, error_size, "'%s': missing F32 '%s'", name, sname);
        return 0;
    }
    int8_t *qb = (int8_t *)malloc((size_t)(rows * cols));
    float *sb = (float *)malloc((size_t)rows * sizeof(float));
    if (!qb || !sb) {
        free(qb); free(sb);
        if (error && error_size) snprintf(error, error_size, "'%s': out of memory", name);
        return 0;
    }
    if (!read_data_range(h, t->data_begin, qb, (size_t)(rows * cols)) ||
        !read_data_range(h, st->data_begin, sb, (size_t)rows * sizeof(float))) {
        free(qb); free(sb);
        if (error && error_size) snprintf(error, error_size, "'%s': raw read failed", name);
        return 0;
    }
    *q = qb; *scales = sb; *rows_out = rows; *cols_out = cols;
    return 1;
}

int lcat_st_read_f32(const lcat_st_header *h, const char *name,
                     lcat_f32_tensor *out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!h || !name || !out) return 0;
    memset(out, 0, sizeof(*out));
    const lcat_st_tensor *t = lcat_st_find(h, name);
    if (!t) {
        if (error && error_size) snprintf(error, error_size, "tensor '%s' not found", name);
        return 0;
    }
    uint64_t elems = lcat_st_elements(t);
    if (!elems || elems > SIZE_MAX / sizeof(float)) {
        if (error && error_size) snprintf(error, error_size, "'%s': unsupported element count", name);
        return 0;
    }
    out->data = (float *)malloc((size_t)elems * sizeof(float));
    if (!out->data) {
        if (error && error_size) snprintf(error, error_size, "'%s': out of memory", name);
        return 0;
    }
    for (int i = 0; i < t->ndim && i < 4; ++i) out->shape[i] = (int64_t)t->shape[i];
    out->ndim = t->ndim < 4 ? t->ndim : 4;

    if (t->dtype == LCAT_T_DTYPE_F32) {
        if (!read_tensor_bytes(h, t, out->data, (size_t)elems * 4)) goto fail;
        return 1;
    }
    if (t->dtype == LCAT_T_DTYPE_F16 || t->dtype == LCAT_T_DTYPE_BF16) {
        uint16_t *half = (uint16_t *)malloc((size_t)elems * 2);
        if (!half) goto fail;
        int ok = read_tensor_bytes(h, t, half, (size_t)elems * 2);
        for (uint64_t i = 0; ok && i < elems; ++i)
            out->data[i] = t->dtype == LCAT_T_DTYPE_F16 ? half_to_float(half[i]) : bf16_to_float(half[i]);
        free(half);
        if (ok) return 1;
        goto fail;
    }
    if (t->dtype == LCAT_T_DTYPE_I8) {
        if (t->ndim != 2) { if (error && error_size) snprintf(error, error_size, "'%s': I8 ConvRot must be 2-D", name); goto fail; }
        uint64_t rows = t->shape[0], cols = t->shape[1];
        if (!rows || !cols || cols % 256) { if (error && error_size) snprintf(error, error_size, "'%s': columns %llu not multiple of 256", name, (unsigned long long)cols); goto fail; }
        /* scale name: strip trailing ".weight" then append ".weight_scale" */
        char sname[512];
        const char *base = name;
        size_t nl = strlen(name);
        if (nl > 7 && !strcmp(name + nl - 7, ".weight")) nl -= 7;
        snprintf(sname, sizeof(sname), "%.*s.weight_scale", (int)nl, base);
        const lcat_st_tensor *st = lcat_st_find(h, sname);
        if (!st || st->dtype != LCAT_T_DTYPE_F32 || lcat_st_elements(st) != rows) {
            if (error && error_size) snprintf(error, error_size, "'%s': missing F32 '%s' with %llu rows", name, sname, (unsigned long long)rows);
            goto fail;
        }
        int8_t *q = (int8_t *)malloc((size_t)elems);
        float *sc = (float *)malloc((size_t)rows * 4);
        if (!q || !sc) { free(q); free(sc); goto fail; }
        int ok = read_tensor_bytes(h, t, q, (size_t)elems) &&
                 read_tensor_bytes(h, st, sc, (size_t)rows * 4);
        if (ok) ok = lcat_convrot_dequantize(q, sc, rows, cols, out->data);
        free(q); free(sc);
        if (ok) return 1;
        if (error && error_size) snprintf(error, error_size, "'%s': ConvRot dequantisation failed", name);
        goto fail;
    }
    if (error && error_size) snprintf(error, error_size, "'%s': dtype %s not supported", name, lcat_st_dtype_name(t->dtype));
fail:
    lcat_f32_free(out);
    return 0;
}

void lcat_f32_free(lcat_f32_tensor *t) {
    if (!t) return;
    free(t->data);
    memset(t, 0, sizeof(*t));
}

typedef struct {
    const float *src;
    float *dst;
    int64_t rows, cols;
    int64_t begin, end;     /* row range */
} lcat_transpose_range;

static void lcat_transpose_run(const lcat_transpose_range *r) {
    const int64_t block = 32;
    for (int64_t r0 = r->begin; r0 < r->end; r0 += block) {
        int64_t r1 = r0 + block < r->end ? r0 + block : r->end;
        for (int64_t c0 = 0; c0 < r->cols; c0 += block) {
            int64_t c1 = c0 + block < r->cols ? c0 + block : r->cols;
            for (int64_t rr = r0; rr < r1; ++rr) {
                const float *src = r->src + rr * r->cols;
                float *dst = r->dst + rr;
                for (int64_t c = c0; c < c1; ++c) dst[c * r->rows] = src[c];
            }
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI lcat_transpose_worker(LPVOID arg) {
    lcat_transpose_run((const lcat_transpose_range *)arg);
    return 0;
}
#else
static void *lcat_transpose_worker(void *arg) {
    lcat_transpose_run((const lcat_transpose_range *)arg);
    return NULL;
}
#endif

int lcat_f32_transpose(const lcat_f32_tensor *in, lcat_f32_tensor *out) {
    if (!in || !out || in->ndim != 2 || !in->data) return 0;
    int64_t rows = in->shape[0], cols = in->shape[1];
    if (rows <= 0 || cols <= 0) return 0;
    memset(out, 0, sizeof(*out));
    out->data = (float *)malloc((size_t)rows * (size_t)cols * sizeof(float));
    if (!out->data) return 0;
    out->ndim = 2; out->shape[0] = cols; out->shape[1] = rows;

    /* Blocked so both streams stay cache-resident, and split across threads
     * because the whole copy is memory-bound.  The naive row-by-row loop
     * dominated DiT weight loading: 3.8 s of the 4.1 s per layer for the
     * 4096x4096 and 11008x4096 projections. */
    int threads = 16;
    const char *env_threads = getenv("LCAT_TRANSPOSE_THREADS");
    if (env_threads && *env_threads) {
        int wanted = atoi(env_threads);
        if (wanted > 0) threads = wanted;
    }
    if (threads > 64) threads = 64;
    if ((int64_t)threads > rows) threads = (int)rows;
    if (threads <= 1) {
        lcat_transpose_range r = { in->data, out->data, rows, cols, 0, rows };
        lcat_transpose_run(&r);
        return 1;
    }
    {
        uint64_t step = (uint64_t)rows / (uint64_t)threads;
        uint64_t extra = (uint64_t)rows % (uint64_t)threads;
        uint64_t at = 0;
        int i;
#ifdef _WIN32
        HANDLE handles[64];
#else
        pthread_t handles[64];
#endif
        for (i = 0; i < threads; ++i) {
            int64_t count = (int64_t)(step + (i < (int)extra ? 1u : 0u));
            lcat_transpose_range *r =
                (lcat_transpose_range *)malloc(sizeof(*r));
            if (!r) break;
            r->src = in->data; r->dst = out->data;
            r->rows = rows; r->cols = cols;
            r->begin = (int64_t)at; r->end = (int64_t)at + count;
            at += (uint64_t)count;
#ifdef _WIN32
            handles[i] = CreateThread(NULL, 0, lcat_transpose_worker, r, 0, NULL);
            if (!handles[i]) { free(r); break; }
#else
            if (pthread_create(&handles[i], NULL, lcat_transpose_worker, r) != 0) {
                free(r); break;
            }
#endif
        }
        int started = i;
        /* Whatever the threads did not take stays on this one. */
        if ((int64_t)at < rows) {
            lcat_transpose_range rest = { in->data, out->data, rows, cols,
                                          (int64_t)at, rows };
            lcat_transpose_run(&rest);
        }
        if (started > 0) {
#ifdef _WIN32
            WaitForMultipleObjects((DWORD)started, handles, TRUE, INFINITE);
            for (int k = 0; k < started; ++k) CloseHandle(handles[k]);
#else
            for (int k = 0; k < started; ++k) pthread_join(handles[k], NULL);
#endif
        }
    }
    return 1;
}

/* --- CPU reference operators ------------------------------------------- */
int lcat_op_matmul_f32(const lcat_f32_tensor *a, const lcat_f32_tensor *b,
                       lcat_f32_tensor *out) {
    if (!a || !b || !out || a->ndim != 2 || b->ndim != 2) return 0;
    int64_t m = a->shape[0], k = a->shape[1], n = b->shape[1];
    if (k != b->shape[0] || m <= 0 || n <= 0) return 0;
    out->ndim = 2; out->shape[0] = m; out->shape[1] = n;
    out->data = (float *)malloc((size_t)m * n * sizeof(float));
    if (!out->data) return 0;
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int64_t p = 0; p < k; ++p) acc += a->data[i * k + p] * b->data[p * n + j];
            out->data[i * n + j] = acc;
        }
    }
    return 1;
}

int lcat_op_rmsnorm_f32(const lcat_f32_tensor *x, const float *gain,
                        lcat_f32_tensor *out) {
    if (!x || !out || x->ndim < 1) return 0;
    int64_t rows = 1, dim = x->shape[x->ndim - 1];
    for (int i = 0; i < x->ndim - 1; ++i) rows *= x->shape[i];
    if (dim <= 0) return 0;
    out->ndim = x->ndim;
    for (int i = 0; i < x->ndim; ++i) out->shape[i] = x->shape[i];
    out->data = (float *)malloc((size_t)rows * dim * sizeof(float));
    if (!out->data) return 0;
    for (int64_t r = 0; r < rows; ++r) {
        const float *src = x->data + r * dim;
        float ss = 0.0f;
        for (int64_t c = 0; c < dim; ++c) ss += src[c] * src[c];
        float inv = 1.0f / sqrtf(ss / (float)dim + 1e-6f);
        for (int64_t c = 0; c < dim; ++c)
            out->data[r * dim + c] = src[c] * inv * (gain ? gain[c] : 1.0f);
    }
    return 1;
}

int lcat_op_rope_f32(lcat_f32_tensor *q, lcat_f32_tensor *k,
                     int64_t pos, float rope_base) {
    if (!q || !q->data || q->ndim < 2) return 0;
    int64_t dim = q->shape[q->ndim - 1];
    if (dim < 2 || (dim & 1)) return 0;
    int64_t rows = 1;
    for (int i = 0; i < q->ndim - 1; ++i) rows *= q->shape[i];
    int64_t half = dim / 2;
    if (k && k->data) {
        if (k->ndim != q->ndim) return 0;
        for (int i = 0; i < q->ndim; ++i) if (k->shape[i] != q->shape[i]) return 0;
    }
    for (int64_t row = 0; row < rows; ++row) {
        float *qv = q->data + row * dim;
        float *kv = k && k->data ? k->data + row * dim : NULL;
        for (int64_t i = 0; i < half; ++i) {
            float angle = (float)pos / powf(rope_base, (float)(2 * i) / (float)dim);
            float c = cosf(angle), s = sinf(angle);
            float q0 = qv[i], q1 = qv[i + half];
            qv[i] = q0 * c - q1 * s;
            qv[i + half] = q0 * s + q1 * c;
            if (kv) {
                float k0 = kv[i], k1 = kv[i + half];
                kv[i] = k0 * c - k1 * s;
                kv[i + half] = k0 * s + k1 * c;
            }
        }
    }
    return 1;
}

int lcat_op_swiglu_f32(const lcat_f32_tensor *gate, const lcat_f32_tensor *up,
                       lcat_f32_tensor *out) {
    if (!gate || !up || !out) return 0;
    size_t n = 1;
    for (int i = 0; i < gate->ndim && i < 4; ++i) n *= (size_t)gate->shape[i];
    if (n == 0) return 0;
    out->ndim = gate->ndim;
    for (int i = 0; i < gate->ndim; ++i) out->shape[i] = gate->shape[i];
    out->data = (float *)malloc(n * sizeof(float));
    if (!out->data) return 0;
    for (size_t i = 0; i < n; ++i) {
        float g = gate->data[i];
        out->data[i] = (g / (1.0f + expf(-g))) * up->data[i];
    }
    return 1;
}

int lcat_op_attention_f32(const lcat_f32_tensor *q, const lcat_f32_tensor *k,
                          const lcat_f32_tensor *v, int causal,
                          lcat_f32_tensor *out) {
    if (!q || !k || !v || !out || q->ndim != 3 || k->ndim != 3 || v->ndim != 3) return 0;
    int64_t seq = q->shape[0], heads = q->shape[1], dim = q->shape[2];
    int64_t kv_seq = k->shape[0];   /* cross-attention: K/V length may differ from Q */
    if (v->shape[0] != kv_seq) return 0;
    if (k->shape[1] != heads || v->shape[1] != heads) return 0;
    if (k->shape[2] != dim || v->shape[2] != dim) return 0;
    if (seq <= 0 || kv_seq <= 0 || heads <= 0 || dim <= 0) return 0;
    out->ndim = 3; out->shape[0] = seq; out->shape[1] = heads; out->shape[2] = dim;
    out->data = (float *)calloc((size_t)seq * heads * dim, sizeof(float));
    if (!out->data) return 0;
    float scale = 1.0f / sqrtf((float)dim);
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t i = 0; i < seq; ++i) {
            float maxv = -INFINITY;
            float *scores = (float *)malloc((size_t)kv_seq * sizeof(float));
            if (!scores) { lcat_f32_free(out); return 0; }
            for (int64_t j = 0; j < kv_seq; ++j) {
                /* causal masking only applies when Q and K share positions. */
                if (causal && kv_seq == seq && j > i) { scores[j] = -INFINITY; continue; }
                float dot = 0.0f;
                const float *qv = q->data + (i * heads + h) * dim;
                const float *kv = k->data + (j * heads + h) * dim;
                for (int64_t d = 0; d < dim; ++d) dot += qv[d] * kv[d];
                scores[j] = dot * scale;
                if (scores[j] > maxv) maxv = scores[j];
            }
            float sum = 0.0f;
            for (int64_t j = 0; j < kv_seq; ++j) { scores[j] = expf(scores[j] - maxv); sum += scores[j]; }
            float *dst = out->data + (i * heads + h) * dim;
            for (int64_t j = 0; j < kv_seq; ++j) {
                float w = scores[j] / sum;
                const float *vv = v->data + (j * heads + h) * dim;
                for (int64_t d = 0; d < dim; ++d) dst[d] += w * vv[d];
            }
            free(scores);
        }
    }
    return 1;
}
