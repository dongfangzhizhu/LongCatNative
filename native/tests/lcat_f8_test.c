/* F8: safetensors whole-file mmap read path.
 *
 * Validates that tensor bytes served from the read-only mapping are identical
 * to a direct FILE read of the same safetensors byte ranges, then times the
 * same read set with the fast path and with LCAT_ST_NO_MMAP=1 (legacy fopen
 * per tensor). The test itself does not depend on Python; reference data is
 * the weight file's own bytes.
 *
 * Usage: lcat_f8_test [safetensors_path] [max_tensors]
 */
#include "lcat_tensor.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t fnv_bytes(const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static double now_s(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}

/* Read the exact data block of a tensor with a standalone FILE stream, used as
 * the independent correctness oracle (does not touch lcat_tensor's read path). */
static unsigned char *raw_read(const lcat_st_header *h, const lcat_st_tensor *t,
                                size_t bytes) {
    if (bytes == 0) return NULL;
    unsigned char *buf = (unsigned char *)malloc(bytes);
    if (!buf) return NULL;
    FILE *f = fopen(h->path, "rb");
    if (!f) { free(buf); return NULL; }
    uint64_t off = h->data_offset + t->data_begin;
#ifdef _WIN32
    if (_fseeki64(f, (int64_t)off, SEEK_SET) != 0) { fclose(f); free(buf); return NULL; }
#else
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) { fclose(f); free(buf); return NULL; }
#endif
    size_t got = fread(buf, 1, bytes, f);
    fclose(f);
    if (got != bytes) { free(buf); return NULL; }
    return buf;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/audio_encoders/whisper_large_v3_encoder_fp16.safetensors";
    int max_tensors = argc > 2 ? atoi(argv[2]) : 24;
    if (max_tensors < 1) max_tensors = 24;

    char error[1024] = {0};
    lcat_st_header h;
    if (!lcat_st_open(path, &h, error, sizeof(error))) {
        fprintf(stderr, "FAIL: lcat_st_open: %s\n", error);
        return 1;
    }
    const char *no_mmap = getenv("LCAT_ST_NO_MMAP");
    int mapped = h.map_base != NULL;
    printf("path=%s\n", path);
    printf("mode=%s mapped=%d tensors=%zu file_size=%llu\n",
           (no_mmap && strcmp(no_mmap, "1") == 0) ? "legacy" : "mmap",
           mapped, h.tensor_count, (unsigned long long)h.file_size);

    if (!(no_mmap && strcmp(no_mmap, "1") == 0) && !mapped) {
        fprintf(stderr, "FAIL: mmap path requested but mapping is absent\n");
        lcat_st_close(&h);
        return 1;
    }

    /* Select a deterministic spread of small/medium tensors so both paths do
     * the same bounded amount of work. */
    const lcat_st_tensor **chosen = (const lcat_st_tensor **)calloc(
        (size_t)max_tensors, sizeof(*chosen));
    if (!chosen) { lcat_st_close(&h); return 1; }
    int picked = 0, step = (int)h.tensor_count / max_tensors;
    if (step < 1) step = 1;
    uint64_t fast_hash = 1469598103934665603ULL;
    uint64_t raw_hash  = 1469598103934665603ULL;
    size_t total_bytes = 0;

    /* Correctness pass: library bytes must equal a standalone FILE read. */
    for (size_t i = 0; i < h.tensor_count && picked < max_tensors; i += (size_t)step) {
        const lcat_st_tensor *t = &h.tensors[i];
        uint64_t elems = lcat_st_elements(t);
        size_t dsize = lcat_st_dtype_size(t->dtype);
        if (elems == 0 || dsize == 0) continue;
        uint64_t full = elems * (uint64_t)dsize;
        if (full > (8u << 20)) continue;  /* cap each read at 8 MiB */
        size_t bytes = (size_t)full;

        unsigned char *via_lib = NULL;
        if (strcmp(lcat_st_dtype_name(t->dtype), "F32") == 0) {
            lcat_f32_tensor out = {0};
            if (!lcat_st_read_f32(&h, t->name, &out, error, sizeof(error))) {
                fprintf(stderr, "FAIL: lcat_st_read_f32(%s): %s\n", t->name, error);
                free(chosen); lcat_st_close(&h); return 1;
            }
            via_lib = (unsigned char *)malloc(bytes);
            if (!via_lib) { lcat_f32_free(&out); free(chosen); lcat_st_close(&h); return 1; }
            memcpy(via_lib, out.data, bytes);
            lcat_f32_free(&out);
        } else {
            if (!lcat_st_read_bytes(&h, t->name, &via_lib, &bytes,
                                    error, sizeof(error))) {
                fprintf(stderr, "FAIL: lcat_st_read_bytes(%s): %s\n", t->name, error);
                free(chosen); lcat_st_close(&h); return 1;
            }
        }
        unsigned char *via_raw = raw_read(&h, t, bytes);
        if (!via_raw) {
            fprintf(stderr, "FAIL: raw FILE read of %s\n", t->name);
            free(via_lib); free(chosen); lcat_st_close(&h); return 1;
        }
        uint64_t a = fnv_bytes(via_lib, bytes);
        uint64_t b = fnv_bytes(via_raw, bytes);
        if (a != b) {
            fprintf(stderr, "FAIL: byte mismatch for %s (%llu bytes): %016llx != %016llx\n",
                    t->name, (unsigned long long)bytes,
                    (unsigned long long)a, (unsigned long long)b);
            free(via_lib); free(via_raw); free(chosen); lcat_st_close(&h); return 1;
        }
        fast_hash = fnv_bytes(&a, sizeof(a)) ^ fast_hash;
        raw_hash  = fnv_bytes(&b, sizeof(b)) ^ raw_hash;
        total_bytes += bytes;
        chosen[picked++] = t;
        free(via_lib);
        free(via_raw);
    }

    /* Timing pass: library reads only. This isolates the fopen/fseek/fread/
     * fclose-per-tensor cost of the legacy path from mmap's memcpy. */
    double t0 = now_s();
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < picked; ++i) {
            lcat_f32_tensor out = {0};
            if (strcmp(lcat_st_dtype_name(chosen[i]->dtype), "F32") == 0) {
                if (!lcat_st_read_f32(&h, chosen[i]->name, &out, error, sizeof(error))) {
                    fprintf(stderr, "FAIL: timed read %s: %s\n", chosen[i]->name, error);
                    free(chosen); lcat_st_close(&h); return 1;
                }
                lcat_f32_free(&out);
            } else {
                uint8_t *raw = NULL; size_t n = 0;
                if (!lcat_st_read_bytes(&h, chosen[i]->name, &raw, &n, error, sizeof(error))) {
                    fprintf(stderr, "FAIL: timed read %s: %s\n", chosen[i]->name, error);
                    free(chosen); lcat_st_close(&h); return 1;
                }
                free(raw);
            }
        }
    }
    double elapsed = now_s() - t0;

    printf("tensors_read=%d bytes=%zu timed_reps=3 elapsed_ms=%.1f\n",
           picked, total_bytes, elapsed * 1000.0);
    printf("hash_fast=%016llx hash_raw=%016llx\n",
           (unsigned long long)fast_hash, (unsigned long long)raw_hash);
    free(chosen);
    lcat_st_close(&h);

    int ok = picked > 0 && fast_hash == raw_hash;
    printf("\n%s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
