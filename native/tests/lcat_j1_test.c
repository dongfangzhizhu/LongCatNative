/* J1: BasicScheduler(simple, steps=8) + SplitSigmas(step=4) alignment. */
#include "lcat_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int read_f32(const char *dir, const char *name, float *dst, size_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("MISSING %s\n", path); return 0; }
    size_t got = fread(dst, sizeof(float), n, f);
    fclose(f);
    if (got != n) { printf("SHORT %s\n", path); return 0; }
    return 1;
}

static int compare(const char *name, const float *got, const float *ref, int n) {
    double mx = 0.0, ss = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)got[i] - (double)ref[i];
        if (fabs(d) > mx) mx = fabs(d);
        ss += d * d;
    }
    int ok = mx <= 2e-6;
    printf("%-10s n=%d max=%.4e rms=%.4e %s\n", name, n, mx,
           sqrt(ss / (double)n), ok ? "OK" : "FAIL");
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_J1_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/j1";
    char error[512] = {0};
    float *sigmas = NULL, *ref = NULL, *s1 = NULL, *s2 = NULL;
    int count = 0, n1 = 0, n2 = 0;
    int pass = 1;

    if (!lcat_sigma_simple(8, &sigmas, &count, error, sizeof(error))) {
        printf("sigma_simple failed: %s\n", error);
        return 1;
    }
    if (count != 9) { printf("bad sigma count %d\n", count); pass = 0; }
    ref = (float *)malloc((size_t)count * sizeof(float));
    if (!ref || !read_f32(dir, "sigmas", ref, (size_t)count) ||
        count != 9 || !compare("sigmas", sigmas, ref, 9)) pass = 0;
    free(ref);

    if (!lcat_sigma_split(sigmas, count, 4, &s1, &n1, &s2, &n2,
                          error, sizeof(error))) {
        printf("sigma_split failed: %s\n", error);
        pass = 0;
    } else {
        if (n1 != 5 || n2 != 5 || s1[4] != s2[0]) {
            printf("bad split counts/overlap %d %d\n", n1, n2);
            pass = 0;
        }
        ref = (float *)malloc((size_t)n1 * sizeof(float));
        if (!ref || !read_f32(dir, "split1", ref, (size_t)n1) ||
            n1 != 5 || !compare("split1", s1, ref, 5)) pass = 0;
        free(ref);
        ref = (float *)malloc((size_t)n2 * sizeof(float));
        if (!ref || !read_f32(dir, "split2", ref, (size_t)n2) ||
            n2 != 5 || !compare("split2", s2, ref, 5)) pass = 0;
        free(ref);
    }

    lcat_sigma_free(sigmas);
    lcat_sigma_free(s1);
    lcat_sigma_free(s2);
    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
