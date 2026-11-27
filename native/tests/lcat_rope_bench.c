/* M8e: microbenchmark for the RoPE-table upload that was paid once per layer.
 *
 * At the reference geometry (noise_len=32768, dim=4096) the noise-stream
 * cos/sin table is 2*32768*4096 floats = 1.0 GiB.  Before the device-resident
 * change, self_attn_dev uploaded that table twice on every one of the 48
 * layers -- 48 GiB per forward.  This benchmark times a single upload so the
 * saving can be stated without depending on a noisy end-to-end run.
 *
 *   ROPE_N=... ROPE_D=... ROPE_REP=... lcat_rope_bench.exe
 */
#include "lcat_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;
}

int main(void) {
    size_t n = getenv("ROPE_N") ? (size_t)atoll(getenv("ROPE_N")) : 32768;
    size_t d = getenv("ROPE_D") ? (size_t)atoll(getenv("ROPE_D")) : 4096;
    int rep = getenv("ROPE_REP") ? atoi(getenv("ROPE_REP")) : 5;
    if (rep < 1) rep = 1;

    printf("lcatrt M8e RoPE upload benchmark\n");
    printf("  table: 2 x %zu x %zu floats = %.2f MiB per layer\n",
           n, d, (double)(2 * n * d * sizeof(float)) / (1024.0 * 1024.0));
    if (!lcat_cuda_runtime_available()) {
        printf("SKIP: no CUDA runtime\n");
        return 0;
    }

    size_t elems = 2 * n * d;
    float *host = (float *)malloc(elems * sizeof(float));
    float *dev = lcat_cuda_dev_alloc(elems);
    if (!host || !dev) { printf("FAIL OOM\n"); free(host); lcat_cuda_dev_free(dev); return 1; }
    for (size_t i = 0; i < elems; ++i) host[i] = 0.01f * (float)(i % 17);

    /* warm up allocation / first-touch */
    if (!lcat_cuda_dev_upload(dev, host, elems)) {
        printf("FAIL upload: %s\n", lcat_cuda_last_error());
        free(host); lcat_cuda_dev_free(dev); return 1;
    }
    lcat_cuda_dev_sync();

    double t0 = now_ms();
    int ok = 1;
    for (int r = 0; r < rep; ++r) {
        if (!lcat_cuda_dev_upload(dev, host, elems)) { ok = 0; break; }
    }
    lcat_cuda_dev_sync();
    double elapsed = now_ms() - t0;
    if (!ok) { printf("FAIL upload: %s\n", lcat_cuda_last_error()); free(host); lcat_cuda_dev_free(dev); return 1; }

    double per = elapsed / rep;
    printf("  upload: %.1f ms/copy  x 2 copies x 48 layers = %.1f ms/forward\n",
           per, per * 2 * 48);
    printf("  device-resident uploads once/forward: %.1f ms (48x saving)\n", per * 2);
    free(host); lcat_cuda_dev_free(dev);
    printf("ALL PASS\n");
    return 0;
}
