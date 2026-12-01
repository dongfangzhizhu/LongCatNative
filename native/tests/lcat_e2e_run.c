/* Headless end-to-end run through the public C ABI, so the bf16 and int8 DiT
 * paths can be compared against the Python reference on identical inputs.
 *
 * The WebUI is the only other front end and it is interactive, which makes a
 * controlled A/B awkward; this drives the same lcatrt_generate the WebUI does
 * and writes the mp4 straight to the path given on the command line.
 *
 *   lcat_e2e_run <image> <audio> <out.mp4> [mode] [seed] [clip_sec]
 *
 * Every tuning knob the engine reads from the environment (LCAT_DIT_I8,
 * LCAT_DIT_WRES_PCT, LCAT_SOL_*, ...) passes through untouched, so the two
 * arms differ only by whatever the caller exports.
 */
#include "lcatrt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_last = -1;

static int on_progress(const char *phase, int completed, int total, void *opaque) {
    (void)opaque;
    /* The engine reports each stage as 0..100, so only log stage transitions;
     * a per-percent print would bury the timings we actually care about. */
    if (completed == 0 || completed >= 100) {
        fprintf(stderr, "  %-24s %3d%%\n", phase ? phase : "?", completed);
        fflush(stderr);
    }
    g_last = completed;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr,
                "usage: %s <image> <audio> <out.mp4> [mode] [seed] [clip_sec]\n",
                argv[0]);
        return 2;
    }
    const char *image = argv[1], *audio = argv[2], *out_path = argv[3];
    const char *mode = argc > 4 ? argv[4] : "sol";
    int seed = argc > 5 ? atoi(argv[5]) : 42;
    int clip = argc > 6 ? atoi(argv[6]) : 8;

    char err[1024] = {0};
    lcatrt_handle *h = NULL;
    int rc = lcatrt_create("{\"work_dir\":\"./work\",\"verbose\":false}", &h,
                           err, sizeof(err));
    if (rc != 0 || !h) {
        fprintf(stderr, "FAIL create: %s\n", err);
        return 1;
    }

    char req[4096];
    snprintf(req, sizeof(req),
             "{\"mode\":\"%s\",\"width\":480,\"height\":832,\"seed\":%d,"
             "\"base_clip_sec\":%d,\"dry_run\":false,"
             "\"image_path\":\"%s\",\"audio_path\":\"%s\","
             "\"output_path\":\"%s\"}",
             mode, seed, clip, image, audio, out_path);

    lcatrt_callbacks cb = { on_progress, NULL, NULL };
    char *result = NULL;
    rc = lcatrt_generate(h, req, &cb, &result);
    if (rc != LCATRT_OK) {
        fprintf(stderr, "FAIL generate (%d): %s\n", rc, lcatrt_last_error(h));
        lcatrt_destroy(h);
        return 1;
    }
    printf("result: %s\n", result ? result : "(null)");
    lcatrt_free_string(result);
    lcatrt_destroy(h);
    return g_last == 100 ? 0 : 1;
}
