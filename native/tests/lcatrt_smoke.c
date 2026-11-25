/* C ABI smoke test: validates version, lifecycle, model/device discovery,
 * pipeline planning, dry-run generation with progress, and media utils. */
#include "lcatrt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int progress_count = 0;
static int last_completed = 0;

static int on_progress(const char *phase, int completed, int total, void *opaque) {
    (void)opaque;
    progress_count++;
    last_completed = completed;
    if (completed == 100)
        printf("    progress: %-22s %d/%d\n", phase, completed, total);
    return 0;
}

static void must(int cond, const char *msg) {
    if (!cond) { fprintf(stderr, "FAIL: %s\n", msg); exit(1); }
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    printf("lcatrt smoke test (ABI %d, version %s)\n",
           lcatrt_abi_version(), lcatrt_version());
    must(lcatrt_abi_version() == LCATRT_ABI_VERSION, "ABI version mismatch");
    must(strcmp(lcatrt_status_text(LCATRT_OK), "ok") == 0, "status_text");

    char *build = lcatrt_build_info();
    must(build && strstr(build, "python_free") != NULL, "build_info");
    printf("  build: %s\n", build);
    lcatrt_free_string(build);

    char err[1024] = {0};
    lcatrt_handle *h = NULL;
    int rc = lcatrt_create("{\"work_dir\":\"./work\",\"verbose\":false}", &h, err, sizeof(err));
    if (rc != 0) { fprintf(stderr, "FAIL create: %s\n", err); return 1; }
    must(h != NULL, "handle created");
    printf("  create: OK\n");

    char *dev = lcatrt_device_info(h);
    must(dev && strstr(dev, "device_type") != NULL, "device_info");
    printf("  device: %s\n", dev);
    lcatrt_free_string(dev);

    char *models = lcatrt_model_info(h);
    must(models && strstr(models, "core_ready") != NULL, "model_info");
    printf("  models: %s\n", models);
    lcatrt_free_string(models);

    char *plan = lcatrt_pipeline_info(h);
    must(plan && strstr(plan, "stages") != NULL, "pipeline_info");
    printf("  plan: %s\n", plan);
    lcatrt_free_string(plan);

    const char *req =
        "{\"mode\":\"schema_a\",\"width\":480,\"height\":832,\"seed\":42,"
        "\"base_clip_sec\":6,\"base_video_path\":\"\","
        "\"dry_run\":true,\"output_path\":\"./work/smoke.mp4\"}";
    lcatrt_callbacks cb = { on_progress, NULL, NULL };
    char *out = NULL;
    rc = lcatrt_generate(h, req, &cb, &out);
    must(rc == LCATRT_OK, "dry-run generate");
    must(out && strstr(out, "\"status\":\"ok\"") != NULL, "generate result");
    must(progress_count > 0 && last_completed == 100, "progress callbacks");
    printf("  generate: OK (%d progress callbacks)\n", progress_count);
    printf("  result: %s\n", out);
    lcatrt_free_string(out);

    /* Real generation is live for modes 1/2, but it must fail explicitly when
     * required image/audio inputs are absent. */
    const char *realreq =
        "{\"mode\":\"sol\",\"width\":480,\"height\":832,\"dry_run\":false}";
    out = NULL;
    rc = lcatrt_generate(h, realreq, NULL, &out);
    must(rc == LCATRT_ERR_INVALID_ARGUMENT, "real generate rejects missing inputs");
    printf("  honest input check: %s\n", lcatrt_last_error(h));

    /* M1 kernel diagnostics (additive ABI). */
    char *selftest = lcatrt_kernel_selftest();
    must(selftest && strstr(selftest, "\"ok\":true") != NULL, "kernel selftest");
    printf("  kernel selftest: %s\n", selftest);
    lcatrt_free_string(selftest);

    char *tinfo = NULL;
    rc = lcatrt_tensor_info(
        "C:/AI_Models/LongCat/diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors",
        "blocks.0.audio_cross_attn.kv_linear.weight", &tinfo);
    if (rc == LCATRT_OK && tinfo) {
        must(strstr(tinfo, "\"f32_readable\":true") != NULL, "real ConvRot tensor F32 read");
        printf("  tensor info: %s\n", tinfo);
        lcatrt_free_string(tinfo);
    } else {
        printf("  tensor info: SKIP (checkpoint not present)\n");
        lcatrt_free_string(tinfo);
    }

    lcatrt_destroy(h);
    printf("ALL PASS\n");
    return 0;
}
