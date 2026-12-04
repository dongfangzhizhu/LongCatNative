/* J6: segment schedule transcribed from the LongCat workflow loop. */
#include "lcat_segment.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void failf(char *error, size_t size, const char *fmt, ...) {
    if (!error || !size) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, size, fmt, ap);
    va_end(ap);
}

int lcat_segment_plan(double duration_sec, uint64_t base_seed,
                      const lcat_segment_options *options,
                      lcat_segment_schedule *schedule,
                      char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!schedule) {
        failf(error, error_size, "segment_plan: bad arguments");
        return 0;
    }
    memset(schedule, 0, sizeof(*schedule));

    int segment_frames = LCAT_SEGMENT_FRAMES;
    int overlap = LCAT_SEGMENT_OVERLAP;
    int fps = LCAT_SEGMENT_FPS;
    if (options) {
        if (options->segment_frames) segment_frames = options->segment_frames;
        if (options->overlap_frames) overlap = options->overlap_frames;
        if (options->fps) fps = options->fps;
    }
    /* Q1: a segment length is a latent budget, and the Wan2.1 VAE only maps
     * n frames to an integer latent length when n == 1 (mod 4): the encoder
     * uses (n-1)/4 + 1 latents and the decoder emits 4*t - 3 frames.  A value
     * such as --segment-frames 30 used to reach the decoder as t = 8 and read
     * one frame past the decoded buffer.  Round the cap down to 1 (mod 4) so
     * every derived length is exact; 17/25/33/93 are unaffected. */
    if (segment_frames >= 5)
        segment_frames = 1 + 4 * ((segment_frames - 1) / 4);
    if (segment_frames < 5 || overlap < 0 || overlap >= segment_frames || fps < 1 ||
        !isfinite(duration_sec) || duration_sec < 0.0) {
        failf(error, error_size, "segment_plan: bad options or duration");
        return 0;
    }

    /* Workflow subgraph:
     *   stride    = length - overlap_frames                 (node 125)
     *   iterations = max(1, ceil((duration*25 - overlap)/stride)) (node 114)
     *   offset[i] = i * stride                              (node 65)
     *   seed[i]   = base_seed + i                          (node 61)
     */
    int stride = segment_frames - overlap;
    double frame_count = duration_sec * (double)fps;
    double raw = (frame_count - (double)overlap) / (double)stride;
    int count = raw > 0.0 ? (int)ceil(raw) : 1;
    if (count < 1) count = 1;
    if ((double)count > (double)INT32_MAX) {
        failf(error, error_size, "segment_plan: too many segments");
        return 0;
    }

    double target = frame_count > 0.0 ? ceil(frame_count) : 0.0;
    if (target > (double)INT32_MAX) {
        failf(error, error_size, "segment_plan: too many frames");
        return 0;
    }
    /* Stitching appends each segment after the previous one, so the frames kept
     * from segment i>0 must be exactly `stride`; that requires trim == overlap.
     * This used to round trim down to 4k+1, which silently broke the invariant
     * for any overlap not of that form (e.g. overlap=8 -> trim=5, keep=4 while
     * stride=1) and surfaced much later as "vae_stitch: segment N overflows
     * output".  All shipped configurations use overlap 1 or 13, where both
     * formulas agree, which is why this stayed hidden. */
    int trim = overlap;
    if (trim > segment_frames) trim = segment_frames;

    lcat_segment *items = (lcat_segment *)calloc((size_t)count, sizeof(*items));
    if (!items) {
        failf(error, error_size, "segment_plan: OOM");
        return 0;
    }
    /* Q1: size every segment to what the timeline still needs instead of
     * unconditionally sampling a full `segment_frames` latent.
     *
     * The workflow loop always samples `length` frames and crops the tail, so
     * a 0.68 s request with the default 93-frame segment sampled a 24-frame
     * latent (t = (93-1)/4 + 1) to keep 17 frames.  That is ~5x the compute,
     * and because the DiT's quality loss grows with the latent length the
     * short clip inherited the damage of a long one (docs/QUALITY.md §3.1).
     * Only the final segment can be short; the middle ones stay at `stride`
     * kept frames, so `count` is unchanged.
     *
     * `frames` must stay 1 + 4k: the Wan2.1 VAE maps n frames to
     * (n-1)/4 + 1 latents, and the decoder emits 4*t - 3 frames, so any other
     * value silently reads past the decoded buffer (previously reachable by
     * passing e.g. --segment-frames 30). */
    int written = 0;
    for (int i = 0; i < count; ++i) {
        int remaining = (int)target - written;   /* frames still missing */
        int frames = i == 0 ? remaining : remaining + trim;
        if (frames < trim + 1) frames = trim + 1;     /* keep >= 1 frame */
        if (frames > segment_frames) frames = segment_frames;
        frames = 1 + 4 * ((frames - 1 + 3) / 4);      /* round up to 1 + 4k */
        if (frames > segment_frames)                  /* stay inside the cap */
            frames = segment_frames;

        items[i].index = i;
        items[i].frame_offset = (uint64_t)i * (uint64_t)stride;
        items[i].noise_seed = base_seed + (uint64_t)i;
        items[i].frames = frames;
        items[i].trim_frames = i == 0 ? 0 : trim;
        written += frames - items[i].trim_frames;
    }

    schedule->items = items;
    schedule->count = count;
    schedule->target_frames = (int)target;
    schedule->total_frames = written;
    return 1;
}

void lcat_segment_plan_free(lcat_segment_schedule *schedule) {
    if (!schedule) return;
    free(schedule->items);
    memset(schedule, 0, sizeof(*schedule));
}
