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
    if (segment_frames < 2 || overlap < 0 || overlap >= segment_frames || fps < 1 ||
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
    for (int i = 0; i < count; ++i) {
        items[i].index = i;
        items[i].frame_offset = (uint64_t)i * (uint64_t)stride;
        items[i].noise_seed = base_seed + (uint64_t)i;
        items[i].frames = segment_frames;
        items[i].trim_frames = i == 0 ? 0 : trim;
    }

    schedule->items = items;
    schedule->count = count;
    schedule->target_frames = (int)target;
    schedule->total_frames = overlap + count * stride;
    return 1;
}

void lcat_segment_plan_free(lcat_segment_schedule *schedule) {
    if (!schedule) return;
    free(schedule->items);
    memset(schedule, 0, sizeof(*schedule));
}
