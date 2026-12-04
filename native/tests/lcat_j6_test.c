/* J6: segment schedule against the real LongCat workflow expressions. */
#include "lcat_segment.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BASE_SEED 0xFEDCBA9876543210ULL

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dir = getenv("LCAT_J6_REF");
    if (!dir || !*dir) dir = "D:/AI/convert/digitalhuman/work/j6";
    char path[512];
    snprintf(path, sizeof(path), "%s/segments.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f) { printf("MISSING %s\n", path); return 1; }

    char line[512];
    int cases = 0, pass = 1;
    lcat_segment_options defaults = {0, 0, 0};
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        double duration = 0.0;
        int want_count = 0, want_target = 0, want_total = 0;
        if (sscanf(line, "CASE %lf %d %d %d", &duration, &want_count,
                   &want_target, &want_total) != 4) {
            printf("BAD LINE %s", line);
            pass = 0;
            break;
        }

        lcat_segment_schedule sched;
        char error[512] = {0};
        if (!lcat_segment_plan(duration, BASE_SEED, &defaults,
                               &sched, error, sizeof(error))) {
            printf("plan failed for %f: %s\n", duration, error);
            pass = 0;
            break;
        }
        int ok = sched.count == want_count &&
                 sched.target_frames == want_target &&
                 sched.total_frames >= want_target;
        (void)want_total;  /* reference value; Q1 shortens the tail segment */
        long keep_sum = 0;
        for (int i = 0; i < sched.count && i < want_count; ++i) {
            if (!fgets(line, sizeof(line), f)) { ok = 0; break; }
            int idx = -1, frames = 0, trim = 0;
            unsigned long long offset = 0, seed = 0;
            if (sscanf(line, "SEG %d %llu %llu %d %d", &idx, &offset,
                       &seed, &frames, &trim) != 5) {
                ok = 0;
                break;
            }
            const lcat_segment *s = &sched.items[i];
            /* Q1: the timeline (offset/seed/trim) still has to match the
             * workflow expression exactly, and a full segment still has to
             * generate the workflow's length.  Only the tail segment is
             * deliberately shorter: it samples just the frames the timeline
             * still needs, so `frames` must be 1 (mod 4), inside the cap, and
             * at least as long as what the reference would have kept. */
            int last = (i == sched.count - 1);
            int frames_ok = last
                ? (s->frames <= frames && s->frames >= 5 &&
                   ((s->frames - 1) % 4) == 0)
                : (s->frames == frames);
            if (idx != i || s->frame_offset != (uint64_t)offset ||
                s->noise_seed != (uint64_t)seed || !frames_ok ||
                s->trim_frames != trim) {
                printf("  seg mismatch case=%d seg=%d got(%d,%llu,%llu,%d,%d) "
                       "ref(%d,%llu,%llu,%d,%d)\n", cases, i, s->index,
                       (unsigned long long)s->frame_offset,
                       (unsigned long long)s->noise_seed, s->frames,
                       s->trim_frames, idx, offset, seed, frames, trim);
                ok = 0;
            }
            keep_sum += s->frames - s->trim_frames;
        }
        if (keep_sum != sched.total_frames) {
            printf("  keep_sum %ld != total_frames %d (case %d)\n",
                   keep_sum, sched.total_frames, cases);
            ok = 0;
        }
        printf("case%-2d d=%-6.2f segments=%-2d target=%-4d total=%-4d %s\n",
               cases, duration, sched.count, sched.target_frames,
               sched.total_frames, ok ? "OK" : "FAIL");
        pass &= ok;
        ++cases;
        lcat_segment_plan_free(&sched);
    }
    fclose(f);

    /* G6e regression: vae_stitch appends each segment after the previous one,
     * so the sum of kept frames must equal total_frames for EVERY legal
     * (segment_frames, overlap).  A trim formula that rounded overlap down to
     * 4k+1 violated this for overlap != 1 (mod 4) and only surfaced much later
     * as "vae_stitch: segment N overflows output". */
    int combos = 0;
    for (int sf = 5; sf <= 93 && pass; sf += 4) {
        for (int ov = 1; ov < sf && pass; ++ov) {
            lcat_segment_options o = {sf, ov, 25};
            lcat_segment_schedule s;
            char err[256] = {0};
            if (!lcat_segment_plan(1.0, BASE_SEED, &o, &s, err, sizeof(err))) {
                printf("  plan failed sf=%d ov=%d: %s\n", sf, ov, err);
                pass = 0;
                break;
            }
            long keep_sum = 0;
            for (int i = 0; i < s.count; ++i) {
                const lcat_segment *seg = &s.items[i];
                if (seg->trim_frames > ov) {
                    printf("  trim %d > overlap %d (sf=%d)\n",
                           seg->trim_frames, ov, sf);
                    pass = 0;
                }
                keep_sum += seg->frames - seg->trim_frames;
            }
            if (keep_sum != s.total_frames) {
                printf("  stitch overflow sf=%d ov=%d keep_sum=%ld total=%d\n",
                       sf, ov, keep_sum, s.total_frames);
                pass = 0;
            }
            lcat_segment_plan_free(&s);
            ++combos;
        }
    }
    printf("stitch invariant: %d (segment_frames, overlap) combos checked\n", combos);

    printf("%s\n", pass && cases == 5 ? "ALL PASS" : "SOME FAIL");
    return pass && cases == 5 ? 0 : 1;
}
