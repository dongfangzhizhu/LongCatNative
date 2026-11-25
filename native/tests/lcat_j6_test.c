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
                 sched.total_frames == want_total;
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
            if (idx != i || s->frame_offset != (uint64_t)offset ||
                s->noise_seed != (uint64_t)seed || s->frames != frames ||
                s->trim_frames != trim) {
                printf("  seg mismatch case=%d seg=%d got(%d,%llu,%llu,%d,%d) "
                       "ref(%d,%llu,%llu,%d,%d)\n", cases, i, s->index,
                       (unsigned long long)s->frame_offset,
                       (unsigned long long)s->noise_seed, s->frames,
                       s->trim_frames, idx, offset, seed, frames, trim);
                ok = 0;
            }
        }
        printf("case%-2d d=%-6.2f segments=%-2d target=%-4d total=%-4d %s\n",
               cases, duration, sched.count, sched.target_frames,
               sched.total_frames, ok ? "OK" : "FAIL");
        pass &= ok;
        ++cases;
        lcat_segment_plan_free(&sched);
    }
    fclose(f);
    printf("%s\n", pass && cases == 5 ? "ALL PASS" : "SOME FAIL");
    return pass && cases == 5 ? 0 : 1;
}
