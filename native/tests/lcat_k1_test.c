/* K1: native Wan2.1 VAE probe must match the ComfyUI-derived contract. */
#include "lcat_vae.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t tensor_count;
    uint32_t bf16_tensors;
    uint32_t z_dim;
    uint32_t latent_channels;
    uint32_t dim;
    uint32_t image_channels;
    uint32_t conv_out_channels;
    uint32_t upscale_temporal;
    uint32_t upscale_spatial;
    uint32_t wan22_layout;
} expected_info;

static int read_expected(const char *path, expected_info *e) {
    FILE *f = fopen(path, "r");
    char line[256], key[64];
    unsigned value;
    int version = 0, have_version = 0;

    if (!f) { printf("MISSING %s\n", path); return 0; }
    memset(e, 0, sizeof(*e));
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "K1_VAE %d", &version) == 1) {
            have_version = 1;
            continue;
        }
        if (sscanf(line, " %63s", key) != 1) continue;
        if (!strcmp(key, "dim_mult") || !strcmp(key, "temperal_downsample")) {
            unsigned a, b, c;
            if (sscanf(line, " %63s %u %u %u", key, &a, &b, &c) != 4) {
                fclose(f);
                return 0;
            }
            continue;
        }
        if (sscanf(line, " %63s %u", key, &value) != 2) continue;
        if (!strcmp(key, "tensor_count")) e->tensor_count = value;
        else if (!strcmp(key, "bf16_tensors")) e->bf16_tensors = value;
        else if (!strcmp(key, "z_dim")) e->z_dim = value;
        else if (!strcmp(key, "latent_channels")) e->latent_channels = value;
        else if (!strcmp(key, "dim")) e->dim = value;
        else if (!strcmp(key, "image_channels")) e->image_channels = value;
        else if (!strcmp(key, "conv_out_channels")) e->conv_out_channels = value;
        else if (!strcmp(key, "upscale_temporal")) e->upscale_temporal = value;
        else if (!strcmp(key, "upscale_spatial")) e->upscale_spatial = value;
        else if (!strcmp(key, "wan22_layout")) e->wan22_layout = value;
    }
    fclose(f);
    return have_version && version == 1;
}

#define CHECK(field) do {                                                   \
    int ok_ = got.field == want.field;                                      \
    printf("%-20s got=%u want=%u %s\n", #field, (unsigned)got.field,       \
           (unsigned)want.field, ok_ ? "OK" : "FAIL");                     \
    pass &= ok_;                                                            \
} while (0)

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *ref = getenv("LCAT_K1_REF");
    const char *vae = getenv("LCAT_VAE_PATH");
    if (!ref || !*ref) ref = "D:/AI/convert/digitalhuman/work/k1/vae_info.txt";
    if (!vae || !*vae) vae = "C:/AI_Models/LongCat/vae/wan_2.1_vae.safetensors";

    expected_info want;
    if (!read_expected(ref, &want)) return 1;

    char error[512] = {0};
    lcat_vae_info got;
    if (!lcat_vae_probe(vae, &got, error, sizeof(error))) {
        printf("probe failed: %s\n", error);
        return 1;
    }

    int pass = 1;
    printf("K1 VAE path: %s\n", vae);
    CHECK(tensor_count);
    CHECK(bf16_tensors);
    CHECK(z_dim);
    CHECK(latent_channels);
    CHECK(dim);
    CHECK(image_channels);
    CHECK(conv_out_channels);
    CHECK(upscale_temporal);
    CHECK(upscale_spatial);
    CHECK(wan22_layout);

    error[0] = 0;
    if (lcat_vae_probe("C:/definitely/missing/vae.safetensors",
                       &got, error, sizeof(error))) {
        printf("missing path should fail FAIL\n");
        pass = 0;
    } else {
        printf("missing path should fail OK (%s)\n", error);
    }

    printf("%s\n", pass ? "ALL PASS" : "SOME FAIL");
    return pass ? 0 : 1;
}
