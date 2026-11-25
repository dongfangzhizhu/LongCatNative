/* M2a: verify the native SentencePiece encoder against sentencepiece 0.2.0
 * reference IDs produced from the exact spiece_model bytes in the UMT5-XXL
 * safetensors file. No Python is needed at test/run time. */
#include "lcat_spiece.h"
#include "lcat_tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static void check(int ok, const char *what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) failures++;
}

static void check_ids(const lcat_spiece *tok, const char *text,
                      const int *expected, int count) {
    int32_t ids[512];
    uint8_t mask[512];
    char err[512];
    int n = lcat_spiece_encode(tok, text, ids, mask, 512, err, sizeof(err));
    printf("  text: %s\n  ids :", text);
    for (int i = 0; i < n && i < 24; ++i) printf(" %d", ids[i]);
    if (n > 24) printf(" ...");
    printf("\n");
    if (n != count) { printf("  got %d ids, expected %d: %s\n", n, count, err); check(0, "token count"); return; }
    int same = 1;
    for (int i = 0; i < count; ++i) if (ids[i] != expected[i]) same = 0;
    check(same, "token IDs match SentencePiece reference");
    int mask_ok = 1;
    for (int i = 0; i < count; ++i) if (!mask[i]) mask_ok = 0;
    for (int i = count; i < 512; ++i) if (mask[i] || ids[i] != 0) mask_ok = 0;
    check(mask_ok, "EOS included, right padding is 0 with mask=0");
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "C:/AI_Models/LongCat/text_encoders/umt5_xxl_int8_convrot.safetensors";
    printf("lcatrt M2a tokenizer test: %s\n\n", path);

    char err[512];
    lcat_st_header h;
    if (!lcat_st_open(path, &h, err, sizeof(err))) {
        printf("SKIP: %s\n", err);
        return 0;
    }
    uint8_t *proto = NULL; size_t proto_bytes = 0;
    if (!lcat_st_read_bytes(&h, "spiece_model", &proto, &proto_bytes, err, sizeof(err))) {
        printf("FAIL: %s\n", err); lcat_st_close(&h); return 1;
    }
    printf("  spiece_model: %zu bytes, vocab tensors: %zu\n", proto_bytes, h.tensor_count);

    lcat_spiece *tok = NULL;
    int ok = lcat_spiece_load(proto, proto_bytes, &tok, err, sizeof(err));
    check(ok, "parse spiece_model protobuf");
    if (!ok) { printf("  %s\n", err); free(proto); lcat_st_close(&h); return 1; }
    check(lcat_spiece_vocab_size(tok) == 256000, "vocab size 256000");
    check(lcat_spiece_pad_id(tok) == 0 && lcat_spiece_eos_id(tok) == 1 &&
          lcat_spiece_unk_id(tok) == 3, "pad/eos/unk ids are 0/1/3");

    static const int english[] = {
        289, 71318, 439, 27502, 301, 289, 4062, 27444, 275, 17443, 8378, 76320, 1
    };
    static const int chinese[] = {
        273, 858, 2110, 36573, 11999, 1838, 9634, 9172, 208592, 431, 4181,
        3346, 869, 10759, 5771, 356, 31111, 2006, 2380, 11616, 1
    };
    check_ids(tok, "a smiling woman in a red dress, cinematic lighting",
              english, (int)(sizeof(english) / sizeof(english[0])));
    /* U+ escapes keep the source valid under MSVC's codepage-936 build. */
    check_ids(tok, "\xE4\xB8\x80\xE4\xBD\x8D\xE7\xA9\xBF\xE7\xBA\xA2\xE8\x89\xB2\xE8\xBF\x9E\xE8\xA1\xA3\xE8\xA3\x99\xE7\x9A\x84\xE5\xA5\xB3\xE5\xA3\xAB\xE5\x9C\xA8\xE5\xBE\xAE\xE7\xAC\x91\xEF\xBC\x8C\xE7\x94\xB5\xE5\xBD\xB1\xE6\x84\x9F\xE5\x85\x89\xE7\x85\xA7",
              chinese, (int)(sizeof(chinese) / sizeof(chinese[0])));

    lcat_spiece_free(tok);
    free(proto);
    lcat_st_close(&h);
    printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
