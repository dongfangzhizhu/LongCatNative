/* Minimal SentencePiece Unigram encoder for the UMT5-XXL tokenizer embedded
 * as the `spiece_model` tensor in ComfyUI's text encoder safetensors.
 *
 * No Python, no sentencepiece library, no external tokenizer.json: the
 * protobuf is parsed directly from the model bytes.
 */
#ifndef LCAT_SPIECE_H
#define LCAT_SPIECE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lcat_spiece lcat_spiece;

int  lcat_spiece_load(const uint8_t *proto, size_t bytes,
                      lcat_spiece **out, char *error, size_t error_size);
void lcat_spiece_free(lcat_spiece *tok);

/* Encode into `ids[0..max_len)` with right padding to max_len. `mask` is 1
 * for real tokens (including EOS) and 0 for padding. Returns real token count
 * or -1 on error. */
int  lcat_spiece_encode(const lcat_spiece *tok, const char *text,
                        int32_t *ids, uint8_t *mask, int max_len,
                        char *error, size_t error_size);

int  lcat_spiece_unk_id(const lcat_spiece *tok);
int  lcat_spiece_eos_id(const lcat_spiece *tok);
int  lcat_spiece_pad_id(const lcat_spiece *tok);
int  lcat_spiece_vocab_size(const lcat_spiece *tok);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_SPIECE_H */
