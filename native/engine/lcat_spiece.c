/* SentencePiece Unigram encoder extracted from the spiece_model protobuf.
 * Viterbi/metaspace logic follows the audited h3_wan22_tokenizer.c port
 * (MIT) that was validated against transformers/tokenizers for WanGP/UMT5.
 */
#include "lcat_spiece.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LCAT_UNIGRAM_UNK_PENALTY 10.0f

struct lcat_spiece {
    char    **pieces;              /* id-ordered UTF-8 strings */
    float    *scores;
    uint8_t  *types;               /* 1=normal, 2=unknown, 3=control, 4=user */
    uint32_t  count;
    uint32_t  max_piece_length;
    float     min_score;           /* min over normal pieces only */

    char     **added;              /* raw-text special tokens */
    uint32_t  *added_lengths;
    int32_t   *added_ids;
    uint32_t   added_count;

    int32_t unk_id, eos_id, pad_id;

    uint32_t *table;               /* normal piece bytes -> id + 1 */
    uint32_t  table_mask;
};

static void tok_fail(char *error, size_t error_size, const char *fmt, ...) {
    if (!error || !error_size) return;
    va_list args; va_start(args, fmt);
    vsnprintf(error, error_size, fmt, args);
    va_end(args);
}

static uint64_t tok_hash(const char *bytes, uint32_t length) {
    uint64_t hash = 1469598103934665603ULL;
    for (uint32_t i = 0; i < length; ++i) {
        hash ^= (unsigned char)bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static char *tok_dup(const char *bytes, uint32_t length) {
    char *p = (char *)malloc((size_t)length + 1);
    if (!p) return NULL;
    memcpy(p, bytes, length); p[length] = 0;
    return p;
}

static int pb_varint(const uint8_t *d, size_t n, size_t *pos, uint64_t *out) {
    uint64_t value = 0;
    int shift = 0;
    while (*pos < n && shift < 64) {
        uint8_t b = d[(*pos)++];
        value |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) { *out = value; return 1; }
        shift += 7;
    }
    return 0;
}

static int pb_skip(const uint8_t *d, size_t n, size_t *pos, int wire) {
    uint64_t tmp;
    if (wire == 0) return pb_varint(d, n, pos, &tmp);
    if (wire == 1) { if (*pos + 8 > n) return 0; *pos += 8; return 1; }
    if (wire == 2) {
        if (!pb_varint(d, n, pos, &tmp) || *pos + tmp > n) return 0;
        *pos += (size_t)tmp; return 1;
    }
    if (wire == 5) { if (*pos + 4 > n) return 0; *pos += 4; return 1; }
    return 0;
}

static int parse_piece_message(const uint8_t *d, size_t n,
                               char **piece, uint32_t *piece_len,
                               float *score, uint8_t *type) {
    size_t pos = 0;
    *piece = NULL; *piece_len = 0; *score = 0.0f; *type = 1;
    while (pos < n) {
        uint64_t key = 0;
        if (!pb_varint(d, n, &pos, &key)) return 0;
        int field = (int)(key >> 3), wire = (int)(key & 7);
        if (field == 1 && wire == 2) {
            uint64_t len = 0;
            if (!pb_varint(d, n, &pos, &len) || pos + len > n) return 0;
            *piece = tok_dup((const char *)d + pos, (uint32_t)len);
            *piece_len = (uint32_t)len;
            if (!*piece) return 0;
            pos += (size_t)len;
        } else if (field == 2 && wire == 5) {
            if (pos + 4 > n) return 0;
            uint32_t bits;
            memcpy(&bits, d + pos, 4);
            memcpy(score, &bits, 4);
            pos += 4;
        } else if (field == 3 && wire == 0) {
            uint64_t v = 0;
            if (!pb_varint(d, n, &pos, &v)) return 0;
            *type = (uint8_t)v;
        } else if (!pb_skip(d, n, &pos, wire)) {
            return 0;
        }
    }
    return *piece != NULL;
}

int lcat_spiece_load(const uint8_t *proto, size_t bytes,
                     lcat_spiece **out, char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    *out = NULL;
    if (!proto || !bytes) { tok_fail(error, error_size, "empty spiece_model"); return 0; }

    lcat_spiece *tok = (lcat_spiece *)calloc(1, sizeof(*tok));
    if (!tok) { tok_fail(error, error_size, "out of memory"); return 0; }

    size_t pos = 0, count = 0, capacity = 0;
    while (pos < bytes) {
        uint64_t key = 0;
        if (!pb_varint(proto, bytes, &pos, &key)) goto fail_format;
        int field = (int)(key >> 3), wire = (int)(key & 7);
        if (field == 1 && wire == 2) {
            uint64_t len = 0;
            if (!pb_varint(proto, bytes, &pos, &len) || pos + len > bytes) goto fail_format;
            if (count == capacity) {
                capacity = capacity ? capacity * 2 : 1024;
                char **p1 = (char **)realloc(tok->pieces, capacity * sizeof(char *));
                float *p2 = (float *)realloc(tok->scores, capacity * sizeof(float));
                uint8_t *p3 = (uint8_t *)realloc(tok->types, capacity);
                if (!p1 || !p2 || !p3) { free(p1); free(p2); free(p3); goto fail_oom; }
                tok->pieces = p1; tok->scores = p2; tok->types = p3;
            }
            char *piece = NULL; uint32_t plen = 0; float score = 0.0f; uint8_t type = 1;
            if (!parse_piece_message(proto + pos, (size_t)len, &piece, &plen, &score, &type)) goto fail_format;
            tok->pieces[count] = piece;
            tok->scores[count] = score;
            tok->types[count] = type;
            count++;
            pos += (size_t)len;
        } else if (!pb_skip(proto, bytes, &pos, wire)) {
            goto fail_format;
        }
    }
    if (!count) goto fail_format;
    tok->count = (uint32_t)count;

    tok->unk_id = tok->eos_id = tok->pad_id = -1;
    for (uint32_t i = 0; i < tok->count; ++i) {
        if (!strcmp(tok->pieces[i], "<unk>")) tok->unk_id = (int32_t)i;
        if (!strcmp(tok->pieces[i], "</s>")) tok->eos_id = (int32_t)i;
        if (!strcmp(tok->pieces[i], "<pad>")) tok->pad_id = (int32_t)i;
    }
    if (tok->unk_id < 0 || tok->eos_id < 0 || tok->pad_id < 0) goto fail_format;

    /* Added tokens: control/unknown/user-defined pieces are matched on raw
     * text before the Unigram walk, just like tokenizer.json added_tokens. */
    tok->added_count = 0;
    for (uint32_t i = 0; i < tok->count; ++i) {
        if (tok->types[i] == 1) continue;
        tok->added_count++;
    }
    tok->added = (char **)calloc(tok->added_count ? tok->added_count : 1, sizeof(char *));
    tok->added_lengths = (uint32_t *)calloc(tok->added_count ? tok->added_count : 1, sizeof(uint32_t));
    tok->added_ids = (int32_t *)calloc(tok->added_count ? tok->added_count : 1, sizeof(int32_t));
    if (!tok->added || !tok->added_lengths || !tok->added_ids) goto fail_oom;
    uint32_t ai = 0;
    for (uint32_t i = 0; i < tok->count; ++i) {
        if (tok->types[i] == 1) continue;
        size_t len = strlen(tok->pieces[i]);
        tok->added[ai] = tok_dup(tok->pieces[i], (uint32_t)len);
        tok->added_lengths[ai] = (uint32_t)len;
        tok->added_ids[ai] = (int32_t)i;
        ai++;
    }

    /* Hash only normal pieces; specials go through raw-text matching. */
    uint32_t table_size = 1;
    while (table_size < tok->count * 2) table_size <<= 1;
    tok->table = (uint32_t *)calloc(table_size, sizeof(uint32_t));
    tok->table_mask = table_size - 1;
    if (!tok->table) goto fail_oom;
    tok->min_score = INFINITY;
    for (uint32_t i = 0; i < tok->count; ++i) {
        if (tok->types[i] != 1) continue;
        uint32_t length = (uint32_t)strlen(tok->pieces[i]);
        if (length > tok->max_piece_length) tok->max_piece_length = length;
        if (tok->scores[i] < tok->min_score) tok->min_score = tok->scores[i];
        uint32_t slot = (uint32_t)tok_hash(tok->pieces[i], length) & tok->table_mask;
        while (tok->table[slot]) slot = (slot + 1) & tok->table_mask;
        tok->table[slot] = i + 1;
    }
    if (!isfinite(tok->min_score)) tok->min_score = -10.0f;

    *out = tok;
    return 1;

fail_oom:
    tok_fail(error, error_size, "out of memory loading spiece_model");
    lcat_spiece_free(tok);
    return 0;
fail_format:
    tok_fail(error, error_size, "invalid SentencePiece protobuf");
    lcat_spiece_free(tok);
    return 0;
}

void lcat_spiece_free(lcat_spiece *tok) {
    if (!tok) return;
    for (uint32_t i = 0; i < tok->count; ++i) free(tok->pieces[i]);
    free(tok->pieces); free(tok->scores); free(tok->types);
    for (uint32_t i = 0; i < tok->added_count; ++i) free(tok->added[i]);
    free(tok->added); free(tok->added_lengths); free(tok->added_ids);
    free(tok->table);
    free(tok);
}

/* Python `\s`: ASCII controls, Unicode separators and line separators.
 * WanGP builds UMT5 with clean="whitespace" (no ftfy/fullwidth fold). */
static int tok_is_space(uint32_t cp) {
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0d)) return 1;
    if (cp == 0x85 || cp == 0xa0 || cp == 0x1680) return 1;
    if (cp >= 0x2000 && cp <= 0x200a) return 1;
    if (cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000) return 1;
    return 0;
}

static uint32_t tok_next_codepoint(const char *cursor, uint32_t *width, uint32_t *cp) {
    unsigned char lead = (unsigned char)cursor[0];
    uint32_t want = lead < 0x80 ? 1
                  : (lead & 0xe0) == 0xc0 ? 2
                  : (lead & 0xf0) == 0xe0 ? 3
                  : (lead & 0xf8) == 0xf0 ? 4 : 1;
    *width = want;
    *cp = lead;
    int valid = want == 1;
    if (want > 1) {
        *cp = lead & (0x7f >> (want - 1));
        valid = 1;
        for (uint32_t i = 1; i < want; ++i) {
            unsigned char cont = (unsigned char)cursor[i];
            if ((cont & 0xc0) != 0x80) { valid = 0; break; }
            *cp = (*cp << 6) | (cont & 0x3f);
        }
    }
    if (!valid) { *width = 1; *cp = (unsigned char)cursor[0]; }
    return *cp;
}

static uint32_t tok_whitespace_clean(const char *text, char *out) {
    uint32_t o = 0;
    const char *cur = text;
    while (*cur) {
        uint32_t width, cp;
        tok_next_codepoint(cur, &width, &cp);
        if (tok_is_space(cp)) {
            while (*cur) {
                uint32_t w2, c2;
                tok_next_codepoint(cur, &w2, &c2);
                if (!tok_is_space(c2)) break;
                cur += w2;
            }
            out[o++] = ' ';
        } else {
            memcpy(out + o, cur, width);
            o += width;
            cur += width;
        }
    }
    while (o && out[o - 1] == ' ') o--;
    uint32_t start = 0;
    while (start < o && out[start] == ' ') start++;
    if (start) memmove(out, out + start, o - start);
    o -= start;
    out[o] = 0;
    return o;
}

static uint32_t tok_char_length(const char *text, uint32_t remaining) {
    uint32_t width, cp;
    tok_next_codepoint(text, &width, &cp);
    return width <= remaining ? width : remaining ? remaining : 1;
}

static int tok_viterbi(const lcat_spiece *tok, const char *segment, uint32_t length,
                       int32_t *ids, uint32_t *id_count,
                       char *error, size_t error_size) {
    double *best = (double *)malloc(((size_t)length + 1) * sizeof(double));
    uint32_t *back_id = (uint32_t *)malloc((size_t)length * sizeof(uint32_t));
    uint32_t *back_len = (uint32_t *)malloc((size_t)length * sizeof(uint32_t));
    if (!best || !back_id || !back_len) {
        free(best); free(back_id); free(back_len);
        tok_fail(error, error_size, "cannot allocate viterbi buffers");
        return 0;
    }
    for (uint32_t i = 0; i <= length; ++i) best[i] = -INFINITY;
    best[0] = 0.0;
    float unk_score = tok->min_score - LCAT_UNIGRAM_UNK_PENALTY;

    for (uint32_t start = 0; start < length; ++start) {
        if (best[start] == -INFINITY) continue;
        uint32_t limit = length - start;
        if (limit > tok->max_piece_length) limit = tok->max_piece_length;
        int matched = 0;
        uint64_t hash = 1469598103934665603ULL;
        for (uint32_t span = 1; span <= limit; ++span) {
            hash ^= (unsigned char)segment[start + span - 1];
            hash *= 1099511628211ULL;
            uint32_t slot = (uint32_t)hash & tok->table_mask;
            while (tok->table[slot]) {
                uint32_t index = tok->table[slot] - 1;
                if ((uint32_t)strlen(tok->pieces[index]) == span &&
                    memcmp(tok->pieces[index], segment + start, span) == 0) {
                    matched = 1;
                    double candidate = best[start] + (double)tok->scores[index];
                    if (best[start + span] == -INFINITY || candidate > best[start + span]) {
                        best[start + span] = candidate;
                        back_id[start + span - 1] = index;
                        back_len[start + span - 1] = span;
                    }
                    break;
                }
                slot = (slot + 1) & tok->table_mask;
            }
        }
        if (!matched) {
            uint32_t clen = tok_char_length(segment + start, length - start);
            double candidate = best[start] + (double)unk_score;
            if (best[start + clen] == -INFINITY || candidate > best[start + clen]) {
                best[start + clen] = candidate;
                back_id[start + clen - 1] = UINT32_MAX;
                back_len[start + clen - 1] = clen;
            }
        }
    }
    if (best[length] == -INFINITY) {
        free(best); free(back_id); free(back_len);
        *id_count = 0;
        return 1;
    }
    uint32_t count = 0, end = length;
    while (end > 0) { end -= back_len[end - 1]; count++; }
    if (count > *id_count) {
        free(best); free(back_id); free(back_len);
        tok_fail(error, error_size, "viterbi needs %u ids", count);
        return 0;
    }
    uint32_t write = count; end = length;
    while (end > 0) {
        uint32_t span = back_len[end - 1], id = back_id[end - 1];
        ids[--write] = id == UINT32_MAX ? tok->unk_id : (int32_t)id;
        end -= span;
    }
    free(best); free(back_id); free(back_len);
    *id_count = count;
    return 1;
}

int lcat_spiece_encode(const lcat_spiece *tok, const char *text,
                       int32_t *ids, uint8_t *mask, int max_len,
                       char *error, size_t error_size) {
    if (error && error_size) error[0] = 0;
    if (!tok || !text || !ids || !mask || max_len < 2) {
        tok_fail(error, error_size, "spiece_encode: bad arguments");
        return -1;
    }
    size_t raw_len = strlen(text);
    char *clean = (char *)malloc(raw_len * 4 + 8);
    char *segment = (char *)malloc(raw_len * 3 + 8);
    int32_t *content = (int32_t *)malloc(((size_t)max_len + 8) * sizeof(int32_t));
    int32_t *piece_ids = (int32_t *)malloc(((size_t)max_len + 8) * sizeof(int32_t));
    if (!clean || !segment || !content || !piece_ids) {
        free(clean); free(segment); free(content); free(piece_ids);
        tok_fail(error, error_size, "cannot allocate encode buffers");
        return -1;
    }
    uint32_t clean_len = tok_whitespace_clean(text, clean);
    uint32_t content_count = 0, cursor = 0;
    static const char prefix[] = "\xe2\x96\x81";

    while (cursor < clean_len && content_count < (uint32_t)max_len) {
        int32_t matched_id = -1;
        uint32_t matched_len = 0;
        for (uint32_t i = 0; i < tok->added_count; ++i) {
            uint32_t len = tok->added_lengths[i];
            if (len > matched_len && cursor + len <= clean_len &&
                memcmp(clean + cursor, tok->added[i], len) == 0) {
                matched_id = tok->added_ids[i]; matched_len = len;
            }
        }
        if (matched_id >= 0) {
            content[content_count++] = matched_id;
            cursor += matched_len;
            continue;
        }
        uint32_t seg_start = cursor, seg_end = cursor;
        while (seg_end < clean_len) {
            int is_added = 0;
            for (uint32_t i = 0; i < tok->added_count; ++i) {
                uint32_t len = tok->added_lengths[i];
                if (seg_end + len <= clean_len &&
                    memcmp(clean + seg_end, tok->added[i], len) == 0) { is_added = 1; break; }
            }
            if (is_added) break;
            seg_end++;
        }
        cursor = seg_end;

        uint32_t w = 0;
        for (uint32_t i = seg_start; i < seg_end; ++i) {
            if (clean[i] == ' ') { memcpy(segment + w, prefix, 3); w += 3; }
            else segment[w++] = clean[i];
        }
        segment[w] = 0;
        if (!w) continue;
        if (memcmp(segment, prefix, 3) != 0) {
            memmove(segment + 3, segment, w);
            memcpy(segment, prefix, 3);
            w += 3;
        }

        uint32_t chunk_start = 0, pos = 0;
        while (pos < w && content_count < (uint32_t)max_len) {
            if (pos > 0 && memcmp(segment + pos, prefix, 3) == 0) {
                uint32_t len = pos - chunk_start;
                if (len) {
                    uint32_t capacity = (uint32_t)max_len - content_count;
                    uint32_t pc = capacity;
                    if (!tok_viterbi(tok, segment + chunk_start, len, piece_ids, &pc, error, error_size)) {
                        free(clean); free(segment); free(content); free(piece_ids);
                        return -1;
                    }
                    if (pc > capacity) pc = capacity;
                    memcpy(content + content_count, piece_ids, (size_t)pc * sizeof(int32_t));
                    content_count += pc;
                }
                chunk_start = pos; pos += 3;
            } else pos++;
        }
        uint32_t len = w - chunk_start;
        if (len && content_count < (uint32_t)max_len) {
            uint32_t capacity = (uint32_t)max_len - content_count;
            uint32_t pc = capacity;
            if (!tok_viterbi(tok, segment + chunk_start, len, piece_ids, &pc, error, error_size)) {
                free(clean); free(segment); free(content); free(piece_ids);
                return -1;
            }
            if (pc > capacity) pc = capacity;
            memcpy(content + content_count, piece_ids, (size_t)pc * sizeof(int32_t));
            content_count += pc;
        }
    }
    free(clean); free(segment); free(piece_ids);

    if (content_count >= (uint32_t)max_len) content_count = (uint32_t)max_len - 1;
    content[content_count++] = tok->eos_id;
    for (int i = 0; i < max_len; ++i) {
        if (i < (int)content_count) { ids[i] = content[i]; mask[i] = 1; }
        else { ids[i] = tok->pad_id; mask[i] = 0; }
    }
    free(content);
    return (int)content_count;
}

int lcat_spiece_unk_id(const lcat_spiece *tok) { return tok ? tok->unk_id : -1; }
int lcat_spiece_eos_id(const lcat_spiece *tok) { return tok ? tok->eos_id : -1; }
int lcat_spiece_pad_id(const lcat_spiece *tok) { return tok ? tok->pad_id : -1; }
int lcat_spiece_vocab_size(const lcat_spiece *tok) { return tok ? (int)tok->count : 0; }
