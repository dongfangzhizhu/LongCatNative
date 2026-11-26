/* L5c: native side of MuseTalk's face-preprocessing boundary and blending.
 *
 * The 68-point landmark detector, BiSeNet jaw mask and SD-VAE encoder stay
 * outside the Python-free runtime (work/reference_l5c.py produces the cache),
 * just like SAM3 masks in L4.  This module validates and consumes that cache,
 * then reproduces musetalk_fast.py's face resize + mask paste so mode 4 can
 * emit a real MP4 without any Python dependency.
 */
#ifndef LCAT_FACE_BLEND_H
#define LCAT_FACE_BLEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LCAT_FACE_LATENT_CHANNELS 8
#define LCAT_FACE_LATENT_SIZE     32
#define LCAT_FACE_CROP_PIXELS     256
#define LCAT_FACE_CACHE_MAGIC     "LCFACE1\0"
#define LCAT_FACE_CACHE_VERSION   1

typedef struct {
    int      width, height;
    int      fps_x1000;      /* 25000 = 25 fps */
    int      frames;
    int      extra_margin;
    int      parsing_mode;   /* 0=jaw, 1=raw, 2=cheek */
    float   *latents;        /* [frames,8,32,32] F32, already VAE-scaled */
    int     *boxes;          /* [frames,4] x1,y1,x2,y2 (image coords) */
    int     *crop_boxes;     /* [frames,4] cx1,cy1,cx2,cy2 */
    uint8_t *masks;          /* packed per-frame mask bytes */
    int     *mask_offsets;   /* [frames] into masks */
    int     *mask_w, *mask_h;/* [frames] */
} lcat_face_cache;

/* Read and fully validate a version-1 LCFACE1 cache. */
int  lcat_face_cache_load(const char *path, lcat_face_cache *out,
                          char *error, size_t error_size);
void lcat_face_cache_free(lcat_face_cache *c);

/* Separable Lanczos4 resize of planar RGB24 [3,sw,sh] -> [3,dw,dh].
 * Matches cv2.INTER_LANCZOS4 (4-lobe sinc, antialiased on downscale,
 * BORDER_REFLECT_101) closely enough for byte-level blending checks. */
int  lcat_face_resize_lanczos4(const uint8_t *src, int sw, int sh,
                               uint8_t *dst, int dw, int dh);

/* Paste a 256x256 generated face into `body` with the external jaw mask.
 * body/face/out are planar RGB24: [3,width,height] and [3,256,256].
 * box/crop are the per-frame records from the cache, mask is mask_w*mask_h
 * bytes in crop-box coordinates. Mirrors get_image_blending() exactly:
 *   face_large = body.crop(crop)
 *   face_large.paste(face_resized, box - crop origin)
 *   body.paste(face_large, crop origin, mask)
 */
int  lcat_face_blend(const uint8_t *body, int width, int height,
                     const uint8_t *face,
                     const int box[4], const int crop[4],
                     const uint8_t *mask, int mask_w, int mask_h,
                     uint8_t *out, char *error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif /* LCAT_FACE_BLEND_H */
