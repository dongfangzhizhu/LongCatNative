/* torch.randn-compatible CPU noise.
 *
 * ComfyUI seeds every run with `comfy.sample.prepare_noise`, which is
 *     torch.randn(shape, dtype=torch.float32, generator=torch.manual_seed(seed),
 *                 device="cpu").to(dtype)
 * (ComfyUI/comfy/sample.py:9).  On the CPU torch uses two different paths:
 * `normal_fill_AVX2` for a contiguous float32 tensor of 16+ elements (draw
 * uniforms, then Box-Muller 16 at a time with its own Cephes log/sincos) and a
 * scalar `normal_distribution<double>` for anything smaller
 * (torch/include/ATen/native/cpu/DistributionTemplates.h:231).  Both are
 * reproduced here bit for bit; that is what makes "same seed" mean "same
 * video" across the two engines, and without it a same-seed A/B compares two
 * unrelated trajectories.
 */
#ifndef LCAT_RNG_H
#define LCAT_RNG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fill `dst[0..n)` with torch.randn(float32, generator=manual_seed(seed)).
 * Element order matches a contiguous CPU tensor, so a [C,T,H,W] latent is
 * filled in exactly the order ComfyUI fills [1,C,T,H,W]. */
int lcat_torch_randn(float *dst, size_t n, uint64_t seed);

#ifdef __cplusplus
}
#endif

#endif /* LCAT_RNG_H */
