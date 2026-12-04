"""Generate the res_multistep references for lcat_j2_test / lcat_j3_test.

The fixtures in work/j2 (OPSD stage) and work/j3 (DMD stage) pin the *Euler*
half of lcat_sample_opsd4 / lcat_sample_dmd4: they were produced from the
reference sampler when the native engine only had first-order Euler, so
out_ref.bin must keep matching lcat_sample_euler exactly.

lcat_sample_res_multistep is a second-order update, so it cannot match those
files.  This script produces the second reference, out_ref_ms.bin, by running
ComfyUI's own comfy/k_diffusion/sampling.py:1462 res_multistep() on the same
inputs with the same velocity callback the C tests use:

    v(x, sigma) = 0.25 * x + 0.01 * sigma

and the same wrapper the engine applies around the sampler:

    OPSD (--stage opsd, add_noise=1)
        x0 = sigmas[0] * noise + (1 - sigmas[0]) * latent   (noise_scaling)
        sigmas = sigmas1.bin
    DMD  (--stage dmd, add_noise=0)
        x0 = (1 - sigmas[0]) * latent
        sigmas = sigmas2.bin  (== the last five of the nine `simple` sigmas,
                               which work/j1/sigmas.bin already pins)
    x  = res_multistep(model, x0, sigmas, eta=0)
    x /= (1 - sigmas[-1])                                   (inverse_noise_scaling)

Run it with the ComfyUI venv:

    venv_cu130/Scripts/python.exe native/tests/tools/gen_j2_multistep_ref.py \
        --comfy D:/AI/ComfyUI_LongCat-Video-Avatar/ComfyUI --stage opsd \
        --data work/j2
    ... --stage dmd --data work/j3
"""

import argparse
import os
import struct
import sys


def read_f32(path):
    with open(path, "rb") as f:
        raw = f.read()
    return list(struct.unpack("<%df" % (len(raw) // 4), raw))


def write_f32(path, values):
    with open(path, "wb") as f:
        f.write(struct.pack("<%df" % len(values), *values))


class _ModelSampling:
    noise_scale = 1.0


class _ModelObject:
    def get_model_object(self, name):
        assert name == "model_sampling", name
        return _ModelSampling()


class _ModelPatcher:
    def get_model_object(self, name):
        return _ModelObject().get_model_object(name)


class _InnerModel:
    model_patcher = _ModelPatcher()


class StubModel:
    """Flow-matching stub.

    The C test's predict() returns the *velocity* v = 0.25*x + 0.01*sigma.
    A k-diffusion model returns the *denoised* estimate instead, and
    to_d(x, sigma, denoised) = (x - denoised)/sigma must reproduce that v, so
    the stub has to return x0 = x - sigma*v.
    """

    inner_model = _InnerModel()

    def __call__(self, x, sigma, **kwargs):
        v = 0.25 * x + 0.01 * sigma
        return x - sigma * v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True, help="ComfyUI root (holds comfy/)")
    ap.add_argument("--data", required=True, help="dir with noise/latent/sigmas .bin")
    ap.add_argument("--stage", choices=["opsd", "dmd"], default="opsd",
                    help="opsd: add_noise=1, sigmas1.bin; dmd: add_noise=0, "
                         "sigmas2.bin")
    args = ap.parse_args()

    sys.path.insert(0, args.comfy)
    import torch  # noqa: E402
    from comfy.k_diffusion.sampling import res_multistep  # noqa: E402

    sigma_file = "sigmas1.bin" if args.stage == "opsd" else "sigmas2.bin"
    latent = torch.tensor(read_f32(os.path.join(args.data, "latent.bin")),
                          dtype=torch.float32)
    sigmas = torch.tensor(read_f32(os.path.join(args.data, sigma_file)),
                          dtype=torch.float32)

    if args.stage == "opsd":
        noise = torch.tensor(read_f32(os.path.join(args.data, "noise.bin")),
                             dtype=torch.float32)
        x = sigmas[0] * noise + (1.0 - sigmas[0]) * latent
    else:
        x = (1.0 - sigmas[0]) * latent
    x = res_multistep(StubModel(), x, sigmas, eta=0.0)
    x = x / (1.0 - sigmas[-1])

    out = os.path.join(args.data, "out_ref_ms.bin")
    write_f32(out, [float(v) for v in x])
    print("wrote", out)
    print("values", [round(float(v), 6) for v in x])


if __name__ == "__main__":
    main()
