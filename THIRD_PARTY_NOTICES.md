# Third-party notices

## cJSON (`native/third_party/cJSON.c/.h`)

MIT License. Vendored from `h3-dotnet-runtime/native/engine/third_party/`,
originally [Dave Gamble's cJSON](https://github.com/DaveGamble/cJSON).

## ConvRot dequantisation algorithm (`native/engine/lcat_tensor.c`)

The INT8 ConvRot reader and the 256-point regular Hadamard butterfly in
`lcat_tensor.c` are a clean-room reimplementation of the algorithm in
`h3_safetensors.c` (`h3_convrot_hadamard_256`, `h3_convrot_dequantize`) from
[h3-spark.c](https://github.com/alexhegit/h3-spark.c) (MIT), vendored in
`h3-dotnet-runtime/native/engine/`. The algorithm is the generic ComfyUI /
WanGP `int8_convrot` weight format (per-row F32 `weight_scale` sidecar,
256-column Hadamard, scale × 1/16), not h3-specific.

## Reference projects

- Architecture pattern: `h3-dotnet-runtime` (Apache-2.0)
- Functional parity target: `ComfyUI_LongCat-Video-Avatar`

Model weights are not included and remain subject to their upstream licenses.
