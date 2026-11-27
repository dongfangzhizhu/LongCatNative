# 原生推理内核移植清单

`lcat_engine.h` 定义了完整的算子契约。下表列出从"骨架"到"完全 Python-free 出片"
必须实现的算子，按依赖顺序排列。每一项都标注了参考的 Python 实现，可直接对照移植。

> **状态更新**：下表是最初的移植清单，所列算子现已全部落地并接入四模式真实出片；
> 逐任务交付与验证记录见 `plan.md`，验收清单见 `docs/RELEASE_NOTES.md`。
> 仍未收敛的是 UMT5 完整 24 层数值对齐（G6b）与编码性能（G8），不是缺失算子。
> **2026-11-27 更新**：G6b 已收敛（最终 embedding cosine 0.999999989、24 层逐层
> 1.000000000），G8 编码性能已优化至 5.17 s；上句所述两项缺口均已关闭。

## 基础算子（`native/engine/`）

| 算子 | 契约 | 参考实现 | 说明 |
|---|---|---|---|
| `safetensors_tensor` | `lcat_engine.h` | `comfy/safetensors.py` | 头部解析已完成；补 mmap + dtype/shape → `lcat_tensor` |
| `matmul_int8_convrot` | 同上 | `comfy/quant_ops.py` | INT8 convrot 反量化 + GEMM；CUDA core/tensor core |
| `rmsnorm` | 同上 | `comfy/rmsnorm.py` | 融合 kernel |
| `rope` | 同上 | DiT 位置编码 | q/k rotary |
| `flash_attention` | 同上 | `comfy/flash_attn*` | 含 sol_attn 块稀疏变体 |

## 模型组件

| 组件 | 权重 | 参考实现 | 关键点 |
|---|---|---|---|
| UMT5-XXL 文本编码 | `umt5_xxl_int8_convrot.safetensors` (5.3G) | `comfy/text_encoders/umt5` | int8 convrot；输出 cond |
| Whisper large-v3 音频编码 | `whisper_large_v3_encoder_fp16.safetensors` (1.2G) | `comfy/audio_encoders` | 单人/双人音频拼接 |
| Wan 2.1 VAE | `wan_2.1_vae.safetensors` (243M) | `comfy/vae.py` | encode/decode latent↔pixel |
| LongCat 1.6 DiT | `longcat-avatar-1.6_int8_convrot.safetensors` (15.9G) | `comfy/model_longcat.py` | 48 层、13.6B、int8 convrot |

## 采样（8 步蒸馏）

工作流参数（来自 `longcat_avatar_single_speaker.json`）：

- 分段：93 帧/段，overlap 13，净增 80 帧，25 fps
- `BasicScheduler`: simple, steps=8, denoise=1；`SplitSigmas`: step=4
- 阶段 A（OPSD LoRA 0.5）：`SamplerCustom(add_noise=True, cfg=1)` → 4 步
- 阶段 B（DMD LoRA 1.0）：`SamplerCustom(add_noise=False, cfg=1)` → 4 步
- `LoraLoaderBypassModelOnly`：底模常驻，消灭段间重载
- sol_attn：`tau=1.3, token_aug=256, start_percent=0.15, dense_blocks="0,1,46,47", min_tokens=12288`
- 双人：SAM3 按文本掩码分离两人 + 双音频 concat(after)

## MuseTalk 1.5（模式 4）

参考 `musetalk_fast.py`：

1. SD-VAE 编码底片 → latents，MD5 缓存到 `cache/musetalk_base_cache/`
2. 68 点关键点 + BiSeNet jaw 掩码（`resnet18` + `79999_iter.pth`）
3. Whisper 分块：30s 段、audio_fps=50、`[T,10,5,384]→[T,50,384]`
4. FP16 UNet 推理（正播 + 倒播 `range(N-2,0,-1)`）
5. 逐帧 blending + BGR24 → FFmpeg `h264_nvenc -p4 -cq17` 管道

## RealESRGAN 2× 超分（模式 3 / 可选）

参考 `video_sr.py`：`RealESRGAN_x2plus.pth`，scale=2，FP16，batch=8，
`h264_nvenc -p4 -cq18`，音轨 copy。

## 显存约束（来自 project memory 的实测结论）

- 24GB 卡装不下 22.6GB 模型 + 激活；dynamic VRAM 关闭即卡死，必须保留
- 段间主模型 load 实测仅 0.15s（虚拟地址映射），真正开销在首步 page-in 与 VAE decode
- 原生实现应优先保证：DiT 常驻 + VAE 用完即释，避免 DiT(16G)+VAE(9.5G) 同时常驻把卡打满
- 8 步画质下纯采样下限约 27 分钟/2 分钟视频（ck CUDA ~4.8s/it）

## 落地建议

1. 先在 `lcat_engine.c` 实现 `matmul_int8_convrot` + `rmsnorm` + `rope`，用单个 DiT 层做数值对齐测试
2. 再接 safetensors mmap tensor view，验证首个 checkpoint 张量形状
3. DiT 48 层 + 8 步调度跑通单段 93 帧
4. 分段循环 + VAE decode + FFmpeg 封装 → 模式 1/2/3 出片
5. MuseTalk 与超分作为独立算子补齐 → 模式 4
6. 全程保持 public ABI 不变，只填充算子表
