# Python-free 内核开发路线图（LongCat 1.6 Avatar）

> 目标：在 `lcatrt` 里逐步实现 `native/engine/lcat_engine.h` 定义的算子，
> 最终 `Generate(dry_run=false)` 能真正产出 MP4，**全程不改 public C ABI**。
>
> 本路线图基于对 `h3-dotnet-runtime/native/engine` 的逐文件审计。
> 关键发现：**h3 的 `int8_convrot` 不是 h3 专属，而是 Comfy/WanGP 通用格式**
> （张量名 `<name>` I8 + `<name去.weight>.weight_scale` F32，256 列 Hadamard，
> scale×1/16），因此量化与基础 kernel 层可以大量复用，真正要新写的是
> LongCat DiT 的计算图（音频注入、两阶段 cond/noise、48 层）。

## 复用资产清单（审计结论）

### A. 可直接复用（搬文件/改前缀即可）

| h3 文件 | 可复用内容 |
|---|---|
| `h3_safetensors.c/.h` | `h3_st_read_header/find/read_f32/read_data`、convrot Hadamard 反量化（`h3_convrot_hadamard_256`、`h3_convrot_dequantize`） |
| `h3_weights.c/.h` | `h3_weight_load_i8_convrot`、`h3_weight_load_bf16/f32`、`h3_weight_load_qkv_perhead` |
| `h3_gpu.cu/.h` | `h3_gpu_convrot_rotate_int8`、`h3_gpu_linear_int8`、`h3_gpu_mlp_int8`、`rms_norm`/`layer_norm_adaln`/`swiglu`/`sdpa_flash`/`sdpa_cross`/`qkv_rope`/`euler`/`lora_merge_i8`/`tensor_stream_file` |
| `h3_ffmpeg.c/.h` | `ffprobe_visual_size`、`read_video_f32`、`read_audio_f32`、`write_av_rgb24_f32` |
| `h3_wan22_tokenizer.c` | UMT5 的 SentencePiece Unigram（Viterbi + pieces/scores） |
| `h3_gguf.c/.h` | 可选 GGUF 编码器加载 |

### B. 需改造复用

| h3 文件 | 改造点 |
|---|---|
| `h3_wan22_dit.c/.h` | 30 层/3072/24 头 → **48 层/4096/32 头**；FFN GELU 14336 → **SwiGLU 11008**；加音频 cross-attn、`audio_modulation`、`MultiTalkAudioProjModel`、两阶段 `cond_cache`/speaker mask |
| `h3_wan22_text.c/.h` | 结构吻合 UMT5-XXL（24 层/4096/64 头×64），只需把 quanto 加载换成 convrot |
| `h3_wan22_vae.c` | Wan2.2 z_dim=48 → LongCat 的 **Wan2.1 VAE z_dim=16**；conv3d/group_norm 复用 |
| `h3_lora.c` | `h3_lora_merge_block_int8` 低层可用；DMD/OPSD rank128 模块表需重写 |
| `h3_dit_schedule.c` | 换成 SplitSigmas(4) + OPSD 4 步 + DMD 4 步 |

### C. 不可复用（需新写）

`h3_dit.c`（HyperFlow Flash 专属）、`h3_text_encoder.c`（Qwen3-VL）、
`h3_video_vae.c`/`h3_audio_vae.c`（MiniMax H3 专属）、`h3_quanto.c`（Z-Image per-row BF16，**无 Hadamard**，勿混用）、
**sol_attn**（tau/token_aug/dense_blocks，h3 没有）、
**Whisper large-v3 编码器**（h3 无）、**MuseTalk UNet**、**RealESRGAN**。

## 阶段规划（每阶段都有独立可验证产物）

### M0 — 权重契约验证 ✅ 已完成
- safetensors 头部解析、文件大小（64 位）、权重清单
- 验证：`lcatrt_model_info` 列出 9 项权重、真实大小

### M1 — 基础算子与 convrot 反量化（本次实施）
- 从 h3 vendor `h3_safetensors.c` 的 convrot 反量化 + `h3_gpu.cu` 的线性/rmsnorm/rope/sdpa kernel
- 填入 `lcat_ops` 函数表：`safetensors_open/tensor`、`matmul_int8_convrot`、`rmsnorm`、`rope`、`flash_attention`
- **验证**：抽 LongCat 主模型一层的 `qkv` 权重与 `.weight_scale`，反量化后与 Python `quant_ops.py` 对照，max abs error < 1e-3；单算子 CUDA vs CPU 一致

### M2 — UMT5 文本编码器
- `h3_wan22_text.c` 换 convrot 加载 + `h3_wan22_tokenizer.c`
- **验证**：固定 prompt 的 embedding 与 ComfyUI 输出 cos > 0.999

### M3 — DiT 单层 → 48 层
- 先做单层：48/4096/32 头、SwiGLU 11008、adaln_dim=512→6×dim、audio cross-attn 占位
- 再扩到 48 层 + 两阶段 cond/noise + cond_cache + ref/speaker mask
- **验证**：单 block 输出 diff < 1e-2 → 单步 noise pred 对齐 ComfyUI

### M4 — 音频链路
- Whisper large-v3 编码器 + `MultiTalkAudioProjModel`（5 窗×5 层，1280→512→768）
- **验证**：`[T,5,5,1280]` → `[T,50,768]` 形状/数值对齐

### M5 — 8 步采样 + LoRA
- `h3_lora_merge_i8` 低层 + 重写 DMD/OPSD rank128 模块表
- SplitSigmas(4) + OPSD4(add_noise) + DMD4，euler
- **验证**：逐步 sigma 与 noise pred 对齐 ComfyUI 日志

### M6 — Wan2.1 VAE + 分段出片
- 改 `h3_wan22_vae.c` z_dim 48→16，复用 conv3d/group_norm；93 帧分段 overlap 13
- `h3_ffmpeg_write_av_rgb24_f32` 封装 MP4
- **验证**：端到端模式 1/2 出片，帧数/时长正确 → `Generate(dry_run=false)` 返回真实 MP4

### M7 — 增量模式
- sol_attn（模式 2）、RealESRGAN（模式 3）、MuseTalk 1.5（模式 4）
- **验证**：四种模式全部真实出片，WebUI 去掉 dry-run 默认

## 每阶段的工程纪律

1. **ABI 冻结**：`include/lcatrt.h` 与 `lcat_engine.h` 的现有签名不改，只填充实现
2. **数值对齐优先**：每个算子先跟 ComfyUI/PyTorch 对照再往上搭，避免误差累积到最后才发现
3. **双平台常绿**：每阶段都在 Windows (MSVC/MinGW) 与 Linux (WSL) 编译 + smoke
4. **显存约束**：24GB 卡不能让 DiT(16G) + VAE(9.5G) 同时常驻；保留 dynamic VRAM 语义
5. **小步提交**：每个验证通过的算子单独 git commit，便于回滚

## 当前进度

- [x] M0 权重契约验证
- [x] M1 基础算子与 convrot 反量化
- [x] M1.5 CUDA 算子层（GPU↔CPU 数值对齐实测通过）
- [x] M2a UMT5 SentencePiece tokenizer（中英文 token ID 与参考实现一致）
- [x] M2 UMT5 transformer forward（完整 24 层对 ComfyUI 全局 cosine 0.999999989，
  逐层 1.000000000；G6c 修 F16 subnormal、G6d 修逐层 rel bias，
  见下方「M2 对齐现状」与 `plan.md` G6b/G6c/G6d）
- [x] M3 DiT（48 层双流 + 音频 cross-attn + 单步 noise pred 对齐）
- [x] M4 音频（Whisper large-v3 / 50 fps tiny / MultiTalk 投影 / 双人 concat）
- [x] M5 采样（OPSD4 + DMD4 + sigma 逐步日志 + rank128 LoRA 模块表）
- [x] M6 Wan2.1 VAE + FFmpeg 出片 + 24GB 显存调度（模式 1/2 真实 MP4）
- [x] M7 增量模式（sol_attn / RealESRGAN x2 / MuseTalk 1.5，四模式真实出片）
- [x] M8 DiT 性能（权重设备端反量化 / staging pool / scratch 池化 /
      融合归一化 / 预算化权重常驻 / 设备内激活接力 / 单遍 softmax；
      参考几何单层 1680.7 ms → 778.2 ms，2.16×，数值逐位不变）
- [x] M9 对齐收口（真实 Wan2.1 `Encoder3d` 编码参考帧作 `cond_latents` /
      `LongCatCache` 等价缓存 + int8·int4 存储精度 / `video_frame_offset`
      音频窗口偏移；`lcat_vae_encoder_test` cos 1.000000000）
- [x] M10 音频块设备化（四张 audio ConvRot 矩阵进常驻池 / 逐帧
      `q→RoPE→cross→proj→modulated_norm→gate` 全设备化 / 激活接力两跳压成一跳；
      audio 桶 170.0 ms → 6.3 ms，单层 283 ms → 107 ms；顺带修复 staging pool
      槽位用裸 `cudaFree` 释放导致池表重复分配的既有缺陷）

对应逐任务验证记录与剩余质量缺口见 `plan.md`；发布说明与验收清单见
`docs/RELEASE_NOTES.md`。

## 性能现状（M8s 收敛，RTX 4090 / CUDA 13.3）

参考几何 24×64×96（36 864 token）、2 层稳态、48 层权重预算化常驻：

| 桶 | 基线 | M8s |
|---|---:|---:|
| 单层 total | 1680.7 ms | **778.2 ms** |
| weights | 156.6 ms | 18.4 ms |
| self-attn | 774.2 ms | 597.7 ms |
| cross-attn | 132.2 ms | 28.4 ms |
| FFN | 243.5 ms | 125.5 ms |
| norm（LN+adaLN） | 332.4 ms | 0.0 ms |
| PCIe/层 | 4241 MB | 1200 MB |

M10 之后 audio 桶不再是大头。下表是 `lcat_k5_test` 模式 1（真实 48 层权重、
2 层常驻）的分桶，几何很小，因此音频块的算术几乎可以忽略——**它的耗时本来就
是权重搬运**（每 block 每步约 184 MB ConvRot），所以这个收益与分辨率无关：

| 桶 | M9 | M10 |
|---|---:|---:|
| audio | 170.0 ms | **6.3 ms** |
| 单层 total | 283 ms | **107 ms** |

剩余数量级收益只剩一条路：手写 flash attention（把 S 留在片上）。self-attn 在
参考几何下仍占 77%，而 `lcat_attn_bench` 实测 `seq=8192/kseq=8256` 的
27.9 ms 只有 4090 bf16 峰值的约 24%，说明瓶颈在 `S` 反复落 HBM 而非算力。
诊断开关：`LCAT_DIT_PROF=1`、`LCAT_DIT_FINE=1`（分桶）、
`LCAT_XFER_STAT=1`（PCIe 字节/带宽）、`LCAT_DIT_WRES_MARGIN_MB`
（常驻显存预留，默认 8000）。

## M2 对齐现状（2026-11-27 收敛）

`native/engine/lcat_umt5.c` 已实现 24 层 UMT5-XXL forward：ConvRot 权重逐层反量化、
T5 RMSNorm、无缩放自注意力 + **逐层** relative position bias、gated GELU FFN、
padding mask，输出 `[1,512,4096]`。ABI 新增 `lcatrt_encode_text`，.NET
`LcatRuntime.EncodeText` 与 WebUI `POST /api/text/encode` 已接通。

逐层数值核对（真实 5.3 GB 权重，逐算子真值由 nn.Module forward hook 抓取）：

- token embedding 与参考逐行 cosine = 1.0；
- RMSNorm / `q` / `k` / `v` / `wi_0` / `wi_1` / `wo` 对 ComfyUI 逐算子真值
  cosine = 1.000000000，max abs err 6.6e-07…1.9e-06
  → **「I8 ConvRot 反量化 + 普通 F32 GEMM」就是参考侧的真实算术**；
- 24 层逐层输出 cosine 全部 1.000000000（绝对误差随残差流增长，相对误差 ~1e-5）；
- 最终 embedding 对 ComfyUI 全局 cosine **0.999999989**（max 1.575e-04）。

历史路径：0.156（F16 subnormal 解码 bug，G6c 修复）→ 0.403 → 0.99999999
（逐层 relative attention bias，G6d 修复）。此前「差异来自 F32 舍入累积、
需 FP64 累加或 bit-level 复刻」的结论已被证伪：参考侧没有 int8 激活量化、
也没有 fp16 中间态，偏差完全由两个确定性 bug 造成。`lcat_umt5_test` 已内嵌
ComfyUI 参考切片做 golden 回归（阈值 0.999）。**M2 标记为完成，其输出可作为
已验证 conditioning 使用。**
