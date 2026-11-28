# 与 ComfyUI_LongCat-Video-Avatar 的功能对齐审计

参考实现：`D:/AI/ComfyUI_LongCat-Video-Avatar`（Gradio 前端 `webui_fast.py` +
ComfyUI 节点 `comfy_extras/nodes_wan.py` 的 `LongCatAvatarToVideo` /
`LongCatSolAttention` / `LongCatCache`）。

本文只记录**逐项核对过的差异**。判定口径：能影响出片结果或用户可操作范围的
差异才算缺口；纯实现方式差异（例如 Python 侧用 `torch.nn.functional`、本侧用
自写 kernel）不计。

## 1. 已对齐

| 能力 | 参考实现 | LongCatNative | 验证 |
|---|---|---|---|
| 模式 1（顶配 8 步 Dense） | 8 步、cfg=1、Dense attention | 同（含全模式 `enable_sr_after` 2× SR） | K5 / M3 真实出片 |
| 模式 2（均衡 8 步 + sol_attn） | `tau=1.3, token_aug=256, start=0.15, dense_blocks="0,1,46,47", min_tokens=12288` | 同（参数表一致，SM89 Tensor-Core Block-Sparse Sol-Attn） | K5 / M3 / `lcat_l1_test` |
| 模式 3（低分 + 2× RealESRGAN） | 低分生成后 RRDBNet x2 | 同（23 blocks、3 RDB/block、5 conv/RDB，全 GPU 常驻推理） | K5 模式 3、M3 模式 3、`lcat_l2_test` |
| 模式 4（极速口播） | LongCat 底片 + MuseTalk 1.5 | 同（自动底片复用缓存 + UNet/SD-VAE GPU 权重常驻 + 流式编码） | M3 模式 4、`lcat_l3_test`、`lcat_l5_*` |
| 采样调度 | `Shift=7`、`BasicScheduler(simple, 8)`、`SplitSigmas(4)`、高 4 步 DMD + 低 4 步 OPSD、euler | 同（已修正高 4 步用 DMD、低 4 步用 OPSD） | K1–K4 / `lcat_j*` |
| LoRA | 两张 rank128、默认 Bypass | 同（设备端 BF16 Tensor-Core 融合 delta + 单层显存缓存） | K2 / `lcat_j3_test` |
| UMT5-XXL 文本编码 | 24 层、逐层 relative position bias | 同 | `lcat_umt5_test` cosine 0.999999989 |
| Whisper large-v3 | 30 s 窗口、1500 token、`encoded_audio_all_layers` → 4×8 层均值 + 末层、50→25 Hz 插值 | 同 | `lcat_i2_test` cos 1.0 |
| MultiTalk 音频注入 | `[speakers,frames,5,5*1280]` → `[speakers,frames,32,768]` | 同（帧分块批处理 GPU 路径） | `lcat_i2_test`、`lcat_audio_test` |
| Wan2.1 VAE | z_dim=16、temporal ×4 / spatial ×8、`Wan21` latent format、`Encoder3d` + `Decoder3d` | 同（GPU 持久 scratch + TF32 Tensor-Core） | L5 系列、`lcat_k3_test`、`lcat_vae_encoder_test` |
| 条件帧缓存 | `LongCatCache`：`device=auto/gpu/cpu/off`、`dtype=default/int8/int4` | 同（主机内存驻留，`off` 等价） | `lcat_dit_full_test` |
| 多段续帧（`previous_frames` + `reference_latent`） | 续接段编码上一段末 `trim_image` 帧作 `cond_latents`，参考图作 `reference_latents`（`ref` 通道） | 同（`i > 0` 真实编码上段末 `trim_img` 帧作 `cond_latents`，`image_lat` 作为 `ref` 传入并按段重置 `cond_cache`） | `lcat_dit_full_test`、`LongCatSmoke` 双段实测 |
| 多人对话与掩码 | `two_speakers` / `three_speakers`、通道序 `[s1, s2, bg, s3]`、1-D RoPE `speaker_attn_map` | 同（GPU `self_attn_dev` 原生计算 `speaker_attn_map` 与 `ref_mask_frame_range`，支持 `concat`/`amix` 音轨合成） | `lcat_l4_test`、K5 |
| 负向提示词 | 节点 6 | 不参与计算（cfg=1，参考侧同样不生效） | — |

## 2. 已补齐的功能缺口（含本轮审计修复）

| # | 缺口 | 参考实现行为 | 补齐方式 |
|---|---|---|---|
| 1 | 正向提示词未贯通 | 正向 prompt 覆盖节点 5 | 请求新增 `prompt`，贯通 `.NET` / WebUI / 原生引擎；WebUI 增加提示词输入区 |
| 2 | 只有单人/双人 | `mode` 支持 `three_speakers` | `speakers` 支持 1–3；新增 `audio3_path` / `mask_3_path`；3 人掩码行序对齐 `[speaker1, speaker2, background, speaker3]`（`nodes_wan.py:1809`） |
| 3 | 双人必须提供 SAM3 掩码 | 缺掩码时默认左右半幅内缩 10%（三人垂直三等分） | 新增 `lcat_speaker_masks_default`；缺掩码自动回退，给了路径但文件不存在仍报错 |
| 4 | 音频硬截断 30 s | `F.pad(audio,(0,1)).split(480000)` 多窗口拼接 | 移除截断；新增 `lcat_whisper_encode_planes`（多窗拼接）与 `lcat_whisper_planes_window`（±2 帧窗口） |
| 5 | `ref_frame_index` / `ref_mask_frame_range` / `audio_strength` 边界值被重置 | `ref_frame_index <= 0`、`audio_strength = 0.0` 合法生效 | `lcat_dit_options` 增加 `has_ref_frame_index` / `has_audio_strength` 标志；GPU `self_attn_dev` 接入三段式 `ref_mask_a/b`；修复 WebUI JS `audioStrength=0` 假值判断 |
| 6 | 长音频分段上限写死 750 帧 | 按音频长度 | 改为按实际 `audio_frames_total` 钳制 |
| 7 | VAE **encoder** 为灰度投影近似 | `cond = encode_ref_cached(start_image)`，走真实 `WanVAE.encode` | 新增 `native/engine/lcat_vae_encoder.c`：完整 `Encoder3d` + 分块 `feat_cache` 调度 + `downsample3d` 延迟交接 + `mu` 头 |
| 8 | `LongCatCache` 与 `video_frame_offset` 未贯通 | 默认 `auto` 复用 cond 帧；音轨按末帧重复补齐 | 贯通 `longcat_cache`、`longcat_cache_dtype`、`video_frame_offset` 及全套 `.NET` / WebUI 参数 |
| 9 | DMD / OPSD LoRA 应用顺序颠倒 | 高 4 步（`SplitSigmas` 前半）用 DMD LoRA，低 4 步用 OPSD LoRA | `src/lcatrt.c` 修正 `lcat_sample_opsd4` 用 `LCAT_LORA_DMD`、`lcat_sample_dmd4` 用 `LCAT_LORA_OPSD` |
| 10 | 多段续帧缺少 `previous_frames` + `reference_latent` | 续接段编码上段末 `trim_image` 帧作 `cond_latents`，首图走 `ref` 通道 | `src/lcatrt.c` 续接段调用 `k5_encode_video_frames` 编码上段末帧并传 `image_lat` 为 `ref`；修复 `lcat_dit_full.c` 在 `ref != NULL` 时的 patch gather 越界 |
| 11 | GPU `self_attn_dev` 缺少 `speaker_attn_map` 与 `ref_mask` | 多人 1-D RoPE 按注意力匹配选说话人，参考帧受 `ref_mask_frame_range` 掩蔽 | `lcat_cuda.cu` 新增 `lcat_cuda_attention_speaker_map_dev` + `lcat_speaker_map_headavg_kernel`，免回传 `d_q` 直接在 GPU 计算 |
| 12 | 视频通道布局与全模式超分 / 模式 4 底片流问题 | 正确 RGB 交错帧、全模式支持 2× SR、模式 4 底片自动复用与流式编码 | 修复 Wan2.1 VAE `[3,T,H,W] → [T,H,W,3]` 转置与 RealESRGAN/MuseTalk planar `[3,H,W]` 帧流式写入 MP4（同步消除超大 F32 内存分配）；全模式接通 `enable_sr_after`；图片缩放对齐 `common_upscale(bilinear, center)`；新增 `dual_audio_concat` / `amix` 多人音轨合成；WebUI 补齐 `FaceCachePath` 等字段 |

## 3. 仍存在的差异与外部边界

| # | 差异 / 边界 | 影响 | 现状与结论 |
|---|---|---|---|
| 1 | 外部前置管线（SAM3 分割掩码 / MuseTalk 68pt+BiSeNet 人脸预处理） | 多人精细掩码与模式 4 需提供掩码图或 `face_cache.bin` | 属外部模型前置产物边界：多人未传掩码时自动回退几何区域掩码；模式 4 WebUI/API 已透传 `face_cache_path` |
| 2 | `LongCatCache` 的 `device` 语义 | 无语义差异 | 本侧条件缓存统一驻留主机内存（`auto`/`gpu`/`cpu` 等价，`off` 每步重算） |
| 3 | `LongCatCache` 的 int8/int4 精度 | 缓存量化引入约 0.16% / 0.67%（相对 rms）偏差 | 256 元素分块 + Hadamard 旋转 + 分块 absmax 缩放，与参考侧 convrot 同族 |
| 4 | attention 精度路径 | 无 | 均采用 F32 softmax 累加；默认走 SM89 BF16 Tensor-Core FlashAttention-2（F32 累加），可通过 `LCAT_ATTN_FLASH=0` / `LCAT_DIT_ATTN=f32` 回退参考路径 |

## 4. 极致性能优化摘要（Windows 优先 + Linux 适配）

| 优化项 | 核心实现 | 实测收益（RTX 4090 / Windows） | 回退开关 |
|---|---|---|---|
| SM89 Tensor-Core FlashAttention-2 | 手写 `mma.sync.aligned.m16n8k16` + `ldmatrix.x4` + `cp.async` + XOR-swizzled SMEM + F32 在线 softmax（支持 Dense / Cross / Batched Audio） | `seq=8192`: `31.0 ms → 7.4 ms` (**4.19×**, ~150 TFLOPS)；`seq=16384`: `100.6 ms → 28.6 ms` (**3.52×**, ~155 TFLOPS) | `LCAT_ATTN_FLASH=0` / `LCAT_DIT_ATTN=f32` |
| SM89 Tensor-Core Block-Sparse Sol-Attn | CTA 级一次性 pooled 项 + 仅对 `exact` 块跑 FA2 + 持久 `g_sol_sc` scratch | `lcat_l1_test` c192 `cos=0.9999979`, c384 `cos=0.9999985` | `LCAT_SOL_F32=1` |
| DiT 权重池持久化 + 跨块显存驻留 + 零拷贝 mmap | 跨步保留 12–15 GB 常驻 I8 权重池、`noise_act` 跨 48 层常驻 GPU、去中间同步、Windows `FILE_FLAG_SEQUENTIAL_SCAN` / Linux `MADV_SEQUENTIAL` | 消除每步 ~58 GB PCIe 往返与跨步 ~120 GB 权重重载；2 层测试 `3384.0 ms → 2752.5 ms` | `LCAT_DIT_PERSIST_CACHE=0` |
| GPU 原始 BF16 Tensor-Core LoRA | 直接对 raw BF16 权重 `cublasGemmEx(CUBLAS_OP_T)` 融合 `beta=1.0` + 单层显存缓存 | 零 CPU 反量化/转置、零中间 `d_delta` 缓冲，`lcat_j3_test` `max ≤ 1.08e-5` | `LCAT_LORA_F32=1` |
| 帧分块批处理音频 Cross-Attention | `lcat_cuda_attention_tc_batched_dev` + `lcat_cuda_dev_rope_1d_batched` + 参数合并单次 H2D | 减少逐帧 kernel 启动与 H2D 次数，`lcat_audio_test` `cos=0.999999445` | `LCAT_ATTN_FLASH=0` |
| Wan2.1 VAE & 全 GPU 常驻 RealESRGAN x2 | VAE 持久 `g_vae_sc` + TF32 cuBLAS；RealESRGAN 351 卷积常驻显存 + 单缓冲零拷贝 RDB + F32 cuBLAS（每帧 1 次 H2D + 1 次 D2H） | VAE `cos=0.999999991`；RealESRGAN 32×24 含加载 `445.4 ms → 321.7 ms`（`cos=1.000000000`, `mismatch(>1)=0`） | `LCAT_VAE_F32=1` / `LCAT_SR_LEGACY=1` |
| MuseTalk UNet/SD-VAE GPU 常驻 + Lanczos4 + NVENC | UNet/SD-VAE 权重一次性驻留显存 + 持久 `g_mt_sc` + F32 FMA Lanczos4 + 自动 `h264_nvenc` 流式 RGB24 编码 | 消除逐帧大内存峰值与 CPU 编码瓶颈 | `LCAT_FFMPEG_CPU=1` |
| 平台编译优化（Windows 优先 / Linux） | Windows MSVC `/O2 /Ob2 /Oi /Ot /arch:AVX2` + NVCC `--extra-device-vectorization`；Linux GCC/Clang `-O3 -ffp-contract=fast -mavx2 -mfma` + 修复 Linux NVCC flags | 全平台原生 Release 向量化与无冗余诊断开销 | — |

## 5. 结论

四种生成模式、采样调度（含 DMD→OPSD 顺序）、多段 `previous_frames` + `reference_latent` 续帧、LoRA、音频链路、多人掩码与 GPU `speaker_attn_map` / `ref_mask_frame_range`、文本/音频编码、VAE 编解码、全模式 2× SR、条件帧缓存、音频窗口偏移及 `.NET`/WebUI 参数均已对齐。87 个原生 CUDA Release 目标、34 项原生回归测试（含 `lcat_m3_test`/`lcat_f8_test`/`lcat_g6b_test`）以及 `.NET Release` + `LongCatSmoke` 真实双段出片全部通过。
