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
| 模式 1（顶配 8 步 Dense） | 8 步、cfg=1、Dense attention | 同 | K5 / M3 真实出片 |
| 模式 2（均衡 8 步 + sol_attn） | `tau=1.3, token_aug=256, start=0.15, dense_blocks="0,1,46,47", min_tokens=12288` | 同（参数表一致） | K5 / M3 |
| 模式 3（低分 + 2× RealESRGAN） | 低分生成后 RRDBNet x2 | 同（23 blocks、3 RDB/block、5 conv/RDB） | K5 模式 3、M3 模式 3 |
| 模式 4（极速口播） | LongCat 底片 + MuseTalk 1.5 | 同 | M3 模式 4 |
| 采样调度 | `Shift=7`、`BasicScheduler(simple, 8)`、`SplitSigmas(4)`、OPSD4 + DMD4、euler | 同 | K1–K4 |
| LoRA | 两张 rank128、默认 Bypass | 同（设备端应用 delta） | K2 |
| UMT5-XXL 文本编码 | 24 层、逐层 relative position bias | 同 | `lcat_umt5_test` cosine 0.999999989 |
| Whisper large-v3 | 30 s 窗口、1500 token、`encoded_audio_all_layers` → 4×8 层均值 + 末层、50→25 Hz 插值 | 同 | `lcat_i2_test` cos 1.0 |
| MultiTalk 音频注入 | `[speakers,frames,5,5*1280]` → `[speakers,frames,32,768]` | 同 | `lcat_i2_test` |
| Wan2.1 VAE | z_dim=16、temporal ×4 / spatial ×8、`Wan21` latent format、`Encoder3d` + `Decoder3d` | 同 | L5 系列、`lcat_vae_encoder_test` |
| 条件帧缓存 | `LongCatCache`：`device=auto/gpu/cpu/off`、`dtype=default/int8/int4` | 同（主机内存驻留，`off` 等价） | `lcat_dit_full_test` |
| 双人对话 | `two_speakers`、两路音频 + 两个 SAM3 掩码 | 同（`speakers=2`） | K5 |
| speaker masks 通道序 | `speaker1..N, background` | 同 | K5 |
| 负向提示词 | 节点 6 | 不参与计算（cfg=1，参考侧同样不生效） | — |

## 2. 本次补齐的缺口

| # | 缺口 | 参考实现行为 | 补齐方式 |
|---|---|---|---|
| 1 | 正向提示词未贯通 | 正向 prompt 覆盖节点 5 | 请求新增 `prompt`，贯通 `.NET` / WebUI / 原生引擎；WebUI 增加提示词输入区 |
| 2 | 只有单人/双人 | `mode` 支持 `three_speakers` | `speakers` 支持 1–3；新增 `audio3_path` / `mask_3_path`；掩码构建支持 N speaker + background 补集 |
| 3 | 双人必须提供 SAM3 掩码 | 缺掩码时默认左右半幅内缩 10%（三人垂直三等分） | 新增 `lcat_speaker_masks_default`；缺掩码自动回退，给了路径但文件不存在仍报错 |
| 4 | 音频硬截断 30 s | `F.pad(audio,(0,1)).split(480000)` 多窗口拼接 | 移除截断；新增 `lcat_whisper_encode_planes`（多窗拼接）与 `lcat_whisper_planes_window`（±2 帧窗口） |
| 5 | `ref_frame_index` / `ref_mask_frame_range` 未贯通 | `ref_frame_index=10`、`ref_mask_frame_range=0` | 请求字段贯通到 `lcat_dit_forward` |
| 6 | `audio_strength` 未暴露 | `audio_strength=1.0` | 请求字段 + WebUI 数字输入 |
| 7 | 长音频分段上限写死 750 帧 | 按音频长度 | 改为按实际 `audio_frames_total` 钳制 |
| 8 | VAE **encoder** 为灰度投影近似 | `cond = encode_ref_cached(start_image)`，走真实 `WanVAE.encode` | 新增 `native/engine/lcat_vae_encoder.c`：完整 `Encoder3d` + 分块 `feat_cache` 调度 + `downsample3d` 延迟交接 + `mu` 头；`k5` 改为真实编码参考帧并作为 `cond_latents` 传入 DiT，删除 `k5_make_image_latent` / `k5_blend_image` |
| 9 | `LongCatCache` 未启用 | 默认 `auto` 复用 cond 帧的逐块输入 | `k5` 创建 `lcat_dit_cond_cache` 并挂到 `lcat_dit_forward`；新增请求字段 `longcat_cache`（`auto`/`gpu`/`cpu`/`off`）与 `longcat_cache_dtype`（`default`/`int8`/`int4`） |
| 10 | `video_frame_offset` 未贯通 | `get_audio_embeds(encoded, off, off+length)`，音轨按末帧重复补齐 | 请求字段 `video_frame_offset` 叠加到分段 `frame_offset`；取消"窗口后移"钳制，改为末帧补齐（`lcat_whisper_planes_window` 允许 `frame_end > total`） |

回归：`lcat_i2_test`（cos 1.0）、`lcat_k5_test`（模式 1/2/3）、`lcat_m3_test`
（四模式真实出片）、`lcat_vae_encoder_test`（max 3.4e-6，cos 1.000000000）、
`lcat_dit_full_test`（F32 缓存 diff 0，int8 0.0016、int4 0.0067 相对 rms）全部
`ALL PASS`；WebUI Release 构建 0 warning / 0 error。

M10 把 audio block 整体搬到设备上（`lcat_dit_audio_block_dev`），参考侧的
算术序列不变：仍是逐帧 `LayerNorm → q → q_norm → 1-D RoPE → cross →
proj → LayerNorm(无 affine) → audio_modulation → gated_residual`，
`y[1].lerp_(y[0], audio_strength)` 由 `lcat_cuda_dev_lerp` 等价实现。
设备链与主机参考链逐元素对比 `cos 0.999999445`（max 2.6e-04），差异只来自
bf16 权重与 F32 原语的累加顺序，属于实现精度选择而非语义差异。

## 3. 仍存在的差异（已评估，未在本次落地）

| # | 差异 | 影响 | 现状与结论 |
|---|---|---|---|
| 1 | 无 `previous_frames` 续帧输入 | 续接段的首帧条件来自参考图而非上一段末帧 | 参考侧在有 `previous_frames` 时用 `encode(previous_frames[-trim_image:])` 作为 `cond_latents`，并把 `start_image` 降级为 `reference_latents`（`ref` 通道）。本侧分段由 `overlap_frames` 驱动、每段都以同一参考图的 latent 作 `cond`，`ref` 通道仍未使用。这是**唯一的条件链路差异** |
| 2 | `LongCatCache` 的 `device` 语义 | 无 | 参考侧 `auto`/`gpu`/`cpu` 区分显存与内存驻留；本侧缓存统一驻留主机内存，三个取值等价，只有 `off`（每步重算）有行为差异。参考侧**没有任何磁盘持久化**（此前文档写成"跨进程存盘"是错的） |
| 3 | `LongCatCache` 的 int8/int4 精度 | 缓存量化引入约 0.16% / 0.67%（相对 rms）偏差 | 已实现：256 元素分块 + Hadamard 旋转 + 分块 absmax 缩放，读出时逐层反量化。参考侧用 convrot 权重旋转，本侧用同族 Hadamard，数值路径不同但目的相同 |
| 4 | attention 精度路径 | 无 | 参考侧 F32 softmax；本侧同为 F32 softmax（`d_s` F32），未走 bf16 近似，因此不存在精度退化 |

## 4. 结论

四种生成模式、采样调度、LoRA、音频链路、掩码语义、文本/音频编码、VAE 编码与
解码、条件帧缓存、音频窗口偏移均已对齐，并有真实出片或数值回归背书。第 2 节
列出的 10 项功能缺口已全部补齐。第 3 节 4 项差异中，只有第 1 项（`previous_frames`
续帧）会实际改变条件链路，其余三项要么已有等价能力、要么属于精度/驻留位置的
实现选择；这些在 `plan.md` 中保留为未收敛项，不作为已对齐能力声明。
