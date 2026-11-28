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
| Wan2.1 VAE | z_dim=16、temporal ×4 / spatial ×8、`Wan21` latent format | 同 | L5 系列 |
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

回归：`lcat_i2_test`（cos 1.0）、`lcat_k5_test`（模式 1/2/3）、`lcat_m3_test`
（四模式真实出片）全部 `ALL PASS`；WebUI Release 构建 0 warning / 0 error。

## 3. 仍存在的差异（已评估，未在本次落地）

| # | 差异 | 影响 | 现状与结论 |
|---|---|---|---|
| 1 | VAE **encoder** 为近似实现 | 首帧参考图的 latent 与参考实现不完全一致 | 参考走真实 `vae.encode`（`concat_latent_image` + `concat_mask`），本侧 `k5_make_image_latent` 用灰度投影 + `k5_blend_image` 近似。数值上 K1–K5 对齐通过，但这是**已知的算术差异**，不是等价实现 |
| 2 | 无 `LongCatCache` 等价能力 | 无 | 参考侧 `LongCatCache` 把 cond K/V 按 device/dtype 存盘复用。本侧有进程内 `lcat_dit_cond_cache`（跨步复用，`diff = 0`），但没有跨进程/跨次运行存盘 |
| 3 | `video_frame_offset` 语义 | 续帧模式未实现 | 参考侧用于长视频续接；本侧分段靠 `overlap_frames`，未实现该偏移语义 |
| 4 | attention 精度路径 | 无 | 参考侧 F32 softmax；本侧同为 F32 softmax（`d_s` F32），未走 bf16 近似，因此不存在精度退化 |

## 4. 结论

四种生成模式、采样调度、LoRA、音频链路、掩码语义、文本/音频编码、VAE 解码
均已对齐并有真实出片或数值回归背书。第 2 节列出的 7 项功能缺口已全部补齐并
通过回归。第 3 节 4 项差异中，只有 VAE encoder 会实际改变首帧条件，其余三项
要么已有等价能力、要么属于尚未实现的可选特性；这些在 `plan.md` 中保留为
未收敛项，不作为已对齐能力声明。
