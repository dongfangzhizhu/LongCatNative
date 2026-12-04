# LongCatNative 发布说明与最终验收清单

> 对应 `plan.md` 的 M4 交付项。本文只记录**已实测**的结果；尚未收敛或属外部边界的
> 部分在第 6 节逐条列出，不作为已验收能力。

## 1. 发布范围

把 `ComfyUI_LongCat-Video-Avatar` 的四种生成模式改写为 **Python-free 的
C/CUDA 推理引擎 + .NET P/Invoke 封装 + ASP.NET Core WebUI**。公共 C ABI
（`include/lcatrt.h`）保持 `LCATRT_ABI_VERSION = 1`，所有新增请求/结果字段均为
additive（如 `face_cache_path`、`mask_1_path`、`super_resolution`、`vram_plan`）。

`Generate(dry_run=false)` 的四种模式均返回真实 H.264/AAC MP4；WebUI 默认
`dry_run=false`，「仅查看执行计划」改为显式勾选（D7）。

## 2. 构建与运行环境

| 项目 | 实测环境 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，24 GB，sm_89 |
| CUDA | nvcc 13.3.33；MSVC 19.51.36260 / Windows SDK 10.0.26100 |
| 媒体 | FFmpeg / ffprobe（H.264 libx264 `yuv420p` CRF 18，AAC） |
| .NET | .NET SDK，Release 构建 0 warning / 0 error |
| 权重 | LongCat 1.6、UMT5-XXL、Whisper large-v3、Wan2.1 VAE、两张 rank128 LoRA、MuseTalk 1.5、RealESRGAN x2plus；均不在仓库内 |

构建命令：

```bat
scripts\build-native.cmd          :: CPU-only / MinGW 构建与基础测试
scripts\build-native-cuda.cmd     :: MSVC + nvcc 构建，复制 dist\win-x64-cuda
scripts\test-all-modes.cmd        :: 四模式真实出片回归（需 CUDA 构建）
```

```bash
bash scripts/build.sh             # Linux / WSL 编译 + smoke
dotnet build dotnet/src/LongCatNetRuntime.WebUI -c Release
```

## 3. 四模式真实出片验收

统一回归测试 `native/tests/lcat_m3_test.c`（target `lcat_m3_test`）在单个进程中
依次执行四种模式（支持 `LCAT_M3_ONLY` 筛选），每次 `dry_run=false`，并用 `lcatrt_probe_media()` 校验
`codec_name`、`width/height`、`nb_frames`、`duration`：

| 模式 | 原生链路 | 实测输出 | 结果 |
|---|---|---|---|
| 1 顶配 | UMT5 + Whisper large-v3 + DiT 48 层（OPSD4→DMD4）+ Wan2.1 VAE | 32×32、10 帧、0.400000 s、H.264/AAC、9821 B | PASS |
| 2 均衡 | 模式 1 + sol_attn（τ=1.3、token_aug=256） | 32×32、10 帧、0.400000 s、H.264/AAC、9821 B | PASS |
| 3 极速超分 | 模式 2 底片 + RealESRGAN x2 RRDBNet 重编码 | 64×64、10 帧、0.400000 s、H.264/AAC、27708 B | PASS |
| 4 口播 | 外部 face cache + Whisper tiny + MuseTalk UNet + SD-VAE + Lanczos4/mask paste | 512×512、10 帧、0.400000 s、H.264/AAC、98297 B | PASS |

说明：

- 模式 1/2/3 的输入由测试自行生成（渐变 PPM + 220 Hz WAV，0.4 s/25 fps），
  分段参数 `segment_frames=9, overlap_frames=1, dit_layers=2` 以压缩回归时间；
- 模式 4 复用仓库外 `work/reference_l5c.py` 产出的 `LCFACE1` 缓存
  （`base.mp4`、`audio_short.wav`、`face_cache.bin`），可用
  `LCAT_M3_FACE_DIR` 覆盖，`LCAT_M3_ONLY=4` 只跑该模式；
- 阶段日志中的 `vae_load` / `vae_release` 成对出现，符合 K6 的 24 GB 显存换入换出策略；
- 模式 3 结果 JSON 含 `super_resolution` 且 `scale=2`，并实际触发 `esrgan_forward` 阶段；
- 模式 4 结果 JSON 含 `mode:"schema_a"`、`face_preprocess_boundary`、
  `consumed_by_musetalk_drive`，缺失 face cache 在触碰权重前返回
  `LCATRT_ERR_INVALID_ARGUMENT`。

独立回归：`lcat_k5_test`（模式 1/2/3）与 `lcat_l5c_mp4_test`（模式 4）均 ALL PASS。
四模式全量单进程复跑同样 ALL PASS（54 min 37 s，退出码 0；期间 GPU 被外部训练任务
占用，耗时明显长于无竞争时的 17 min）。

## 4. 数值对齐与算子验收摘要

| 阶段 | 与参考的对齐结果 |
|---|---|
| H2/H3/H6 DiT | time emb/modulation cosine=1.0；1/2 层 noise pred cosine ≥ 0.99999998 |
| I1 Whisper large-v3 | 1 层 final cos=0.999999989；32 层 final cos=0.999999715 |
| I2/I3 音频投影与双人 concat | features cos=1.0；projection cos=1.0；concat max=0 |
| J1–J7 采样 | sigmas/split max=0；OPSD4 max=0；DMD4 max=7.45e-09；逐步 sigma/x/v 全部 OK |
| K1–K3 Wan2.1 VAE | 194 tensor 契约逐项一致；conv/rms 误差 < 5e-07；RGB cos=1.0 |
| L1 sol_attn | eager F32 max≈2e-07；编译核 cos≥0.999757；门控 8 例 OK |
| L2 RealESRGAN | F32 max=1.26e-05、cos=1.0；RGB24 mismatch(>1)=0/9216 |
| L3 MuseTalk UNet | t=0 max=3.10e-06、t=100 max=1.97e-06，cos=1.0 |
| L5a SD-VAE | decoder cos=1.0；RGB24 mismatch>1=0 |
| L5b Whisper tiny | hidden/final/prompts cosine 均 1.0 |
| L5c face blend | blend diff>1=0，resize 最大差 2 |
| G6c F16 subnormal | 202752 元素 / 41 subnormal / 0 bad；修复后 UMT5 cosine 0.156→0.403 |
| G6d 逐层 rel bias | 24 层逐层 cosine 1.000000000；最终 embedding cosine 0.999999989（max 1.575e-04） |
| M8a DiT + LoRA | 单层单步 noise pred cosine 0.999999988（DMD max 5.9e-03 / OPSD max 6.0e-03）；忽略 LoRA 只得 0.999803、max 9.95e-01 |
| M8c VAE GPU | k2 device kernel max ≤ 5.96e-08；k3 在 GPU / 分块 / CPU 三条路径均 cos=1.000000000（max 2.03e-06 / 2.74e-06 / 2.74e-06）；64×64 解码 0.5 s vs CPU 422.5 s |
| M8b 权重加载 | 分块+多线程转置后 DiT 每层 4.8 s → 0.99 s（权重 4.1 s → 0.55 s），输出 rms 逐位相同 |
| M8b 注意力核 | 4096 token 单层 compute 10.0 s → 1.64 s（6.1×）；GPU/CPU 对齐 PASS，H6 cosine 0.999999988 不变 |
| M9 VAE encoder | 三例 golden（t=1 / t=13 / t=5，含非方形）max 3.4e-06、rms 4.4e-07、cos 1.000000000；CUDA 与 CPU 双路径均通过 |
| M9 条件帧缓存 | F32 缓存跨步复用 max abs diff = 0；int8 存储相对 rms 0.0016、int4 0.0067 |
| M10 设备音频块 | 设备链 vs 主机参考链 cos 0.999999445（max 2.6e-04、rms 1.5e-05）；设备 1-D RoPE vs 主机 cos/sin 表 max 5.96e-08 |
| M10 音频块耗时 | audio 桶 170.0 ms → 6.3 ms（约 27×）；单层 283 ms → 107 ms（2.6×），激活接力两跳压成一跳 |

## 5. 平台与集成验证

- G8 编码性能：阶段计时（`LCAT_UMT5_TIMING=1`）定位到 I8 ConvRot 反量化占
  196.20 s 中的 175.46 s；通过按行多线程反量化、只计算 mask 有效前缀
  （输出仍补齐 `[1,512,4096]`）、设备端反量化+转置后直接 GEMM 三级优化，
  `lcat_umt5_test` 由 196.20 s 降至 5.17 s，首值/RMS/shape 与优化前一致。
  回退开关：`LCAT_DEQUANT_THREADS=1`、`LCAT_UMT5_FULL_PAD=1`、
  `LCAT_UMT5_NO_DEVICE_WEIGHTS=1`；CPU-only 构建使用同算术的主机路径。
- Windows CUDA 全量构建（102 个 target）通过；`lcat_ops_test`、`lcat_cuda_test`、
  `lcat_tokenizer_test` 基础测试通过；四模式回归通过。
- CPU-only 构建及 `lcatrt_smoke`、`lcat_ops_test`、F8/K2/K3/K4/L4/L5a/L5c 边界测试通过。
  Whisper（含 tiny）依赖 CUDA kernel，因此音频相关端到端测试只在 CUDA 构建上运行，
  不声称 CPU-only runtime 通过。
- .NET Release 构建通过；WebUI `/api/config` 返回 `dry_run_default=false`，
  `/api/generate` 作业、进度、取消、历史链路与播放器/下载保持可用。
- .NET / WebUI 侧新增的 additive 字段：`FaceCachePath` / `face_cache_path`、
  双人 `mask_1_path` / `mask_2_path`，模式 4 上传控件与校验已接入。

### 5.1 DiT 性能（M8s）
参考几何 24×64×96（36 864 token）、2 层稳态，单层 **1680.7 ms → 778.2 ms
（2.16×）**，输出 `rms=16184.724521`、`cond cache diff = 0` 与优化前逐位一致。

| 桶 | 基线 | M8s |
|---|---:|---:|
| total | 1680.7 ms | **778.2 ms** |
| weights（设备端反量化） | 156.6 ms | 18.4 ms |
| self-attn | 774.2 ms | 597.7 ms |
| cross-attn | 132.2 ms | 28.4 ms |
| FFN | 243.5 ms | 125.5 ms |
| norm（LayerNorm + adaLN） | 332.4 ms | 0.0 ms |
| PCIe 流量/层 | 4241 MB | 1200 MB |

改动要点：LayerNorm + adaLN 融合进设备端 FFN 链；I8 权重常驻改为按可用
显存预算化并默认开启；self / cross / FFN 三条设备链之间传递设备端激活
（只上传/下载各一次）；两遍 online-softmax 合并为一遍。

新增诊断开关（默认关闭，不影响行为）：
`LCAT_XFER_STAT=1` 打印每层 PCIe 字节与达成带宽；
`LCAT_DIT_FINE=1` 现在额外打印 `self/cross/ffn/audio/cond` 与
`mod/norm/kv/other` 两行互斥分桶。
新增调优开关：`LCAT_DIT_WRES_MARGIN_MB`（常驻权重时给激活预留的显存，
默认 8000 MB）、`LCAT_DIT_WRESIDENT=<n>`（钉死常驻层数，`0`/`off` 关闭）。

### 5.2 对齐收口（M9）

三项残余差异全部落地：

1. **真实 VAE encoder**。新增 `native/engine/lcat_vae_encoder.c`，完整复刻
   `WanVAE.encode` 的分块 `feat_cache` 调度（1 + 2 + 2 + …帧，`downsample3d`
   延迟一块交接，中断块整体作废），参考帧改为真实编码并作为 `cond_latents`
   传入 DiT；`k5_make_image_latent` / `k5_blend_image` 删除。
   `lcat_vae_encoder_test` 对真实 `WanVAE` golden 三例 cos 1.000000000。
2. **`LongCatCache` 等价能力**。修正文档：参考侧该节点**不做磁盘持久化**，
   只是把干净条件帧的逐块输入按 `device`/`dtype` 复用。本侧此前虽有
   `lcat_dit_cond_cache` 但从未启用，等同一直跑 `off`。现按请求字段
   `longcat_cache`（`auto`/`gpu`/`cpu`/`off`）与 `longcat_cache_dtype`
   （`default`/`int8`/`int4`）启用；int8/int4 用 256 元素分块 Hadamard
   旋转 + 分块 absmax 缩放，读出时逐层反量化，相对 rms 偏差 0.0016 / 0.0067。
3. **`video_frame_offset`**。请求字段叠加到分段 `frame_offset`；音轨越界改为
   **末帧重复补齐**（原先会把窗口整体往回挪，等于换了音频内容）。

新增 ABI 字段（additive）：`video_frame_offset`、`longcat_cache`、
`longcat_cache_dtype`，`.NET` 侧对应 `VideoFrameOffset` / `LongCatCache` /
`LongCatCacheDtype`。

### 5.3 音频块设备化（M10）

M8s 分桶里 audio 是最大单项（单层 170 ms / 283 ms），但几乎不花在算术上：每个
block、每个采样步都要重新读约 184 MB 的 ConvRot 权重并在 CPU 上反量化+转置，
同时因为有音频时激活必须在 cross-attn 后落回主机、FFN 再抬上去，每 block 多
两次 25 MB 级 PCIe 往返。

1. **全设备音频链**。`lcat_dit_audio_block_dev()` 逐帧跑
   `LayerNorm → q_linear → q_norm → 1-D RoPE → 交叉注意力 → proj →
   LayerNorm(无 affine) → audio_modulation(scale/shift) → gated_residual`，
   激活原地更新，不再离开显存。新增 `lcat_cuda_dev_split_kv`（`kv_linear` 的
   `chunk(2,-1)`）与 `lcat_cuda_dev_lerp`（`y[1].lerp_(y[0], strength)`）。
2. **四张 audio 矩阵进常驻池**。常驻槽位由 11 增至 15，仅在本次前向带音频时
   计入预算，因此纯视频路径不多付显存。
3. **激活接力两跳压成一跳**。`act.keep` 改为 `allow_handoff &&
   (!has_audio || audio_dev_ready)`；设备链一旦接手，中途失败即为致命错误，
   避免主机侧把 gated residual 叠加两次。
4. **修掉既有 RoPE 缺陷**。主机侧 `apply_1d_rope` 把同一个交错数组同时填进
   cos 与 sin 表，正弦槽里是余弦，旋转退化成剪切；修正后独立探针最大误差
   7.07e-01 → 5.96e-08。
5. **修掉 staging pool 所有权错配（M8k 遗留）**。池化分配的 15 个 bf16 槽位
   原先用裸 `cudaFree` 释放，池表留下 `in_use=1` 的僵尸条目；`cudaMalloc` 把
   同一地址再分配一次后，`dev_pool_enforce_cap` 会 `cudaFree` 掉仍在使用的块。
   现按所有权区分释放路径，并让池在新建条目时丢弃同指针的陈旧记录。

## 6. 已知边界与未收敛项（非验收通过项）

1. **G6b / F9（已收敛，不再是边界项）**：UMT5 完整 24 层自由传播对 ComfyUI 的
   全局 cosine 现为 **0.999999989**（max 1.575e-04、rmsErr 4.7e-06、refRms
   3.1e-02），24 层逐层 cosine 全部 1.000000000。收敛由两次真实 bug 修复构成。
   G6c 修正 `lcat_tensor.c` 的 `half_to_float()`：F16 次正规数偏置指数
   `127-shift` 应为 `113-shift`，此前把每个次正规数放大 2^14 倍，污染 UMT5
   24 层 layer_norm 权重（全模型 41 个 subnormal），cosine 0.156 → 0.402580。
   G6d 重做参考采集（nn.Module forward hook 抓 `encoder.block.1` 的
   ln1/q/k/v/o/ln2/wi0/wi1/wo 真值），在 float64 下逐段复算，得到两个结论：
   (a) 「I8 ConvRot 反量化 + 普通 F32 GEMM」**就是** ComfyUI 的真实算术——
   q/k/v/wi0/wi1/wo 与真值 cosine=1.000000000、max 6.6e-07…1.9e-06，因此
   不存在 int8 激活量化噪声，也不存在 fp16 中间态（激活仅 0.02% 可被
   binary16 精确表示；`T5.forward` 以 `out_dtype=kwargs.get("dtype",
   torch.float32)` 取 fp32）。此前「需复刻 comfy_kitchen 量化核累加」的
   判断被证伪。(b) 唯一偏离环节是 attention（cos 0.998529）：`t5.py` 的
   `T5Stack` 传 `relative_attention_bias=((not relative_attention) or (i==0))`，
   而 `relative_attention=(model_type != "umt5")`，UMT5 下该式对**全部 24 层**
   为真，`T5Attention.forward` 会覆盖上一层传下的 `past_bias`；原生引擎此前
   只加载 `encoder.block.0` 的表并 24 层复用。改为逐层加载后 attention
   cos 立即 1.000000000（max 5.7e-04）。注意 logit 缩放仍为 1
   （`k*sqrt(4096/64)` 与 SDPA 的 `1/sqrt(64)` 相消），padding mask 必须保留。
   `lcat_umt5_test` 已内嵌 ComfyUI 参考切片（8×64=512 个浮点值）做 golden
   回归，要求 cosine ≥ 0.999；共享表的旧代码只得 0.303620，必定失败。
2. **F9**：随 G6b/G6d 收敛而关闭，见上一条。
3. **M8a LoRA（已实现，不再是边界项）**：DiT 前向现按 ComfyUI 的
   `LoraLoaderBypassModelOnly` 语义注入 rank128 DMD/OPSD LoRA——9 类投影
   （self_attn q/k/v/o、cross_attn q/k/v、ffn w1/w2/w3）逐层加
   `up(down(x))*strength*alpha/rank`，`cross_attn.o` 因不在 LoRA 表中
   （文件恰为 48×9×3=1440 个 tensor）保持基模。采样时按阶段切换 adapter：
   OPSD 4 步用 OPSD、DMD 4 步用 DMD，基模权重从不重载。
   单层单步对 ComfyUI 参考 cosine **0.999999988**（DMD max 5.9e-03、
   OPSD max 6.0e-03），与不带 LoRA 的基线同量级。仍为 F32 计算。
4. **M8b 完整深度仍未验证，但权重加载已提速 7.5×**：`dit_layers` 默认 48、
   `segment_frames` 93、`text_max_len` 512，但所有自动化用例都传 2/9/160。
   以默认值实测 32×32、0.4 s 音频跑 54 min 27 s 仍未出片（进程持续推进，
   非死锁）。`LCAT_DIT_PROF=1` 逐层计时定位到：每层 4.1 s 里有 **3.8 s** 花在
   主机端 `lcat_f32_transpose`（权重文件是 `[out,in]`，GEMM 要 `[in,out]`，
   原实现逐行跨列写、全 cache miss）。改为 32×32 分块 + 16 线程后，
   每层权重 4.1 s → **0.55 s**，逐层总耗时 4.8 s → 0.99 s，输出 rms 与改前
   逐位相同。按 48 层 × 8 步外推，权重部分从 ~26 min 降到 ~3.5 min。
   仍未做：DiT 每步每层仍重新反量化 + 上传，没有 int8 常驻显存（13 GB）或跨步
   缓存。（cond 流 K/V 缓存已在 M9 接入生产路径，见 5.2。）
   **真正的瓶颈是注意力，已修一轮**：把 latent 尺寸做成
   可配（`DIT_T/DIT_H/DIT_W`）后实测单层 compute，256 token 0.34 s、
   1024 token 0.94 s→**0.57 s**、4096 token 10.0 s→**1.64 s**、8192 token
   6.0 s。旧核每个 (query, head) 一个 block，为 max/sum/加权和把 `q·k` 重算
   三遍，且输出阶段每个维度重扫全部 key（`seq×dim` 次点积而非 `seq` 次）；
   改为 tile（2048 key）+ online-softmax 后，分数只算一次并写进共享内存复用。
   `lcat_cuda_test` 的 GPU/CPU 注意力对齐与 H6 的 cosine 0.999999988 均保持。
   8192 token 时约 0.17 TFLOPS 且仍随 token 二次增长：480×832 的 37 440 token
   按外推单层约 125 s、48 层 × 8 步 ≈ 13 h，仍需 K/V 共享内存复用、2D 分块
   与 FP16/tensor-core 路径，或改走模式 2 的 sol_attn 块稀疏路径。
   有界冒烟（2 层/9 帧段）从 226 s 降到 **67.8 s**（权重加载 + 注意力两处提速）。
5. **M8c Wan2.1 VAE 解码已 GPU 化**（原为纯 CPU）：conv3d（小层朴素 kernel、
   大层 im2col + SGEMM）、RMSNorm、逐帧空间注意力都接入了 device 实现，
   `LCAT_VAE_CPU=1` 仍固定走主机参考路径。`lcat_k2_test` 三个 device kernel
   max ≤ 5.96e-08；`lcat_k3_test` 在 GPU / `LCAT_VAE_CHUNK=2` / CPU 三条路径上
   对 ComfyUI 参考都是 cosine **1.000000000**。64×64（latent 8×8、T=3）
   0.5 s vs CPU 422.5 s = **845×**，输出逐位一致；.NET 端到端有界冒烟
   386 s → **212 s**。
6. **M8d 真实分辨率 VAE 解码仍受主机内存限制**：480×832（latent 60×104、
   T=13 → 49 帧）整段 344 s，其中 up3 占 242 s（70%）。up3 与 up2 的 FLOPs
   相同却慢 4 倍，原因是 up3 单层激活即 7.5 GB，整段 resblock 同时存活约
   33.7 GB，超过本机 32 GB 物理内存而进入换页。按帧分块（`LCAT_VAE_CHUNK`）
   因 3×2 个 causal 卷积串联需要 12 帧左侧上下文，chunk=8 要重算 2.5 倍，
   实测 446 s（自动分块 481 s），均慢于整段 344 s，故仅作为长片段的
   内存兜底保留。正确解法是参考实现的 feat_cache 流式解码（每层缓存最近
   2 帧、按 2 帧推进），尚未实现。
7. **外部预处理边界**：模式 4 的 68 点关键点、BiSeNet jaw mask、底片 latent 由
   仓库外脚本产出 `LCFACE1` 缓存；模式 3 双人 SAM3 文本掩码由外部检测器产出，
   native 端只消费 mask，不声称实现检测器。
8. **近似实现**：模式 1/2/3 结果 JSON 如实标注 sol_attn 编译核的 F32 近似；
   MuseTalk/SD-VAE/RealESRGAN 当前为 F32，未启用 FP16 tensor-core 与批量流式
   管道。VAE encoder 已不再是近似实现（M9，见 5.2）。
9. **显存规划**：K6 的 `vram_plan` 按权重文件大小与文档化运行时张力估算，
   非实时 allocator 计数；实测 4090 上换入换出后峰值驻留估算 17282 MB < 24564 MB。
10. **回归规模**：端到端测试为 0.4 s / 10 帧小样本，用于验证链路与封装正确性，
   不等价于长视频质量或吞吐验收。

## 7. 最终验收清单

- [x] 公共 C ABI 版本不变，新增字段 additive
- [x] Windows MSVC/nvcc 与 CPU-only 两套构建通过
- [x] Linux/WSL 编译 + smoke 通过（M2）
- [x] .NET SDK 与 WebUI Release 构建通过
- [x] 四模式 `dry_run=false` 真实 MP4，ffprobe 校验 codec/尺寸/帧数/时长
- [x] 24 GB 显存换入换出策略接入并产生成对阶段日志
- [x] 关键算子数值对齐记录完整（第 4 节）
- [x] WebUI 默认真实出片，dry-run 可显式开启
- [x] 外部预处理边界在请求/结果 JSON 与错误路径中明确声明
- [x] `plan.md` 逐任务状态与验证记录先于 git commit 更新
- [x] G6b UMT5 完整 24 层数值收敛（cosine 0.999999989、24 层逐层 1.000000000；G6c 修 F16 subnormal、G6d 修逐层 rel bias，见第 6 节）
- [x] G6d 逐层 relative attention bias（attention cos 0.998529→1.000000000，`lcat_umt5_test` golden 回归阈值 0.999）
- [x] G8 编码性能优化至 < 10 s（实测 5.17 s，输出逐项一致）
- [x] F9 数值稳定性收敛（随 G6b/G6d 关闭）

## 8. 复现命令

```bat
:: 在仓库根目录，CUDA 构建后
scripts\test-all-modes.cmd
build-cuda\bin\lcat_l5c_mp4_test.exe
build-cuda\bin\lcat_k5_test.exe
```

输出目录默认为 `work/m3`（gitignored）；face cache 默认
`D:\AI\convert\digitalhuman\work\l5c`，可用 `LCAT_M3_FACE_DIR` 覆盖。

## 9. v0.1.1 画质修复：采样器阶数 + 分段规划

`docs/QUALITY.md`（LongCatCli）逐层排除了 VAE、RoPE、SAGE、FA2、bf16、条件帧缓存、
音频、LoRA 等假设后，把「段内发糊、逐段累积、最后成噪点」定位到 **DiT 采样阶段**，
根因是两个实现缺陷加三个派生缺陷。本节只记录已实测结果。

### 9.1 根因：只实现了一阶 Euler

参考工作流的 `KSampler` 选的是 `res_multistep`（二阶指数积分），原生引擎的
`lcat_sample_opsd4` / `lcat_sample_dmd4` 只有一阶 Euler。flow matching 的 4 步积分里
Euler 每步误差 O(h²)，`res_multistep` 用上一步导数做二阶修正后为 O(h³)；段内发糊
正是「积分误差在 4 步里累积」的形状，也解释了为什么所有精度类开关（bf16/f32、SAGE、
FA2、INT8）都测不出差异——它们改的是每步精度，不是积分阶数。

`native/engine/lcat_sampler.c` 新增 `lcat_sample_res_multistep()`，逐行对照
`comfy/k_diffusion/sampling.py:1462 res_multistep()`（`eta=0`、`cfg_pp=False` 分支）：

| ComfyUI | 原生 |
|---|---|
| `t_fn(σ) = -log σ`，`h = t_next - t` | 同 |
| `c2 = (t_prev - t_old) / h` | 同 |
| `phi1_fn(-h) = expm1(-h)/(-h)`，`phi2_fn(-h)` | 同 |
| `b1 = phi1 - phi2/c2`，`b2 = phi2/c2`（NaN→0） | 同（`c2→0` 时退化为 `b1=phi1, b2=0`） |
| `x = sigma_fn(h)*x + h*(b1*denoised + b2*old_denoised)` | `x = exp(-h)*x + h*(b1*den + b2*old_den)` |
| `sigma_down == 0` 或 `old_denoised is None` → Euler | 同 |
| `noise_scaling` / `inverse_noise_scaling` | 同 |

本模型 `predict` 返回速度 `v`，故 `den = x - σ*v` 即 ComfyUI 的 `denoised`。
**NFE 不变**：`old_den` 复用上一步结果。

对齐证据：`lcat_j2_test` / `lcat_j3_test` 用 ComfyUI 的 `res_multistep` 本体在
`work/j2`（OPSD）、`work/j3`（DMD）的同一组输入上生成 `out_ref_ms.bin`
（`native/tests/tools/gen_j2_multistep_ref.py`），原生实现与之
**max 4.8e-07 / rms 1.4e-07**（OPSD）、**max 3.7e-09 / rms 1.7e-09**（DMD）；
两条 Euler 路径对旧参考仍是 **max 0.0 / 7.5e-09**。两个测试都按
`LCAT_SAMPLER` 选择参考文件，因此两种采样器都有 parity 断言。

开关：`LCAT_SAMPLER`。不设 → `res_multistep`；`LCAT_SAMPLER=euler`（或 `0`）→ 旧行为。

### 9.2 派生缺陷

| 文件 | 缺陷 | 修复 |
|---|---|---|
| `native/engine/lcat_segment.c` | 每段无条件生成满 `segment_frames`：0.68 s 的片子也按 93 帧采样，短片子平白继承长段落的画质损失，算力浪费约 5× | 按剩余时长分配，只有末段可以短；`count` 不变 |
| `native/engine/lcat_segment.c` | 段长未对齐 `1 (mod 4)`：`--segment-frames 30` 得到 `t=8`、解码 29 帧，转置循环越界读 | 段长向下取整到 `1+4k`，段内长度向上取整到 `1+4k` |
| `native/engine/lcat_dit_audio.c` | `lcat_dit_speaker_positions()` 单说话人时 `h1` 未分配却被逐 query 解引用 | `h1` 无条件分配，`h2` 仅双人时分配 |
| `src/lcatrt.c` | 高噪声段（DMD）与低噪声段（OPSD）切换 LoRA 时沿用上一套权重算出的条件帧 K/V | 换 adapter 时失效并重建 `lcat_dit_cond_cache` |
| `src/lcatrt.c`、`dotnet/src/LongCatNetRuntime/LcatModels.cs`、`WebUI/ApiModels.cs` | 默认分段 93 / 重叠 13（33 帧 + 13 重叠只剩 20 新帧） | 改为 25 / 1，与 Help/README/Validator 一致 |

### 9.3 修复后的安全分段长度：25，不是 33

"不起噪"不等于"细节没丢"。480×832 / 2.4 s / 60 帧，每组跑两遍
（HF＝末 8 帧 Laplacian 高频能量，越高细节越多；段内对比度漂移＝每段末帧减首帧）：

| `segment_frames` | t | 段数 | 墙钟（最好） | HF | 段内 dContrast | 画面 |
|---|---|---|---|---|---|---|
| 17 | 5 | 4 | 40.6 s | 9.37 | +0.5 | 毛孔/发丝保留 |
| **25** | **7** | **3** | **38.7 s** | **9.70** | **+0.3** | **毛孔/发丝保留（默认）** |
| 33 | 9 | 2 | 32.9 s | 7.37 | −3.7 | 明显磨皮，仍不起噪 |
| 45 | 11 | 2 | 34.0 s | 7.82 | −5.7 | 第 16 帧起起噪 |

t=9 的磨皮不是 `sol_attn` 稀疏造成的：强制稠密（`sol_min_tokens=999999999`）
HF 仍是 7.96，墙钟 38.0 s（稀疏 32.9 s），即稀疏只换到 13% 速度、损失 8% 细节；
也不是条件帧缓存造成的：`longcat-cache off` 与默认**逐字节相同**。段内潜变量帧一多，
DiT 本身拿空间细节换时间一致性。

所以默认从 33 收回 **25**：细节与 17 同级（9.70 vs 9.37）但快 5%，段数还少一段，
17 在两个维度上都被支配；33 只剩"更快 + 段边界更少"（seam jump 0.17 vs 0.39，
肉眼不可见）。t=11 以上仍会起噪，那是模型的分辨率×时长上限，不是引擎缺陷。

### 9.4 回归

- `lcat_j2_test`：OPSD 阶段，Euler 参考 `max 0.0`；`res_multistep` 参考
  `max 4.8e-07`；另校验 `sample_opsd4` 的分派与 `LCAT_SAMPLER` 一致。
- `lcat_j3_test`：DMD 阶段，Euler `max 7.5e-09`、`res_multistep` `max 3.7e-09`
  （按 `LCAT_SAMPLER` 选参考）。
- `lcat_j6_test`：5 个时间轴用例 + 1104 组 `(segment_frames, overlap)` 的
  `keep_sum == total_frames` 不变量全部通过。
- 端到端出片矩阵（模式 / 分辨率 / 分段 / 采样器）见 `docs/QUALITY.md` §7 与
  LongCatCli `q2/verify2/`。

