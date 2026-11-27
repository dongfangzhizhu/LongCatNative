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

## 6. 已知边界与未收敛项（非验收通过项）

1. **G6b（阻塞，部分收敛）**：UMT5 完整 24 层自由传播与 ComfyUI 的全局 cosine
   原为 ≈ 0.156。G6c 定位并修复了一个真实 bug：`lcat_tensor.c` 的
   `half_to_float()` 把 F16 次正规数放大 2^14 倍（偏置指数 127-shift 应为
   113-shift），污染 UMT5 24 层 layer_norm 权重（全模型 41 个 subnormal）。
   修复后全局 cosine 提升为 **0.402580**（`lcat_g6b_test` 202752 元素 / 41
   subnormal / 0 bad ALL PASS）。逐层用 float64 独立重算验证：attention
   cos=1.0（max 1.2e-06）、FFN cos=1.0（max 3.2e-04）、norm/q/k/v cos≥0.99999999，
   即单层算子全部正确。残余 ~0.4 gap 来自 ComfyUI int8_convrot 量化 GEMM
   自身的低精度累加（从 ComfyUI block0 出发用纯 float64 算完整 layer1 也只得
   cos 0.997672，说明参考侧每层自带 ~0.2% 量化噪声）；要完全收敛需在原生
   GEMM 复刻 comfy_kitchen 量化核的累加行为。H6 已确认与 DiT 计算图无关。
   **该偏差仍影响最终 conditioning 的逐元素一致性，未标记为验收通过**。
2. **F9**：数值稳定性收敛依赖 G6b；G6c 修复 F16 bug 后部分收敛，仍未完全收敛；
   G8 编码性能已优化至 5.17 s（见下节），不再是未收敛项。
3. **外部预处理边界**：模式 4 的 68 点关键点、BiSeNet jaw mask、底片 latent 由
   仓库外脚本产出 `LCFACE1` 缓存；模式 3 双人 SAM3 文本掩码由外部检测器产出，
   native 端只消费 mask，不声称实现检测器。
4. **近似实现**：模式 1/2/3 结果 JSON 如实标注 VAE encoder 近似、LoRA delta 与
   sol_attn 编译核的 F32 近似；MuseTalk/SD-VAE/RealESRGAN 当前为 F32，未启用
   FP16 tensor-core 与批量流式管道。
5. **显存规划**：K6 的 `vram_plan` 按权重文件大小与文档化运行时张力估算，
   非实时 allocator 计数；实测 4090 上换入换出后峰值驻留估算 17282 MB < 24564 MB。
6. **回归规模**：端到端测试为 0.4 s / 10 帧小样本，用于验证链路与封装正确性，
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
- [ ] G6b UMT5 完整 24 层数值收敛（`[!]` 阻塞，G6c 修复 F16 subnormal bug 后 cosine 0.156→0.403，仍未完全收敛，见第 6 节）
- [x] G8 编码性能优化至 < 10 s（实测 5.17 s，输出逐项一致）
- [ ] F9 数值稳定性收敛（`[!]` 依赖 G6b）

## 8. 复现命令

```bat
:: 在仓库根目录，CUDA 构建后
scripts\test-all-modes.cmd
build-cuda\bin\lcat_l5c_mp4_test.exe
build-cuda\bin\lcat_k5_test.exe
```

输出目录默认为 `work/m3`（gitignored）；face cache 默认
`D:\AI\convert\digitalhuman\work\l5c`，可用 `LCAT_M3_FACE_DIR` 覆盖。
