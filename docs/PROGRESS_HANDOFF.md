# 优化进度交接文档（P0 完成 / P1-3 中断点）

> 用途：从中断处继续。本文记录截至 2026-12-02 的代码状态、已完成项、
> P1-3 调研到哪一步、以及恢复工作所需的全部命令与门禁。
> 引导文档：`docs/PERF_GAP_DEEP_ANALYSIS.md`（根因 + P0/P1/P2 路线）
> 落地记录：`docs/PERF_ALIGNMENT_PLAN.md`（§50–§53 是 P0 的实际落地）

---

## 0. 工作约束（用户明确要求，勿违反）

- **暂时不做完整流程测试**，只测单个修改的组件。
- GPU 已被占用约 5.9 GB：资源够时可做**功能正确性**测试，
  但**不做定量性能测试**（计时/带宽/PSNR 的端到端对比）。
- 完整测试与端到端 `rep1/rep2` 计时，**等 GPU 完全空闲**后再做。
- 每次改动单独 commit，commit message 写清楚"为什么"和"验证证据"。

---

## 1. 当前代码状态

工作树干净（`git status` 为空），HEAD 在 `2903167`：

| commit | 内容 |
|---|---|
| `2903167` | perf(umt5): UMT5 整链设备化 |
| `9e5a31b` | perf(lora): LoRA delta 的 rank-128 中间量直接存 BF16 |
| `7d017b9` | perf(lora): 每组激活只 cast 一次 |
| `623e885` | perf(dit): self-attn 缓冲 7→3，Sol-Attn 去 q pad |
| `4c9d440` | docs(perf): 3.2× 差距分析 + §50 P0 落地 |
| `45694bc` | perf(p0): VAE Encoder 设备化 / RoPE 压缩 / LoRA 常驻 / UMT5 缓存 |

（`origin/master` 停在 `c2e7c77`，尚未 push。）

### 构建方式（唯一可用）

MSVC 环境未进 shell，`cmake --build` 会报 `C1083: stddef.h`。必须走：

```powershell
cd d:/AI/convert/digitalhuman/LongCatNative
./work/build-target.ps1 -Targets @('lcat_dit_align_test','lcat_l1_test',...)
```

注意 `-Targets` 必须是**数组**，空格分隔的位置参数会被拒绝。产物在
`build-cuda/bin/`。

---

## 2. 已完成（P0 全部落地，见 §50–§53）

| 项 | 文件 | 结果 |
|---|---|---|
| P0-1 VAE Encoder 整链常驻 | `lcat_vae_encoder.c` | 权重一次上传，激活/feat_cache/concat 全在 VRAM；消灭 ~84 GB Host↔Device 搬运 |
| P0-2 RoPE 32× 压缩 | `lcat_dit_full.c`, `lcat_cuda.cu` | `[tokens,4096]`→`[tokens,128]`（1.58 GB→49 MB），新增 `*_heads*` 入口，逐位一致 |
| P0-3 LoRA 全层常驻 + 双折 Bug 修复 | `lcat_lora.c` | 48 层 × 模块常驻 ~1.1 GB；去掉 M11i 的 INT8 二次折入 |
| P0-4 UMT5 prompt 缓存 | `src/lcatrt.c` | 按 `(model,prompt,max_len)` 缓存，热态 0 s |
| 补：self-attn 缓冲复用 | `lcat_dit_full.c` | `d_att=d_nm`、`d_o=d_q`，noise K/V 直写 `d_kall/d_vall` 尾部；7→3 个行宽缓冲 |
| 补：Sol-Attn 去 pad | `lcat_cuda.cu/.h`, `lcat_cuda_stub.c` | `lcat_cuda_sol_attn_dev` 增 `off` 参数；`d_qpad`/`d_sol` 及三次 memset/copy 消失 |
| 补：LoRA cast 共享 | `lcat_lora.c`, `lcat_dit_full.c` | `lcat_lora_delta_dev_shared`；q/k/v、cross k/v、ffn w1/w3 各 cast 一次 |
| 补：delta hidden 存 BF16 | `lcat_cuda.cu` | down GEMM 直出 `CUDA_R_16BF`，省一次转换 + 24 MB scratch |
| 补：UMT5 整链设备化 | `lcat_umt5.c`, `lcat_cuda.cu` | `umt5_layers_dev` + 两个新设备原语；主机循环保留为 `LCAT_UMT5_CPU=1` |

### 组件级验证基线（改动后逐位/近位不变）

```
lcat_dit_align_test   max 1.431198e-01 / cos 0.999990437（与改造前逐位相同）
                      LCAT_DIT_I8=1 + H6_LORA=dmd → cos 0.999439473（原 0.999428320）
lcat_l1_test          ALL PASS（dit gated vs dense cos 1.000000000，走 sol 分支）
lcat_j5_test          ALL PASS（lora-dmd-dev / lora-opsd-dev 走新共享路径）
lcat_umt5_test        ALL PASS，两条路径 cos 均 0.999999986
lcat_audio_test / lcat_dit_test / lcat_dev_ops_test   ALL PASS
lcat_vae_encoder_test 2/3 PASS（t13_h32_w32 超 2e-3 门限是**改造前就存在**的，
                      由 M9j conv 默认 bf16 引起；`LCAT_VAE_CONV_BF16=0` 时为 5.06e-4）
```

> **重要实测纠正**：UMT5 设备化**没有**带来分析文档预期的 6~10 s→1.5 s。
> 13-token 提示词下逐算子乒乓 < 3 MB，真正大头是每层读+反量化 ~193 MB
> ConvRot（24 层 4.6 GB）。热态设备链 4.95~5.34 s vs 主机链 5.77 s，仅 ~10%。
> 已写入 §53。

---

## 3. 中断点：P1-3 VAE Decoder 架构升级（刚开始调研，未改代码）

目标（`PERF_GAP_DEEP_ANALYSIS.md` 第 315 行附近）：VAE 解码 **40 s → 10~12 s**，
端到端省 ~30 s。分析文档给的两条路：

1. **首选：动态加载 cuDNN 9**（`cudnn_ops64_9.dll` / `cudnn_cnn64_9.dll`），
   `CUDNN_TENSOR_NDHWC` + BF16 + `IMPLICIT_PRECOMP_GEMM`，2 帧递归微块全 GPU；
   缺 DLL 时回退自研 im2col+GEMM。
2. **备选：自写 NDHWC Implicit-GEMM BF16/FP16-acc kernel** + 融合 RMSNorm/SiLU。

### 3.1 已查清的事实（恢复时不用重查）

**cuDNN 在机器上不存在。** 中断前执行的搜索：

```bash
find /d/AI -maxdepth 7 -iname 'cudnn*.dll'                 # 无结果
find '/c/Program Files/NVIDIA GPU Computing Toolkit' ...    # 无结果
find /d/AI /c/ProgramData -iname 'cudnn*.h'                 # 无结果
```

→ 若坚持"首选路径"，必须先获取 cuDNN 9 的 DLL + header + lib 并配进
`work/build-target.ps1` 的 INCLUDE/LIB（该脚本从 vswhere 组装 MSVC 环境）。
否则首选路径的"动态探测"永远走回退分支，等于白做。**建议先向用户确认是否
允许引入 cuDNN 依赖**，再决定走首选还是备选。

**当前实现就是 im2col+GEMM，且已 bf16 化。**

- 核心：`lcat_cuda.cu:3119 vae_conv3d_sgemm_dev`
  - `LCAT_VAE_CONV_BF16=0` 才回 TF32；默认 bf16。
  - im2col kernel 三个版本：flat `:2936`、bf16 `:2970`、
    tiled `:3019`（M10b 的默认路径，`LCAT_VAE_IM2COL=flat` 可 A/B）。
  - 分块大小 `LCAT_VAE_COL_BYTES`；`n_chunk = COL_BYTES / (2 * k_total)`；
    大张量走 `sc->dtmp` + `lcat_vae_conv_scatter_kernel`。
  - 剖析开关：`LCAT_VAE_CONV_PROF=1` 分桶打 im2col / GEMM / scatter 时间。
- 设备链已在 decoder 里：`up_dev_*`（`lcat_vae_decoder.c:985+`）、
  `head_dev_*`（`:1697+`）、`upblock_run_stream_dev_tup`（`:1355`）。
  也就是说 P1-3 的"2 帧微块全 GPU"部分 M9o/M10b 已经做了大半，剩下的瓶颈
  **只在 conv 算子本身**。
- 4 个 up block 的通道/残差配置在 `lcat_vae_decoder.c:316-328`：
  `BLOCK_IN={384,192,192,96}`、`BLOCK_OUT={192,192,96,96}`、
  `RES_IN` 三残差、`RESAMPLE_IDX={3,7,11,-1}`、`T_UP={1,1,0,0}`。

**M10b 实测的 conv 分桶（已优化后的 tiled 调度，GPU 共享时测的）：**

| 形状 | 调用数 | im2col 改前→改后 | GEMM | 说明 |
|---|---|---:|---:|---|
| 96→96 K=2592（up3 resblock） | 96 | 4137→2800 ms | 2679 ms | 最大头 |
| 192→192 K=5184（up2 resblock） | 96 | 2074→1408 ms | 1292 ms | |
| 96→3 K=2592（head） | 16 | 821→573 ms | 443 ms | |
| 384→384 K=10368 | 68 | 543 ms | 674 ms | |
| **合计** | | **8.3→5.7 s** | | im2col 已接近 HBM 上限 ~850 GB/s |

→ 关键洞察：im2col 已经被 M10b 优化到接近带宽上限，**再靠调调度压不出
30 s**。要拿分析文档许诺的 ~30 s，只能：
- (a) 引入 cuDNN 的 implicit GEMM（不物化列矩阵，直接消除 5.7 s 的 im2col
  写入 + 读取），即首选路径；或
- (b) 自写 implicit-GEMM kernel（工作量大），即备选路径。
单靠现有 `im2col + cublasGemmEx` 的微调**达不到目标**。

---

## 4. 下一步（按顺序）

1. **决策点**：向用户确认 cuDNN 依赖。
   - 同意 → 下载 cuDNN 9 for CUDA 13.3 / Windows x64，把
     `cudnn_ops64_9.dll`/`cudnn_cnn64_9.dll` 放到运行时 PATH，
     header/lib 加进 `work/build-target.ps1`；用 `LoadLibraryA`+
     `GetProcAddress` 动态绑定（缺失时保持现有回退）。
   - 不同意 → 走备选：为 96→96 / 192→192 / 384→384 / 96→3 四种形状写
     NDHWC implicit-GEMM bf16 kernel，融合 RMSNorm+SiLU。
2. 无论哪条路，**先在 `LCAT_VAE_CONV_PROF=1` 下抓一份当前基线分桶**
   （组件级，`lcat_vae_bench` 或 `lcat_l5_vae_test`，GPU 共享时只做功能验证
   不做定量对比），作为改动后的数值正确性参照。
3. 门禁（来自 `PERF_GAP_DEEP_ANALYSIS.md` §6）：
   - `lcat_l5_vae_test` cosine ≥ 0.999；
   - `lcat_vae_bench` 输出 fnv/rms/max 与基线一致或可解释；
   - 端到端 PSNR ≥ 35 dB、SSIM ≥ 0.96（**空载后**才做）。
4. 提交格式沿用前面四个 commit：说明"为什么改"+"验证证据"+"仍未做"。

---

## 5. 尚未开始 / 待空载

- **P1-1** DiT 全链路 BF16 激活：201 s 差距的主体（72%），数周量级重构。
- **P1-2** int8 GEMM epilogue 融合 + `adaln/swiglu_rotquant` 融合。
- **P1-3** 当前项（见 §3）。
- **Whisper**：bf16 权重实测 max abs 2.58（门限 1.36）被否决；FP16 需要另一
  checkpoint，不是改代码能解决。
- **端到端 `rep1/rep2` + `peak_gpu_mem_mb`**：等 GPU 完全空闲。

---

## 6. 恢复工作速查

```bash
cd /d/AI/convert/digitalhuman/LongCatNative
git status                                    # 确认为空
git log --oneline -6                          # HEAD 应为 2903167
# 构建
powershell -NoProfile -ExecutionPolicy Bypass -File work/build-target.ps1   -Targets lcat_vae_bench,lcat_l5_vae_test     # 注意要用 @() 数组形式调用
# 功能验证（不做计时对比）
./build-cuda/bin/lcat_l5_vae_test.exe
LCAT_VAE_CONV_PROF=1 ./build-cuda/bin/lcat_vae_bench.exe
```

相关代码位置：
- `native/engine/lcat_cuda.cu:3119` `vae_conv3d_sgemm_dev`（要改的核心）
- `native/engine/lcat_cuda.cu:2880/2936/2970/3019` 三个 im2col kernel
- `native/engine/lcat_vae_decoder.c:316-328` up block 配置
- `native/engine/lcat_vae_decoder.c:985+` up 设备链、`:1697+` head 设备链
- `native/engine/lcat_cuda.h:401/427` conv3d 设备 API 声明
- `docs/PERF_GAP_DEEP_ANALYSIS.md:315` P1-3 定义、`:360` 门禁
- `docs/PERF_ALIGNMENT_PLAN.md:2650` §36 M10b im2col 优化与分桶数据

---

## 7. P1-3 续作记录（cuDNN 后端已落地，未做性能验收）

### 7.1 依赖决策已解开

"机器上没有 cuDNN"只适用于 CUDA Toolkit 目录。实际 `venv_cu130` 的
PyTorch 2.9.1+cu130 自带完整 cuDNN 9：

```
D:/AI/ComfyUI_LongCat-Video-Avatar/venv_cu130/Lib/site-packages/torch/lib/
  cudnn64_9.dll  cudnn_ops64_9.dll  cudnn_cnn64_9.dll  ...
```

`cudnn64_9.dll` 是伞形 DLL，探测到 18/18 个所需 legacy API 全部导出
（`cudnnCreate` / `cudnnSetTensorNdDescriptor` / `cudnnSetConvolutionNdDescriptor` /
`cudnnConvolutionForward` / ...）。因此无需下载安装，也无需 header/import lib：
用 `LoadLibraryA` + `GetProcAddress` 运行时绑定，缺失时自动回退原路径。

### 7.2 实现（`native/engine/lcat_cuda.cu`）

- 新增 `lcat_cudnn_init()`：按 `LCAT_CUDNN_DLL` → PATH → 模块目录 /
  `LCAT_CUDNN_DIR` 顺序找 `cudnn64_9.dll`，绑定函数指针并创建 handle。
- 新增 `vae_conv3d_cudnn_dev()`：把 `[C,T,H,W]` 输入加 `pad_front` 个零帧
  （cuDNN 只支持对称 pad）后做 3D 卷积；权重 `[O,I,KT,KH,KW]` 与 cuDNN
  NCHW filter 布局天然一致；输出 `[1,O,T,H,W]` 直接写回调用方缓冲。
- 在 `vae_conv3d_sgemm_dev()` 入口按 `LCAT_VAE_CUDNN=1` 选择新路径，
  任何 cuDNN 失败都回退 im2col + cuBLAS。

**环境变量**（均为可选项，默认全关）：

| 变量 | 作用 |
|---|---|
| `LCAT_VAE_CUDNN=1` | 启用 cuDNN 后端 |
| `LCAT_CUDNN_DLL` | DLL 完整路径；不设则按 PATH / 模块目录查找 |
| `LCAT_VAE_CUDNN_DBG=1` | 打印回退原因 |
| `LCAT_VAE_CUDNN_ALGO` | 卷积算法，默认 1（IMPLICIT_PRECOMP_GEMM） |
| `LCAT_VAE_CUDNN_MATH` | mathType，默认 0；1=TENSOR_OP，2=ALLOW_CONVERSION |
| `LCAT_VAE_CUDNN_BF16=1` | BF16 x/w/y（**精度门禁不过**，见下） |

### 7.3 已做的独立模块验证（GPU 被占用，只验功能不计时）

```
lcat_k3_test   基线  max=3.0081e-03 rms=7.0298e-04 cos=0.999999354  ALL PASS
               cuDNN F32  max=4.2343e-04 rms=8.9988e-05 cos=0.999999989  ALL PASS
               （math=0/1/2 三者数值相同）
lcat_vae_bench 小几何 [16,6,8,14]->[3,21,64,112]：
               基线 rms=0.3132 max=0.8014 fnv=d8eb5541a7f1abd8
               cuDNN rms=0.3132 max=0.8022 fnv=54a7a2cd674fd6b1（均 finite）
lcat_l5_vae_test  cos=1.000000000  ALL PASS（不受影响）
lcat_vae_encoder_test 基线 t13 FAIL（既有问题）；
               cuDNN 下 t13 PASS（max 4.82e-3 -> 1.06e-3），无非 cuDNN 回归
```

关键负结果：**cuDNN 拒绝 BF16 x/w + F32 y**（workspace query 报
`CUDNN_STATUS_NOT_SUPPORTED`）；纯 BF16 x/w/y 虽可跑，但 K3 max 涨到
9.53e-3，超过 5e-3 门禁。所以默认是全 F32 张量（精度反而优于原 bf16
im2col 路径），TF32 math 的数值结果本次与默认一致。

### 7.4 尚未完成（必须等 GPU 空载）

- **性能未验收**：全 F32 cuDNN 是否比现有 bf16 im2col+cuBLAS 快是未知数，
  `LCAT_VAE_CUDNN_MATH=1/2` 的 TF32 路线也只验了精度。空载后必须用
  `LCAT_VAE_CONV_PROF=1` + 小几何 `lcat_vae_bench` 做同进程 A/B，再决定
  是否把开关转正 / 改默认。
- 未做端到端 `rep1/rep2`、PSNR/SSIM 与 `peak_gpu_mem_mb`。
- 若 TF32 仍不够快，再考虑 NDHWC 显式布局或 P2 的 implicit-GEMM 自研 kernel。

---

## 8. P1-2 续作记录（int8 GEMM epilogue 融合，已落地，未做性能验收）

### 8.1 改动

- `native/engine/lcat_cuda.cu`：`lcat_i8mm_kernel` 增加可选 epilogue 参数。
  `fused=0` 保持原 int32 写回；`fused=1` 在 MMA 写回时直接算
  `acc * xs[row] * ws[col] + bias[col]` 并写 F32，删掉 `acc_i32` 的整趟 HBM
  往返与 `lcat_i32_scale_kernel` 的一次发射。新增
  `lcat_cuda_dev_gemm_i8_mma_fused()` / `lcat_cuda_dev_linear_i8_mma_fused()`。
- `native/engine/lcat_dit_full.c` 的 `dev_linear_prepped()` 与
  `native/engine/lcat_dit_audio.c` 的 `ads_linear()`：按 `LCAT_I8_FUSED=1`
  选择融合路径；默认关闭。
- `native/tests/lcat_i8mm_test.c`：新增 `fusedcheck` 模式（小形状、无计时），
  对比融合与未融合的完整线性层输出。

### 8.2 已做的独立模块验证（GPU 共享，未计时）

```
lcat_i8mm_test fusedcheck
  fused vs unfused: 0/1048576 differ, max |d|=0 -> IDENTICAL
lcat_dit_align_test
  默认 bf16          cos=0.999990437  ALL PASS
  LCAT_DIT_I8=1      cos=0.999492041  FAILED（融合前后数字完全相同，既有现象）
  I8 + LCAT_I8_FUSED cos=0.999492041  FAILED（同上，无回归）
lcat_audio_test / lcat_j5_test
  默认 ALL PASS；I8 未融合与融合均为 FAILED/相同数值（既有现象，无回归）
```

> 注意：`LCAT_DIT_I8=1` 在 `lcat_dit_align_test` / `lcat_audio_test` 上的
> 精度不达标是**融合前就存在**的（见 §48），epilogue 融合只改变访存次数，
> 不改变算术顺序，因此数值逐位一致。

### 8.3 尚未完成（必须等 GPU 空载）

- 融合路径的耗时 A/B（`scale_i32` 约 1.3~3.4 ms/矩阵，预计单层省
  15~18 ms，但需实测）；
- 是否把 `LCAT_I8_FUSED` 转正为默认，必须等 I8 的精度方案解决后决定；
- 端到端 `rep1/rep2`、PSNR/SSIM、峰值显存。

---

## 9. Whisper fp16 vs int8_convrot 专用 W8A8（已实现，组件级 A/B 完成）

### 9.1 改动

- `native/engine/lcat_whisper.c`：新增 `LCAT_WHISPER_I8MMA`（默认 0）控制的
  int8_convrot 专用路径。`DEV_LIN` 在该路径下直接上传 `[n,k] int8 + [n] scale`，
  不物化 F32 权重；激活由 `lcat_cuda_dev_rotquant()` 旋转并量化，
  `lcat_cuda_dev_gemm_i8_mma_fused()` 在 MMA 写回时融合 `xs×ws+bias`。
  fp16 checkpoint 没有 ConvRot payload，自动回退原 F32 路径。
- `LCAT_WHISPER_MEMPROF=1`：在层边界与权重上传后采样 `cudaMemGetInfo`，输出
  相对首次采样的峰值显存增量。
- `native/tests/lcat_whisper_test.c`：新增 encode 同步计时、CUDA 显存前后值、
  池化 scratch 统计，以及 `LCAT_WHISPER_TEST_DUMP` 全量输出导出。

### 9.2 已做的组件级验证

- 1 层：fp16 与 int8 dequant+F32 均 `ALL PASS`；W8A8 `SOME FAIL`
  （`l0_out` max 2.6097e-02 / rms 2.3119e-03 / cos 0.999989017）。
- 32 层热缓存：fp16 / dequant+F32 `ALL PASS`，final cos 0.999999711；
  W8A8 `SOME FAIL`，final max 4.7735e+00 / rms 3.2036e-02 /
  cos 0.999141109。
- 直接导出对比 W8A8 vs dequant+F32：`x0` 逐位相同，`l0_out` max 2.6101e-02，
  `final` max 4.7699e+00，与对 fp16 参考的误差一致 → 是量化激活的固有误差，
  不是接线错误。
- 显存峰值增量：fp16 / dequant+F32 均 150 MiB，W8A8 132 MiB（-18 MiB / -12%）。
- 分层 GEMM 三次平均：fp16 390.5 ms、dequant+F32 375.3 ms、W8A8 339.2 ms；
  W8A8 的 Linear 快 9.6–13.1%，但 32 层整链只快约 2–4%。
- 首轮 6.8–6.9 s 是权重文件冷读，性能取热缓存 rep2/rep3。

### 9.3 决策与未完成

- W8A8 路径保持 opt-in，不作为默认；它验证了专用优化可行，但未过现有数值门禁。
- 完整数据、表格与命令见 `docs/PERF_ALIGNMENT_PLAN.md` §54。
- 端到端 `rep1/rep2`、PSNR/SSIM、空载 GPU A/B 仍待做；不要把本轮组件级数字
  当成完整视频生成收益。
