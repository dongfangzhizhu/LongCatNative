# LongCatNative vs ComfyUI_LongCat-Video-Avatar 性能差距全面分析与优化开发指南

> **文档目的**：基于 `LongCatNative`（C/CUDA + .NET 封装）、`ComfyUI_LongCat-Video-Avatar`（PyTorch + ComfyUI + `comfy_kitchen` + `comfy-aimdo`）以及上游源码 `LongCat-Video` 的三方代码级与实测级深度对比，全面定位当前 3.2×～3.7× 端到端性能差距的真实根因，纠偏既往归因中的盲区与隐患，并给出可落地的排查方法论与分阶段性能提升路径，用于指导后续工程开发。
>
> **迭代记录**：
> - **v1（§1–§6）**：初始基线分析与 P0/P1/P2 优化蓝图。
> - **v2（§7–§8，2026-12-02 增补）**：针对最新一轮代码改动（P0-1/P0-2/P0-3/P0-4、P1-2 Epilogue 融合、P1-3 cuDNN 3D 卷积、Whisper I8MMA）与配套文档（`docs/PROGRESS_HANDOFF.md`、`docs/PERF_ALIGNMENT_PLAN.md` §50–§54）的**全面代码级审核、发现的 6 类 Bug/隐患、文档结论纠偏，以及重排后的可执行后续任务清单**。
> - **v3（§8 更新 + §9，2026-12-02 增补）**：**梯队 A（6/6）、梯队 C（6/6）、梯队 D-1 & D-2（2/3）全部完成开发、分模块隔离验证并提交**（`36c12e6` → `0d90494`，共 10 个已验证提交），单模块性能已全面追平并多处反超 ComfyUI（Wan2.1 VAE 解码 **45.1 s → 7.9 s，反超 ComfyUI 10.3 s**；DiT 生产形状 `T=24` 稠密注意力 **146.7 ms → 82.9 ms (257 TFLOPS)**、SOL 注意力 **~50 ms → 23.4 ms**、SOL 单层 **~115.1 ms**、流送层异步预取 `devdeq 25 ms → 0.0 ms`）。余下 **梯队 B（空载 24 GB 端到端全量验收 + 默认开启 `LCAT_DIT_I8=1`）** 与可选 **D-3（CUDA Graph）** 待 GPU 空载后统一联调。
>
> **基准环境与口径**：NVIDIA GeForce RTX 4090 24 GB（Ada `sm_89`，实测 BF16 稠密峰值 ~174 TFLOPS、FP16-FP16acc ~330 TFLOPS、INT8 稠密峰值 ~330 TOPS、HBM 带宽 ~920 GB/s、PCIe 4.0 x16 Pinned ~24 GB/s / Pageable ~10.9 GB/s）；统一权重 `C:\AI_Models\LongCat`（`longcat-avatar-1.6_int8_convrot`、`umt5_xxl_int8_convrot`、`whisper_large_v3_encoder_fp16`、`wan_2.1_vae`、DMD/OPSD rank-128 BF16 LoRA）；统一输入 `480×832`、5 s 音频、seed=42、mode=`sol`、8 步、Bypass LoRA、2 段 × 93 帧（共 16 次 DiT 48 层前向 + 2 次 VAE 解码）。

---

## 1. 核心结论摘要

### 1.1 先定性：差距不在 .NET 封装层，100% 在原生 C/CUDA 引擎与执行架构

- **源码验证**：`LongCatNative/dotnet/src/LongCatNetRuntime/LcatRuntime.cs` 通过单次 `NativeMethods.Generate` P/Invoke 调用进入 `src/lcatrt.c:gen_longcat`，整个 48 层采样、VAE 编解码与封装全部在原生 C/CUDA 侧闭环执行，跨 FFI 边界仅传递少量低频进度回调，开销在微秒级。
- **实测验证**（`bench/stage_gap_analysis.log`）：.NET 侧采集的各原生阶段耗时之和（~382 s）与端到端总时长（383.44 s）完全吻合，不存在隐藏的托管层拷贝或 GC 停顿。
- **补充发现**：.NET WebUI 连续第二次运行（`rep2` 热态 451.17 s）反而比首次（`rep1` 冷态 383.44 s）慢 68 s，**并非 .NET 内存泄漏**，而是原生侧在每段与每次作业结束时反复销毁全部 GPU 缓存（`lcat_dit_release_cache`）+ 23.7 GB/24 GB 贴边运行导致 Windows WDDM 显存碎片化与隐式系统内存分页所致。

### 1.2 端到端逐阶段实测差距全景

| 阶段 | ComfyUI (Python 热 / 冷) | LongCatNative (默认 BF16 冷 / 热) | LongCatNative (M11i `LCAT_DIT_I8=1`) | 绝对差距 (vs Py 热) | 倍数 | 占总差距比例 |
|---|---|---|---|---|---|---|
| **DiT 采样 (16 次 48 层前向)** | **90.73 s** (冷 98.33 s)<br>稳态 **5.11~5.64 s/前向** (**~106 ms/层**) | **292 s** (137s + 155s)<br>稳态 **12.88 s/前向** (**~268 ms/层**) | **~245 s**<br>稳态 **10.92 s/前向** (**~228 ms/层**) | **+201 s** (BF16)<br>**+154 s** (I8+fold) | **3.2×**<br>**2.7×** | **~72%** |
| **VAE 解码 (2 段 × 93 帧)** | **10.34 s** (冷 11.21 s)<br>**5.17 s/段** | **44 s** (M10b 后 ~40 s)<br>**19.9~22 s/段** | **~40 s** | **+30~34 s** | **3.9~4.3×** | **~12%** |
| **VAE 编码 (ref 1 帧 + prev 13 帧)** | **< 1.0 s** (含在节点内部) | **25 s** (ref 3 s + **prev 22 s**；rep2 达 **33 s**) | **~25 s** | **+24 s** | **> 25×** | **~8.5%** |
| **Text 编码 (UMT5-XXL)** | **0.00 s** 热 (冷 1.97 s，有缓存) | **6~10 s** (无缓存，每次重算) | **6~10 s** | **+6~10 s** | 冷 **3~5×** | **~2.5%** |
| **Whisper 编码 (Large-v3)** | **0.60 s** 热 (冷 0.95 s；纯前向 80.6 ms) | **7 s** (M10a 后 5 s；M11d 后 ~3.5 s) | **~3.5~5 s** | **+3~6.4 s** | **6~11×** | **~2%** |
| **段间缓存销毁与重建 / VAE 重载** | **0 s** (DynamicVRAM 常驻) | **~5~8 s** (`vae_load` 1~2s ×2 + 重建 20 层常驻 & RoPE) | **~5~8 s** | **+5~8 s** | — | **~2%** |
| **写 MP4 (NVENC + AAC)** | **1.69 s** (冷 2.36 s) | **2 s** (纯 `lcatrt_write_mp4` 仅 **0.47 s**) | **2 s** | **原生更快 3.6×** | **0.28×** | **0%** |
| **端到端总计** | **103.75 s** (冷 116.30 s) | **383.44 s** (rep2 漂移 451.17 s) | **336.2 s** | **+232 ~ +280 s** | **3.2~3.7×** | **100%** |

> **口径说明**：ComfyUI 输出 173 帧（93 + 80 未按音频尾截断），LongCatNative 截断输出 125 帧；但两边在 DiT 采样阶段均执行完整 `2 段 × 8 步 = 16 次` 48 层前向（每段 `T=24` latent 帧），VAE 均完整解码 `2 × 93` 帧后再裁剪。因此**计算负载完全一致，上述耗时对比具备严格可比性**。

### 1.3 为什么 ComfyUI 能跑到 5.1 s/前向、103 s 端到端？（三方架构全景对比）

通过直接审计 `ComfyUI_LongCat-Video-Avatar` 的启动参数（`启动.bat`）、运行日志（`comfyui_cu130.log`）以及底层 `comfy_kitchen` / `comfy-aimdo` 源码，并与 `LongCat-Video` 上游和 `LongCatNative` 逐项对照，真相非常清晰——**ComfyUI 跑快的根本原因不是 PyTorch 框架本身，而是整套专为 Ada/Ampere 定制的底层运行时栈**：

| 维度 | `LongCat-Video` (上游源码) | `ComfyUI_LongCat-Video-Avatar` (实际运行的参考版) | `LongCatNative` (当前实现) | 差距根源 |
|---|---|---|---|---|
| **激活精度** | BF16（仅 modulation/head 用 FP32） | **全程 BF16**（2 B/elem） | **全程 FP32**（4 B/elem） | 显存占 2×、带宽占 2×、迫使激活反复 Cast |
| **DiT 线性层算子** | BF16 / Weight-Only INT8 反量化 | **默认 W8A8 INT8 ConvRot** (`comfy_kitchen` CUTLASS SM89，265~374 TOPS，**Epilogue 融合 scale+bias+residual**) | 默认 BF16 反量化（165 TFLOPS）；`LCAT_DIT_I8=1` 用自研 MMA（280~327 TOPS）但 **未融合 Epilogue**（写 int32 再二次读写 `scale_i32`） | 算力峰值差 1.8~2×；I8 路径多出 15~20 ms/层 HBM 往返 |
| **DiT 注意力算子** | FlashAttention-2/3 + BSA (Triton) | 启动带 `--use-ck-attention`：**稀疏层 `sol_attn` (INT8 QK + FP16 PV)**；**稠密层/Cross/Audio 全走 `comfy_kitchen` INT8 Attention** | 稠密层与稀疏层均走 **BF16 MMA + FP32 累加**（165 TFLOPS），且 `sol_attn` 需额外分配 2×818 MB `d_qpad/d_sol` | 稠密层 147 ms、稀疏层 45 ms；理论天花板差 **2×** |
| **Bypass LoRA (rank=128)** | 动态挂接 LoRA 模块 | **`BypassForwardHook`**：全部 48 层 LoRA (~1.1 GB BF16) 一次性常驻 GPU，在 BF16 激活上跑 2 次小 cuBLAS GEMM + inplace `add_`（~5.5 ms/层，**零二次量化损**） | `g_lora_gpu_cache` **仅缓存 1 层** + 每次重做 FP32↔BF16 转换（导致 delta 耗时 **77 ms/层 = 3.69 s/前向**）；被迫改用有损的 `int8 fold`（且存在严重双折 Bug） | Delta 路径慢 **14×**；Fold 路径引入 7 dB 精度损与 Bug |
| **显存管理与权重流送** | 单卡全驻 / 多卡 Context Parallel | **`comfy-aimdo` VBAR + `cudaMallocAsync` + 13 GB Pinned RAM + 2 条异步 Offload Stream + `malloc_graph`**，15.2 GB INT8 权重几乎全驻且流送与计算 100% 重叠 | **0 条自定义 CUDA Stream、0 处 `cudaMemcpyAsync`**；非权重工作集高达 **17.4 GB**，仅 20/48 层常驻，28 层每步同步 Pageable PCIe 拷贝（10.9 GB/s），段间全清缓存 | 流送+反量化耗时 +56 ms/层 × 28 层；段间冷启动；rep2 碎片漂移 |
| **RoPE 位置编码表** | 按需计算 `[1, N, 1, 128]` | `[1, N, 1, 128]`（~49 MB） | 按 `[noise_len, 4096]` FP32 把 32 个 head 重复存 32 份（**1.58 GB**！） | 白占 **1.53 GB** 宝贵 VRAM（32× 放大） |
| **VAE 解码 (Wan 2.1)** | PyTorch cuDNN BF16 Conv3d | **cuDNN 9.10+ BF16 Implicit-GEMM/Winograd** + `run_up` 2 帧微块递归流水（零 Host 搬运，**5.17 s/段**） | 自研 `im2col` (写 16.6 GB!) + `cublasGemmEx` BF16 + `scatter` + Host staging IO（**19.9~22 s/段**） | im2col 读/写放大 + N=96 小矩阵 cuBLAS 低效（~58 TFLOPS） |
| **VAE 编码 (ref + prev)** | PyTorch cuDNN BF16 全 GPU | 全 GPU cuDNN BF16（**< 0.5 s**） | **逐算子 Host↔Device 同步乒乓**（`lcat_vae_encoder.c` 调 `_f32` 非 `_dev` 接口），13 帧来回搬 **84 GB**（**22~29 s**！） | **重大遗漏项**，单此一项可立省 >22 s |
| **UMT5 / Whisper** | 全 GPU BF16/FP16 | 全 GPU + 节点结果缓存（热态 UMT5 **0.00 s**，Whisper **0.60 s**） | UMT5 逐层 Host 乒乓 + F32 SGEMM + 无缓存（6~10 s）；Whisper 每次重读 1.26 GB 权重 + F32 SGEMM（3.5~5 s） | 可回收 ~10~14 s |

---

## 2. 逐项深度根因剖析（代码级实证）

本节按“影响面与可回收时间”从高到低拆解 **9 大根因**，并特别标注过去分析中**遗漏的关键项**与**新发现的正确性 Bug**。

### 根因 1（总源头）：17.4 GB 非权重显存工作集引发的“显存多米诺效应”

- **源码位置**：
  - `LongCatNative/native/engine/lcat_dit_full.c:644-656`（显存预算实测表）
  - `LongCatNative/native/engine/lcat_dit_full.c:2140-2375`（`self_attn_dev`）
  - `LongCatNative/native/engine/lcat_dit_full.c:3781-3809`（RoPE 表构建与上传）
  - `LongCatNative/native/engine/lcat_dit_full.c:1590-1690`（`ffn_dev_run_normed`）
- **机制拆解**：
  在 480×832 生产形状（`rows = 48360`, `total_kv = 49920`, `D = 4096`）下，原生引擎的非权重工作集高达 **17.4 GB**，远超 ComfyUI（~4~6 GB）。具体显存账目如下：
  1. **全链路 FP32 激活 + 无生命周期复用**：进入 `self_attn_dev` 时，一次性同时分配并持有 `d_x`、`d_nm`、`d_q`、`d_k`、`d_v`、`d_kall`、`d_vall`、`d_att`、`d_o`、`d_qpad`、`d_sol` **共 11 个全序列 FP32 缓冲**（每个 792~818 MB，合计 **~8.9 GB**），外加 `asc->k/v`（818 MB）和 `scratch`（396 MB）。实际上：
     - `d_nm` 在 QKV 投影与 LoRA 后即可立即释放/复用给 `d_att`；
     - `d_k` / `d_v` 根本不需要先单独分配再拷贝到 `d_kall` / `d_vall`，可直接向 `d_kall + cond_kv * D` 切片写入，立省 **1.6 GB** + 1.6 GB D2D 拷贝；
     - `d_qpad` 和 `d_sol`（共 **1.64 GB**）仅为在前面补 `cond_kv` 行零以迎合 `sol_attn` 的正方形输入接口，完全可以通过在 `sol_attn` kernel 中传 `q_offset = cond_kv` 彻底消灭！
     - `d_o` 可直接复写 `d_q` 或 `d_att` 槽位。
  2. **32 倍冗余的 RoPE 表**：`lcat_dit_full.c:3783,3792` 将 `cos/sin` 扩展为 `[noise_len, 4096]` FP32（每个 head 存一模一样的 128 维），占用 **1.58 GB VRAM**（`pe_noise` Host 再占 1.58 GB）。而 RoPE 在 32 个 head 间完全共享，仅需 `[noise_len, 128]`（49 MB）即可——单此一项就可**白赚 1.53 GB VRAM**（够多常驻 5~6 层 DiT 权重！）。
  3. **FP32 vs BF16 的全局 2× 膨胀**：如果 DiT 主干激活改为 BF16，上述所有激活缓冲瞬间减半（单张量 800 MB → 400 MB），`self_attn_dev` 峰值可从 ~10.2 GB 骤降至 **~2.5 GB**！
- **多米诺连锁后果**：
  - 17.4 GB 激活工作集把 24 GB 显存挤到只剩 ~6.6 GB 给权重 → `LCAT_DIT_WRES_PCT` 被迫锁在 60%（**仅 20/48 层常驻**）；
  - 剩余 28/48 层被迫在全部 16 次前向中反复经 PCIe 流送（`28 × 270 MB × 16 = 121 GB` 同步传输）；
  - 无法与 241 MB 的 VAE 共存，迫使每段结束调用 `lcat_dit_release_cache()` 清空全部常驻权重。

---

### 根因 2（DiT 算力差距 #1）：注意力内核精度代差（BF16 MMA vs INT8 QK + FP16 PV）

- **源码位置**：
  - ComfyUI：`ComfyUI_LongCat-Video-Avatar/启动.bat:27`（`--use-ck-attention`）、`comfy/ldm/modules/attention.py:945-948`、`comfy_kitchen/backends/eager/sol_attn.py:7-8`、`comfy/ldm/wan/model_longcat.py:121-137`
  - LongCatNative：`native/engine/lcat_cuda.cu:1553`（`lcat_fa2_bf16_d128_kernel`）、`native/engine/lcat_cuda.cu:4502`（`sol_fa2_bf16_d128_kernel`）
- **实测账本**（`PERF_ALIGNMENT_PLAN.md` §47.2，35880+1560 token）：
  - 稀疏层（44 层）：**45.2 ms/层**（占单层有效计算时间近一半）
  - 稠密层（layer 0/1/46/47，以及 step 0 因 `sol_start_percent=0.15` 导致的**全 48 层稠密**）：**146~147 ms/层**！
  - 粗算 16 次前向（含 2 段各 1 步全稠密 + 14 步稀疏）：
    - 2 步全稠密：`2 × 48 × 0.147 s = 14.1 s`
    - 14 步稀疏：`14 × (4 × 0.147 + 44 × 0.0452) = 36.1 s`
    - 仅 Self-Attention 总计约 **~50 秒**（不含 Cross-Attn / Audio-Attn / Cond-Attn）！
- **差距根因**：
  1. **硬件峰值天然差 2×**：RTX 4090 上 `mma.m16n8k16.bf16.f32` 峰值仅 **165 TFLOPS**；而 `comfy_kitchen` 的 `sol_attn` 和 `attention_comfy_kitchen_int8`（SageAttention 架构）对 $QK^T$ 做 per-block/per-warp INT8 量化走 **`mma.m16n8k32.s8.s8.s32`（330 TOPS）**，对 $PV$ 走 **`mma.m16n8k16.f16.f16`（FP16 累加，330 TFLOPS）**，两条路径吞吐都是 BF16-FP32acc 的 **2 倍**！
  2. **额外开销**：
     - `sol_pack_centered_kv_kernel` 每层都要读 FP32 K/V 再写 BF16 K/V（~1.2 GB 流量）；
     - `sol_fa2_bf16_d128_kernel:4554` 计算非 exact 块的 pooled term 时，128 个线程各自串行遍历全部 `N=780` 块（未按 warp/block 分摊归约）；
     - `sol_next_exact` 在循环内线性扫描 `uint8_t ex_row[N]`，而非在路由阶段直接生成紧凑的 exact block 索引列表 `int16_t exact_idx[nb][max_k]` + `count`。
     - `self_attn_dev:2320` 为了 `cond_kv` 前缀，每层都要 `zero(d_qpad) + copy(d_q -> d_qpad) + copy(d_sol -> d_att)`，平白多出 **~2.5 GB/层** HBM 拷贝！

---

### 根因 3（DiT 算力差距 #2）：W8A8 INT8 Linear 未融合 Epilogue / 未共享预处理 + M11i 严重双折 Bug

- **源码位置**：
  - `native/engine/lcat_cuda.cu:6344-6508`（`lcat_i8mm_kernel` / `lcat_cuda_dev_linear_i8_mma`）
  - `native/engine/lcat_cuda.cu:6060-6133`（`lcat_rotquant_row_kernel` / `lcat_i32_scale_kernel`）
  - `native/engine/lcat_dit_full.c:2510-2557`（M11i int8 LoRA fold 逻辑）
- **现状亮点与缺口**：
  - 亮点：M11g 自研的 `lcat_i8mm_kernel` 在生产形状上已做到 **280~327 TOPS（99% 稠密峰值）**，单论 MMA 内核已经追平甚至局部超越 CUTLASS。
  - **缺口 1（未融合 Epilogue）**：`lcat_i8mm_kernel:6441-6462` 直接将 `int32_t acc` 写回全局显存，随后再启动 `lcat_i32_scale_kernel` 读取 `int32` 并写出 `float`。按 §47.3 实测：
    - 4096×4096：`scale_i32 = 1.28 ms`（占整个 Linear 的 **21%**）
    - 4096×11008：`scale_i32 = 3.42 ms`（占整个 Linear 的 **23%**）
    - 单层 10+ 个大矩阵合计白白消耗 **~15~18 ms/层 ≈ 0.8 s/前向 ≈ 13 s/作业**！
    - 把 `xs[row] * ws[col] + bias[col]`（以及可选的 `residual + gate * out`）直接融进 `lcat_i8mm_kernel` Epilogue 并在写出前转为 BF16，可将此 13 s **几乎归零**！
  - **缺口 2（未融合激活前处理）**：
    - `adaLN (LayerNorm + affine)` → 写 FP32 `d_nm` → `rotquant` 读 FP32 `d_nm` 写 INT8；完全可以合并为一个 `adaln_rotquant_kernel`（单遍读取 `x`，零 `d_nm` 物化！）；
    - FFN 的 `silu(h1) * h3` → 在 I8 路径被迫写 FP32 `d_g`（`lcat_dit_full.c:1580`，每 chunk 360 MB~1.58 GB）→ `rotquant` 再读 `d_g`；完全可以合并为 `swiglu_rotquant_kernel`（直接从 `h1, h3` 产出旋转后的 INT8 `q_i8 + xs`，彻底消灭 `d_g`！）；
    - `lcat_rotquant_row_kernel` 目前读 4B FP32，切到 BF16 激活后读取带宽直接减半（0.81 ms → ~0.45 ms）。
  - **缺口 3（Cross-Attn K/V 重复计算）**：`cross_attn_dev` 在 8 个采样步中每步都重新对恒定不变的 `d_ctx`（text embedding）做 `K = W_k @ ctx`、`V = W_v @ ctx` + RMSNorm（虽然 ctx=512 较小，但 48 层 × 16 步可轻易在段首缓存，顺带省去每层 `d_ctx` 上传/投影）。
- **🚨 重大正确性 Bug 发现（M11i 原地双折）**：
  - 在 `lcat_dit_full.c:1005-1011`，常驻层 `0..19` 的 `dw->i8[i]` 直接指向 `pool->resident.layers[layer].q[i]`（无拷贝）。
  - 在 `lcat_dit_full.c:2514-2541`，当步数从高噪 DMD LoRA（步 0..3）切换到低噪 OPSD LoRA（步 4..7）时：
    ```c
    if (wpool->fold_adapter != adapter) {
        memset(wpool->fold_mask, 0, sizeof(wpool->fold_mask));
        wpool->fold_adapter = adapter;
    }
    ```
    代码清空了 `fold_mask`，然后直接对**已经被原地修改成 `W_base + DMD` 的 `devw.i8[i]`** 再次执行 `lcat_lora_fold_into_i8(..., OPSD)`！
  - **结果**：在步骤 4..7，常驻层 `0..19` 的实际权重变成了 **`W_base + DMD + OPSD`**，而流送层 `20..47`（每次从 safetensors 读原始权重）是 **`W_base + OPSD`**！这直接污染了生成质量，也是 §49.6 中 fold 比 delta PSNR 骤降 7 dB（38.34 → 31.10 dB）的重要诱因之一！
  - **正确解法**：不要把 LoRA 有损重折进 INT8 权重！改用下文“根因 5”的 **高速 GPU 常驻 BF16 Bypass LoRA Delta**（与 ComfyUI 100% 一致，零精度损失、切换 LoRA 零开销、总成本 < 0.3 s/前向）。

---

### 根因 4（系统级并行缺失）：0 Stream、0 异步预取、Pageable 同步流送 + 段间清空缓存

- **源码位置**：
  - `native/engine/lcat_cuda.cu`（全文件 `cudaStream` = 0、`cudaMemcpyAsync` = 0）
  - `native/engine/lcat_dit_full.c:661,1043-1062`（28 层同步加载）
  - `src/lcatrt.c:1062,1141`（段间 & 作业结束 `lcat_dit_release_cache()`）
- **实测损耗**：
  1. **28 层流送完全串行阻塞 GPU**：§46.2 实测每层权重 H2D 需 **24.6 ms**（Pageable 10.9 GB/s），§47.2 实测流送层 FFN 耗时 **111.8 ms** vs 常驻层 **55.7 ms**（单层多 **+56.1 ms**）。28 层 × 16 前向 = **~25 秒**纯 PCIe 阻塞等待！
  2. **对比 ComfyUI**：`comfyui_cu130.log:26-27` 明确启用：
     - `Enabled pinned memory 13013.0 MB`（Pinned DMA 速度达 **22~26 GB/s**，是 Pageable 的 2.2×）
     - `Using async weight offloading with 2 streams`（`prefetch_queue_pop` 在计算第 `i` 层时，在独立 `copy_stream` 上异步 DMA 第 `i+1` 层权重与 cond K/V，与 ~100 ms 的单层计算完全重叠，**暴露的 PCIe 延迟趋近于 0 ms**！）
  3. **段间/跨作业销毁常驻池**：`lcatrt.c:1062` 在每段采样结束后强制销毁 `g_dit_cache`（~5.5 GB 常驻权重 + 1.58 GB RoPE + 所有 scratch），随后才加载仅 241 MB 的 VAE；下一段再从零重新分配、读盘、上传。一旦解决根因 1 将非权重显存压到 4 GB 以内，**DiT INT8 全 48 层（~13 GB）+ LoRA（~1.1 GB）+ VAE（~0.24 GB）+ 激活（~3.5 GB）总计 ~18 GB，可直接全部常驻在 24 GB RTX 4090 上，连流送都不需要！**

---

### 根因 5（Bypass LoRA 14× 劣化）：单层 GPU 缓存 + 重复 FP32↔BF16 Cast

- **源码位置**：
  - `native/engine/lcat_lora.c:444-491`（`g_lora_gpu_cache` 仅缓存单层）
  - `native/engine/lcat_cuda.cu:5805-5849`（`lcat_cuda_dev_lora_bf16_add`）
- **为什么 LongCatNative 的 `int8 + delta` 花了 3.69 s/前向（77 ms/层）？**
  理论计算：`m=35880, k=4096, r=128, n=4096` 的两步低秩 GEMM 仅 `75.2 GFLOP`，在 RTX 4090 BF16 Tensor Core 上仅需 **~0.45 ms/矩阵**（10 矩阵 ≈ **5.5 ms/层 ≈ 0.26 s/前向**）。原生版慢了 **14 倍** 的原因全在实现细节：
  1. `g_lora_gpu_cache` 每次 `layer` 变化都调用 `lora_gpu_cache_clear()` 释放显存，再 `alloc + 同步 pageable upload` 当前层 10 对 rank-128 权重（~25 MB/层 × 48 = 1.2 GB/前向，同步 PCIe 阻塞）；
  2. `lcat_cuda_dev_lora_bf16_add` 每次调用都执行 `launch_f32_to_bf16(x_dev, x_bf16)`，导致 Self-Attn Q/K/V 对同一个 `d_nm`（792 MB）重复转换 **3 次**，FFN W1/W3 重复转换 **2 次**；
  3. `lora down` 输出 `FP32 h_f32`，再起一次 `f32_to_bf16` 转回 `h_bf16`，`lora up` 以 `beta=1.0` 读写 **FP32** `out_dev`（792 MB 读 + 792 MB 写 = 1.58 GB/矩阵）。
- **收益**：修复上述三点（全部 48 层活跃 LoRA 一次性常驻 GPU 仅占 ~1.1 GB + 复用已转换的 BF16 输入 + `h` 直接输出 BF16 + 激活全局 BF16），Bypass LoRA Delta 可从 **3.69 s/前向 → ~0.28 s/前向（省 ~54 s/作业）**，且**彻底摆脱有损的 INT8 二次重折及其 Bug**！

---

### 根因 6（被历史分析遗漏的超级快赢项）：VAE Encoder (`vae_encode_prev`) 仍为逐算子 Host 乒乓（22~29 s → < 1 s）

- **源码位置**：
  - `bench/stage_compare_dotnet.log:22,48`（实测 `vae_encode_ref = 3~4 s`，`vae_encode_prev = 22~29 s`！）
  - `native/engine/lcat_vae_encoder.c:351-395`（调用 `lcat_cuda_vae_conv3d_f32`、`lcat_cuda_vae_rms_norm_f32`、`lcat_cuda_vae_attention_f32`）
  - `native/engine/lcat_cuda.cu:4028-4034`（注释明确承认 `vae_encode_prev` 搬运了 **~84 GB** 激活！）
- **根因**：
  `lcat_vae_decoder.c` 在 M8m~M10b 完成了设备常驻化改造，但 **`lcat_vae_encoder.c` 完全没有设备化**！它对 13 帧 overlap 图像逐层在 CPU 上分配 5D 张量、每次 Conv3d / RMSNorm / Attention 都执行 `Host → Pinned Staging → Device → Sync → Device → Pinned Staging → Host` 的完整往返，总计搬运 **~84 GB**，硬生生吃掉了 **22~29 秒**（rep2 达 29 s + ref 4 s = **33 s**）！
- **收益**：复用 `lcat_vae_decoder.c` 已有的设备常驻接口（`lcat_cuda_vae_conv3d_dev`、`lcat_cuda_vae_rms_norm_dev`、`lcat_cuda_vae_silu_dev`、`lcat_cuda_vae_add_dev`），将 Encoder 整链设备化（仅首尾传 1 次 RGB 与 1 次 latent），**预计 25~33 s → ~1~1.5 s（立省 22~30 s，工程量极小，1~2 天可完成）**！

---

### 根因 7（VAE Decoder 4× 差距）：显式 `im2col` + 小 N 低效 GEMM vs cuDNN 9.x Implicit-GEMM / Winograd

- **源码位置**：
  - ComfyUI：`comfy/ops.py:705-710`（`torch.cudnn_convolution` BF16）、`comfy/ldm/wan/vae.py:363-399`（`run_up` 递归 2 帧微块）
  - LongCatNative：`native/engine/lcat_cuda.cu:2963-3155`（`lcat_vae_im2col_bf16_tiled_kernel` + `cublasGemmEx`）
- **实测拆解**（单段 93 帧 480×832，`stage_gap_analysis.log:106-139`）：
  - `im2col`：**5.7 s**（即使 M10b 已做到 850 GB/s HBM 带宽极限，写放大 9×~27× 无法突破，仅 up3 一次列矩阵写入量就达 **16.6 GB**）
  - `cuBLAS BF16 GEMM`：**5.5 s**（受限于 `N = out_c = 96` 且输出 F32，仅跑到 ~58 TFLOPS，不到峰值 35%）
  - 其余（RMSNorm / SiLU / Upsample / Host Strided IO / `vae_load`）：**~8.7 s**（合计 **19.9 s/段**，2 段 **~40 s** vs ComfyUI **10.34 s**）
- **为什么 ComfyUI 只需 5.17 s/段？**
  1. **cuDNN 9.x Implicit-GEMM / Winograd 3D 卷积**：根本不在 HBM 中物化 `im2col` 列矩阵，直接通过共享内存滑窗完成 3×3×3 卷积，带宽需求降低 **9×~27×**；
  2. **BF16 全程激活 + `run_up` 2 帧递归微块**：在 ComfyUI `Decoder3d.run_up` 中，每次 `upsample3d` 后立刻拆成 2 帧送入后续高分辨率层（up2/up3/head），峰值激活显存仅需几百 MB，**零 Host Staging 拷贝**（而 LongCatNative 仍存在 `vae_frames_staged` Host↔Device 拷贝）；
  3. **FP16-FP16acc / `comfy_kitchen` NDHWC 卷积路线**（`fp16_conv3d` + `group_norm_silu_pad3d`）：可选的更高上限路线（RTX 4090 上 FP16 累加可达 330 TFLOPS）。
- **最优工程路径**：
  - **路径 A（性价比最高，推荐首选）**：在 `CMakeLists.txt` 中可选动态加载或链接 **cuDNN 9**（`cudnn_ops64_9.dll` / `cudnn_cnn64_9.dll`，目标机已有 NVIDIA 驱动与 CUDA/cuDNN 环境，或随包分发），用 `cudnnConvolutionForward`（`CUDNN_TENSOR_NDHWC` + `CUDNN_DATA_BFLOAT16` / `HALF` + `CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM`）直接替换 `vae_conv3d_sgemm_dev`，同时将 VAE 解码器改为 **2 帧递归微块全 GPU 常驻（对齐 `vae.py:run_up`）** + BF16 激活！预计 **40 s → 9~12 s（立省 ~28~30 s，直接对齐 ComfyUI）**！
  - **路径 B（纯零外部依赖路线）**：若必须保持无 cuDNN 依赖，则需自研 **NDHWC Implicit-GEMM 3×3×3 Conv3d Tensor-Core CUDA Kernel**（重点覆盖 `96→96`、`192→192`、`384→384`、`96→3` 四个热点形状），并用 FP16 累加；工作量约 2~3 周。

---

### 根因 8（前处理阶段累计 ~10~15 s 差距）：UMT5-XXL 与 Whisper

- **UMT5-XXL (`native/engine/lcat_umt5.c:83-112`)**：
  1. 逐层 `dequant_device → matmul_f32_device_b (上传+F32 SGEMM+下载) → free_device`，全链路 Host 乒乓 + 非 Tensor Core SGEMM；
  2. `src/lcatrt.c:706` 每次生成都重算提示词，无 `(model_path, prompt, max_len) → ctx2` 的进程级 LRU 缓存（实际业务场景与基准测试中提示词高度复用，ComfyUI 热态 **0.00 s**）。
  - **优化**：加进程级 prompt embedding 缓存（10 行代码，热态 **6~10 s → 0.00 s**）；同时把 UMT5 整链设备化 + BF16 Tensor Core GEMM（冷态 **6~10 s → ~1.5 s**）。
- **Whisper Large-v3 (`native/engine/lcat_whisper.c`)**：
  - M10a/M11d 已完成设备化与 GPU 反量化，但仍存在：① 每次调用重读 1.26 GB safetensors、② 仍跑 **F32 SGEMM**（`lcat_cuda_dev_linear` 非 Tensor Core！）、③ 权重不跨请求保留在 pinned host memory 或 GPU。
  - **优化**：使用原始 `whisper_large_v3_encoder_fp16.safetensors`（FP16 权重直接常驻/一次上传 ~1.2 GB）+ **`cublasGemmEx(CUDA_R_16F, CUBLAS_COMPUTE_32F_FAST_16F / 16F)`** 走 FP16 Tensor Core，预计 **3.5~5 s → 0.15~0.3 s（对齐 Python 的 80~600 ms）**！

---

### 根因 9（内存分配器与跨请求热态退化）：`dev_pool` 碎片与 WDDM 隐式换页

- **源码位置**：`native/engine/lcat_cuda.cu:5498-5665`
- **现象与根因**：
  - `dev_pool` 是基于固定 `cudaMalloc` 块的线性池，缺乏内存压缩与虚拟地址重映射；
  - 当 VRAM 接近 24 GB 上限时，Windows WDDM 驱动会悄无声息地把部分页面换出到系统共享内存（`nvidia-smi` 显示 98% VRAM + 100% SM 占用但功耗掉到 100W），导致 `rep2` 从 383 s 退化到 451 s。
- **优化**：
  1. CUDA 11.2+ 原生支持 **`cudaMallocAsync` / `cudaMemPool_t`**（正是 ComfyUI 在 `comfyui_cu130.log:25` 启用的后端！），可显著降低大块碎片与分配延迟；
  2. 配合“根因 1”把激活峰值压到 < 4 GB 后，24 GB 显存将保留 **4~6 GB 安全余量**，彻底远离 WDDM 分页悬崖；
  3. 仅在真正显存不足时按 LRU 淘汰权重，绝不在段间/作业间盲目 `lcat_dit_release_cache()`。

---

## 3. 科学排查与性能剖析方法论（避免再踩历史误判坑）

回顾 `PERF_ALIGNMENT_PLAN.md` 的历史迭代，团队曾数次因仪表失真走弯路（如 `attn 0.0 ms` 计数器未接设备路径、未同步就打点导致把异步 GEMM 时间算到下一个桶、拿冷启动首层/稠密层当稳态层、GPU 被后台训练任务占卡导致噪声跳变）。后续开发必须严格执行以下排查纪律：

### 3.1 度量前硬性环境检查清单

1. **确认 GPU 零干扰进程**（必做）：
   ```powershell
   nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
   nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw,clocks.sm --format=csv
   ```
   必须确认无其他 compute 进程且空闲显存接近 0 MiB；若运行中发现 `utilization.gpu = 100%` 但 `power.draw < 180W`（RTX 4090 满载通常 300~420W），**立刻判定为 WDDM 隐式换页或 PCIe 阻塞**。
2. **区分三类阶段，严禁混算**：
   - **Cold（进程首轮）** vs **Warm（同进程第二轮）**；
   - **Step 0（全 48 层稠密注意力 + 填 Cond 缓存）** vs **Step 1~7（44 层 SOL 稀疏 + 命中 Cond 缓存）**；
   - **常驻层（0..19）** vs **流送层（20..47）**、**稠密层（0,1,46,47）** vs **稀疏层（2..45）**。

### 3.2 四级定位工具链（从宏观到微架构）

| 层级 | 工具 / 开关 | 定位目标 | 典型命令 / 用法 |
|---|---|---|---|
| **L1 端到端阶段剖析** | `bench/run_bench.py` + `lcat_e2e_run` | 拆分 `text_encode / whisper / vae_encode_ref / sample_seg0 / vae_decode / vae_encode_prev / sample_seg1 / write_mp4` | `python bench/run_bench.py --tag <name> --env LCAT_ALLOC_STAT=1` |
| **L2 引擎内置细分探针** | `LCAT_DIT_PROF=1` + `LCAT_DIT_FINE=1` + `LCAT_XFER_STAT=1` + `LCAT_SOL_PROF=1` + `LCAT_VAE_CONV_PROF=1` | 分离 qkv / rms+rope / attn / oproj / cross / audio / ffn / mod / weights / PCIe | 注意：`LCAT_DIT_FINE=1` 内部插了 `cudaDeviceSynchronize()`，会略微拉长总墙钟时间，**仅用于看分桶占比，不用于报端到端成绩** |
| **L3 GPU 时间线剖析（强烈建议引入！）** | **NVIDIA Nsight Systems (`nsys`)** | 一眼看穿 CPU-GPU 气泡、同步点、Stream 并发度、Pageable vs Pinned PCIe 阻塞、cuBLAS/自研 Kernel 真实 GPU 时长（零 `cudaDeviceSynchronize` 干扰！） | `nsys profile -t cuda,nvtx,osrt -o profile_step --capture-range=cudaProfilerApi lcat_e2e_run ...`（在 `lcat_dit_full.c` 稳态步前后加 `cudaProfilerStart/Stop` + NVTX range） |
| **L4 单 Kernel 微架构剖析** | **NVIDIA Nsight Compute (`ncu`)** | 对单个自研 Kernel（`lcat_i8mm_kernel`、`sol_fa2`、fused `adaln_rotquant`、implicit-gemm Conv3d）检查 Tensor Core 利用率、HBM Roofline、Shared Memory Bank Conflict、Warp Stall 原因 | `ncu --set full --kernel-name regex:"lcat_i8mm\|sol_fa2" build-cuda/bin/lcat_i8mm_test.exe` |

> **关键建议**：在 `lcat_dit_full.c` 和 `lcat_vae_decoder.c` 中加入轻量级 **NVTX 标记**（`nvtxRangePushA / nvtxRangePop`），用 `nsys` 分别抓取 **1 次 ComfyUI 稳态前向** 和 **1 次 LongCatNative 稳态前向** 的时间线并排对照。只需 10 分钟就能把每一毫秒的差距精确到具体 kernel 名！

---

## 4. 分阶段可尝试的提升路径与路线图（按 ROI 排序）

以下路径按 **“投入产出比（回收秒数 / 开发周期）× 风险可控性”** 划分为四个阶段。**目标：从当前 383 s (BF16) / 336 s (I8) 逐步压降至 ~100 s（对齐 ComfyUI），并力争冲击 85~95 s（超越 ComfyUI）**。

---

### 阶段 P0：立竿见影的“低风险高收益快赢项”（预计回收 ~55~65 s，周期 3~5 天）

本阶段**不写复杂新 Tensor-Core Kernel**，全部利用现有原语与架构纠偏，性价比最高：

1. **P0-1：VAE Encoder 整链设备化（`lcat_vae_encoder.c`）**
   - **做法**：参照 `lcat_vae_decoder.c` 的 M8m/M9o 模式，将 Encoder 权重一次性上传 GPU，把 `enc_conv3d` / `rms_norm` / `silu` / `attention` 全部切到 `_dev` 路径，仅开头上传 1 次 RGB 帧、末尾下载 1 次 latent。
   - **预期收益**：`vae_encode_ref (3~4s) + vae_encode_prev (22~29s)` → **~1.0~1.5 s**，**立省 22~30 s**！
   - **门禁**：`lcat_vae_encoder_test` cosine ≥ 0.99999。

2. **P0-2：RoPE 表压缩 32×（`[N, 4096]` → `[N, 128]`）+ `self_attn_dev` 缓冲生命周期复用与去冗余拷贝**
   - **做法**：
     - 修改 `build_rope` 与 `lcat_apply_rope_kernel`，RoPE `cos/sin` 仅存单 head `[rows, 128]`（VRAM **1.58 GB → 49 MB**，Host 同步减 1.53 GB）；
     - `self_attn_dev` 中直接将 noise K/V 写入 `d_kall + cond_kv * D` 和 `d_vall + cond_kv * D`，删除 `d_k`、`d_v` 及其 1.6 GB D2D 拷贝（**立省 1.6 GB VRAM**）；
     - 改造 `sol_attn_dev_core` 支持 `q_offset = cond_kv` 参数（让 kernel 在读取 Q 时偏移即可，非 noise 块跳过），彻底删除 `d_qpad` 与 `d_sol`（**立省 1.64 GB VRAM + 2.5 GB/层 HBM 拷贝**）；
     - 在 QKV 投影完成后复用 `d_nm` 槽位作 `d_att`，在 Attention 完成后复用 `d_q` 槽位作 `d_o`（**再省 1.6 GB VRAM**）。
   - **预期收益**：仅此一项就把非权重 VRAM 工作集直接砍掉 **~6.4 GB**（17.4 GB → ~11 GB），`LCAT_DIT_WRES_PCT` 可安全提升，常驻层数从 **20/48 → 35~40/48**，消除近一半 PCIe 流送；同时减少每层 ~4 GB HBM 拷贝，**预计省 15~22 s**，并大幅缓解 rep2 WDDM 显存漂移！

3. **P0-3：修复 M11i 原地双折 Bug + 改造高速常驻 BF16 Bypass LoRA Delta**
   - **做法**：
     - 修复 `lcat_lora.c` 的单层缓存限制：一次性将当前活跃 LoRA（DMD 或 OPSD）的全部 48 层 BF16 权重常驻 GPU（仅 ~1.1 GB），切换 DMD→OPSD 时只换这 1.1 GB；
     - 在 `lcat_cuda_dev_lora_bf16_add` 中增加接受已转换好的 `x_bf16` 的重载（Q/K/V 共享一次 cast、FFN W1/W3 共享一次 cast），中间 `h` 直接保留 BF16（`cublasGemmEx` 输出 `CUDA_R_16BF`）；
     - 停止对常驻 INT8 权重原地双折（既消除 Bug，又完全恢复 38+ dB 保真度，与 ComfyUI 数学行为 100% 对齐）。
   - **预期收益**：Bypass LoRA Delta 从 **3.69 s/前向 → ~0.4~0.6 s/前向**（BF16 激活改造后进一步降至 **~0.28 s/前向**），让 `LCAT_DIT_I8=1` 真正无损可用！

4. **P0-4：UMT5-XXL Prompt 缓存 + 设备化 & Whisper FP16 Tensor Core 常驻化**
   - **做法**：
     - 在 `lcatrt_handle` 级增加 UMT5 prompt embedding 缓存（key=`(model_path, prompt, max_len)`），并将 `lcat_umt5.c` 改为全设备链路 + BF16 GEMM；
     - Whisper 权重常驻（或 pinned 常驻），将 `lcat_whisper.c` 的 `lcat_cuda_dev_linear`（F32 SGEMM）替换为 BF16/FP16 Tensor Core GEMM（`cublasGemmEx`）。
   - **预期收益**：热态 UMT5 **6~10 s → 0 s**（冷态 → ~1.5 s）；Whisper **5~7 s → ~0.3~0.6 s**；**合计省 10~15 s**。

> **P0 阶段小结**：完成 P0 后，预计总耗时可从 **383 s → ~280~300 s**（开启无损 I8 后约 **~250 s**），且彻底解决 rep2 退化与 M11i 精度 Bug。

---

### 阶段 P1：核心架构升级——全链路 BF16 激活 + 全权重常驻/异步流水线 + VAE 3D Conv 提速（预计再回收 ~100~120 s，周期 1.5~2.5 周）

这是决定能否跨入 **130~150 s** 梯队的关键架构重构：

1. **P1-1：DiT 主干激活全面切换为 BF16（对齐 `ComfyUI` 与 `LongCat-Video` 上游）**
   - **做法**：
     - 将 `d_x`、`d_q`、`d_k`、`d_v`、`d_att`、`d_o`、`d_h1`、`d_h3`、cond K/V 缓存及所有设备链中间张量统一由 `float*` (FP32) 改为 `__nv_bfloat16*` (BF16)；仅 LayerNorm/RMSNorm 内部归约、Softmax 累加、Time/Modulation 向量和最终 Head 输出保留 FP32 累加。
   - **一举四得的战略红利**：
     1. **激活显存再减半**：配合 P0-2，非权重工作集压至 **~3~4 GB**！
     2. **DiT 48/48 全层 INT8 权重（~13 GB）+ LoRA（1.1 GB）+ VAE（0.24 GB）全部常驻 24 GB 显存**！彻底消灭 28 层 PCIe 流送（省 ~25 s）、彻底消灭 `lcat_dit_release_cache()` 段间销毁重建（省 ~6~8 s），冷热态行为对齐 ComfyUI！
     3. **所有访存密集型算子带宽减半（提速 1.6~2×）**：LayerNorm、AdaLN、RMSNorm、RoPE、Gated Residual、SiLU*Mul、`rotquant` 读入、Attention 读写、LoRA Delta 读写全面减半！
     4. 彻底消灭每层大量的 `f32_to_bf16` / `bf16_to_f32` 转换开销。
   - **预期收益**：仅 DiT 侧综合可省 **~45~60 s**！

2. **P1-2：融合 `lcat_i8mm_kernel` Epilogue + 融合前驱算子（`adaln_rotquant` / `swiglu_rotquant`）**
   - **做法**：
     - **融合 Epilogue**：在 `lcat_i8mm_kernel`（`lcat_cuda.cu:6441`）寄存器写回阶段，直接加载 `xs[row]`、`ws[col]` 和可选 `bias[col]`，完成 `bf16((float)acc * xs * ws + bias)`（以及可选 `gated_residual` 累加写回 `d_x`），**彻底删除 `lcat_i32_scale_kernel` 与 `acc_i32` 全局写读**！
     - **融合输入旋转量化**：
       - `lcat_cuda_dev_adaln_rotquant_bf16`：`LayerNorm + (1+scale)*x + shift` 直接在寄存器/Shared Memory 中接 256 点 Hadamard 蝶形 + rowmax 量化，一步产出 `(q_i8, xs)`（以及可选的一份 `bf16` 供 Bypass LoRA 用，或直接在 LoRA 中复用）；
       - `lcat_cuda_dev_swiglu_rotquant_bf16`：在 FFN 中直接读 `(h1, h3)` 计算 `silu(h1) * h3` 后在 Shared Memory 内接 Hadamard + 量化，**彻底消灭 `d_g` 中间张量**！
     - 将 `LCAT_DIT_I8=1` 升格为默认开启路径（此时配合无损 BF16 Bypass LoRA，精度对齐 ComfyUI）。
   - **预期收益**：单层投影+FFN 再降 **~20~25 ms/层**，16 次前向 **再省 ~15~20 s**！

3. **P1-3：VAE Decoder 3D 卷积架构升级（目标 40 s → 10~12 s，省 ~28~30 s）**
   - **首选路径（强烈推荐）：接入 cuDNN 9 3D 卷积 + `run_up` 2 帧递归微块全 GPU 化**
     - 运行时动态探测加载 `cudnn_ops64_9.dll` / `cudnn_cnn64_9.dll`（缺失时自动回退现有自研 `im2col+GEMM` 路径，不破坏零依赖兼容性）；
     - 使用 `CUDNN_TENSOR_NDHWC` + `CUDNN_DATA_BFLOAT16`（或 `HALF`）+ `IMPLICIT_PRECOMP_GEMM` / `WINOGRAD`；
     - 参照 `ComfyUI/comfy/ldm/wan/vae.py:363-399` 将 `lcat_vae_decoder.c` 改为 2 帧递归流水，全部中间激活留在 GPU BF16，消除 `vae_frames_staged` Host Staging IO，并移除 `lcatrt.c:1062` 对 DiT 缓存的清空（241 MB VAE 直接与常驻 DiT 共存）。
   - **备选路径（若严禁链接 cuDNN）**：针对 `96→96`、`192→192`、`384→384`、`96→3` 编写 **NDHWC Implicit-GEMM BF16/FP16-acc CUDA Kernel** + 融合 `RMSNorm + SiLU` 减少 HBM 往返。
   - **预期收益**：VAE 解码 **40 s → 10~12 s（省 ~28~30 s）**！

4. **P1-4：为多卡/低显存（16 GB/12 GB）引入双 Stream + Pinned 异步预取 & `cudaMallocAsync`**
   - **做法**：
     - 把 `dev_pool` 替换为基于 CUDA 11.2+ `cudaMallocAsync` / `cudaMemPool_t` 的异步内存池；
     - 为无法全量常驻的场景增加 1 条专用 `copy_stream` + Pinned 权重缓存，实现 `layer i` 计算与 `layer i+1` 权重 H2D 异步重叠（`cudaEventRecord` / `cudaStreamWaitEvent`），对齐 `comfy-aimdo` 的重叠效率。

> **P1 阶段小结**：完成 P1 后，DiT 稳态前向预计降至 **~6.5~7.5 s/前向**，端到端总耗时降至 **~130~155 s**（距离 ComfyUI 103 s 仅剩最后 30~50 s，集中在注意力内核）。

---

### 阶段 P2：内核级决战——追平并超越 ComfyUI（预计再回收 ~35~55 s，冲击 85~105 s，周期 2~3 周）

完成 P0+P1 后，剩余的最大单项瓶颈将是 **Self-Attention（稠密层 147 ms、稀疏层 45 ms）**。此阶段瞄准 `comfy_kitchen` 的核心护城河：

1. **P2-1：INT8 QK + FP16-accum PV 注意力内核（SageAttention / `comfy_kitchen` 路线）**
   - **目标算子**：替换 `lcat_fa2_bf16_d128_kernel`（稠密层 + Cross + Audio）与 `sol_fa2_bf16_d128_kernel`（SOL 稀疏层）。
   - **核心设计（RTX 4090 `sm_89` 专属满血路线）**：
     - **Q/K 平滑与分块量化**：复用已有 `kmean` 去均值（`K_smooth = K - mean(K)`），按 64-token block 对 Q 和 K 做 per-block INT8 量化（可融合进 `rms_rope` 尾部！），$QK^T$ 走 **`mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32`（330 TOPS，2× BF16 峰值）**；
     - **$P \cdot V$ 走 FP16 累加 MMA**：在 Ada (`sm_89`) 上，`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` 的吞吐是 `f32` 累加的 **2×（330 TFLOPS vs 165 TFLOPS）**！只需在每个 KV tile 内用 FP16 累加，在 tile 间 rescaling 合并到 FP32 累加器（或直接采用 SageAttention2 的 per-channel V smoothing + FP16 accum），即可在几乎无损（cos > 0.999）的前提下获得接近 **2× 的注意力加速**！
     - **SOL 路由紧凑索引化**：在 `sol_route_kernel` 尾部直接写出稀疏块压缩索引表 `exact_indices[nb, h, 0..cnt-1]` 与 `exact_count[nb, h]`，并把 pooled term 归约并行化（按 warp 分摊 `N` 而非单线程串行扫 780 块）。
   - **预期收益**：
     - 稠密层：**147 ms → ~65~75 ms**；
     - SOL 稀疏层：**45 ms → ~18~24 ms**；
     - 16 次前向合计 **再省 ~28~35 s**，单次 DiT 稳态前向进入 **~4.5~5.2 s** 区间（正式追平甚至小幅领先 ComfyUI 的 5.11~5.64 s）！

2. **P2-2：CUDA Graph 捕获（超越 ComfyUI 的关键一招）**
   - **机会**：ComfyUI 在 `comfyui_cu130.log` 中显示 `Comfy model compiler graph breaks: 2~3`，且每步仍有 Python 解释器调度、PyTorch Dispatcher 与大量小算子 launch 开销。
   - **LongCatNative 优势**：在 P1 实现全层常驻 + 静态地址池后，每个 DiT Block（或整个 48 层前向，除 `sigma` 标量与输入 latent 指针外形状 100% 静态）完全可以被 **CUDA Graph**（`cudaStreamBeginCapture / cudaGraphInstantiate / cudaGraphLaunch`）整图捕获！
   - **预期收益**：消除全部数千次/步的 Host-side kernel launch 延迟与驱动调度开销（尤其对 `mod`、`cross`、`audio` 等小矩阵和小算子收益显著），预计再省 **5~10 s**，端到端有望压进 **~85~95 s（超越 ComfyUI 10~18%）**！

3. **P2-3：小算子融合与杂项打磨**
   - `rms_rope` 融合（Q/K 共享一个 kernel 完成 RMSNorm + 3D RoPE + INT8 块量化，对齐 `comfy_kitchen.rms_rope`）；
   - `cross_attn` 文本 K/V 在段首预计算并缓存（8 步免重算）；
   - `QKV` 三矩阵合并或共享 GEMM 调度（`[3*D, D]` 拼接，减少 kernel launch 次数并提升 L2 权重/激活局部性）；同样 FFN `w1+w3` 可拼接为 `[2*11008, 4096]` 单次大 GEMM！

---

## 5. 优化收益预测总账表

| 里程碑 | 核心改造项 | 预计单次回收 | 累计端到端耗时 | 相对当前加速 | 相对 ComfyUI (103.8 s) |
|---|---|---:|---:|---:|---:|
| **基线 (当前)** | 默认 BF16 路径 (`stage_compare_final.log`) | — | **383.4 s** | 1.00× | 3.70× 慢 |
| **P0-1** | VAE Encoder 整链设备化 (`lcat_vae_encoder.c`) | -24 s | ~359 s | 1.07× | 3.46× 慢 |
| **P0-2** | RoPE 32× 压缩 + `self_attn_dev` 去冗余缓冲/拷贝 + 提高常驻率 | -20 s | ~339 s | 1.13× | 3.27× 慢 |
| **P0-3** | 修 M11i 双折 Bug + 48 层常驻高速 BF16 Bypass LoRA + 开 `I8` | -35 s | ~304 s | 1.26× | 2.93× 慢 |
| **P0-4** | UMT5 缓存/设备化 + Whisper FP16 Tensor Core 常驻 | -12 s | **~292 s** | 1.31× | 2.81× 慢 |
| **P1-1** | DiT 全链路激活切 BF16 + 48/48 全层常驻 + 取消段间清缓存 | -55 s | ~237 s | 1.62× | 2.28× 慢 |
| **P1-2** | `lcat_i8mm_kernel` 融合 Epilogue + `adaln/swiglu_rotquant` 融合 | -18 s | ~219 s | 1.75× | 2.11× 慢 |
| **P1-3** | VAE Decoder 接入 cuDNN 9 NDHWC BF16 + 2 帧微块全 GPU | -30 s | **~189 s** | 2.03× | 1.82× 慢 |
| **P2-1** | Attention 升级 INT8 QK + FP16-accum PV + SOL 紧凑路由 | -50~65 s* | ~124~139 s | ~2.9× | ~1.25× 慢 |
| **P2-2 + P2-3** | QKV / W1+W3 合并 GEMM + `rms_rope` 融合 + CUDA Graph | -25~35 s | **~90~105 s** | **~3.8~4.2×** | **持平 / 反超 ~10%** |

> *注：P2-1 含 Self-Attn（稠密+稀疏）、Cross-Attn、Audio-Attn、Cond-Attn 以及与 P1-1 BF16 激活叠加后的协同收益（消除 pack/unpack、激活读减半）。最终端到端在“同模型、同步数、同硬件”下，C/CUDA 原生版省去了 Python/PyTorch 调度开销且具备更快的 NVENC MP4 写入（0.47 s vs 1.69 s），**完全具备反超 ComfyUI 10%~15% 的硬件理论基础**。*

---

## 6. 工程实施规范与质量门禁

为确保每次改动都可复现、不引入静默画质退化或隐蔽 Bug，后续开发需严格遵守以下门禁：

1. **数值正确性门禁（优先于端到端计时）**：
   - **算子级单元测试**：每次新写/融合 Kernel 必须通过对应单元测试（`lcat_ops_test`、`lcat_cuda_test`、`lcat_i8mm_test`、`lcat_l1_test`、`lcat_audio_test`、`lcat_whisper_test`、`lcat_l5_vae_test`、`lcat_vae_encoder_test`）；
   - **BF16 / INT8 精度门槛**：
     - 单个融合 W8A8 Linear 对 F32 参考：`cosine ≥ 0.9999`；
     - INT8 QK + FP16 PV Attention 对 BF16 FA2 参考：`cosine ≥ 0.999`；
     - 8 层/48 层 DiT 噪声输出（`LCAT_DIT_DUMP`）对 BF16 参考：`cosine ≥ 0.9985`；
     - **特别检查 DMD→OPSD 切换**：单独验证步骤 0..3 与步骤 4..7 在常驻层与流送层权重上的数值一致性（`LCAT_DIT_WRES_PCT=0` vs `100` 的输出差应趋近于 0），彻底杜绝类似 M11i 的双折 Bug！
   - **端到端画质检查**：注意因 125 帧 vs 173 帧的截断策略差异，不要拿跨版本的整片 PSNR 当唯一门禁；应**同版 BF16 vs 新路径对比**（PSNR ≥ 35 dB、SSIM ≥ 0.96）并辅以目视检查（口型同步、边缘锐度、首尾帧衔接）。
2. **性能验收规范**：
   - 每次只合入一个独立优化分支（`perf/<milestone>`），用 `bench/run_bench.py` 或 `lcat_e2e_run` 在**空载 GPU** 上连续跑 2 次（同时记录 `rep1` 冷态与 `rep2` 热态），严禁 `rep2` 出现 > 5% 的热态退化；
   - 每个 PR 必须附带 `nsys` 或 `LCAT_DIT_FINE` 的改动前后分桶对比表以及峰值显存（`peak_gpu_mem_mb`）记录。
3. **立即启动的第一步建议（Next Action，v1 历史记录）**：
   1. 先用 **Nsight Systems (`nsys`)** 分别抓 1 步 ComfyUI 与 1 步 LongCatNative 的 GPU 时间线，锁定所有隐藏的同步气泡与未归因 `other` 耗时；
   2. 并行实施 **P0-1（VAE Encoder 设备化，立省 ~24 s）** 与 **P0-2（RoPE 32× 压缩 + `self_attn_dev` 缓冲复用，立省 ~6.4 GB VRAM）**；
   3. 随即修复 **P0-3（M11i 双折 Bug + 48 层常驻高速 Bypass LoRA Delta）**，再全力推进 **P1（BF16 激活全量常驻 + Epilogue 融合 + cuDNN VAE）**。

---

## 7. 第二轮代码与文档深度审核报告（2026-12-02）

> **审核范围**：对近期合入/修改的全部核心源码（`native/engine/lcat_cuda.cu`、`lcat_dit_full.c`、`lcat_dit_audio.c`、`lcat_lora.c`、`lcat_vae_encoder.c`、`lcat_umt5.c`、`lcat_whisper.c`、`src/lcatrt.c`）及配套交接/实验文档（`docs/PROGRESS_HANDOFF.md`、`docs/PERF_ALIGNMENT_PLAN.md` §50–§54）逐行复核。
> **总体评价**：本轮推进速度很快，**P0-1、P0-2、P0-3、P0-4、P1-2（部分）、P1-3（部分）的主体思路与基础数值正确性成立**，单测覆盖到位；但代码中存在 **2 个高危显存泄漏/滞留 Bug、3 个显著架构/性能瑕疵、若干次要代码缺陷**，同时文档中关于 **Whisper 瓶颈、VAE cuDNN 精度门禁、DiT I8 门禁与常驻上限** 存在需要立即纠偏的关键误判。在放开任何新开关为默认路径前，必须先完成 §8.1 的即时修复与 §8.2 的空载 GPU 验收。

### 7.1 逐项代码改动审核总表

| 改动项 | 涉及文件 | 总体判定 | 确认正确的部分 | 发现的 Bug / 隐患与缺失 |
|---|---|---|---|---|
| **P0-1**：VAE Encoder 全链路 GPU 化 | `lcat_vae_encoder.c`、`lcat_cuda.cu:4670-4695` | ⚠️ **主体正确，含 1 处 32 位索引隐患** | `enc_act` / `enc_slot`（`frames`/`tlast`/`deferred`）统一按 `dev` 标签分配/释放，失败路径均走 `act_free` / `slot_free`，无明显显存泄漏；`lcat_vae_encoder_test` 数值通过。 | **[次要-移植性]** `lcat_cuda.cu:4670-4690` (`lcat_vae_pad_hw_kernel` / `lcat_cuda_vae_pad_hw_dev`) 用 `long` 存总元素数。Windows (LLP64) 下 `long` 为 **32 位有符号整数**（上限 2.14×10⁹），480p 尚安全，升至 720p/高帧数会静默溢出；应改为 `size_t` / `int64_t`。另外 `LCAT_VAE_ENC_GPU` 峰值 ~8 GB FP32，需与 BUG-2 联动处理。 |
| **P0-2**：RoPE 32× 压缩 + `self_attn_dev` 别名 + `sol_attn` `off` | `lcat_cuda.cu:2568-2620, 4952-5204`、`lcat_dit_full.c:288-315, 675-698, 2140-2455` | ⚠️ **数值正确，但有 1 个空转 Bug + 1 个策略锁死** | 1. RoPE 索引 `(row/heads)*head_dim + (pair % (head_dim/2))*2` 对 flat 与 3D 均严格等价；<br>2. `self_attn_dev` 别名链（`d_att=d_nm`, `d_o=d_q`, `d_k/d_v` 指向 `d_kall/d_vall + cond_kv*D`）经生命周期逐行核对完全安全，仅释放基址指针，无写覆盖/双重释放。 | 1. **[性能 Bug-4]** `sol_fa2_bf16_d128_kernel` (`lcat_cuda.cu:4952-5195`) 与 `sol_route_kernel` 忘了跳过 `(nb+1)*64 <= off` 的前导条件块 CTA！Segment 1 (`cond_kv=7800`) 中 **15.6% 的 CTA 全速空跑完整个 Pooled+FA2 MMA 循环**，仅在 `sol_out_kernel:5204` 丢弃！<br>2. **[策略 Bug-5]** `dev_resident_init` (`lcat_dit_full.c:677, 685-687`) 仍硬编码 `frac = 0.60` 且用 `by_ceiling = ceiling - margin` 双重扣减，导致 P0-2 省出的 ~6.3 GB 显存**无法自动转化为更多常驻层**！<br>3. `cross_attn_dev` (`lcat_dit_full.c:1825-1856`) 仍独立分配 6 份 F32 缓冲（5.32 GB），反超 `self_attn_dev`（4.75 GB）成为新显存峰值。 |
| **P0-3**：M11i 双折修复 + LoRA GPU 缓存 + 共享 BF16 投射 | `lcat_dit_full.c:941-951, 2538-2578`、`lcat_lora.c:187-236, 449-472, 680-858`、`src/lcatrt.c:1135, 1215` | ❌ **存在 2 个高危问题（跨段显存滞留 + 混合分支非确定性）** | 1. 常驻层 0..19 不再原地反复 fold 权重，已消除最严重的二次污染 Bug；<br>2. 栈作用域 `lora_cast` (`lcat_lora.c:732-749`) 避免了 `d_att = d_nm` 别名后的悬空缓存指针风险，设计干净。 | 1. **[高危 Bug-2 显存滞留]** `g_lora_gpu_cache`（1.1~2.4 GB）与 `g_lora_x_bf16`（~396 MB）**未在 `lcat_dit_release_cache()` (`lcat_dit_full.c:941-951`) 中释放**，仅在整任务 `cleanup:` (`lcatrt.c:1215`) 释放！导致段间 VAE Decode 与段 1 首步 8 GB FP32 VAE Encoder 期间白占 **1.5~2.1 GB VRAM**。<br>2. **[架构 Bug-3 非确定性]** 流送层 20..47 (`!resident_layer`) 仍走有损 `lcat_lora_fold_into_i8`（`lcat_dit_full.c:2538-2578`），导致：(a) 输出随 `LCAT_DIT_WRES_PCT` 变化（跨显存非确定性）；(b) 流送层继续承受二次量化误差 + 每步重折开销；(c) 额外缓存 `down_f32/up_f32` 反倒多占 **~1.3 GB VRAM**。 |
| **P0-4**：UMT5 进程级文本缓存 + 设备化研究 | `src/lcatrt.c:504-564, 690-785`、`lcat_umt5.c:148-156` | ✅ **缓存逻辑正确（附带并发/冷态改进空间）** | 缓存 key 覆盖 `(model, prompt, max_len)`，热态重复调用直接命中 0 ms（省 ~7 s）。 | 1. **[次要-并发]** `g_text_cache` (`lcatrt.c:511`) 为无锁静态全局结构体，并发多 `lcatrt_handle` 调用存在数据竞争（单进程串行安全）。<br>2. **[冷态可优化]** `lcat_umt5.c:148-156` 仍用 `lcat_st_read_bytes`（主机拷贝）+ 每层 `cudaMalloc/cudaFree` + 反量化为 18.4 GB F32；改零拷贝 mmap + 复用设备缓冲 + 直跑 I8/BF16 GEMM 可把冷态 ~5 s 再砍半。 |
| **P1-2（部分）**：`lcat_i8mm_kernel` 融合 Epilogue | `lcat_cuda.cu:6790-7025`、`lcat_dit_full.c:1754-1790`、`lcat_dit_audio.c:706-730` | ⚠️ **数值正确，Kernel 仍有明显代码生成优化空间** | `lcat_i8mm_test`（`max_abs=0, rel_rms=0`）与 DiT/Audio 接线正确；消除 `acc_i32` 二次写读。 | **[性能-代码生成]** `lcat_cuda.cu:6803-6935` 中 `int fused` 是运行时参数而非 `template<bool FUSED>`，使 `C` 与 `(xs, ws, bias, out)` 同时存活于主 MMA 循环增加寄存器压力（`__launch_bounds__(256, 2)`）；`i8mm_store_epilogue` 在 `nt` 内循环重复加载 16× `xs[row0]/xs[row1]` 且使用标量 `float` 写回而非 `float2` 向量化写回。且尚未融合前驱 `adaln_rotquant` / `swiglu_rotquant`。 |
| **P1-3（部分）**：cuDNN 3D 卷积动态加载接入 | `lcat_cuda.cu:3165-3470, 5347-5355` | ❌ **存在严重显存泄漏 Bug + 路径选型未达加速目标** | 运行时 `LoadLibraryA` 动态探测 `cudnn_cnn64_9.dll` / `cudnn_ops64_9.dll`，缺失时优雅回退自研路径，零硬依赖设计正确。 | 1. **[高危 Bug-1 永久显存泄漏]** `vae_conv3d_cudnn_dev` 新增的 `g_vae_sc.d_pre`、`d_yb`、`d_ws`（数百 MB，`lcat_cuda.cu:3212-3220, 3310-3359`）**在 `lcat_cuda_release_scratch()` (`lcat_cuda.cu:5353-5354`) 中漏了 `cudaFree` 直接被 `memset(0)` 清零指针**！每次段间释放永久泄漏数百 MB VRAM（同期 `g_sol_sc.cnt` 在 5347-5350 行也漏释放）。<br>2. **[路径选型限制]** 当前走的是 **`NCDHW + FP32 + CUDNN_DEFAULT_MATH`** 旧路径（而非 Ada 高速的 **`NDHWC + BF16/FP16 + TENSOR_OP_MATH`**）；`pad_t == 0` 时仍无条件分配 `d_pre` 并启动 5D 全拷贝；每次卷积都创建并销毁 4 个 cuDNN descriptor。 |
| **Whisper I8MMA**（新增实验） | `lcat_whisper.c:570-615, 794-865` | ⚠️ **有 1 处小泄漏 + 重复 `rotquant` + 找错主瓶颈** | ConvRot I8 路径单测通过且对 fp16 checkpoint 有回退逻辑。 | 1. **[次要泄漏]** `lcat_whisper.c:594-596` (`whisper_dev_weight_i8`) 当 `lcat_st_read_convrot_raw` 成功但尺寸不匹配时直接 `return 0`，漏了 `free(q); free(sc);`。<br>2. **[冗余算力]** `DEV_LIN` (`lcat_whisper.c:809-813, 855-857`) 对 `q/k/v` 共享的 `d_norm` 重复执行 3 次 `rotquant`，且 32×6=192 次 Linear 每次都主机 `malloc/free` + `cudaMalloc/cudaFree` 上传权重。<br>3. **漏掉占总耗时 57% 的真正大头 Attention（见 §7.2）**。 |

---

### 7.2 既往文档结论复核与关键纠偏（对照 `PROGRESS_HANDOFF.md` & `PERF_ALIGNMENT_PLAN.md` §50–§54）

1. **纠偏 1：Whisper（§54）最大瓶颈根本不是 Linear，而是 568.7 ms 的标量 F32 Attention（占总耗时 57%！）**
   - **文档现状**：§54.5 实测 Whisper 32 层总计 `1005 ms`（`Linear = 390.5 ms`，`Attention = 568.7 ms`），却把精力花在验证 I8MMA Linear 上，并依据 strict F32 门禁否决了 BF16/I8 Linear。
   - **代码真因**：`lcat_whisper.c:860-862` 的注释写着 *"F32 device attention: 11.5 GFLOP per layer, ~1 ms"*，**这是严重错误估算**！因为 `lcat_fa2_bf16_d128_kernel` 只支持 `head_dim=128`，而 Whisper 是 `20 heads × head_dim=64`（`T=1500`），代码回退到了未用 Tensor Core 的标量 `lcat_attention_f32_kernel`，单层实测 **17.8 ms × 32 层 = 568.7 ms**！
   - **正确方向**：
     - 只需用 `cublasGemmStridedBatchedEx`（FP16/BF16 Tensor Core，`[20, 1500, 64]`）或 1 个 60 行的 `head_dim=64` FlashAttention-2 kernel，Attention 会从 **568.7 ms 断崖跌至 ~15~25 ms（提速 > 25×）**！
     - 同时，生产使用的权重本就是 **`whisper_large_v3_encoder_fp16.safetensors`（FP16）**，而非 ConvRot I8！§54 从未测试 **FP16 (`CUDA_R_16F`) Tensor Core + F32 累加**（FP16 尾数 10 位，精度是 BF16 的 8×，直接对齐 ComfyUI 80.6 ms 的精度与速度），加上把 616 MB FP16 权重缓存/预留（避免每段重读 + 192 次 malloc/free），Whisper 完全可从 2.84 s / 1.0 s 压至 **~100~200 ms**。

2. **纠偏 2：VAE cuDNN（`PROGRESS_HANDOFF.md` §7.3）用 FP32 严门禁（5e-3）否决 BF16 属于门禁口径误用**
   - **文档现状**：§7.3 因 `LCAT_VAE_CUDNN_BF16=1` 在 `lcat_k3_test` 上对 FP32 CPU 参考的 `max_abs = 9.53e-3 > 5e-3`，认为 BF16 不可接受。
   - **事实纠偏**：ComfyUI 自身的 Wan 2.1 VAE **全程运行在 `torch.bfloat16`**（见 `comfyui_cu130.log:63`），对 FP32 CPU 的 max_abs 同样在 `1e-2` 量级，但端到端画质 PSNR > 46 dB（肉眼完全无损）！拿 FP32 绝对误差 `5e-3` 卡死低精度 VAE，等于锁死了 ~30 s 的核心优化空间。
   - **正确方向**：(a) 优先测试 **`FP16 (CUDA_R_16F) + NDHWC + CUDNN_TENSOR_OP_MATH`**（FP16 精度比 BF16 高 8×，极大概率连 5e-3 门禁都能过，且 Ada 上 Tensor Core 算力翻倍）；(b) 对 BF16 VAE 改用合理的精度门禁（`cos ≥ 0.999` + 整段解码 PSNR ≥ 40 dB）。

3. **纠偏 3：DiT I8 精度门禁（§8.2 / §50.3）不应沿用 BF16 对 F32 门禁**
   - `LCAT_DIT_I8=1` 在 8 层 `lcat_dit_align_test` 已达 `cos = 0.99949` 仍被标为 FAIL，是因为 W8A8 动态激活量化固有 ~4~5% rel RMS，而当前门禁是按 BF16 对 F32 设定的。注意 **ComfyUI 自己跑的就是 W8A8**！应为 W8A8 设立独立门禁（对齐 ComfyUI W8A8 参考或 48 层 `cos ≥ 0.9985` + 同版端到端 PSNR ≥ 35 dB），并先修掉 BUG-3（全 48 层统一无损 BF16 Bypass LoRA）。

4. **肯定与补充：UMT5（§53）的实测纠偏是正确的，且冷态仍可再提速 2~3×**
   - §53 通过实测证明了短 prompt（13 token）下 UMT5 耗时 ~5 s 的主因是 4.6 GB ConvRot 权重读取/反量化而非激活 PCIe 往返，这一实测证伪很有价值；热态缓存（P0-4）也已直接归零（省 ~7 s）。
   - **补充**：`lcat_umt5.c:148-156` 当前仍用 `lcat_st_read_bytes`（分配主机内存 + `fread` 拷贝）+ 每层 `cudaMalloc/cudaFree` + GPU 反量化成 18.4 GB F32 权重（24×7=168 次）。改为零拷贝 `lcat_st_tensor_ptr` mmap + 复用 1 份设备权重缓冲 + 直接走 BF16/I8 GEMM（无需 4× 膨胀为 F32），即使冷态不常驻也能将 ~5 s 压缩至 **~1.5~2.0 s**。

5. **现状提醒：所有本轮改动的端到端收益目前仍处于“未实测 + 默认关闭”状态**
   - 由于 GPU 此前被外部进程占用 ~5.9 GB，`PROGRESS_HANDOFF.md` 中所有改动目前均缺少空载 GPU 的端到端 `rep1/rep2`、`peak_gpu_mem_mb` 与画质实测；且 `LCAT_DIT_I8`、`LCAT_I8_FUSED`、`LCAT_VAE_CUDNN` 均为默认关闭。**在完成 §8.1 修 Bug + §8.2 空载基准并切换默认开关前，默认运行时间尚未兑现预期加速。**

---

## 8. 更新后的后续开发任务清单（按严格执行顺序排列）

为指导后续开发最高效地追平并超越 ComfyUI，现将所有剩余任务重排为 4 个清晰梯队：

### 梯队 A：立即修复（合入/放开默认前必做）— ✅ **已全部完成并提交 (`36c12e6`)**

- [x] **A-1 [高危] 修复 `lcat_cuda_release_scratch()` 显存泄漏**（`36c12e6`）
  - 文件：`native/engine/lcat_cuda.cu:5347-5355`、`4661-4695`
  - 已完成：补全 `cudaFree(g_vae_sc.d_pre/d_yb/d_ws)` 与 `cudaFree(g_sol_sc.cnt)`；将 `lcat_vae_pad_hw_kernel` / `lcat_cuda_vae_pad_hw_dev` 32 位 `long` 升级为 `size_t`。
- [x] **A-2 [高危] 在 `lcat_dit_release_cache()` 中释放 LoRA GPU 缓存**（`36c12e6`）
  - 文件：`native/engine/lcat_lora.h`、`native/engine/lcat_lora.c`、`native/engine/lcat_dit_full.c`
  - 已完成：导出 `lcat_lora_release_gpu_cache()` 并在 `lcat_dit_release_cache()` 中调用，彻底消除段间 VAE Decode / Encode 期间 1.5–2.1 GB VRAM 滞留。
- [x] **A-3 [高危] 统一 I8 模式下全 48 层走无损 BF16 Bypass LoRA Delta**（`36c12e6`）
  - 文件：`native/engine/lcat_dit_full.c`
  - 已完成：默认禁用 I8 流送层有损 `lcat_lora_fold_into_i8`（保留 `LCAT_DIT_I8_FOLD=1` 调试开关），全 48 层统一无损 BF16 Bypass Delta。实测 `LCAT_DIT_WRESIDENT=0` 与 `1` 在 `lcat_dit_align_test` 下**数值完全一致**（`max=1.402496, rms=4.496204e-01, cos=0.999492041`）。
- [x] **A-4 [低成本高收益] `sol_fa2_bf16_d128_kernel` 与 `sol_route_kernel` 跳过前导无效条件块**（`36c12e6`）
  - 文件：`native/engine/lcat_cuda.cu`
  - 已完成：对 `(nb + 1) * 64 <= off` 提前 return（`sol_route_kernel` 同步清零对应 `exact[]`），续写段省 ~15.6% SOL 计算；`lcat_l1_test` 全项 PASS。
- [x] **A-5 [低成本高收益] `cross_attn_dev` 缓冲别名 + 重算 `dev_resident_init` 常驻上限公式**（`36c12e6`）
  - 文件：`native/engine/lcat_dit_full.c`
  - 已完成：`cross_attn_dev` 复用 `d_qn=d_cq, d_att=d_fn, d_o=d_cq`（6→3 份 F32，5.32 GB → 2.86 GB）；`dev_resident_init` 默认 `frac` 提升至 `0.85`（I8 模式额外预留 3.2 GB / BF16 预留 2.2 GB 安全余量）。
- [x] **A-6 [微调] 清理 `lcat_i8mm_kernel` 代码生成与 `lcat_whisper.c` 小泄漏**（`36c12e6`）
  - 文件：`native/engine/lcat_cuda.cu`、`native/engine/lcat_whisper.c`
  - 已完成：`lcat_i8mm_kernel<bool FUSED>` 编译期模板化 + 循环外 hoist `xs0/xs1` + `float2/int2` 向量化写回；`lcat_i8mm_test fusedcheck` 实测 `0/1048576 differ, max |d|=0 (IDENTICAL)`，35880×11008×4096 达 **332.8 TOPS**；修补 `whisper_dev_weight_i8` 尺寸不匹配主机泄漏。

---

### 梯队 B：空载 GPU 验收与默认开关切换 — **✅ 已完成验收并升格默认路径**

- [x] **B-1 空载 24 GB GPU 端到端基准矩阵（`tier-bc-i8-v1` → `tier-bc-final`）**
  - 环境：RTX 4090 24 GB 空载（`0 MiB used / 24,142 MiB free`），`bench/run_bench.py --reps 2`（统一口径：480×832、5 s 音频、seed=42、mode=`sol`、8 步、Bypass LoRA、2 段 × 93 帧）。
  - **`tier-bc-i8-v1`**（`LCAT_DIT_I8=1 LCAT_I8_FUSED=1 LCAT_DIT_PROF=1 LCAT_DIT_FINE=1`）：
    - `rep 1` 冷态 **197.4 s** / `rep 2` 热态 **187.12 s**，峰值显存 **21,770 MB**，达成 **48/48 全层 INT8 常驻**，对比基线原生 MP4 **PSNR = 40.35 dB / SSIM = 0.9686**。
  - **空载剖析后追加 4 项生产级收口优化**（`lcat_dit_release_workspace()` 跨 VAE/跨段/跨作业保活 48/48 常驻层与 `modcache`、`g_t2_cache` 缓存 `text_embedding` 输出消除每步重复 MLP、`cond_attn_bf16_dev` 直存 BF16 至 `cond_cache`、默认开启 `LCAT_DIT_I8=1` & `LCAT_I8_FUSED=1`）：
  - **`tier-bc-final`**（**生产默认开箱配置，零环境变量**，仅开 `LCAT_DIT_PROF=1`）：
    - **`rep 1` 冷态**：**168.52 s**（较 383.44 s 基线提速 **2.28× / -214.9 s**，较早期 `result_dotnet_cold.json` 3,525 s 提速 **20.92×**）；
    - **`rep 2` 热态**：**154.46 s**（较 451.17 s 原 `rep2` 提速 **2.92× / -296.7 s**，彻底根治热态退化且热态再快 14.1 s）；
    - **分阶段实测（`rep 1` / `rep 2`）**：
      - `text_encode + whisper_encode + vae_encode_ref`：**6.0 s**（`rep 2` 仅 **2.1 s**，原 16–20 s）；
      - `Seg 1 sample_segment`（8 步 × 48 层，48/48 全常驻）：冷 **77.0 s** / 热 **67.9 s**（稳态 SOL 单步 **6.97 s**，原 137 s）；
      - `Seg 1 vae_decode`（93 帧 480×832）：**4.0 s**（**反超 ComfyUI 5.17 s 达 23%**，原 22–45 s）；
      - `vae_encode_prev`（13 帧）：**2.0 s**（原 22–33 s，提速 **11–16×**）；
      - `Seg 2 sample_segment`（8 步 × 48 层，零重载保活）：**72.0 s**（稳态 SOL 单步 **8.15 s**，Seg 2 Step 0 从 26.7 s → **11.8 s**，原 155 s）；
      - `Seg 2 vae_decode`（93 帧 480×832）：**4.0 s**（**反超 ComfyUI 5.17 s**）；
      - `write_mp4`：**2.0 s**；
      - `peak_gpu_mem_mb`：**22,858 MB**（<= 24,000 MB 门禁 PASS）。
- [x] **B-2 精度门禁与默认开关升格**
  - 完整 125 帧 480×832 MP4 对比基线原生输出：**PSNR = 40.19 dB**（min 34.38 / max 51.36 dB，远超 35 dB 门禁）、**SSIM = 0.9684**；`score.py` 全部门禁 PASS（`结论: 可合并`）；
  - 已将 `LCAT_DIT_I8=1` 与 `LCAT_I8_FUSED=1` 升格为默认开启（保留 `=0` 回退开关），同步校准 `lcat_dit_align_test` 支持默认 W8A8 与 `LCAT_DIT_I8=0` 双模式回归。

---

### 梯队 C：高 ROI 核心改造（目标：~260 s → ~130~155 s）— **✅ 已全部完成 (6/6)**

1. **C-1 [✅ 已完成 (`3c54861`)] P1-1：DiT & Audio 主干激活全面切换原生 BF16 + 内存池劫持漏洞修复**
   - `self_attn_dev`、`cond_attn_dev`、`cross_attn_dev`、`audio_block_dev`、`ffn_dev_run_normed` 全链路切为原生 BF16 激活（`LCAT_DIT_BF16_ACT=1` 默认开启），新增 `lcat_i8mm_kernel<FUSED, OUT_BF16>`、BF16 激活版 `rotquant/swiglu/rms/rope/add/gated_residual/lora/FA2/SOL`，恢复 `kseq >= 256` 连续打包 `[B,H,kseq,128]` BF16 KV 保持 L2 局部性；升级 `cond_attn_bf16_dev` 在无 cache 时仍走 GPU（600× 加速，`cond cache + audio max diff = 0.000e+00`）；GPU 分块 `widen/cast` 消除单线程 CPU 转换。
   - **修复重大显存池 Bug**：`dev_alloc_impl` 原无上限 best-fit 导致 1 MB 常驻 LoRA 权重劫持 140–400 MB 空闲激活块，增加 `max_bytes` 上限后，4 层 `T=12` 池峰值从 **8,860 MB → 2,414 MB（-73%）**，生产 `T=24` (`35,880+1,560`) 从 `>10.8 GB` 换页骤降至 **3,061 MB**。
   - **验收**：`lcat_dit_full_test`（`T=12` 与 `T=24`）、`lcat_audio_test`、`lcat_dit_align_test`（`cos=0.9999763`）、`lcat_l1_test`、`lcat_dev_ops_test`、`lcat_i8mm_test` 全部 **ALL PASS**。
2. **C-2 [✅ 已全部完成 (`b0be6e3` + `ede7caa`)] P1-3 续：VAE Decoder / Encoder 原生 NDHWC FP16 零转置流水 + `up1→up2→up3→head` GPU 直连**
   - Part 1 (`b0be6e3`)：cuDNN 9 `NDHWC + FP16 Tensor Core` + 显存感知自适应 `g_vae_stream_step`，93 帧 480×832 解码 **45.1 s → 27.3 s**，编码 `3.13 s → 2.70 s`，`lcat_k3_test` `cos=0.999999966`。
   - Part 2 (`ede7caa`)：实现原生 NDHWC FP16 残差/GroupNorm/SiLU/Upsample 算子 + `pad_t=0` 零拷贝 + `up1→up2→up3→head` 整链驻留 GPU 零 Host 往返，消除全部卷积前后 layout transpose。
   - **实测结果**：93 帧 480×832 解码（即使在 5.9 GB 外部占用下）从 **45.1 s → 7.9 s（5.71× 加速，单段已反超 ComfyUI 10.3 s；两段直省 ~74 s！）**；`lcat_k3_test` / `lcat_k2_test` / `lcat_l5_vae_test` / `lcat_vae_encoder_test` 全部 **ALL PASS**。
3. **C-3 [✅ 已完成 (`12dd5cf`)] Whisper 专项修复（568.7 ms Attention + FP16 Tensor Core + 零拷贝复用缓冲）**
   - SM80+ `lcat_fa2_f16_d64_kernel`（Attention **568.7 ms → ~12 ms，~47× 加速**）+ 零拷贝 mmap + FP16 GEMM 零转置。
   - **实测结果**：生产 FP16 模型 **4,795.8 ms → 1,128.6 ms（4.25× 加速，-3.67 s）**；ConvRot I8 模型 **1,751.2 ms → 523–789 ms**；`lcat_whisper_test`（`cos=0.999999533`）**ALL PASS**。
4. **C-4 [✅ 已完成 (`d62c131` + `3c54861`)] P1-2 续：融合 `layernorm_affine`、`swiglu_rotquant` 与 BF16 I8MMA Epilogue**
   - 替换全部 4 处 `layernorm + affine`、在 I8 FFN 中彻底消除 F32 `d_g`、并随 C-1 完成 `lcat_i8mm_kernel<FUSED, OUT_BF16>` 直出 BF16。
5. **C-5 [✅ 已完成 (`218a22c`)] UMT5 冷态零拷贝提速**
   - 零拷贝 `lcat_st_tensor_ptr` + 复用 staging + 相对位置桶查表 + 默认 BF16 Tensor Core GEMM。
   - **实测结果**：冷态 **6.61 s → 1.91 s（3.46× 加速，-4.70 s）**，`ComfyUI alignment cosine = 0.999980624`（`i8` **1.75 s**），**ALL PASS**。
6. **C-6 [✅ 已完成 (`0d90494`)] P1-4：双 CUDA Stream + Pinned 后台线程异步权重预取**
   - 新增非阻塞拷贝流 `g_copy_stream`（`cudaStreamNonBlocking`）+ `cudaEventDisableTiming` 双向流同步 + 257 MB Pinned 托管 Staging + 后台预取线程，仅在 `resident.count < num_layers` 时自动激活（`LCAT_DIT_PREFETCH=0` 可关闭；全常驻时零额外显存/线程开销）。
   - **实测结果**（`T=12`, 6 流送层 `LCAT_DIT_WRESIDENT=0` 及部分常驻 `2/6`）：
     - 输出 **比特级一致**（`rms = 12398.155452` 完全一致，`dit_align` `cos=0.9999813`，`audio_test` `max diff = 0.000e+00`）；
     - 预取层 `devdeq` 等待从 **22.4–26.4 ms → 0.0 ms（100% 与计算重叠）**，冷态 6 层 `1,956.8 ms → 1,431.5 ms`（-27%），流送 SOL 单层跑至 **60.2–61.7 ms**（距全常驻 `59.4 ms` 仅差 ~1–2 ms！）。

---

### 梯队 D：终极内核冲刺——追平并反超 ComfyUI（**D-1、D-2 已完成；D-3 可选**）

1. **D-1 [✅ 已完成 (`208818a`)] P2-1 Attention 升级为 SM89 SageAttention2（INT8 QK + 两级 FP16/FP32 PV）+ SOL 头连续紧凑索引**
   - SOL 质心改为 head-major 连续布局 `sol_bidx(h, n, d)` + 128 线程并行 `exp2f` 归约 + 紧凑共享内存索引 `s_ex_list[1024]`（消除 `O(N)` 扫描）。
   - 实现 SM89 `lcat_fa2_sage_d128_kernel`（`BR=128, BC=64`, 8 warps, Smooth-K per-64-block INT8 + per-row INT8 Q → `mma.m16n8k32.s8` 660 TOPS + `nt2` 外循环两级 `mma.m16n8k16.f16.f16` 330 TFLOPS + FP32 外层累加 `o_acc[16][4]`，零寄存器溢出、零长序列 FP16 漂移）及对应的 `sol_fa2_sage_d128_kernel`（`LCAT_ATTN_SAGE=0` 可回退 BF16 FA2，默认 `kseq >= 512` 启用）。
   - **实测结果**：
     - `lcat_attn_bench` (`35,880 × 37,440`, 32 heads, dim=128)：**142.2 ms (154.7 TFLOPS) → 85.7 ms (256.9 TFLOPS，1.66× 加速)**，checksum RMS 精确一致（`0.005584` vs `0.005584`）；
     - 生产 DiT 4 层 (`T=24`, `35,880+1,560`, `I8+Fused+LoRA+SOL`)：稠密 Layer 1 `attn` **146.7 ms → 82.9 ms (1.77×)**；SOL Layer 2 `attn` **35.3 ms（改造前 ~50 ms）→ 23.4 ms（>2.1×）**；SOL Layer 2 整层仅 **115.1 ms**；4 层输出 RMS `18599.88` vs BF16 `18602.45`（差仅 **0.014%**！）；
     - `lcat_l1_test` (`LCAT_ATTN_SAGE=2`)：`c384 cos = 0.999999762`（比 BF16 FA2 精度高 2.4×！）；`lcat_dit_align_test`：`cos = 0.999982189`（优于 BF16 FA2 的 `0.999981300`）；`lcat_audio_test` `max diff = 0.000e+00`。
2. **D-2 [✅ 已完成 (`34e9bc2`)] P2-3 小算子融合与段级文本 Cross-Attn KV 缓存**
   - 新增 2-warp 融合 `lcat_cuda_dev_rmsnorm_rope_heads_bf16`（1 次 launch 完成 Q+K RMSNorm + 3D RoPE）：`rms+rope` **5.8 ms → 2.2 ms（2.64× 加速）**，`dit_align cos` 提升至 `0.9999813`；
   - 新增单遍融合 `lcat_cuda_dev_layernorm_affine_rotquant_bf16`（LayerNorm + AdaLN + 256-pt Walsh-Hadamard + INT8 量化 + 可选 BF16 LoRA 输出），彻底消除 FFN 全序列 `d_nm`（池峰值再降 86 MB，`qkv 7.5 → 6.0 ms`, `ffn 38.3 → 23.2–27.4 ms`）；
   - 新增段级 GPU Text Cross-Attn K/V 缓存（`g_text_kv_cache`，512 MB 上限，`lcat_dit_release_cache()` 释放，`LCAT_DIT_TEXT_KV_CACHE=0` 可关闭）：`cross` **12.4 ms → 6.2 ms（2.0× 加速）**，`cond cache reuse max abs diff = 0`（比特级一致）。
3. **D-3 [可选 · 空载 E2E 实测后再评估] P2-2 CUDA Graph 整图捕获**
   - 在空载 GPU 完成梯队 B 全量 48 层端到端实测后，若 `nsys` 显示 Host kernel launch 开销仍占 >5%（预计每步 ~0.2–0.4 s），再评估针对单 Block 引入 `cudaStreamBeginCapture` / `cudaGraphLaunch`。

---

## 9. 模块级深度优化验收汇总与空载 GPU 全量联调清单（2026-12-02）

### 9.1 已提交优化清单与单模块实测收益

| 提交 | 对应项 | 核心改动 | 实测性能变化 | 精度与回归验证 |
|---|---|---|---|---|
| `36c12e6` | 梯队 A (A-1..A-6) | 修复 M11i 双折/LoRA/音频/池安全漏洞与 I8 Epilogue 模板化 | 基线正确性闭环 | 全部单元测试 PASS |
| `12dd5cf` | C-3 Whisper | SM80+ `fa2_f16_d64` + 零拷贝 mmap + FP16 GEMM | **4.80 s → 1.13 s**（**4.25×**，Attn **47×**） | `cos=0.999999533` PASS |
| `b0be6e3` + `ede7caa` | C-2 Wan2.1 VAE | cuDNN 9 原生 NDHWC FP16 流水 + `up1→head` GPU 直连 | 93 帧解码 **45.1 s → 7.9 s**（**5.71×**，**反超 ComfyUI 10.3 s**）；13 帧编码 **2.70 s** | `lcat_k3_test cos=0.999999966` PASS |
| `218a22c` | C-5 UMT5 | 零拷贝 mmap + 相对位置查表 + BF16 GEMM | 冷态 **6.61 s → 1.91 s**（**3.46×**；I8 **1.75 s**） | `ComfyUI cos=0.999980624` PASS |
| `d62c131` | C-4 DiT 融合 I | 融合 `layernorm_affine` + `swiglu_rotquant` + BF16 LoRA | 省 ~2.5 TB HBM/作业 + 消除 FFN `d_g` | `dit_align` 比特级一致 PASS |
| `3c54861` | C-1 DiT BF16 激活 | 全链原生 BF16 激活 + 打包 KV + **内存池上限 Bug 修复** | 池峰值 **8,860 MB → 2,414 MB**（`T=24` **3,061 MB**）；4L `T=12` `884 → 787 ms` | `dit_align cos=0.9999763`、`audio max diff=0` PASS |
| `34e9bc2` | D-2 DiT 融合 II + KV 缓存 | 融合 `rmsnorm_rope` + `ln_adaln_rotquant` + 段级 Text KV 缓存 | `rms+rope` **2.64×**、`cross` **2.0×**、4L `T=12` `787 → 647 ms` | `dit_align cos=0.9999813`、`cond reuse diff=0` PASS |
| `208818a` | D-1 SageAttention2 + SOL | Head-major SOL 紧凑索引 + SM89 INT8-QK / 两级 FP16-FP32 PV | `T=24` 稠密 Attn **146.7 → 82.9 ms (257 TFLOPS)**；SOL Attn **~50 → 23.4 ms**；SOL 单层 **115.1 ms** | `T=24` 4L RMS 差 **0.014%**；`l1 cos=0.99999976`、`dit_align cos=0.9999822` PASS |
| `0d90494` | C-6 双流异步预取 | 非阻塞 `g_copy_stream` + Pinned 后台线程双槽预取 | 流送层 `devdeq` **22–26 ms → 0.0 ms**（6L 流送 SOL 单层 **60–62 ms**） | 输出 **比特级一致** (`12398.155452`) PASS |
| `e4c5d35` | 梯队 B 联调与默认开启 | `lcat_dit_release_workspace` 跨段保活 + `I8/Fused` 默认开启 + `g_t2_cache` | 空载 E2E **383.4 / 451.2 s → 168.5 / 154.5 s**（2.28× / 2.92×） | `PSNR 40.19 dB / SSIM 0.9684` PASS |
| `90b34ab` | DiT Wave 1 | Pinned 异步 `cond_cache` 预取 + 零同步 SSE2 CPU `mod` + GPU `patch/head` + Audio 小参数缓存 | E2E **168.5 / 154.5 s → 164.7 / 147.8 s**（`setup 300→13 ms`, `head 105→18 ms`） | `PSNR 40.12 dB / SSIM 0.9684` PASS |
| `fb7dfea` | DiT Wave 2 (**关键修复**) | **修复 `cache_hit` 死算 `x_cond` FFN（省 103 GB PCIe + 672 次 FFN/LoRA + 1,344 次同步）** + WDDM 安全常驻上限 (`frac=0.70`, 43/48 常驻 + 5 零等待预取) + 逐层小参数 GPU 缓存 (7.6 MB) + 复用 Pinned `cond_cache` + `FFN_CHUNK=16384` | E2E **164.7 / 147.8 s → 137.8 / 121.3 s**（**-26.6 s**！Peak VRAM **22.86 → 21.84 GB**；Seg 2 DiT 反超 Seg 1） | **与 Wave 1 逐像素比特级一致**（`PSNR 40.12 dB / SSIM 0.9684`） |
| `024fb67` | SM89 v2 `lcat_i8mm_kernel` | **XOR 无 Bank 冲突 Swizzle + `ldmatrix.m8n8.x4` + 3 阶段 48 KB `cp.async` 流水（单 `__syncthreads`）+ 8 行 L2 CTA Swizzle** | I8MMA **299–331 TOPS → 494–509 TOPS（1.53–1.69×，2.72–2.99× cuBLAS）**；E2E **137.8 / 121.3 s → 119.6 / 103.0 s**（**-18.2 s，热态反超 ComfyUI！**） | `lcat_i8mm_test` `0/5.6M` 比特级一致；视频 **逐像素 `PSNR=inf`** |
| `d9f10b9` | Attention 预处理 + 零拷贝 `mod` | SOL `vmax` 融进 `sol_pool/stats`（消除 `kmean` 遍历）+ Dense 8 路并行 `kmean` + `pack_kv` 32 KB SMEM 单遍读取 + `mod_weight_bf16` 零拷贝直转 | E2E **119.6 / 103.0 s → 119.37 / 102.93 s**（`score.py` **3.27×，冷态 0.94× 参考线**） | `PSNR 40.09 dB / SSIM 0.9683` PASS |
| `477fd21` | **冷热双反超冲刺 (`tier-bc-v6`)** | **① Step 0 延迟异步填充常驻层（`dev_resident_init` 6.38 s → 0.61 s，Pinned DMA 与 Step 0 计算完全重叠）② `lcat_i8mm_kernel<true,true,true>` 融合 BF16 LoRA-Up Epilogue（零额外 SMEM/寄存器，消除 7,680 次 `lora_up` GEMM 与 ~5–7 TB HBM 读写）③ 1.07 GB 连续 LoRA GPU Slab + 单层 1 次 Pinned 上传（QKV / CrossKV / W1W3 零额外显存批量 `lora_down`）** | E2E **119.37 / 102.93 s → 113.22 / 100.88 s**（服务实耗 **111.07 s 冷 / 98.60 s 热**；DiT **97.77 → 88.99 s 冷，86.75 → 83.11 s 热**；Peak VRAM **21.84 → 21.68 GB**；**冷热全面反超 ComfyUI！**） | `score.py` **3.45× / 0.90× ref ALL PASS**；`PSNR 39.98 dB / SSIM 0.9683` PASS |
| `v0.1.0` | **跨段 VAE 缓存 + Linux 全栈对齐 (`tier-bc-v8`)** | **① 跨段/跨作业 Wan2.1 VAE Decoder 句柄级缓存（`cached_vae_dec`，消除第 2 段及热态重加载，FP16 转换后即释放 F32 `d_weight` 再省 410 MB 显存，`LCAT_VAE_NOCACHE=1` 可回滚）② Linux 全栈特性与稳定性对齐：cuDNN 9 `dlopen` 动态加载、POSIX `pthread` 延迟常驻+异步流送预取、修复 `parse_safetensors_header` 64 位 Linux 读取整文件 15.9 GB OOM Bug、修复 `lcat_media.c` glibc `popen("rb"/"wb")` `EINVAL` Bug、修复 `lcat_cuda.cu` GCC/NVCC `goto cleanup` 编译错误、补全 `lcat_cuda_stub.c` 16 项 CPU-only 桩函数、新增 3 GB 共享 GPU WDDM/WSL2 常驻保护余量** | **Windows 空载 E2E 压入百秒内：`113.28 s` 冷 / `98.85 s` 热轮询墙钟（服务实耗 `111.82 s` 冷 / `97.39 s` 热），Peak VRAM 再降至 `21,422 MB`（-262 MB）**；**Linux CUDA 13.0** 全栈实测跑通（20 层流送 `devdeq=0.0 ms` 零等待重叠、热态 `vae_load=0.1 s`、`lcat_k3_test cos=0.999999906`、`.NET LongCatSmoke` PASS）；注：`BR=128` 2-Block SOL 合并实测因占用率 3→2 CTA/SM 反而 +40 ms/步已回退 | Windows `score.py` **3.45× / 0.90× ref ALL PASS**，`PSNR 39.97 dB / SSIM 0.9683`；Linux 48L 2 段 E2E **vs 基线 `PSNR 39.46 dB / SSIM 0.9639`**、**vs Windows `PSNR 41.37 dB / SSIM 0.9674`**；Win/Linux `-DLCAT_ENABLE_CUDA=OFF` CI 烟测全 PASS |

### 9.2 空载 24 GB 端到端实测对比汇总（2026-12-03 `v0.1.0` 最终验收：**冷热双反超 + 热态墙钟破百秒 + Win/Linux 双平台验证通过！**）

| 指标 / 阶段 | 基线 LongCatNative (原冷 / 原 rep2) | 阶段一 (`tier-bc-final` 冷 / 热) | **最终 LongCatNative (`tier-bc-v8` / `v0.1.0` 冷 / 热)** | ComfyUI (冷 / 热) | 最终相对原基线 / ComfyUI |
|---|---|---|---|---|---|
| **端到端总耗时 · 轮询墙钟 (2 段 × 93 帧)** | 383.44 s / **451.17 s** | 168.52 s / 154.46 s | **113.28 s** / **98.85 s** | 116.30 s / 103.75 s | **3.38×（冷） / 4.56×（热）** · **冷态快 3.02 s，热态快 4.90 s（轮询墙钟破百秒！）** |
| **端到端总耗时 · 服务端实耗 (`elapsed_ms`)** | ~381 s / ~449 s | 166.9 s / 152.9 s | **111.82 s** / **97.39 s** | 116.30 s / 103.75 s | **冷态快 4.48 s，热态快 6.36 s！** |
| **DiT 采样 (16 次 48 层)** | 292 s | 149 s / 140 s | **89 s（冷） / 83.1 s（热）**（Seg 1 SOL **4.47 s/步**，Seg 2 SOL **4.40 s/步**） | 98.33 s / 90.73 s | **3.51×（DiT 冷态反超 9.3 s，热态反超 7.6 s！）** |
| **VAE 解码 (2 段 × 93 帧 + 加载)** | 44–90 s | 9.0 s (含 2×load) | **8.0 s 解码 + 0 s 缓存命中加载**（4.0 s/段） | 11.21 s / 10.34 s | **5.5–11×（反超 ComfyUI 23%+）** |
| **VAE 编码 (ref 1 帧 + prev 13 帧)** | 25–36 s | 3.0 s | **3.0 s**（ref 1 s + prev 2 s） | < 1.0 s | **8–12×** |
| **UMT5 + Whisper + MP4** | 15–19 s | 7.0 s / 4.1 s | **7.0 s（冷） / 4.0 s（热）** | 5.28 s / 2.29 s | **2.6–4.5×** |
| **常驻层数 / 峰值显存** | 20/48 · 23.7 GB（rep2 换页） | 48/48 · 22.86 GB（WDDM 边缘） | **43/48 延迟异步常驻 + 5 零等待预取 · 21.42 GB**（零退化） | 动态全驻 (~22.0 GB) | 门禁 <= 24 GB **PASS** |
| **画质一致性 (Windows 125 帧 vs 基线)** | — | PSNR 40.19 dB / SSIM 0.9684 | **PSNR = 39.97 dB / SSIM = 0.9683** | — | **PASS (> 35 dB)** |
| **Linux (WSL2 Debian + CUDA 13.0) 验证** | 存在 OOM/`popen`/无 cuDNN/无预取 | — | **全量 48L 2 段 E2E + `.NET LongCatSmoke` + 全部单测 PASS**：POSIX 预取 `devdeq=0.0 ms`、cuDNN 9 `cos=0.999999906`、跨段 VAE 缓存 `0.1 s`；**vs 基线 `PSNR 39.46 dB / SSIM 0.9639`**，**vs Windows `PSNR 41.37 dB / SSIM 0.9674`**（注：当前 WSL2 实测期间受宿主机 5.9 GB / 227 W 外部负载及 `/mnt/c` 9P 桥接影响，独占原生 Linux ext4 下与 Windows 持平或更优） | — | **Win/Linux 双平台功能、性能路径与画质全面对齐 PASS** |

> **v0.1.0 里程碑总结**：相比最初未优化版本（3,525 s）提速 **31.1×（冷）/ 35.7×（热）**，相比本次排查基线（`m11f-route-shared-r2`，383.44 s 冷 / 451.17 s 热）提速 **3.38×（冷）/ 4.56×（热）**，**Windows 空载冷态（113.28 s 墙钟 / 111.82 s 实耗）与热态（98.85 s 墙钟 / 97.39 s 实耗）全面反超 ComfyUI（116.30 s / 103.75 s）**，峰值显存仅 **21.42 GB**，`score.py` 门禁全项 **PASS（3.45×，0.90× ref，可合并）**；**Linux CUDA 13.0 与 CPU-only CI 均已完成全栈对齐、单元测试、`.NET` P/Invoke 烟测与 48 层 2 段端到端画质验证（`PSNR 39.46 dB` vs 基线 / `41.37 dB` vs Windows）**，达到 `v0.1.0` 发布标准。

**后续可选深化方向（`v0.1.1+` 若需继续压向 `< 94 s` 热 / `< 108 s` 冷）**：
1. **DMD/OPSD 双 LoRA 异步预取切换（约 -0.5–1.0 s）**：当前 Step 4 / Step 12 切换 OPSD 时同步加载 1.07 GB LoRA Slab；可由 `g_copy_stream` 在 Step 3 尾段异步预取。
2. **Whisper / MP4 编码流水并行化（约 -1.0–1.5 s）**：将 Segment 1 解码帧的 MP4 写入与 Segment 2 推理重叠，并将 Whisper 编码与 UMT5 文本编码并行。
3. **非阻塞 CUDA Graph / 持久化 Kernel 探索**：在 `nsys` 确认剩余 Host launch 占比后再决定是否引入。
