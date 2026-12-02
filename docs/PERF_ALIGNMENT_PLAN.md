# .NET 版性能对齐计划（对齐并超越 ComfyUI 原版）

> 状态：草案 v3 · 基线日期 2026-11-29
> **M1 已完成：3525 s → 687 s（5.13×）**，新基线见 §10.1
> **M2-2 已完成：683 s → 604 s（1.13×，累计 5.84×）**，见 §10.7
> 目标：端到端 3525 s → **≤130 s（对齐）** → **≤95 s（超越）**
> 纪律：所有改动在 `perf/*` 分支上进行，通过数值门禁 + 端到端门禁后合并 `master`

> **v3 重要修正**（`lcat_ffn_bench` 实测推翻了 §10.5 的第一条推论）：
> 1. **FFN 不是 146 ms，是 88.8 ms**。FINE 的 `ffn` 分项把上一条链的尾巴算了进来
>    （链首 5 个小 H2D 是阻塞 `cudaMemcpy`，会等 self-attn 的 kernel 收尾）。
>    FFN 链已跑到 139 TFLOPS 有效值，可回收只有 ~12 ms/层，不是 66 ms。
> 2. **cond 未命中步的 68 s 已消除**（§10.7），段采样 195→165 s / 286→238 s。
> 3. 每 forward 在层循环外还有 setup 920 ms + head 410 ms（16 步 ≈ 21 s），
>    此前完全不在任何分项里，已加入剖析输出。

> **v2 重要修正**（实测推翻了两条假设，详见 §10）：
> 1. **R1 的机制不是 malloc 抖动，而是「活占用越界 → 驱动换页」**。临界点在进程活占用约 15 GB，
>    不是「空闲显存 = 0」。48 层 I8 全常驻（12.9 GB）本身就会把卡推过临界点。
> 2. **R2（cond 流 207 s）不存在**。cond 缓存从段 0 第 2 步起就命中，分项 0.0 ms；
>    计划里 270 ms 的观测只发生在首步（缓存未填充）。
> 3. **B0 结论：cuBLAS int8 在 4090 上没有任何收益**（171 TOPS vs bf16 174 TFLOPS），
>    §1.4「必须 int8 才能对齐」的推论需要重做（§10.2）。

---

## 0. 结论摘要

实测基线：同图同音频同权重同参数下，.NET 版 3525 s，原版 126.5 s，差 27.9×。

但**这不是"kernel 写得慢"**。分项剖析显示：

- 权重全常驻（显存 24.1 GB）时，单层 self-attention 要 2.5–4.3 s；
- 关掉权重常驻（显存 13.4 GB）时，同一 kernel 同一几何只要 0.26–0.38 s。

**同一段代码，10 倍差距，唯一变量是显存占用。** 也就是说当前 8× 的深度衰减来自显存压力（分配器在接近满显存时反复 `cudaMalloc`/`cudaFree` 并 purge，导致全设备同步、流水线彻底失序），不是算法或 kernel 质量问题。

在此之上还有三个独立的、可量化的差距：

| 项 | 实测 | 原版/理论上限 | 差距性质 |
|---|---:|---:|---|
| FFN 单层 | 108 ms（10.1 TFLOP → 94 TFLOPS，57% 峰值） | bf16 峰值 165 TFLOPS，int8 峰值 660 TOPS | bf16 还有 1.7×，int8 可再拿 4× |
| 稠密注意力 | 148.6 ms（23.3 TFLOP → **157 TFLOPS，95% 峰值**） | bf16 已到顶 | **bf16 无空间，只能 int8** |
| sol 注意力（实际走的路径） | 260–382 ms | 稠密 148.6 ms | kernel 比稠密慢 1.8×，且路由可能已退化 |
| cond 流（512 token） | 270–357 ms/层 | 应 ≈3 ms | 纯浪费，约 207 s |
| 权重 I8→bf16 反量化 | 240–460 ms/层 | 0（常驻）或设备端融合 | 约 300 s |
| VAE 解码 | 172 s | ≈30 s | 5.7× |

因此路线不是"再优化一下 kernel"，而是四条主线：**先解除显存枷锁（A，M1）→ 再消掉纯浪费（D/E，M2）→ 对齐注意力（C，M3）→ 最后换 int8 计算（B，M4–M5）**。下面第 4 节按收益排序介绍每条路线，实际执行顺序见第 7 节里程碑。

---

## 1. 基线（可复现）

### 1.1 测试协议

| 项 | 值 |
|---|---|
| 硬件 | RTX 4090 24 GB，单卡独占 |
| 输入 | `bench/inputs/face.jpg`（1080×1440）、`bench/inputs/audio_5s.wav`（5.000 s / 24 kHz mono） |
| 权重 | `C:\AI_Models\LongCat`（LongCat 1.6 int8 / UMT5 / Whisper-large-v3 / Wan2.1 VAE / DMD+OPSD LoRA） |
| 参数 | mode=`sol`、480×832、seed 42、8 步、segment 93 / overlap 13、fps 25、Bypass LoRA、48 层 |
| 度量 | 墙钟 + `LCAT_DIT_PROF=1 LCAT_DIT_FINE=1` 阶段日志 + 1 Hz 显存采样 |

### 1.2 端到端

| 指标 | .NET | 原版 | 比值 |
|---|---:|---:|---:|
| 端到端（冷） | 3525 s | 126.5 s | 27.9× |
| DiT 采样 | 3296 s（93.5%） | ≈85 s | 38.8× |
| VAE 解码 | 172 s | ≈30 s | 5.7× |
| 其他（文本/Whisper/封装） | 28 s | ≈11 s | 2.5× |

### 1.3 单层剖析（48 层，三种配置，同几何）

几何：noise 37440 token + cond 512 token，32 head × 128 dim。

| 项 | 权重常驻<br>24.1 GB | 权重非常驻<br>13.4 GB | 2 层<br>权重命中缓存 |
|---|---:|---:|---:|
| **单层总耗时** | **4350–5330 ms** | **1163–1349 ms** | **510 ms** |
| self-attention | 2500–4300 ms | 260–382 ms | 含在 rest |
| cross-attention | 650–840 ms | 52 ms | 含在 rest |
| FFN | 108 / 1100 ms（交替） | 108 ms | 含在 rest |
| cond 流 | 270–480 ms | 270–357 ms | 341 ms |
| audio | 27 ms | 27 ms | 28 ms |
| mod / norm | 25–60 ms | 25–33 ms | 40 ms |
| 权重取用 | 240–360 ms（host 反量化） | 330–460 ms（host+dev 反量化） | 15 ms |

关键对照：`lcat_attn_bench` 在同一几何下测**稠密**张量核注意力 = **148.6 ms**（23.3 TFLOP → 157 TFLOPS，已达 bf16 峰值的 95%）。也就是说满深度下 2.5–4.3 s 的 self-attention 里，真正的注意力计算上限只占 0.15 s，其余全是显存压力带来的停顿。

### 1.4 预算推导

原版 0.111 s/层·步。逐项算 bf16 的理论下界：

- FFN：10.1 TFLOP/层·步，即使打到峰值 165 TFLOPS 也要 **61 ms**；
- 注意力：23.3 TFLOP/层·步（稠密），峰值也要 **141 ms**。

两项相加 202 ms > 98 ms 目标。**bf16 路线在数学上不可能对齐原版**——原版跑的是 int8（`comfy_kitchen_int8`），4090 的 int8 峰值是 bf16 的 4 倍。这就是必须引入 int8 的硬理由，不是"可以试试"的优化项。

---

## 2. 根因（按可回收时间排序）

### R1 显存压力导致全设备串行 —— 约 2900 s（最大项）

证据：同 kernel、同几何，24.1 GB 时 2.5–4.3 s，13.4 GB 时 0.26–0.38 s。

机制：`dev_alloc_impl()`（`native/engine/lcat_cuda.cu:4782` → `dev_alloc_impl`）在池未命中时直接 `cudaMalloc`；失败时先 `dev_pool_purge_free()` 再重试。`cudaMalloc` / `cudaFree` 在设备上会隐式同步，接近满显存时还会触发驱动侧回收。单层有 20+ 次分配（`ffn_dev_run_normed` 10 次、`self_attn_dev` 18 次、sol 分支额外 2×621 MB），每次都打断流水线，于是 kernel 之间失去重叠、H2D/D2H 与计算串行。

同时 `dev_resident_init()`（`lcat_dit_full.c:380`）用"剩余显存 − 8 GB 余量"决定常驻层数，把 12.9 GB I8 权重全部塞进去，正好把激活工作集挤到边缘。

### R2 cond 流每步重算 —— 约 207 s

512 token 的文本流单层 270–357 ms，比 37440 token 的 FFN 还贵。说明它不是"小 GEMM"，而是每层都在做权重取用 + 多次同步。48 层 × 16 步 × 0.27 s ≈ 207 s。

### R3 权重 I8→bf16 反量化 —— 约 300 s

非常驻时每层 240–460 ms（host butterfly 反量化 + H2D），48 × 16 × 0.4 ≈ 307 s。常驻能消掉它，但常驻又触发 R1，形成死锁——这正是当前架构卡住的点。

### R4 bf16 而非 int8 计算 —— 上限差 4×，且无法绕开

FFN 10.1 TFLOP/层·步，实测 94 TFLOPS（57% 峰值），bf16 最多还能提 1.7×（→ 约 61 ms），离 30 ms 预算仍差一倍；
注意力更极端：稠密 157 TFLOPS 已经打满，bf16 一点都省不出来（→ 141 ms，预算是 35 ms）。
两项相加 202 ms，**bf16 的理论下界就已经超过 98 ms 的对齐目标**。只有 int8 能同时把两项压进预算。

### R5 VAE 解码 —— 约 140 s

每段 66–102 s，原版约 15 s/段。VAE 走的是逐层 H2D 的 conv 路径，未做 fp16 与融合。

### R6 sol 注意力比稠密慢 1.8×

同几何下 sol 路径 260–382 ms vs 稠密 148.6 ms。除 kernel 本身外，`self_attn_dev` 每层还要额外
分配 2×621 MB 的 `d_qpad`/`d_sol`（`lcat_dit_full.c:1549`），并做整张 K/V 的 bf16 重打包。稀疏带来的收益被这些固定开销吃掉。

---

## 3. 目标与单层预算

| 里程碑 | 端到端 | DiT/层·步 | 说明 |
|---|---:|---:|---|
| 基线 | 3525 s | 4160 ms | 当前 |
| **对齐** | **≤130 s** | **≤98 ms** | 与原版持平 |
| **超越** | **≤95 s** | **≤72 ms** | 靠 int8 + 段间流水 |

对齐目标的单层预算（98 ms）：

| 子项 | 预算 | 当前（13.4 GB 配置） |
|---|---:|---:|
| FFN（int8） | 30 ms | 108 ms（bf16，94 TFLOPS） |
| self-attention（int8 + 调优 tile） | 35 ms | 260 ms（bf16 sol） |
| cross-attention | 8 ms | 52 ms |
| cond 流（缓存命中） | 2 ms | 270 ms |
| mod / norm / audio / residual | 12 ms | 55 ms |
| 权重取用 | 0 ms | 400 ms |
| 其他 | 11 ms | — |
| **bf16 理论下界（参照）** | **202 ms** | 即使 kernel 全打满也达不到 98 ms |

注：右侧"当前"列取自权重非常驻（13.4 GB）配置。其中 audio 27 ms / mod 30 ms 对小算子而言明显偏高（主要是 launch 与同步开销），cross 52 ms 对应 2.8 TFLOP、仅 33% 峰值——这三项能否收敛，是达成 98 ms 的必要条件。

---

## 4. 路线

每条路线独立成分支、独立可回滚、独立可验证。**顺序不可打乱**：A 不解开显存枷锁，后面所有路线的测量都会被噪声淹没。本节按收益大小排列，执行顺序见第 7 节。

### 路线 A —— 显存与分配器（P0，性价比最高）

**假设**：满深度 8× 衰减完全由分配器在高压下的同步行为造成。

改动：
1. `A1` 采样期零 `cudaMalloc`/`cudaFree`：进程启动时一次性 `cudaMalloc` 一个 arena（建议 6–8 GB），内部按 size-class 子分配；`dev_pool_purge_free` 在采样期禁用。
2. `A2` 每层激活缓冲改为**常驻复用**：`ffn_dev_run_normed` 的 `d_nm/d_h1/d_h3/d_g/d_f`、`self_attn_dev` 的 `d_q/d_k/d_v/d_att/d_o/d_kall/d_vall/d_qpad/d_sol` 全部走一个按几何 keyed 的 persistent workspace，首次分配后不再释放。
3. `A3` 显存预算器联动：`dev_resident_init` 的余量从固定 8 GB 改为"实测激活峰值 + 1.5 GB"，并把常驻层数与 `ffn_chunk` 一起决策（chunk 越大，激活峰值越高，常驻层数就要降）。
4. `A4` `LCAT_ALLOC_STAT` 在 `lcatrt` 生成结束时 dump（现在只有测试程序调用 `lcat_cuda_alloc_stat_dump`，线上看不到）。

预期：满深度 self 2.5–4.3 s → 0.3 s；端到端 **3525 → ~880 s（4.0×）**。
风险：低。arena 大小给不足会 OOM，用 `A3` 的预算器兜底。
验证：`LCAT_ALLOC_STAT=1` 前后对比（malloc 调用数应趋近 0，oom-purge 应为 0）；`LCAT_DIT_FINE` 单层耗时；端到端 bench。

### 路线 B —— int8 张量核 GEMM（P0，上限最大）

**假设**：权重本来就是 I8 ConvRot，只要不展开成 bf16，就能直接用 int8 tensor core。

改动：
1. `B0` 先做可行性验证：用 `cublasGemmEx(CUDA_R_8I, CUBLAS_COMPUTE_32I)` + per-tensor scale 跑一次 4096×16384 的微基准，确认 4090 上的实际 TOPS 与数值误差。**这一步不写 kernel，一天内出结论。**
2. `B1` W8A8 主路径：激活按 per-token absmax 量化到 int8（融合在 layernorm/affine 的 epilogue 里，不额外起 kernel），GEMM 出 int32，epilogue 乘 `act_scale × weight_scale[256 通道]` 反量化回 F32。
3. `B2` 若 cuBLAS int8 在小 m 下效率差，再写自定义 `mma.sync.aligned.m16n8k32.s8.s8.s32` kernel，按 128×128×64 tile + 3 级 cp.async。
4. `B3` 保留 `LCAT_DIT_GEMM=f32|bf16|int8` 三档开关，数值对齐测试固定跑 f32。

预期：FFN 108 → 25–30 ms；权重常驻体积 12.9 GB（不再需要 27 GB bf16 展开）→ 同时缓解 R1；**4×**。
风险：中（精度）。缓解：ConvRot 旋转本身就是为了压 int8 误差，`lcat_dit_align_test` 已有 cos 门禁；另加"int8 vs bf16 单层输出 cos ≥ 0.9995"作为合入门槛。
验证：`lcat_ops_test` + `lcat_dit_align_test` + 端到端画质对比（PSNR/SSIM 不低于基线）。

### 路线 C —— 注意力

改动：
1. `C1` 去掉每层 2×621 MB 的 `d_qpad`/`d_sol` 分配（`lcat_dit_full.c:1549`）：改成常驻 buffer，或直接在 `d_kall` 前面预留 cond 槽位、输出原地写回。
2. `C2` 让 sol 真正跑出稀疏收益：现在 sol 260–382 ms 比稠密 148.6 ms 还慢，说明"稀疏省下的 FLOP"被 kernel 低效和固定开销吃掉了。目标是 bf16 下 sol ≈ 稠密 × 路由密度（若密度 50%，则 ≈75 ms）。注意**不要指望把稠密路径压到 148 ms 以下——它已经在 95% 峰值**。
3. `C3` 路由密度可观测：`sol_route_kernel` 输出选中块比例，确认 tau=1.3 在 37k token 下是否已经退化成稠密（若是，稀疏化参数本身也要重标定）。
4. `C4` int8 注意力（QK^T int8 + PV int8），对齐 `comfy_kitchen_int8`——这是把 148 ms 打到 40 ms 的唯一途径。

预期：260 → 75–100 ms（bf16，靠真实稀疏率）→ 40 ms（int8）。**bf16 阶段只是"让稀疏生效"，真正的 3.7× 在 int8。**
风险：中。`lcat_l1_test` 已覆盖 CPU/CUDA/gated 三方一致性，改动后必须全绿。

### 路线 D —— cond 流固定开销

改动：
1. `D1` 定位 270 ms 来源：给 cond 分支单独加计时点（cross/ffn/权重取用分开）。
2. `D2` cond 的 K/V 与 FFN 输出在 segment 内缓存（`filled` 标志已存在，但计时显示它每步都在跑，需确认是否真的命中）。
3. `D3` cond 只有 512 token，若仍需每步算，就把它并进 noise 流的 batch（一次 GEMM 出 37952 行而不是 37440+512 两次）。

预期：270 → 2 ms；**省 207 s**。
风险：低。

### 路线 E —— 权重取用

改动：
1. `E1` 常驻 I8 + 设备端 `convrot_dequantize_bf16`（已有，`lcat_dit_full.c:185`），替掉 host 反量化。
2. `E2` 若走 B，直接消除（int8 不需要反量化）。
3. `E3` 分层预取：第 N 层算的时候异步把第 N+1 层的 I8 从 host 拷到设备（独立 stream + event），把 400 ms 藏进计算里。

预期：400 → 0 ms（配合 A 的预算器）。
风险：低。

### 路线 F —— VAE 解码

改动：
1. `F1` 定位：每段 decode 66–102 s，先按层打点看是 conv 慢还是 H2D 慢。
2. `F2` 全链路 fp16（权重与激活），conv 用 tensor core 的 implicit GEMM。
3. `F3` 消除逐层 H2D：权重一次性常驻，激活全程留在设备。
4. `F4` 与采样重叠：段 N 的 VAE 解码与段 N+1 的采样放不同 stream，显存允许时并行。

预期：172 → 40 s（对齐）→ 25 s（超越）。
风险：中（fp16 数值）。用现有 `lcat_ops_test` 的 VAE 用例做门禁。

### 路线 G —— 端到端管线（可选，超越用）

1. `G1` 段间流水（F4）。
2. `G2` 重新标定分段：当前 93 帧 + 13 overlap，两段共 125 帧输出。若 overlap 能降到 9 帧，直接省 8% 计算。
3. `G3` 首段预热与权重加载重叠（当前冷启动 28 s 其他开销里有可省部分）。

---

## 5. 分支与合并流程

### 5.0 前置（第 0 步，必须先做）

工作区当前有 3 个未提交改动（`dotnet/src/LongCatNetRuntime/NativeMethods.cs`、
`dotnet/src/LongCatNetRuntime.WebUI/Program.cs`、`scripts/build.cmd`），是上一轮
"CUDA 库回退优先级"修复，已端到端验证通过。**先提交到 master**，否则后面所有
`perf/*` 分支都会带着脏工作区，A/B 对比不可信。

```bash
git add dotnet/src/LongCatNetRuntime/NativeMethods.cs \
        dotnet/src/LongCatNetRuntime.WebUI/Program.cs scripts/build.cmd
git commit -m "fix(native): prefer dist/<rid>-cuda on fallback; warn at startup when kernels missing"
```

### 5.1 分支命名

```
master                     始终保持可发布
perf/m0-harness            度量工具（先落地，所有分支依赖它）
perf/a-alloc               路线 A
perf/b0-int8-probe         路线 B0 可行性
perf/b-int8-gemm           路线 B
perf/c-attn                路线 C
perf/d-cond                路线 D
perf/e-weights             路线 E
perf/f-vae                 路线 F
```

一个分支只做一条路线；跨路线依赖用 `rebase` 到最新 master，不互相 merge。

### 5.2 单个分支的生命周期

1. `git switch -c perf/x-... master`
2. 改动 + 自测（数值测试 + 端到端 bench）
3. 写实验记录 `bench/experiments/<id>/`：`result.json`（原始数据）、`notes.md`（假设、改动、结论、是否保留）
4. 跑门禁（见 6.2）
5. 通过 → `git switch master && git merge --no-ff perf/x-...`，提交信息带实测数字：`perf(dit): int8 FFN, 108ms -> 27ms/layer (A/B: 3525s -> 330s)`
6. 不通过 → 分支保留 + `notes.md` 记负结果，**不删除**（避免后人重复踩坑）

### 5.3 合并硬性条件

- 数值门禁全绿（`lcat_ops_test` / `lcat_dit_align_test` / `lcat_l1_test` / `lcat_cuda_test`）
- 端到端 bench 相对 master **≥1.3×**（单路线），且不得低于 master
- 画质不退化：与 master 输出的 PSNR 差 ≤1 dB、SSIM 差 ≤0.02；int8 路线另加单层 cos ≥0.9995
- 显存峰值 ≤24 GB 且不出现 `oom-purge`
- 失败路径有 fallback（环境变量可回退到旧实现），默认值才是新路径

---

## 6. 度量与门禁

### 6.1 统一度量工具（M0 交付）

`bench/run_bench.py`：一条命令完成"启动 WebUI → 提交作业 → 采集阶段耗时/显存 → 写 JSON"，参数化 `--mode --layers --env --tag`。
`bench/score.py`：读两份 result.json，输出加速比表 + 门禁判定（PASS/FAIL）。

每次测量要求：单卡独占、无其他进程、连续 3 次取中位数、`LCAT_DIT_PROF=1 LCAT_DIT_FINE=1`。

### 6.2 门禁清单

| 门禁 | 命令 | 通过条件 |
|---|---|---|
| 算子契约 | `build-cuda/bin/lcat_ops_test.exe` | ALL PASS |
| CUDA 自检 | `build-cuda/bin/lcat_cuda_test.exe` | ALL PASS |
| DiT 数值对齐 | `build-cuda/bin/lcat_dit_align_test.exe` | cos ≥ 0.999 |
| sol 注意力 | `build-cuda/bin/lcat_l1_test.exe` | 全绿 |
| 端到端 | `python bench/run_bench.py --tag <x>` | 相对 master ≥1.3× |
| 画质 | `python bench/compare.py a.mp4 b.mp4` | PSNR 差 ≤1 dB |

---

## 7. 里程碑

| # | 内容 | 产出 | 单层预算 | 目标 |
|---|---|---|---|---|
| M0 | 度量工具 + 分配统计上线 + 基线固化 | `bench/run_bench.py`、`bench/score.py`（**已就绪**）、`LCAT_ALLOC_STAT` dump（待加） | — | 基线可一键复现 |
| M1 | 路线 A（分配器 + 常驻 workspace + 预算器） | `perf/a-alloc` | 850 ms | ≤900 s（3.9×） |
| M2 | 路线 D + E（cond 下沉设备 + 设备端反量化/预取） | `perf/m2-conddev`：**D 已完成 683→604 s**，E 待做 | 550 ms | ≤620 s → **已达 604 s** |
| M3 | 路线 C（注意力去分配 + 让稀疏真正生效） | `perf/c-attn` | 340 ms | ≤420 s |
| M4 | 路线 B（int8 FFN，先 B0 探针再 B1 主路径） | `perf/b-int8-gemm` | 260 ms | ≤330 s |
| M5 | int8 注意力 + 路线 F（VAE）+ 小算子开销收敛 | — | 98 ms | **≤130 s（对齐）** |
| M6 | 尾项收敛 + 路线 G（段间流水/分段重标定） | — | 72 ms | **≤95 s（超越）** |

换算口径：DiT 总时长 = 单层预算 × 48 层 × 16 步（2 段 × 8 步），再加 VAE 与前置开销。

**M5 的隐含前提**：单层里还有三项需要单独收敛——cross（52 ms）、audio（27 ms）、mod（30 ms）。其中 cross 是真实算力（q/o 投影 + 注意力约 2.8 TFLOP，52 ms → 54 TFLOPS，只有 33% 峰值，int8 可到 ~15 ms）；audio 和 mod 合计 57 ms 对小算子来说明显过高，主要是 launch/sync 开销，应随 M1 的分配器修复一起塌掉。M1 完成后要立即用 `LCAT_DIT_FINE` 复核这三项，若没降下来，说明还有别的同步点在，先修它再进 M3。

M1 完成后必须先重测一次全量基线并更新本文档第 1 节，后续所有对比以新基线为准。

---

## 8. 风险与预案

| 风险 | 影响 | 预案 |
|---|---|---|
| arena 预留过多导致 OOM | 无法启动 | 预算器按 `cudaMemGetInfo` 动态算，预留失败降级为 pool |
| int8 精度不达标 | 画质退化 | 保留 bf16 档；ConvRot 已压误差；逐层回退（`dense_blocks` 式白名单） |
| cuBLAS int8 小 m 效率差 | B1 收益打折 | 走 B2 自定义 kernel；或只对 FFN 用 int8，注意力保持 bf16 |
| 注意力 tile 改动引入数值偏差 | 对齐测试红 | 保留原 kernel，环境变量切换 |
| 段间流水抢显存 | 抖动 | 默认关闭，显存 >4 GB 空闲才启用 |

---

## 9. 附录：复现命令

```bat
:: 构建（CUDA）
scripts\build-native-cuda.cmd

:: 启动带剖析的 WebUI
cd dotnet\src\LongCatNetRuntime.WebUI\bin\Release\net8.0
set LCAT_DIT_PROF=1
set LCAT_DIT_FINE=1
set LCAT_ALLOC_STAT=1
LongCatNetRuntime.WebUI.exe --port 7869 --work-dir D:/AI/convert/digitalhuman/bench/dotnet/work
```

```bash
# 统一基准（推荐，自动起停 + 落盘）
python bench/run_bench.py --tag m1-a-alloc --env LCAT_DIT_PROF=1 --env LCAT_DIT_FINE=1
python bench/score.py --base bench/dotnet/result_dotnet_cold.json \
                      --cand bench/experiments/m1-a-alloc/result.json

# 分层探针（只改层数，验证深度衰减）
python bench/dotnet/probe_layers.py 2
python bench/dotnet/probe_layers.py 48

# 稠密注意力基准（真实几何）
ATTN_SEQ=37440 ATTN_KSEQ=37952 ATTN_REP=2 build-cuda/bin/lcat_attn_bench.exe

# 判别实验：关闭权重常驻，验证显存压力假设
set LCAT_DIT_WRESIDENT=0
```

**已排除的伪归因**（避免重复走弯路）：
- 不是稀疏/稠密分支选错：`premium`（Dense 注意力）在同几何下 20.5 min 未完成，`sol` 是 26.6 min，两条路都慢，且原因相同。
- 不是张量核没启用：真实几何（37k token）下稠密注意力 157 TFLOPS，达 bf16 峰值的 95%。
- 不是分段/帧数差异：.NET 少做 28% 画面（125 vs 173 帧）却慢 33×。
- 不是权重文件读取：2 层时权重取用仅 15 ms。
- 不是 kernel 写得差：同一 kernel 在 13.4 GB 显存下比 24.1 GB 快 10 倍。

---

## 10. 实测回写（v2，2026-11-29）

### 10.1 M1 结果：新基线 687 s

分支 `perf/a-alloc`（已合并 master），实验记录 `bench/experiments/m1-final/`。

| 指标 | 旧基线 | 新基线 | 倍数 |
|---|---:|---:|---:|
| 端到端 | 3525 s | **687 s** | **5.13×** |
| 段 0 采样 | 1597 s | 196 s | 8.1× |
| 段 1 采样 | 1699 s | 293 s | 5.8× |
| VAE 解码（2 段） | 172 s | 143 s | 1.2× |
| 峰值显存 | 24094 MB | 21420 MB | — |

单层（段 1 稳态，`LCAT_DIT_FINE`）：**471 ms** = self 209 + ffn 146 + weights 49 + cross 30 + audio 27 + mod 22。

**后续所有对比以 687 s 为准**（v3：M2-2 之后的新基线是 **604 s**，见 §11）。

### 10.2 R1 的真实机制：活占用越界，不是 malloc 抖动

关闭权重常驻的判别实验（48 层，同几何）给出清晰的阶梯：

| I8 常驻层数 | 常驻体积 | 单层耗时 |
|---:|---:|---:|
| 0 | 0 | **340 ms** |
| 16 | 4.3 GB | 295 ms |
| 24 | 6.5 GB | 307 ms |
| 32 | 8.6 GB | **6.6 s** |
| 48 | 12.9 GB | **5.1–8.6 s** |

结论：**常驻几乎不赚钱，越界一次赔 20 倍**。非驻留层的权重取用只有 49–65 ms
（host 18 ms + 设备反量化 34 ms，mmap 页缓存已把读盘成本吃掉），而常驻只省 ~50 ms/层。
临界点是「进程活占用 ≈ 15 GB」——超过就换页，不是「空闲显存 = 0」。

因此 A3 的预算器按 **60% 显存**封顶常驻层数（24 GB 卡 → 23 层），
并且池在每次释放时查 `cudaMemGetInfo`，余量 < 2.5 GB 就回收空闲块。
旧的 4 GB 空闲上限确实是个放大器：2 层冒烟就有 `cap-free=175`、`oom-purge=5`。

### 10.3 R2 不存在：cond 缓存是好的

`cond` 分项在段 0 第 2 步起即为 0.0 ms，段 1 全程 0.0；只有首步 793 ms（缓存填充）。
`lcat_dit_cache_put/get` 与 `filled` 标志工作正常，D1–D3 无需改动。
计划 §2 里「48 × 16 × 0.27 ≈ 207 s」是按「每步都重算」推的，实测不成立。

### 10.4 B0：cuBLAS int8 在 4090 上没有收益

`lcat_gemm_bench` 新增探针（`GB_INT8=1`），同 shape 同 rep：

| 配置 | m=8192 k=4096 n=11008 | m=8192 k=8192 n=8192 | 峰值 |
|---|---:|---:|---:|
| bf16 + fp32 累加（当前路径） | 174 TFLOPS | 173 TFLOPS | 已到 bf16/fp32 峰值 |
| fp16 in + f32 out（FAST_16F） | 152–175 TFLOPS | — | 无提升 |
| int8 + int32 累加（cuBLAS） | **170 TOPS** | 171 TOPS | 仅 int8 峰值的 26% |

**int8 与 bf16 等速**，§1.4「int8 可再拿 4×」在 cuBLAS 路径上不成立：
Ada 消费卡的 int8 IMMA 在 cuBLAS 里没有被有效调度，实测只有理论峰值的 1/4。
计划 §8 的预案「走 B2 自定义 kernel」理论上限是 330 TOPS（dense int8，约 1.9×），
但那是一个完整的手写 MMA kernel 工程，收益远低于原计划的 4×。

**因此 B1（cuBLAS int8 主路径）不建议启动。** 在写自定义 kernel 之前，
更有性价比的是把现有 bf16 路径的利用率从 69 TFLOPS 拉到接近 174：

| 子项 | 当前 | bf16 上限 | 可回收 |
|---|---:|---:|---:|
| FFN | 146 ms（69 TFLOPS） | 58 ms（174 TFLOPS） | 88 ms/层 |
| self-attn | 209 ms（111 TFLOPS） | 134 ms | 75 ms/层 |
| weights | 49 ms | 0（预取重叠） | 49 ms/层 |
| audio + mod | 49 ms | ~15 ms | 34 ms/层 |

四项合计约 246 ms/层 → DiT 可从 489 s 降到约 235 s，端到端约 **430 s（8.2×）**。
这是不依赖 int8 的现实路线，应作为 M2–M4 的新顺序：

1. **FFN 效率**（最大单项）：查 chunk=8192 下 5 次 cast + 3 次 GEMM 的实际耗时分布。
2. **self-attn 效率**：sol 路径 209 ms vs 稠密基准 148 ms，先按 C1 去掉 `d_qpad/d_sol` 的
   每层 2×621 MB 分配与整张 K/V 重打包，再看是否该退回稠密。
3. **VAE 143 s（占 21%）**：现在是第二大项，按路线 F 先打点再决定 fp16/常驻。

### 10.5 M2 的两个新线索（实测）

> **v3 修正**：下面第 1 条已被 `lcat_ffn_bench` 推翻，保留原文以免后人重复推导。
> 真实结论见 §10.7 末尾的「FFN 到底多少」一节：FFN 链 88.8 ms，其中 LoRA 14.8 ms，
> 可回收上限约 12 ms/层。`lora` 分项确实是纯主机时间，但它只有 ~20 ms/层（FFN 内），
> 不是 66 ms。

1. **FFN 里有一半时间不是 GEMM。** 按 174 TFLOPS 算，FFN 的 10.1 TFLOP 只需 58 ms，
   实测 146 ms。加细粒度计时后发现：`gemm` 分项只有 0.3 ms（launch 时间），而
   **`lora` 分项 21.3 ms 是纯主机时间**——每层 3 个 FFN 模块 × 5 个 chunk = 15 次
   `lcat_lora_delta_dev` 调用，每次 2 个 GEMM，即 30 次小 GEMM launch。
   rank 很小（约 16），FLOPs 可忽略，成本全在 launch 与 `lcat_st_find` 上。
   修法：把 LoRA delta 融进 FFN 的 GEMM epilogue，或按层批一次。
   （注意：`use_bypass_lora=true` 指的是 DMD→OPSD 两个 adapter 按 sigma 切换，
   不是关闭 LoRA，所以这条路径是必要的计算。）
2. **`LCAT_DIT_FINE` 的分项计时对「未同步」的子步只测到 launch 时间。**
   加计时点时必须在被测量子步后同步，否则数字会小两个数量级（本次先按此判定，
   已回退该临时计时，避免留下误导性输出）。

### 10.6 下一步顺序（v3，按实测重排）

| 顺序 | 项 | 预期 | 风险 |
|---|---|---|---|
| 1 | **LoRA 全链合并进基权重**（FFN 20 + self 15 + cross 5 ms/层，768 层步 ≈ 38 s） | −38 s | 中（bf16 舍入；adapter 每段切 2 次，需失效重建） |
| 2 | VAE 解码（150 s，占 25%，已是最大单项）：按 F1 先打点，再决定 fp16/常驻 | 150 → 60 s | 中（数值） |
| 3 | 层循环外开销：setup 920 ms + head 410 ms，16 步 ≈ 21 s（§10.7） | −19 s | 低 |
| 4 | self-attn 路由：sol 209 ms vs 稠密基准 148.7 ms，用 `sol_dense_blocks` 全稠密 A/B | −15 s | 低（稠密更精确） |
| 5 | 权重取用与计算重叠（E3 预取） | −14 s | 中 |
| 6 | FFN 残余：共享 x 的 bf16 cast、silu_mul 直出 bf16 | −4 s | 低 |

做完 1–5 约 604 → ~520 s。**再往下（<200 s）需要自定义 int8 MMA kernel 或
fp16 累加 kernel**，那是独立立项的量级。

已排除/已完成的路线：
- 路线 D（cond 固定开销）→ 已完成，见 §10.7。
- 路线 B1（cuBLAS int8 主路径）→ B0 实测等速，不做（§10.4）。
- 「FFN 从 146 降到 80」→ 前提错误，FFN 本来就是 88.8 ms（§10.7）。

---

## 11. M2-2 实测回写（v3，2026-11-29）

分支 `perf/m2-conddev`，实验记录 `bench/experiments/m2-conddev/`。

### 11.1 结果：683 s → 604 s（1.13×）

同一份二进制，只切 `LCAT_DIT_COND=0|1`，48 层全量：

| 指标 | host cond | device cond | 变化 |
|---|---:|---:|---:|
| 端到端 | 683.4 s | **603.9 s** | −79.5 s（1.132×） |
| 段 0 采样 | 195 s | 165 s | 1.18× |
| 段 1 采样 | 286 s | 238 s | 1.20× |
| VAE 解码（2 段） | 153 s | 150 s | 持平 |
| 峰值显存 | 21664 MB | 21864 MB | +200 MB |

单层分项（段 0 第 1 步）：`cond` 300–418 ms → **24–30 ms**；
`weights` 306 ms → 130 ms（主机 F32 self-attn 权重不再物化）；
该步单层 total 1126–1344 ms → 611–791 ms。

### 11.2 机制

cond 流是最后一条仍跑在主机上的链：`layernorm_f32 / affine_f32 / 4×linear_lora_fwd /
2×rmsnorm_f32 / apply_rope_f32 / 2×attention / gated_residual_f32`，每个都是
「上传→kernel→下载→阻塞同步」。1560 token 也要 300 ms，7800 token 要 1120 ms，
而它只在每段第 1 步跑（48 层 × 2 段）。叠加第二个放大器：`need_host_self` 在
未命中步为真，主机侧 F32 self-attn 权重被完整物化（~240–310 ms/层），
而那批权重只有主机 cond 路径消费。

`cond_attn_dev()` 用设备常驻的 bf16 权重重放同一算子序列，只在末尾下载一次
激活与 post-RoPE K/V 交给主机侧缓存；o 投影合并成一次全行 GEMM（逐行运算，
分段合并精确等价）；workspace 单块池化分配，sampling cap 不受影响。

### 11.3 一致性

`lcat_ops_test` / `lcat_cuda_test` / `lcat_l1_test` 全绿；
`lcat_dit_align_test` cos=0.999990437（改前改后逐位相同，含 `H6_CACHE=1`
走新链的版本）；输出视频 vs 主机路径 PSNR 42.87 dB、125 帧、时长一致。
唯一的数值差异来源是主机链用 F32 权重、设备链用 bf16 权重（与 noise 流一致）。

### 11.4 FFN 到底多少（`lcat_ffn_bench`）

真实几何（rows 37440、chunk 8192、D 4096、FFN 11008）重放 FFN 链：

| 变体 | 耗时 | 有效算力 |
|---|---:|---:|
| V0 cast+3×GEMM+silu（无 LoRA、无 norm） | 72.6 ms | 139.5 TFLOPS |
| V1 + norm/affine/residual | 74.0 ms | 136.9 TFLOPS |
| V2 + 三个 LoRA delta（= 线上路径） | 88.8 ms | 114.1 TFLOPS |

分项（每 chunk 8192 行，逐个 op 同步，故为上界）：gemm w1 4.50 / gemm w3 4.50 /
gemm w2 4.97 / silu_mul 1.18 / lora 1.09–1.12×3 / residual 0.45 / norm+affine 2.67 ms。

除 GEMM 外全部贴着带宽上限（silu_mul 917 GB/s、norm+affine 918 GB/s、
lora 908 GB/s，4090 理论 ~1 TB/s）。**FFN 已经没有 66 ms 可挖**，
可回收上限是 ~12 ms/层（共享 x 的 cast 3 ms + silu_mul 直出 bf16 3.6 ms +
LoRA 合并 5 ms）。

推论：`LCAT_DIT_FINE` 的分项计时在**链首有阻塞 H2D** 时不可跨链比较——
`ffn` 之所以显示 146 ms，是因为它替 self-attn 背了 57 ms 的尾巴。



---

## 12. 距离原版 126.5 s 的差距分解（v3，604 s 时点）

目标是最硬的一条：**同任务不比 Python 版慢**（126.5 s）。先把 604 s 摊开：

| 块 | 耗时 | 占比 |
|---|---:|---:|
| DiT 采样 | 403 s | 67% |
| VAE 解码（2 段） | 150 s | 25% |
| VAE 编码（prev） | 28 s | 5% |
| 文本/Whisper/封装/其他 | 23 s | 4% |

采样内部（`m2-conddev` 逐步数据）：

| 项 | 耗时 | 说明 |
|---|---:|---|
| 段 0 稳态（step 2–7） | 322 ms/层 × 6 步 = 92.9 s | self 123 + ffn 101 + weights 37 + cross 31 + audio 26 + mod 23 |
| 段 1 稳态（step 10–15） | 463 ms/层 × 6 步 = 133.2 s | self 222 + ffn 127 + weights 52 |
| 前 2 步（0,1,8,9） | 128.6 s | 4 步吃掉 32% 的采样时间 |
| setup + head（层循环外） | 21 s | 920 ms + 410 ms 每步 |

### 12.1 三块可回收的"纯浪费"

1. **段 1 稳态比段 0 慢 141 ms/层**（self 222 vs 123）。q×kv 只有 1.22e9 vs 1.34e9，
   理论上段 1 该更快。8 层探针里段 1 的 self 只有 172 ms，48 层时涨到 222 ms
   → 是**显存压力**（pool 12854/18301 vs 12240/17150），不是算法。
   折 40.6 s。
2. **前 2 步的预热**（step 0/1/8/9）。cond 已修（140→0），剩下的是主机 F32 权重
   首次物化、池冷启动。折 66 s。
3. **LoRA 全链 ≈ 50 ms/层**（FFN 20 + self 15 + cross 5 + cond 10）→ 38 s。

三项合计 ~145 s，做完约 **460 s**。这些都不需要新 kernel。

### 12.2 VAE：150 s → 40 s 的空间在 conv

`lcat_vae_bench` 在真实几何（latent 16×24×60×104 → rgb 3×93×480×832）实测 70 s/段：

| 阶段 | 耗时 |
|---|---:|
| up0 | 3.1 s |
| up1 | 21.7 s |
| up2 | 11.8 s |
| up3 | 23.9 s |
| head | 6.6 s |
| mid（res+attn） | 1.8 s |
| **HOST silu** | **5.8 s** |
| HOST add | 0.7 s |

按 FLOPs 估，up1 的卷积在 fp32 CUDA core 峰值下应 ~4 s，实测 21.7 s → conv 路径
有 ~5× 空间（隐式 GEMM + bf16 tensor core）。`HOST silu 5.8 s` 是设备链退化到主机
路径的直接证据，应一并修掉。这一段做完 ≈ −110 s。

### 12.3 剩下的就是"换算法"

做完 12.1 + 12.2 约 **350 s**。再往下必须换计算精度：

| 手段 | 4090 上限 | 对 FFN+attention 的效果 |
|---|---|---|
| bf16 + fp32 累加（当前） | 165 TFLOPS | FFN 101 + self 123 = 224 ms/层步 |
| **int8（330 TOPS，需自定义 MMA）** | 2.0× | 224 → ~120 ms/层步 |
| fp16 + fp16 累加（`CUBLAS_COMPUTE_16F`） | 2.0× | 同上，但 k=4096 累加溢出风险高 |

即便 int8 全打满：采样 ≈ 200 s + VAE 40 s + 其他 45 s ≈ **285 s**，仍高于 126.5 s。
原因在注意力：37k token 的稠密 bf16 注意力单层就要 148.7 ms，int8 也只能到 ~75 ms，
而原版用的是 `comfy_kitchen_int8` 的融合 int8 注意力（QK^T/PV 全 int8 + 在线 softmax），
把这一项压到了我们估算值的一半以下。

**结论**：126.5 s 不是"再优化一下"能到的量级，需要 M4–M6（自定义 int8 MMA +
融合注意力 + tensor core VAE）整体立项。本仓库当前可达的现实区间是
**350–460 s（1.3–1.7×）**，全部靠"消浪费"获得，不需要新 kernel。

### 12.4 建议执行顺序（按 s/工作量 排序）

| 顺序 | 项 | 收益 | 风险 |
|---|---|---:|---|
| 1 | VAE `HOST silu/add` → 设备 + 定位设备链为何退化 | −12 s | 低 |
| 2 | LoRA 合并进基权重（adapter 每段切 2 次，需按 merge-key 失效权重池） | −38 s | 中 |
| 3 | 段 1 显存压力：降 `d_pe_cond`/cond workspace，或按段重算常驻预算 | −40 s | 中 |
| 4 | 层循环外 setup（RoPE 表按段缓存）+ head 下沉设备 | −19 s | 低 |
| 5 | VAE conv 隐式 GEMM + bf16 | −60 s | 中高 |
| 6 | 权重预取（E3） | −14 s | 中 |

## 13. M3 实测回写：VAE 解码 71.6 s → 47.9 s（v3.1，2026-11-29）

### 13.1 §12.2 的判断是错的：瓶颈不是 conv，是 host 内存

§12.2 按 FLOPs 估算认为 VAE 有 5× 空间在卷积上。给设备流式路径加上
**按算子类计时**（`conv / copy / ew / io`）后，真实分布是：

| 阶段 | conv | copy | ew | io | 合计 |
|---|---:|---:|---:|---:|---:|
| up2 (240x416, 192ch) | 4972 | 122 | 426 | 4326 | 10.1 s |
| up3 (480x832, 96ch) | 8343 | 257 | 988 | **12579** | 22.9 s |

`io`（upload/download）是最大项，而 GEMM 只占 conv 的 5/142。**更关键的是
它不是 PCIe 带宽问题**：把帧数从 24 减到 12（数据量减半），io 从 12.58 s 掉到
2.08 s —— 6× 而不是 2×。这是**页面文件**的特征：480x832/96ch 一段激活是
14.3 GB，解码时同时存在 act + dst 两份 = 28.6 GB，而本机只有 32 GB 内存。

第一版把 `frames_copy` 的内层两次 64 位除法去掉（改成 3D grid + float4）后，
`copy` 从 12.2 s 降到 0.24 s（那个桶当时还混着一个 shortcut conv，现已归到 conv），
但**总量只降了 1.2 s** —— 因为 io 才是大头。

### 13.2 改动：让中间激活根本不落 host

| 文件 | 改动 |
|---|---|
| `lcat_vae_decoder.c` | 把流式 up-stage 拆成 `vae_up_dev` + `up_dev_open/chunk/close`，一级只开一次、可由上一级直接喂，不再要求「整段激活先写到 host」 |
| `lcat_vae_decoder.c` | 同样拆 `vae_head_dev` + `head_dev_open/chunk/close`，新增 `head_chain_sink` |
| `lcat_vae_decoder.c` | `lcat_wan21_vae_decode` 在最后一级 up-stage 与 head 都可设备化时**串成一条链**：96ch 激活不再往返 host，只下载 RGB |
| `lcat_cuda.cu` | `lcat_vae_frames_copy_kernel` 去掉每元素两次 64 位除法，(ch,f) 由 grid 提供；新增 float4 版本 |
| `lcat_vae_decoder.c` | `LCAT_VAE_PROF=1` 增加按类计时（`vae-prof stream_dev ... conv/copy/ew/io`） |

链式交接时下游把上游的 buffer 拷进自己的 `cur`（~1.2 ms/chunk）：resblock 的
ping-pong 会写 `src`，直接用上游 buffer 会污染它；而这一次设备内拷贝替掉的是
~500 ms 的 host 往返。

### 13.3 结果（`lcat_vae_bench`，latent 16×24×60×104 → rgb 3×93×480×832）

| 阶段 | 改前 | 改后 |
|---|---:|---:|
| up0 | 2.79 | 2.81 |
| up1 | 20.59 | 20.17 |
| up2 | 10.15 | 10.06 |
| up3 | 22.88 | **12.98** |
| head | 6.65 | **0.06** |
| **decode 合计** | **65.5** | **47.9 s（1.37×）** |

端到端（`bench/run_bench.py --tag m3-vaechain-b`，48 层全量，与基线同环境）：

| 指标 | m2-conddev | m3-vaechain-b | 变化 |
|---|---:|---:|---:|
| 端到端 | 603.9 s | **565.3 s** | **−38.6 s（1.068×）** |
| 段 0 采样 | 165 | 163 | 持平 |
| 段 1 采样 | 238 | 230 | 持平 |
| VAE 解码（2 段） | 150 s | **120 s** | −30 s |
| 峰值显存 | 21864 MB | 21594 MB | −270 MB |
| `oom-purge` | 5 | 5 | 持平 |

### 13.4 一致性

| 门禁 | 结果 |
|---|---|
| `lcat_l5_vae_test` | **cosine 1.000000000**，rms_err 8.78e-07（与改前相同） |
| 输出视频 vs 基线 | **PSNR = inf（逐位相同）**，125 帧、480×832、25 fps |
| bench `rms/max` | 0.3209 / 1.1984（与改前相同） |

回退：`LCAT_VAE_STREAM_DEV=0` 走原主机路径，`LCAT_VAE_STREAM=0` 关掉整条流式路径。

### 13.5 修正 §12.4 的执行顺序

VAE 剩下的空间不再是「conv 隐式 GEMM −60 s」：

| 项 | 收益 | 说明 |
|---|---:|---|
| up1（`t_up`）设备化 | −10 s | `T_UP={1,1,0,0}`，up0/up1 有帧间上采样，设备链目前直接拒绝；需按 `slice = R[1:]` 语义做带 1 帧 lookahead 的窗口卷积 |
| up2→up3 链式 | −8 s | 与 13.2 同一机制，再串一级即可；顺带把 host 峰值从 14.3 GB 降到 7.1 GB |
| conv 隐式 GEMM / bf16 | −20 s | GEMM 本身只占 conv 的 3.5%，收益主要在去掉 im2col 的 27× 展开与 scatter |

## 14. 段 1 为什么比段 0 慢：self-attn，不是显存搬用（v3.1）

用 `LCAT_DIT_FINE=1` 把两段的稳态单层分项对齐（`m3-vaechain-b`，第 6 / 15 个 forward）：

| 分项 | 段 0（rows 35880+1560） | 段 1（rows 31200+7800） | 变化 |
|---|---:|---:|---:|
| self | 121 ms | **204 ms** | **+69%** |
| cross | 30 | 28 | −7% |
| ffn | 99 | 124 | +25% |
| audio | 26 | 22 | −15% |
| mod | 22 | 27 | +23% |
| **单层合计** | **298 ms** | **404 ms** | **+36%** |

token 数只涨 4%（37440 → 39000），self-attn 理论上只该涨 8.5%（二次项），
实测 +69%。FFN 是行数线性的，也只该 +4%，实测 +25%。**两项都超出比例**，
说明段 1 的瓶颈不是算力而是显存/带宽压力。

### 14.1 已排除：cond 缓存的 host 占用

段 1 的 cond 是 7800 token，F32 缓存的 host 占用是
`7800 × 4096 × 4 × 2 × 48 = 12.3 GB`（段 0 只有 2.45 GB），一度怀疑是它把
32 GB 内存压到页面文件。用请求参数 `longcat_cache_dtype=int8`（现成的 int8 存储，
Hadamard 旋转 + 256 元素分块）实测：

| | F32 缓存 | int8 缓存 |
|---|---:|---:|
| 端到端 | **565.3 s** | 592.6 s |
| 段 0 采样 | 163 | 165 |
| 段 1 采样 | **230** | 262 |

**int8 更慢**（每层多一次反量化，省下的 host 内存不值）。假设否决，
`longcat_cache_dtype` 保持默认 F32。

### 14.2 剩下的方向

段 1 的 self-attn（204 ms/层 × 48 × 8 = 78 s，段 0 是 46 s）是当前最大的单项。
`pool` 日志显示段 0 是 `12240/0 MB`、段 1 是 `13098/18301 MB`——段 1 的采样池
带了 18.3 GB 的上限，`oom-purge` 5 次都落在这里。`g_dit_res_margin =
dit_act_peak_estimate(...) + 2 GB` 在段 1 反而更小（6.13 vs 6.82 GB），
于是常驻 I8 权重更多、激活的可用空间更少。

要动这块需要重新设计驻留预算（把"权重常驻"和"激活峰值"分开算，并按段重估），
不是调参数能解决的。收益上限约 30 s。

## 15. M3b 负结果：VAE 两级链式串联落在噪声里（2026-11-30）

§13.5 列出的第二项是「up2→up3 再串一级 −8 s」。实现了（`up_chain_run_dev`
把 `[first, VAE_UP_BLOCKS)` 的所有 stage 加 head 串成一条链），但**实测拿不到
可复现的收益**，回退。

### 15.1 实现了什么

`up_dev_chunk` 的 sink 本来只接 head。新增 `up_chain_sink`：上游一个 chunk
（`[C][n][plane]`，设备常驻）直接喂进下游的 `cur`，下游再按自己的 sink 继续往下
传。`up_chain_run_dev` 由内向外打开各 stage（最里面那个接 head），循环只从 host
读第一个 stage 的输入。

### 15.2 踩到的两个坑（都是真实约束）

1. **chunk 的通道 stride 必须是 `n` 而不是 `step`。** 下游 `cur` 按 `[C][n][plane]`
   解释，而 `frames_copy_dev` 的 `dst_frames` 我一开始传了 `step`；最后一个 chunk
   是短块（93 帧 / step 8 → n=5），于是从第 2 个通道起全错位。表现不是崩溃而是
   **数值轻微偏移**（bench `rms` 0.3209 → 0.3141），只有对照 `rms` 才能发现。
2. **链式让两级 scratch 同时在显存里。** step=8 时 2 级 + head 要 24 GB，
   Windows 驱动直接开始换页：`nvidia-smi` 峰值 24110 MB，decode 从 49.5 s 变成
   **83.7 s**（`conv` 正常、`io`/`copy` 慢 25 倍）。把链内 step 降到 `step/nst`
   （8→4）后峰值回到 6.5 GB。

### 15.3 结果：拿不到可复现的收益

同一二进制、同一环境，交替跑（每次 T=24）：

| 配置 | rep1 | rep2 |
|---|---:|---:|
| 只串最后一级（M3 现状） | 65.8 s | 48.5 s |
| 串 up2+up3+head（链内 step=4） | 59.6 s | 59.8 s |

不链的时候同一配置能差 17 s（±25%）。链式看起来「稳定在 59.7」，但最好的一次
不链是 48.5 s，最差 65.8 s —— **两个分布重叠，无法证明收益**。原因也清楚：
M3 之后 up2→up3 的那次 host 往返只剩 ~2 s（21 GB 走 ~10 GB/s，因为 act+dst
已经不再同时存在），而链式要多付「两级 scratch 常驻 + 更小的 chunk」。

**结论：回退。** VAE 解码保持 M3 的状态（up3→head 串一条链），`LCAT_VAE_CHAIN`
开关没有保留。要再动 VAE 只剩 §13.5 的 up1 `t_up` 设备化（−10 s），那是另一个
机制，不是链式。

### 15.4 顺带确认的方法论

这台机器上单次 VAE decode 的方差是 ±25%（host 内存压力决定），**任何小于 5 s
的 VAE 改动都必须交替复跑**，否则得到的结论是噪声。§13 的 65.5 → 47.9 s 之所以
可信，是因为差值 17.6 s 远大于方差。

## 16. M5/M6 两个负结果：cond K/V 既没搬对地方，也没搬对方式（2026-11-30）

§14 把段 1 慢归因到 self-attn（204 ms/层 vs 段 0 的 121 ms）。这一节先用
`LCAT_XFER_STAT=1` 把**每层到底搬了多少字节、跑多快**测出来，再试了两种消除办法，
都失败，但拿到了可复用的数据。

### 16.1 每层传输预算（实测）

`LCAT_XFER_STAT=1` 在每层末尾打印一次累计值（`diag-xfer` 实验，端到端 562.6 s）：

| 层 | total | 其中 weights | 传输 | 字节 | 调用 | 速率 |
|---|---:|---:|---:|---:|---:|---:|
| 段 0 L1 | 388 ms | 15.0（host 14.9 + devdeq 0.1） | 100.6 ms | 123 MB | 48 | 1.3 GB/s |
| 段 0 L20 | 328 | 50.7（15.5 + **36.2**） | 136.4 | 424 MB | 78 | 3.3 |
| 段 0 L47 | 474 | 54.0（17.0 + **37.0**） | 185.2 | 985 MB | 79 | 5.6 |
| 段 1 L1 | 582 | 39.3（39.2 + 0.1） | 287.8 | 513 MB | 48 | 1.9 |
| 段 1 L20 | 368 | 20.7（20.5 + 0.1） | 140.6 | 513 MB | 48 | 3.8 |
| 段 1 L47 | 526 | 72.8（21.2 + **51.6**） | 249.7 | 1302 MB | 79 | 5.5 |

三件事：

1. **段 1 每层固定 513 MB、段 0 固定 123 MB**（前 ~15 层）。段 1 的 cond 是 7800
   token，K/V 一对是 256 MB，所以其中一半是 §16.2 的 cond K/V 重传。
2. **层越靠后传输越多**（段 0 L1 123 MB → L47 985 MB）。多出来的是**权重**：常驻
   I8 权重被挤出去以后，`devdeq` 从 0.1 ms 涨到 34–52 ms，同时多出 30 次上传。
   也就是说 §14 说的「驻留预算变紧」是真的，代价是每层 35–50 ms。
3. 传输速率只有 1.3–5.6 GB/s —— 这是 pageable 内存的典型值（PCIe 4.0 x16 的
   pinned 路径能到 11–13 GB/s）。

### 16.2 试法一：双缓冲异步预取 —— 更慢

实现了 `lcat_cuda_prefetch_pair()`：cond K/V 用一条 `cudaStreamNonBlocking` 的私有
流，在**上一层计算期间**把下一层的 K/V 搬进两个设备槽之一，主流程只在用之前
`cudaStreamWaitEvent`。改动：`lcat_cuda.{h,cu}` 三个函数 + `self_attn_dev` /
`block_two_stream` 各加两个指针 + 前向层循环里 20 行。

结果（同二进制、同环境，`LCAT_DIT_PREFETCH=0/1`）：

| 指标 | 关 | 开 |
|---|---:|---:|
| 端到端 | **562.6 s** | 583.4 s |
| 段 0 采样 | 162 | 167 |
| 段 1 采样 | 236 | 250 |
| 段 1 L47 同步传输字节 | 1302 MB | **1058 MB**（cond K/V 确实离开了同步路径） |
| 段 1 L20 `self` | 170.4 ms | 131.3 ms |
| 段 1 L20 层总时间 | 368.5 ms | 361.5 ms |

**机制**：cond K/V 确实被移出了同步路径（字节数掉了 244 MB），`self` 也降了 39 ms，
但**层总时间只降 7 ms，整体反而慢 21 s**。原因是 pageable 源的
`cudaMemcpyAsync` 并不是真的异步：驱动要先把数据拷进自己的 pinned staging 缓冲，
**这一步阻塞主机线程**，所以「预取」只是把成本挪了个位置，还额外多了每层两个
event 操作和一条流的调度。

### 16.3 试法二：把 cond 缓存 pin 住 —— 进程直接死

`cudaHostRegister` 每层 K/V（96 个 128 MB 区域，合计 12.3 GB）后跑端到端：
进程在第一个 forward 的第 ~25 s 无声退出（`peak=12432MB`，日志里没有错误行）。
同一二进制 `LCAT_PIN_COND=0` 正常跑完 567.2 s。**放弃**：在这个平台上
（Windows / WDDM）锁定十几 GB 页面的路径不可靠。

### 16.4 结论与下一步

- 单纯「把传输藏起来」不成立：源是 pageable，异步不异步都要阻塞主机；pin 又不可靠。
- 所以要动就只能**减字节**：cond K/V 现在在 host 上是 F32（12.3 GB），而注意力
  本来就要把它转成 bf16。**host 侧直接存 bf16**（6.1 GB，字节数减半，同时把
  host 峰值从 12.3 GB 降到 6.1 GB），再让注意力直接吃 bf16 K/V，可以同时去掉
  「每层 F32→bf16 转换」和一半传输。
- 另一项更大的：**后半段层（L20 以后）的 `devdeq` 34–52 ms/层**。这是常驻预算
  不足导致的 int8→bf16 重解量化，每段 `48×8×~35 ms ≈ 13 s`。要动得重设驻留预算
  （§14.2 已说明），收益 20–30 s。

## 17. M8t：驻留预算不能靠抬天花板，浪费在主机转置上（v3.2，2026-11-30）

§16.4 留了两个待办：把 cond K/V 在 host 侧改存 bf16（已做，见提交 `6c88cc2`，
536.7 → 513.5 s），以及**重设 I8 权重驻留预算**，消掉 L20 以后每层 34–52 ms 的
`devdeq`。这一节是第二项的实测。

### 17.1 先量清楚：稳态每轮到底浪费多少

用 `LCAT_DIT_PROF` 把 `m7-cache-bf16`（513.5 s 基线，常驻 20/48 层）的 768 行层日志
按前向汇总。**注意：每段第一个前向是冷启动，必须单独看**，否则会把结论带偏：

| 前向 | 层总时间 | `host`（主机 F32 读+转置） | `devdeq`（I8 上传+反量化） |
|---|---:|---:|---:|
| fwd0（段 0 冷） | 31.3 s | 1.30 s | **6.03 s** |
| fwd1 | 20.3 s | 0.76 s | 1.43 s |
| fwd2 | 15.3 s | 0.72 s | 0.97 s |
| fwd4 | 16.8 s | 0.82 s | 0.98 s |
| fwd7 | 15.5 s | 0.74 s | 1.09 s |
| fwd8（段 1 冷） | 36.6 s | 1.37 s | **5.74 s** |
| fwd15 | 18.2 s | 0.82 s | 1.31 s |

结论：

1. **稳态 `devdeq` 是 1.0 s/前向**（L20–L47 每层 34–53 ms），不是 §16.1 冷启动时看到的
   210 ms/层。16 个前向合计 ~17 s，和 §16.4 的估计一致。
2. **`host` 是 0.75 s/前向**（每层 ~17 ms），16 个前向合计 ~12.5 s。这一段是
   `load_f32("blocks.N.modulation.1.weight", transpose=1)`：`[6*dim,512]` 的
   F32 = 50 MB，**每个采样步、每一层都重新从映射里读一遍再在主机上转置**，
   而它的值 16 个前向完全相同。
3. 冷启动的两个前向各多花 16–18 s，合计 ~34 s，是 12.9 GB 权重文件的**首次缺页**
   （段 1 会重付一次，因为中间的 VAE 解码用掉 14.3 GB 主机内存把页缓存挤掉了）。
   这一项和驻留预算无关，单独记在 §18。

### 17.2 试法一：把驻留上限从 60 % 抬到 70 % —— 明显更慢（负结果）

`dev_resident_init` 里原本硬编码 `ceiling = 0.60 * total`，这一节把它换成
`LCAT_DIT_WRES_PCT`（1–90）以便不重编译就扫，同时把常驻层数改成无条件打印。

| 指标 | 60 %（基线） | 70 % |
|---|---:|---:|
| 常驻层数 | 20/48 | **28/48** |
| 段 0 稳态前向 | **18.2 s** | 24.7 / 21.4 s |
| L47 `devdeq` | 218.9 ms | 280.1 ms |
| L47 `rest`（纯计算） | 501 ms | 602 ms |
| 判定 | — | **更慢 ~27 %** |

多留 8 层 I8（+2.2 GB）确实让常驻层数从 20 涨到 28，但 `devdeq` 和 `rest` **一起**
变慢 —— 这是 §M1/A3 记过的那个悬崖：进程驻留显存一逼近设备上限，WDDM 就开始换页，
每个 kernel 都变慢。**80 % 没有再测**（70 % 已经跨过悬崖，再往上只会更差）。

**结论：60 % 不是保守值，是悬崖边上的最优值。** 抬天花板这条路封死，`LCAT_DIT_WRES_PCT`
保留为诊断开关（默认 60，行为不变）。

### 17.3 试法二：把 modulation 权重的主机转置搬到「一次」（M8t）

`modulation.1.weight` 是 `[6*dim, 512]`（`dim=4096` → 24576×512，F32 50 MB），
用途是 `[2,512] × [512,24576]` 的投影，其中 `[2,512]` 是 `silu(e_noise/e_cond)`。
即：**为了 25 MFLOP 的乘法，每层每步读 50 MB、在主机上转置 50 MB、再上传 50 MB
F32 给 GEMM 当场转回 bf16**。三项全是重复劳动。

改法（提交见下）：在 `lcat_dev_wpool` 里加一份 **host 侧 bf16、已转置**的缓存
（48 × 25 MB = 1.2 GB 主机内存，**不占显存**），首次用到某层时构建，之后只上传
25 MB 且不做 cast；新增 `lcat_cuda_matmul_bf16_bt()` 直接吃 bf16 的 B 操作数。
舍入用与 `__float2bfloat16` 相同的 RNE（§M7 已验证位相同），所以 GEMM 的操作数
逐位一致、输出不动。

因为缓存挂在 `lcat_dev_wpool` 上，它随 `lcat_dit_release_cache()` 在 VAE 之前释放，
**不会在 VAE 解码的主机内存高峰里多占 1.2 GB**；代价是每段重建一次（48×22 ms ≈ 1.1 s）。

**实测（`LCAT_DIT_MODCACHE=0/1`，同二进制；注意这台机器在本次测量期间有明显环境漂移，
所以下表用「热/热」两次配对，并把 profiler 的 `host` 直接计数作为机制证据）**：

| 指标 | 关 | 开 |
|---|---:|---:|
| `host`/前向（段 0 稳态） | 0.77 s | **0.01 s** |
| `host`/前向（段 1 稳态） | 0.77 s | **0.01 s** |
| 层总时间/前向（段 0） | 15.69 s | 14.67 s |
| 层总时间/前向（段 1） | 18.10 s | 17.41 s |
| 显存峰值 | 21594 MB | 21482 MB |
| **端到端（热/热配对）** | **523.3 s** | **500.8 s** |
| 输出视频 PSNR | — | **inf（逐位一致）** |

`host` 从 0.77 s 掉到 0.01 s 是直接计数，不受环境影响：那 0.77 s 就是被删掉的主机转置。
端到端 −22.5 s 比「0.77 s × 16 前向 ≈ 12 s」大，多出来的部分是上传从 50 MB F32 降到
25 MB bf16（`48 × 25 MB × 16 ≈ 19 GB` PCIe ≈ 4 s）和去掉的 cast kernel。

一致性：`lcat_dit_align_test` 的 `cosine = 0.999990437` 与改动前**完全相同**，
`time_noise/time_cond` 的 `max` 也相同；端到端视频 PSNR = inf。回滚开关
`LCAT_DIT_MODCACHE=0`。

### 17.4 结论

1. **抬驻留天花板这条路是死的**：60 % 已经是 WDDM 换页悬崖边上的最优值（§17.2）。
   后半段层每层 34–53 ms 的 `devdeq` 只能靠「减少要搬的字节」或「换算法」解决，
   不能再靠多留 I8 层。
2. 真正的浪费在**主机侧**：`modulation.1.weight` 的主机转置，0.77 s/前向、合计 ~12 s，
   外加 19 GB 冗余 PCIe。已修，−22.5 s。
3. 本机环境漂移很大（同一二进制、同一环境，一次 off 跑 642.6 s，另一次 523.3 s）。
   **任何 A/B 必须热/热配对，且优先看 profiler 计数器而不是端到端墙钟。**

## 18. M8u：RoPE 表按段缓存（有效）与整文件页预取（负结果）

§12.4 把「层循环外的 setup + head」列为 −19 s 的低风险项。setup 稳态 1.04–1.16 s/前向，
拆开看几乎全是 `build_rope`：每个采样步都重算一遍 `[noise_len,2*4096]` 的 cos/sin 表
（段 0 是 35880 token），2.3 M 次 `pow/cosf/sinf` + 约 3.5 GB 主机拷贝 + 1.18 GB H2D。
而这张表只取决于 token 的几何（帧/高/宽 id），**与 timestep 无关**，所以同一段内
8 个采样步重建的是逐位相同的表。

### 18.1 改法：按段缓存 RoPE 表

`lcat_rope_cache` 持有 host 侧的 `pe_noise/pe_cond` 和 device 侧的 `d_pe_noise/d_pe_cond`，
键覆盖所有影响位置的量（`noise_len, cond_len, T_noise, Tc, hw, gh, gw,
ref_len_frames, ref_index, n_cond`）。命中就复用，未命中就重建并接管所有权；
`lcat_dit_release_cache()` 里释放，**这样 1.44 GB 设备表不会在 VAE 解码期间占显存**。

实测（`LCAT_DIT_ROPECACHE=0/1`，同二进制）：

| 指标 | 关 | 开 |
|---|---:|---:|
| `setup`/前向（稳态） | 1043–1156 ms | **518–573 ms** |
| 每段重建次数 | 8 | 1 |

稳态每前向省 ~0.55 s，14 个稳态前向合计约 **−7.7 s**（不是整 1.04 s，因为 setup 里
还有 time embedding 和 text embedding 两项固定成本，见 §18.3）。

### 18.2 试法二：整文件页预取 —— 更慢（负结果）

每段第一个前向比稳态多 16–18 s，是 12.9 GB 权重文件的**首次缺页**（段 1 会重付一次，
因为中间的 VAE 解码峰值 14.3 GB 主机内存把页缓存挤掉了）。看起来 `PrefetchVirtualMemory`
正好对症：它只排队不阻塞。

实测（在常驻上传**之前**发起，`LCAT_ST_PREFETCH=0/1`）：

| 指标 | 关 | 开 |
|---|---:|---:|
| 段 0 冷 setup | 6270 ms | **8007 ms** |
| 段 1 冷 setup | 5575 ms | **8112 ms** |
| 段 1 第一个前向 | 49.3 s | **55.7 s** |
| 段 0 第一个前向 | 42.5 s | 42.7 s |
| 端到端 | 566.86 s | 568.05 s |

**机制**：预取把 12.9 GB 一次性压进磁盘队列，而紧接着 `dev_resident_init` 要**同步**
读 5.4 GB I8 上传常驻权重 —— 两者抢同一块盘，冷启动反而更慢。

把它挪到常驻上传**之后**再试一次（`LCAT_ST_PREFETCH=1`，其余相同）：

| 指标 | 预取关 | 预取开（上传后） |
|---|---:|---:|
| 段 0 冷 setup | 5729 ms | 7365 ms |
| 段 1 冷 setup | 6952 ms | 7403 ms |
| 段 0 第一个前向 | 37.9 s | 37.4 s |
| **段 1 第一个前向** | 53.2 s | **47.9 s** |
| 端到端 | 541.6 s | 494.0 s |

段 1 的首个前向确实快了 5.3 s（说明页缓存被 VAE 挤掉之后预取是有用的），但两段的冷
setup 各慢了 0.5–1.6 s，**净值落在噪声里**。按 §15 定下的规矩（小于 5 s 的改动必须交替
重复才能定论），这一项**不默认开启**：`lcat_st_prefetch()` 保留，`LCAT_ST_PREFETCH=1`
才启用。将来若要做，正确形态是**只预取非常驻层的 I8**（约 7.5 GB，而不是整文件 12.9 GB），
并且放在常驻上传完成之后。

### 18.3 结论

- RoPE 表按段缓存：**setup 稳态 1100 → 426 ms/前向**（14 个稳态前向约 −9.4 s），
  输出 PSNR = inf。默认开启，回滚 `LCAT_DIT_ROPECACHE=0`。
- 整文件页预取：两种发起时机都不划算，保留为 opt-in。
- 剩下的 setup（426 ms/前向 ≈ 6.8 s/次运行）主要是 `lcat_dit_time_embedding()`：
  它**每个前向重新 `lcat_st_open` 解析一遍 safetensors 头**（每次 forward 调两次），
  再读+转置 4 个小矩阵。这是下一个可做的低风险项。


### 18.4 M8w：time embedding 权重缓存 —— 只有 0.3 s（如实记录）

`lcat_dit_time_embedding()` 每个前向被调两次，每次都 `lcat_st_open()` 重新解析一遍
safetensors 头，再读+转置 4 个小矩阵。按 §18.3 的推测这里应该还有几秒，于是加了
按路径键控的权重缓存（`g_time_emb`，8.5 MB 主机内存）。

实测（`LCAT_DIT_TIMECACHE=0/1`，同二进制）：

| 指标 | 关 | 开 |
|---|---:|---:|
| `setup` 稳态（段 0） | 413 ms | 406 ms |
| `setup` 稳态（段 1） | 436 ms | 404 ms |
| 端到端 | 482.3 s | 480.2 s |

**只有 −19 ms/前向（约 −0.3 s/次运行），落在噪声里。** 原因是页缓存热的时候
`lcat_st_open` 本身很快（只读几百 KB 的头），四个矩阵又都很小，所以推测的
「重新解析 + 转置」成本并不存在。保留的理由只剩「去掉每个前向的文件打开和整份
JSON 解析」，在页缓存冷的时候更稳；**不要把它当成性能项**。

结论：setup 剩下的 405 ms/前向里，RoPE 已经不占大头，其余是 text embedding、
patch 投影、audio 投影等一次性加载，没有单点可摘。

## 19. M8y：`devdeq` 的 57 ms 其实不是反量化（v3.3，2026-11-30）

§17 之后，分层 profiler 里最大的一项不再是 GEMM，而是每层开头的
`weights (host + devdeq)`：驻留层稳定在 **57.5 ms/层**。粗算一下体量：
每层 202 M 个 I8 权重（4 个 attn 16.8 M + 3 个 FFN 45 M），反量化成 bf16
是读 202 MB、写 404 MB，按 900 GB/s 只有 **0.7 ms**。差 80 倍。

### 19.1 定位：转置存储把写放大 16 倍

`lcat_convrot_dequant_bf16_kernel` 的收尾是

```c
int col = group * 256 + tid;
out[col * rows + row] = __float2bfloat16(block_values[tid]);
```

`col` 由 `tid` 直接给出，于是**相邻 lane 的 2 字节写在 `2*rows` 字节之外**
（ffn.w1 的 rows=11008，也就是 22 KB）。一个 warp 为了送出 64 字节要碰 32 个
不同的 32 B sector —— 写放大 16 倍。按 3.5 G 次散写/秒折算，202 M 元素正好
58 ms，和实测吻合，所以先按这个假设动手。

### 19.2 改法：共享内存分块转置，算术完全不动

新增 `lcat_convrot_dequant_bf16_t_kernel`：一个 block 负责「一个 256 列组 × 32 行」，
先把 32 行逐个过同样的蝴蝶变换（同样的 `scales[row] * 0.0625f`、同样的
`__float2bfloat16`），暂存到 `__shared__ bf16 tile[32][256]`，最后一次性按转置写，
让相邻 lane 填同一输出列的相邻行 —— 每个 warp 写 64 字节连续。`transpose=1` 的
三条调用路径（`_dev` / `_into` / `_bf16`）统一走 `launch_dequant_bf16()`，
`LCAT_DIT_WDEQ_T=0` 可以退回旧内核做同二进制 A/B。

一致性：`lcat_convrot_bf16_test` 的判据是「设备反量化 + GEMM 的输出与
主机 dequant → 主机转置 → bf16 上传的参考路径 **max abs diff == 0**」，通过。
端到端产物的 mp4 **md5 完全相同**（`a9d51abd…`），比 PSNR=inf 更硬。

### 19.3 结果：只有 4 s，而且推翻了 19.1 的归因

同二进制、热/热交替（`m8y-t-on` / `m8y-t-off`）：

| 指标 | 旧内核 | 新内核 |
|---|---:|---:|
| 段 0 采样 | 170 s | **169 s** |
| 段 1 采样 | 207 s | **202 s** |
| 端到端 | 598.9 s | **594.9 s** |
| `devdeq`（驻留层中位数） | 57.5 ms | 53.3 ms |

写放大确实降了 16 倍，但 `devdeq` 只从 57.5 掉到 53.3，端到端只快 4 s。
**说明那 57 ms 里绝大部分不是反量化内核本身。**

真正的原因：`block_two_stream` 在 `act->keep` 且非 FINE 模式下**层尾不 sync**，
GPU 还在跑上一层时 CPU 已经进了下一层，于是「下一层开头那 11 次内核发射」把
**上一层剩余的 GPU 计算**记到了 `devdeq` 头上。也就是说 `devdeq` 主要是
**发射背压（launch backpressure）**，不是内核耗时。

这条修正很重要，因为它改变了后续的判断：

* 分层 profiler 的桶是**顺序墙钟区间**，加起来必然等于 `total`。某个桶里出现
  stall，就意味着别的桶里「计算」被低估 —— 不能拿单个桶直接当「可摘掉的成本」。
* 也正因为如此，§17 的 host 转置缓存（`devdeq` 之外的真实主机工作）能拿到
  −22.5 s，而这次内核优化只有 −4 s：**前者减少的是 CPU 工作，后者减少的是
  GPU 工作，而 GPU 已经接近饱和。**
* 后续要拿大收益，只能减少 **GPU 可见的工作或字节**，或者**消除传输 stall**。

保留这个改动的理由：写放大是真实的浪费，−4 s 在两次独立测量（分层计数和端到端）
里符号与量级一致，且新内核在任何环境下都不会更差。

### 19.4 顺带确认：FP8 / int8 两条低精度路线都已关闭

给 `lcat_gemm_bench` 加了 `GB_FP8` 探针（`cublasGemmEx` + `CUDA_R_8F_E4M3` /
`CUDA_R_8F_E5M2`）：

```
fp8 e4m3 m=8192 k=4096 n=11008 -> cublas status 7 (unsupported)   # 四种形状、两种编码全部如此
bf16  m=8192 k=4096 n=11008 -> mean 4.52 ms = 163.3 TFLOPS        # 165 峰值的 99%
```

叠加 §10.4 的 int8 = 170 TOPS（峰值的 26%，cuBLAS 走 IMMA 反而更慢），
**bf16 GEMM 已经在硬件天花板上**，剩下的差距全在非 GEMM 开销上。

### 19.5 下一步：传输 stall 是唯一的大项

按 §16.1 的实测，每层传输只有 1.3–5.6 GB/s（pageable 内存的典型值，pinned 能到
11–13 GB/s）。段 1 每层固定 513 MB，其中

| 项 | 字节/层（段 1） | 说明 |
|---|---:|---|
| cond 的 `x_cond` 上传 + 回读 | 256 MB | **纯浪费**：cond 流只被自己消费，却每层都过一遍主机 |
| cond K/V 回读 + 重传 | 256 MB | `cache_put` 写主机，紧接着 `cache_get` 又传回设备 |
| 其余 | ~1 MB | |

段 0 对应是 51 + 51 MB。这两项都可以用现成的 `lcat_dev_act` 跨层交接模式消掉，
预计收益 **25–40 s**，是 §12.3 那条 350–460 s 现实区间里最实在的一块。

## 20. M8z：cond 流的激活改成设备常驻（有效，但只有 3 s）

§19.5 预计 cond 的 `x_cond` 每层上传 + 回读是 256 MB（段 1）。改法是把噪声流
已经在用的 `lcat_dev_act` 交接模式套到 cond 流上：`cond_attn_dev()` 多收一个
`lcat_dev_act *`，`d_x` 从 6 块共享工作区里拆出来单独分配（这样它能在函数返回后
存活），出口按 `keep` 决定是交给下一层还是回读主机；`ffn_dev_run_normed()`
的 cond 调用点也收同一个句柄。失败回退时先把设备上的激活拉回主机再走主机路径，
`LCAT_DIT_CONDHO=0` 可以关掉做同二进制 A/B。

实测（同二进制、热/热交替）：

| 指标 | 关 | 开 |
|---|---:|---:|
| 段 0 采样 | 170 s | **168 s** |
| 段 1 采样 | 206 s | **202 s** |
| 端到端 | 595.8 s | **593.0 s** |
| 产物 mp4 md5 | `a9d51abd…` | `a9d51abd…`（相同） |

**比预估小得多（3 s 而不是 25–40 s），原因是我之前把前向数和层数搞混了。**
`cache_hit = cache->filled && lcat_dit_cache_ready(cache, layer)`，而 `filled`
只在一次前向结束时置位 —— 所以 **cond 流只在每段的第一个前向跑**，之后 7 步都
命中缓存、`cond` 桶为 0。§14 的 FINE 数据正好印证：`cond` 桶在 fwd 0 是 45.7 ms/层、
fwd 1–7 全是 0，fwd 8 是 232.4、fwd 9–15 全是 0。

所以这 256 MB/层只发生在 16 个前向里的 2 个。收益上限就是那两个前向，实测 3 s。

### 20.1 由此修正的记账

每层 513 MB（段 1）不是 cond 激活的往返，而是：

* **cond K/V 从主机缓存重新上传**：7800 × 4096 × 2 B × 2 = **128 MB/层**，
  每层每步都发生（缓存是主机驻留的，设备侧每次都要重新拿）；
* 其余 385 MB 还没有逐项归因，需要一次 `LCAT_XFER_STAT=1` 的逐层字节表才能确认。

下一步的两件事因此变成：**(a) 把 cond K/V 在层内从 `cond_attn_dev` 直接交给
`self_attn_dev`（省掉 128 MB/层）**；**(b) 用 pinned bounce buffer 把 pageable
的 1.3–5.6 GB/s 提到 11–13 GB/s**。后者需要先单独测一次 pinned/pageable 带宽，
不能只信 §16.1 的折算。

## 21. M8y-2：`devdeq` 那 53 ms 到底在哪（负结果，问题关闭）

§19.3 推断 `devdeq` 主要是发射背压，这一节用两个独立实验把它钉死。

### 21.1 单独测内核：2.07 ms/层，不是 53 ms

给 `lcat_gemm_bench` 加 `GB_DEQ=1`：按一层真实权重的形状（4×4096² + 3×11008×4096）
循环 `lcat_cuda_convrot_dequantize_bf16_into()`，用 CUDA event 计时。

| 内核 | 4096² | 11008×4096 | 一层合计 | 有效写带宽 |
|---|---:|---:|---:|---:|
| 新（分块转置） | 0.17 ms | 0.46 ms | **2.07 ms** | 197 GB/s |
| 旧（散列写） | 0.48 ms | 1.33 ms | **5.80 ms** | 68 GB/s |

分层 profiler 报的 53.3 / 57.5 ms 是这两个数的 **26 倍 / 10 倍**。

### 21.2 显存压力不是原因

`GB_DEQ_FILL=<MB>` 先把显卡填满再测（真实前向的显存占用是 21.5 GB / 24 GB）：

| 填充 | 一层合计 |
|---|---:|
| 0 MB | 2.06 ms |
| 8000 MB | 1.95 ms |
| 14000 MB | 1.94 ms |
| 16000 MB | 1.94 ms |
| 18000 MB | 1.94 ms |

**显存压力对反量化没有任何影响**（甚至略快，因为时钟已经拉起来了）。§17.2 那个
WDDM 悬崖只影响 GEMM 类长内核，不影响这种 2 ms 的纯带宽内核。

### 21.3 链式复现：CPU 根本不阻塞

`GB_DEQ_CHAIN=1` 复现真实的一层节奏：3 个 FFN GEMM（8192×4096×11008）+ 11 次反量化
发射，连做 48 层，中间**不 sync**（正是 `block_two_stream` 交接激活时的行为），
同时记录「发射循环的 CPU 墙钟」（也就是 profiler 里的 `devdeq`）和「同一批内核的
真实 GPU 时间」：

```
chain 48 blocks: launch interval 0.0 ms/block, GPU time 2.0 ms/block
```

CPU 发射 7 个内核耗时 0.0 ms，GPU 实际执行 2.0 ms —— **完全没有背压**。

### 21.4 结论

1. **反量化不是瓶颈，一层只有 2 ms（占单层 332 ms 的 0.6%）。** 这条线关闭，
   不要再从「优化反量化」上找收益。
2. 真实前向里 `devdeq` 那 53 ms 是**整层 GPU 队列的背压**：一层的发射量（30+ 个内核、
   十几次小 H2D、每层的主机权重读取）远超 GPU 的执行速度，CPU 冲在前面，
   于是「下一层开头那段」吸收了「上一层还没算完的部分」。所以这个数字**随层波动、
   且与内核实测完全脱钩**。
3. 推论：**分层 profiler 的任何桶都不能直接当作「可摘掉的成本」**。要判断一个桶
   能不能优化，必须像 §21.1 这样把对应内核单独测一遍。§19 的 4 s 收益也是这么来的：
   内核确实从 5.80 ms 降到 2.07 ms（−3.7 ms/层 ≈ −2.5 s），端到端测到 −4 s，两者吻合。
4. 因此 §19.5 里「反量化 38.6 s」的估算**作废**。剩余的大项只有
   **self-attn 的约 80 ms/层**、**FFN 的 92 ms/层（含 LoRA 17 + 元素级 16）**，
   以及 **VAE 的约 188 s**（解码 146 + 编码 42）。按 §12.3 的算法，只有换算法
   （注意力块划分、VAE 卷积、token 数）才可能把总量压到 400 s 以下。

## 22. M8y-3：探针把 `devdeq` 彻底拆开，并留下 52 ms/层的未归因块

§21 用合成链证明「反量化不慢」，但合成链毕竟不是真实前向。这一节直接在
`dev_weights_load_into()` 里加探针（`LCAT_DIT_WDEQ_PROBE=1`），在 11 次发射之后
插一次 `lcat_cuda_dev_sync()`，同时打印**发射循环的 CPU 墙钟**和**这批内核的真实
GPU 时间**。

`m8y-deqprobe`（全量任务，582.3 s，336 个采样）：

| 指标 | 中位数 | 最大 |
|---|---:|---:|
| 发射循环 CPU 墙钟 | **0.12 ms** | 0.39 ms |
| 这批内核真实 GPU 时间 | **3.03 ms** | 21.21 ms |
| 分层 profiler 的 `devdeq` | 53.3 ms | — |

**发射 0.12 ms、执行 3.03 ms、profiler 报 53.3 ms。** 那 50 ms 是纯粹的队列背压：
一层要发射 30+ 个内核、十几次小 H2D，GPU 追不上，CPU 冲在前面，于是下一层开头那段
时间就把上一层还没算完的部分吞了进来。**这个桶与内核完全脱钩，不能当成本看。**

顺带得到两个副产品：

1. **真实在体时间 3.03 ms vs 单独测 2.07 ms**，只差 1.5 倍（显存竞争 + 时钟），
   所以 §19 的优化在体收益是「旧内核约 8.5 ms → 新内核 3.03 ms」，约 −5.5 ms/层
   ≈ −4.2 s，与端到端测到的 −4 s 吻合。§19.5 里「38.6 s」的估算偏高约 9 倍，作废。
2. **驻留层数是动态的**：这次是 0..21（22 层），上一次跑出来是 20..47。`dev_resident_init`
   按启动时剩余显存算，而 VAE 解码会把主机页缓存挤掉、影响下一次前向的可用显存。
   所以「哪些层走 devdeq」在不同 run 之间会变，读日志时必须看 `dit-deq layer N` 的实际范围。

### 22.1 剩下的账（按本次测量重算，单层 332 ms）

| 项 | ms/层 | 占比 |
|---|---:|---:|
| self（QKV+O GEMM 30 + 注意力约 80） | 111.9 | 34% |
| ffn（大 GEMM 59 + LoRA 17 + 元素级 16 + 尾部） | 102.2 | 31% |
| **未归因（`other`，见下）** | **~52** | **16%** |
| cross | 30.4 | 9% |
| audio | 26.7 | 8% |
| 反量化（真实） | 3.0 | 1% |
| mod | 5.5 | 2% |

52 ms/层 × 48 × 16 ≈ **40 s**，是现在最大的一块**未知**。它不在 `host`（0.3 ms）、
不在反量化（3 ms）、也不在已知的五个链条里，只可能藏在链条之间的设备池分配
（每条链每层 10–19 次 `lcat_cuda_dev_alloc`）、小张量 H2D、以及各链自身的 sync 尾巴里。
下一步应该给「链间」加同样的探针（分配/释放/H2D 各自计时），而不是继续猜。

## 23. M8y-4：设备池的 cap-free 抖动（真实但只有 1.4 s，不改默认）

`LCAT_ALLOC_STAT=1` 的整次任务汇总（`m8y-alloc`，589.3 s）：

```
alloc-stat malloc 1147.0 ms (2108 calls)  free 5037.1 ms (2088 calls)
           pool hit 58898 miss 2108 recycle 61006
           oom-purge 5  purged-blocks 1214  cap-free 874  peak 18664 MB
```

**`cudaFree` 花了 5.04 s（2088 次，平均 2.4 ms/次）**——因为 `cudaFree` 会隐式
同步整个设备。来源是 `dev_pool_enforce_cap()` 在采样期按「剩余显存 < reserve
（默认 2560 MB）」回收空闲块：cap-free 874 次 + oom-purge 清掉 1214 块，
之后下一层又要 `cudaMalloc` 回来（2108 次）。这是典型的池抖动。

把 reserve 降到 512 MB（`LCAT_POOL_RESERVE_MB=512`）后，同样是直接计数：

| 指标 | 默认 2560 MB | 512 MB |
|---|---:|---:|
| `cudaMalloc` | 1147.0 ms / 2108 次 | **895.8 ms / 1845 次** |
| `cudaFree` | 5037.1 ms / 2088 次 | **3912.5 ms / 1825 次** |
| `cap-free` | 874 | **611** |
| `oom-purge` | 5 | 5（不变，来自 VAE） |
| 合计 | 6.18 s | **4.81 s** |

**只省 1.4 s，低于单次运行的噪声，而且 reserve 压到 512 MB 会在 VAE 解码前
挤掉 I8 驻留的空间。所以默认值不动**，`LCAT_POOL_RESERVE_MB` 保留为诊断开关。

（这一次运行在生成结束、alloc-stat 打印完之后卡在 harness 里，没拿到干净的端到端
数字，因此上面只引用两个不受环境漂移影响的直接计数。）

真正的结论是：**池抖动只占 1%，不值得动。** 单层那 52 ms 的未归因块（§22.1）
不在这里。

## 24. M9c：VAE 的两处传输浪费（有效：单段解码 52.1 → 39.9 s）

### 24.1 先把「慢多少」逐条对齐

原版（ComfyUI/PyTorch，`bench/reports/performance_comparison.md`）与 Native 的
逐阶段对照（Native 用 M9b 之后的实测，Python 用报告里的冷启动分解）：

| 阶段 | Python | Native（M9b） | 倍数 |
|---|---:|---:|---:|
| 模型/前置加载 | 30 s | 28 s | 0.9× |
| DiT 采样（16 次前向） | 85 s | 370 s | **4.4×** |
| VAE 解码（2 段） | 12 s | 146 s | **12.2×** |
| vae_encode_prev | 含在上面 | 41 s | — |

VAE 是倍数最大的一项，而且它的账目最干净：`LCAT_VAE_PROF=1` 的单段分解是

```
up0 2709.0  up1 21552.4  up2 15106.0  up3 12710.0  head 77.0 ms
stream_dev t=93 416x240 step=8  conv 3333.9  copy 125.2  ew 455.6  io 10663.4
stream_dev t=93 832x480 step=8  conv 6114.1  copy 238.8  ew 837.4  io  4860.0
HOST silu 12012.9 ms  add 1633.4 ms
```

两笔可疑的开销：`io` 合计 15.5 s，`HOST silu` 12.0 s。

### 24.2 `io` 不是 PCIe 带宽，是可分页内存

`lcat_cuda_vae_upload_frames_strided` 用 `cudaMemcpy2D` 直接在调用方的 `malloc`
缓冲上按通道跨步搬。可分页内存的每一次拷贝都要驱动先做一次暂存，实测有效带宽
只有 ~2.3 GB/s（35 GB / 15.5 s）。改成「先 gather 到 pinned 缓冲，再一次 DMA」：

- `vae_stage_get()`：`cudaHostAlloc` 的 pinned 缓冲，上限 `LCAT_VAE_STAGE_MB`
  （默认 512，0 = 关闭退回旧路径）；超过上限就按通道分批，保证非分页内存不随
  480×832 的 chunk 无限增长。
- `vae_conv3d_sgemm()`（主机路径卷积的包装）：把每次调用的
  `cudaMalloc`/`cudaFree` 换成设备池（`cudaFree` 会隐式同步整个设备），并把
  两端拷贝也走 pinned 暂存。up1 每个 chunk 有 11 个这样的卷积，单段 132 个。

### 24.3 `HOST silu` 是标量 `expf`，不是带宽

up1 走主机路径，3 个 resblock 共 14.4 s，其中 12.0 s 是 `silu_inplace` 的
标量 `expf`（5.5 G 个元素，约 9 cycle/元素）。§M8l 记过「16 线程反而更慢」，
原因是线程抢 H2D 带宽；这里换的是**同一条线程上的向量化**，不改变流水线：

- AVX2 + Cephes 归约 + 5 次多项式（`LCAT_VAE_SILU_AVX=0` 可关），带 CPUID 检查。
- `LCAT_VAE_SILU_SELFTEST=1` 在真实函数上跑一遍扫描，实测
  `max_abs 9.5e-07  max_rel 3.2e-06`——比 bf16 的 4e-3 低三个数量级。

### 24.4 结果（`m9c-silu-stage2`，同机同参）

| 项 | M9b | M9c | 变化 |
|---|---:|---:|---:|
| `io` 240×416 | 10663 ms | **5406 ms** | −5.3 s |
| `io` 480×832 | 4860 ms | **3741 ms** | −1.1 s |
| `HOST silu` | 12013 ms | **1074 ms** | −10.9 s |
| up0 | 2709 ms | **2049 ms** | −0.7 s |
| up1 | 21552 ms | **16800 ms** | −4.8 s |
| up2 | 15106 ms | **9422 ms** | −5.7 s |
| up3 | 12710 ms | **11608 ms** | −1.1 s |
| 单段解码 | 52.1 s | **39.9 s** | −12.2 s |
| 两段 `vae_decode_done` | ~113 s | **41 + 49 = 90 s** | −23 s |
| 端到端 | 540.2 s | **456.0 s** | −84 s |

端到端那 84 s 里有一部分是环境漂移（同一次运行的采样 316 s，之前是 370 s），
所以只把 **VAE 的 −23 s** 当作这次改动的确定收益。

### 24.5 一致性证据

- **传输改造是逐位一致的**：`m9d-stage-only`（暂存开启、`LCAT_VAE_SILU_AVX=0`）
  的输出 md5 = `93df05deae811e77f476cabaf0f2566f`，与 bf16 基线 `m9a-vaebf16`
  **完全相同**。pinned 暂存与设备池只改运输方式，不碰数值。
- `lcat_l5_vae_test`：`ALL PASS`，`max 4.77e-06  rms_err 8.78e-07  cosine 1.000000000`。
- silu 自检：`max_abs 9.5e-07  max_rel 3.2e-06`（见 24.3）。
- **silu 不是逐位一致的**：`m9c-silu-stage2`（两者都开）与基线 PSNR =
  **42.39 dB**（y），min 41.78。同代码连跑两次 md5 相同（流水线是确定性的），
  所以这 42 dB 是 3e-6 扰动经过 4 个 up 块 + 第二段 cond 回灌后的真实放大。
  量级与「f32 卷积换 bf16 卷积」（42.86 dB）一致——**这个 VAE 对任何精度级扰动
  的放大都落在 42 dB 附近**，不是 silu 特有的问题。需要逐位复现时用
  `LCAT_VAE_SILU_AVX=0`。

### 24.6 收益归因（同一台机器，两两对照）

| 运行 | 帧暂存 | 卷积暂存 | AVX silu | 两段解码 | 端到端 |
|---|---|---:|---:|---:|---:|
| `m9a-vaebf16`（基线） | — | — | — | ~113 s | 540.2 s |
| `m9c-silu-stage2` | 开 | 关 | 开 | **90 s** | 456.0 s |
| `m9d-stage-only` | 开 | 开 | 关 | **99 s** | 468.6 s |

两个暂存改动是同一笔提交（`2e536b5`），没有单独拆开测：113 → 99 s 的 **−14 s**
只能记在「帧暂存 + 卷积暂存」合计上。从 `m9c` 反推，帧暂存大约占满这 14 s，
**卷积暂存的实际收益接近 0**。原因值得记下来：`vae_conv3d_sgemm` 原本用的是
**一次连续 `cudaMemcpy`**（153 MB 一整块），驱动按 32 MB 分块流水，实测已有
6–8 GB/s；真正病态的是帧拷贝的 `cudaMemcpy2D`——384 行、每行一次暂存。
所以「pin 一下」并不是万能药，**要 pin 的是跨步拷贝，不是所有拷贝**。
卷积暂存保留下来是因为它逐位一致、并且去掉了每次调用的
`cudaMalloc`/`cudaFree`（后者会隐式同步），属于低风险的清理。

silu 的 **−9 s** 是干净的：m9c 与 m9d 只差这一个开关。
端到端那 84 s 里剩下的部分是环境漂移（同一次运行的采样 316 s，基线是 370 s），
只把 VAE 的 **−23 s** 当作确定收益。



### 24.7 下一步（已测量，未实施）

- **LoRA 折叠**：`LCAT_DIT_NOLORA=1` 的 A/B 显示采样 361 → 338 s，
  即 bypass LoRA 的 delta GEMM 占 **23 s**。把 delta 在反量化时并入 bf16 权重
  （每层一次 0.4 ms）可以拿回大部分。
- **up1 的 t_up 设备链**：up1 仍是主机路径（16.8 s），`spatial` 5.5 s 是 185 次
  单帧卷积；t_up 一旦进设备链，up1 与它的 io 一起消失。
- **VAE 编码器跨段复用**：`vae_encode_prev` 27–41 s 里有相当一部分是
  `lcat_wan21_vae_encoder_load/free`（每段一次）。

## 25. M9e：把 bypass LoRA 折进权重（有效：采样 −34 s）

### 25.1 先测清楚它到底多贵

`LCAT_DIT_NOLORA=1` 的成对 A/B（`m8x-fine` vs `m8x-nolora`，同二进制）给出
采样 361 → 338 s，也就是 **23 s**。但 `--no-lora` 同时把 `useBypassLora` 关掉，
连 adapter 的加载都省了，所以 23 s 是上界。真正的成本来自
`lcat_cuda_dev_lora_bf16_add`：每个模块 2 个 GEMM（K=128 或 N=128，tensor core
利用率极低）+ 中间量的 f32→bf16 转换；FFN 每层 3 个模块 × 5 个 chunk = 15 次，
self 4 次、cross 3 次。

### 25.2 折叠的做法

W' = W + scale·up·down，在每层反量化之后对 bf16 权重做一次 `beta=1` 的 GEMM：

```
cublasGemmEx(OP_T, OP_T, m=out_dim, n=in_dim, k=rank, &scale,
             up, lda=rank, down, ldb=in_dim, &one, w_bf16, ldc=out_dim,
             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
```

**两个操作数都要转置**：up 存成 `[out][rank]` 行主序（= `[rank][out]` 列主序），
down 存成 `[rank][in]` 行主序（= `[in][rank]` 列主序）。第一版把 down 写成
`OP_N`，ldb=in_dim 会按错误步长读，直接 `illegal memory access`——这是这次唯一
踩到的坑。代价：每模块 1 次 GEMM，整层约 0.4 ms。

### 25.3 三个必须做对的细节

1. **只折设备权重。** 主机回退路径用的是未折叠的 F32 权重，所以折叠后设备链拿
   `lora=NULL`，主机回退仍拿真 ctx——否则回退时会少算 delta。
2. **全有或全无。** 半折叠的层会把已折模块算两次、其余一次都不算。先用
   `lcat_lora_fold_fits()` 按设备池块字节数校验每个模块（模型 dim 与 adapter
   不一致时——比如降维的单元测试——直接不折），全部通过才动手。
3. **bf16 二次舍入是可接受的。** W 本身是 int8×scale（量化步长 ~1/127 ≈ 0.8%），
   折完再舍入到 bf16（~0.2%）比已有的量化噪声还小。

### 25.4 结果（成对，同一小时内背靠背）

| 运行 | 折叠 | 段 1 采样 | 段 2 采样 | 采样合计 | 端到端 |
|---|---|---:|---:|---:|---:|
| `m9e-lorafold-off` | 关 | 168 s | 204 s | 372 s | 587.0 s |
| `m9e-lorafold-on` | 开 | 150 s | 188 s | **338 s** | **530.5 s** |

**采样 −34 s（−9.1%）**。同一时段 `m9c`/`m9d` 的采样是 316 s，说明这一小时整机
偏慢约 17%，所以只有成对数字可用；两段的差值（−18 s / −16 s）很一致，不是噪声。

### 25.5 一致性

- `lcat_dit_full_test`（`DIT_LORA=dmd`）：`ALL PASS`，折叠开 `rms=83.109132`、
  折叠关 `rms=83.097532`、完全不挂 LoRA `rms=83.213042`。折叠值落在两者之间
  且贴近 delta 路径，符合「同一次近似、只多一次 bf16 舍入」。
- 端到端：折叠开 vs 关 PSNR = **39.10 dB**（y），min 35.10。比 silu 的 42.39 dB
  略大，因为这里是权重级舍入而不是激活级。需要逐位复现时用
  `LCAT_DIT_LORAFOLD=0`。

### 25.6 诊断开关

`LCAT_DIT_PROF=1` 会在 teardown 打印 `lora-stat delta calls N  fold calls M`，
一次运行就能确认走的是哪条路，不需要再做跨运行 A/B（这台机器的漂移有 25%）。

## 26. M9f：FFN 的账目修正——它已经在 85% 的硬件天花板上

`lcat_ffn_bench` 的逐算子标签一直是错的：前两行标成 `cast x (w1)` / `gemm w1`，
实际都调 `lcat_cuda_dev_linear_wbf16`（= cast + GEMM）。我按这个标签推断「cast
和 GEMM 一样贵」，然后去优化 cast，方向错了。改标签后重测（48 层、37440 token、
chunk 8192、rank128 LoRA）：

```
V0 gemm          72.5 ms    139.7 TFLOPS(eff)
V1 nolora        74.2 ms    136.5 TFLOPS(eff)
V2 current       88.8 ms    114.1 TFLOPS(eff)
lora cost        14.6 ms  (= V2 - V1)
norm+resid        1.7 ms  (= V1 - V0)
```

FFN 的 10.1 TFLOP 在 72.5 ms 内跑完 = **139.7 TFLOPS，是 bf16 峰值 163 的 86%**。
也就是说 **FFN 没有多少余量了**：剩下的 16 ms 里 14.6 ms 是 LoRA（已用折叠消掉），
1.7 ms 是 norm+残差。cast 本身只有 ~0.04 ms/chunk（4.58 vs 4.54 的差）。

对照真实任务：`ffn` 桶是 102 ms，比独立基准的 88.8 ms 高 13 ms——这 13 ms 是
**in-situ 开销**（反量化背压、池争用），不是 GEMM 效率。

顺带做的两件事（都是逐位一致，已用 `lcat_dit_full_test` 的 rms 不变验证）：

- `lcat_f32_to_bf16_vec_kernel`：8 元素/线程、16 字节读写，`__floats2bfloat162_rn`
  与 `__float2bfloat16` 同为 RN，结果逐位相同。
- FFN 的 w1/w3 共用同一个激活，改成 cast 一次 + `lcat_cuda_dev_gemm_bf16` 两次。
  收益只有 ~0.2 ms/层（cast 本来就很便宜），属于清理。

**结论：DiT 的 FFN 路径已经到顶，后续只能从「GEMM 之外」找**——每层 52 ms 的
未归因间隙（§22）和 self-attention 的 112 ms 才是真正的目标，而这两者都指向
kernel 发射间隙，标准解法是 CUDA Graph。

---

## 27. M9g：up0/up1 的 t_up 设备链（解码 62.5 s → 36.0 s）

### 27.1 为什么这两个阶段一直留在主机上

`upblock_run_stream_dev` 的入口守卫是 `if (up->t_up || ...) return 0;`——t_up 阶段
的 Resample 不是逐帧上采样，而是：

1. `Conv3d(3,1,1)` 只作用在帧 `[1, t)`（`slice[i] = whole[i+1]`），输出两半
   `2*res_out` 通道；
2. 两半按 `out[2k+1] / out[2k+2]` 交错散回，`out[0]` 单独取 `whole[0]` 的上采样。

一个 chunk 产不出自己的输出帧（`y[k]` 跨 chunk 边界），所以主机回退路径干脆
整段重算，每次 conv 都上传/下载一次——up1 因此要 28.7 s。

### 27.2 设备侧的做法

resblock 仍然逐 chunk 流式跑（它们只回看 2 帧，分块是精确的），但结果**累积到
一个整段设备缓冲** `d_whole`。然后：

- 时间卷积按批做：要产 `y[c .. c+nc)` 只需要 `P[c-1 .. c+nc+1)`（`nc+2` 帧），
  `P[0] = 0`、`P[i] = whole[i]`，正好是 `slice` 的两帧前零填充；
- 空间卷积 `kernel_t = 1`，所以按帧批量做是精确的——一批 `2*nc` 帧一次 conv。

索引恒等式（从 `upblock_run` 主机分支反推）：

```
y[i]      = w0*P[i-1] + w1*P[i] + w2*P[i+1]
out[2k+1] = spatial(n2x(y[0][k]))     out[2k+2] = spatial(n2x(y[1][k]))
```

### 27.3 结果（同机同参，`lcat_vae_bench`，latent 16×24×60×104 → 3×93×480×832）

| 项 | t_up 关 | t_up 开 | 变化 |
|---|---:|---:|---:|
| up0 | 2.7 s（含在主机路径） | **0.64 s** | |
| up1 | **28.7 s** | **4.10 s** | **−24.6 s** |
| up2 | 14.05 s | 12.86 s | 噪声 |
| up3 | 15.66 s | 16.73 s | 噪声 |
| 单段解码 | **62.5 s** | **36.0 s** | **−26.5 s** |

两段解码 = −53 s。回滚开关 `LCAT_VAE_TUP=0`（还有 `LCAT_VAE_TUP_MAX_MB` 限制
整段缓冲，默认 4096 MB，超了自动回主机路径）。

### 27.4 一致性证据

- 端到端输出（同一二进制，只切 `LCAT_VAE_TUP`）：`rms=0.3209 max=1.1984`，
  **四项数字完全相同**。
- 小几何（8×8×6，可全量导出）逐阶段 PSNR：`up0` 78.31 dB、`up1` 73.89 dB、
  `up2` 74.58 dB、`head` 76.11 dB——全部是 bf16 卷积噪声量级，与已接受的
  f32→bf16 卷积改动（42.86 dB）同源。
- `lcat_l5_vae_test` ALL PASS（max 4.77e-06，cosine 1.000000000）。

### 27.5 过程中撞到的三个坑（都值得记住）

1. **`hidden` / `cur` / `nxt` 按 `up->in` 分配是错的。** up1 的第一个 resblock
   把 192 变 384，之后乒乓缓冲里要写 384 通道。up0/up2/up3 恰好 `in == res_out`，
   所以这条路径一直没暴露。现象是 `cudaErrorIllegalAddress`，而且报在**下一个**
   conv 上，很容易误判。现在按 `max(in, res_out, 各 resblock.in)` 分配。
2. **`whole[0]` 必须当成零帧。** 主机路径的 `slice` 只取 `[1, t)`，设备侧一开始
   把 `whole[0]` 也喂进时间卷积，PSNR 直接为负。
3. **`nearest2x` 写的是 `[frame][channel][plane]`，而 conv3d 读的是
   `[channel][frame][plane]`。** 帧数为 1 时两者完全一样——这正是逐帧路径一直
   正确、一改成批量就崩的原因。加了 `lcat_cuda_vae_nearest2x_dev_strided`
   （多一个 `dst_stride`），按 `d_n2x + jj*out_plane`、跨度为 `2*nc*out_plane`
   写入，批量空间卷积就对了。

顺带一个测量纪律：这台机器 C 盘长期 100% 满，`dump_stage` 的 `fwrite` 会静默
写 0 字节。看到「文件存在但大小为 0」先查磁盘，别怀疑代码。

### 27.6 端到端与注意力账目的两个修正

**四模式回归**（`lcat_m3_test`，10 帧 / 2 层 / 32×32，覆盖多段续写、SR 2×、
MuseTalk 四条链路）：`ALL PASS`，四个 MP4 帧数/时长都正确。

**注意力的真实账目**：之前把「self-attention 112 ms」当成低效证据是错的。
按 32 头 × 128 维、35880 查询 × 37440 键算，一层自注意力的浮点工作量是
`2 × 32 × 35880 × 37440 × 128 × 2 = 22 TFLOP`。独立基准（`lcat_attn_bench`，
真实规模）测到：

```
tile loop  140.4 ms/次   = 157 TFLOPS  （bf16 峰值 163 的 96%）
fa2        142.9 ms/次   = 154 TFLOPS
```

也就是说**稠密自注意力已经贴着张量核屋顶跑**，没有余量可挖；FA2 内核与
cuBLAS tile loop 打平（HBM 上都是 0 次 S/P 往返，差别只在调度）。
真正的省法是**少算**（Sol-Attn 的块稀疏路由），不是算得更快。

**48 层真实前向分解**（`DIT_T=24 DIT_H=60 DIT_W=104`，一次前向 20.66 s）：

```
self 196  ffn 74.4  cond 66  cross 25.5  mod 7  other ~29  未归因 ~57  (ms/层)
```

`cond` 的 66 ms 只在**第一帧**出现（cond K/V 缓存填充），后面 15 步命中缓存为 0，
所以它是一次性成本（≈3 s），不是每步成本。据此每步的真实大头是
**self 196 → 150 s / 16 步**（占采样的 43%），其次是 ffn 74.4（57 s）和
未归因的 57 ms/层（44 s）。

### 27.7 剩下的 `io` 到底花在哪（`LCAT_VAE_IO_PROF=1`）

给帧暂存加了 CPU/H2D 分项计时后，答案很干净：

```
vae-io down 1170.0 MB  cpu  205-262 ms (4.5-5.4 GB/s)  xfer 110 ms (10.1 GB/s)
vae-io up    585.0 MB  cpu   48-75  ms (7.4-11.6 GB/s) xfer  26 ms (21.5 GB/s)
```

**PCIe 侧 21–23 GB/s，基本满速；慢的是往可分页内存里写的 CPU 聚合（4.5 GB/s）。**
M9c 的 pinned 暂存已经把传输修好了，剩下的是「14.3 GB 激活必须落在可分页 RAM 里」
这件事本身。

两个候选修法，都不该顺手做：

- **多线程聚合**：预计 4.5 → 12 GB/s，一段省 ~3.5 s，一个任务 ~9 s（2%）。
  收益配不上风险。
- **阶段间设备直连**（`vae_stage_sink` 本来就是为此留的）：up2→up3 的 chunk 尺寸
  都是 `step`=8、帧数都是 93，天然对齐，可以完全不过主机内存，一段省 ~13.7 s。
  但 t_up 阶段输出的 chunk 是 `1 + 2*nc`（nc 最大 16），和下一阶段的 8 帧不对齐，
  要么拆批要么改 sink 契约——今天已经在 VAE 缓冲尺寸上踩了三个坑，这个改动要
  单独一轮预算来做。

### 27.8 结论：VAE 的下一步不值得现在做

按 48 层真实前向（20.66 s/次）算，采样里 **self-attention 占 46%**（9.4 s/次），
而稠密自注意力已经在 157 TFLOPS（峰值 163 的 96%）。生产用的 Sol-Attn 把
196 ms 压到 ~112 ms，参数（`tau=1.3`、`min_tokens=12288`、`dense_blocks=0,1,46,47`）
是从 ComfyUI 对齐来的，动它就动质量。

所以剩下的余量只有两条，都需要单独规划：
1. 更好的块稀疏路由（少算，不是算得快）；
2. 阶段间/层间设备直连，消掉主机往返（VAE ~27 s/任务，DiT 层间间隙 ~44 s/任务）。

---

## 28. M9h：把生产路径真正量一遍（并推翻三处旧结论）

前面几节的 DiT 分解都来自 `lcat_dit_full_test`，那个测试台有 48/48 层常驻、
且 `sol_attn = NULL`（稠密）。生产路径是 20/48 层常驻 + Sol-Attn，两者不是一回事。
给 `lcat_m3_test` 加了 `LCAT_M3_W/H/SEG/OVL/LAYERS/MODE` 覆盖后，可以驱动一个
和真实作业同几何（480×832、93 帧、48 层、`mode=sol`）的任务并打开 profiler。

### 28.1 真实前向分解（13.8 s/次，270 ms/层）

```
dit-prof layer 40  total 269.7 ms  weights 29.1 (host 0.2 + devdeq 28.9)  rest 240.6
          self 98.7  cross 25.4  ffn 81.2  audio 26.5  cond 0.0  mod 3.9  other 5.0
```

`cond` 是 0——条件流的 K/V 缓存跨步命中，只有第一步付一次 66 ms×48≈3 s。

**推翻的三处旧结论：**

1. **前向不是 18–21 s。** `mode 1`（不启用 Sol-Attn）是 18.0 s；`mode sol` 是
   **13.8 s**。之前拿 mode 1 的数字当生产数据，把注意力算成了 196 ms/层。
2. **注意力不是低效。** `self` 的 98.7 ms 里只有 **43 ms 是注意力**，另外 ~55 ms
   是 self q/k/v/o 四个投影。Sol-Attn 内部（`LCAT_SOL_PROF=1`）：
   ```
   pool+route 12.1 ms   pack 2.1 ms   fa2 29.1 ms
   ```
   路由只保留 **15.5%** 的块（`LCAT_SOL_PROBE=1` 实测 1684755/10951200），
   稠密 fa2 是 140 ms，15.5% 的线性外推是 21.7 ms，实测 29.1 ms——**75% 效率**。
3. **驻留层数已经是最优。** `LCAT_DIT_WRESIDENT=24` → 14.2 s，`=32` → 16.8 s，
   默认自动预算给的 20 层 → 13.8 s。多加的层把显存推到贴顶，驱动开始抖动。

### 28.2 一个失败的优化：pinned 中转

非驻留层的权重加载看起来像「可分页 H2D 只有 1.6 GB/s」，于是给
`lcat_cuda_dev_upload_bytes` 加了一层 pinned 中转。A/B 结果**更慢**：

| 每层权重耗时 | 中转关 | 中转开 |
|---|---:|---:|
| layer 40 稳态 | **29–32 ms** | 37 ms |
| 前向合计 | **17.97 s** | 18.15 s |

原因：文件页进了 OS 缓存之后，驱动的 bounce buffer 已经能跑 ~9 GB/s
（43 MB 用 4.5 ms），多一次 memcpy 纯属加料。**慢的是第一步的磁盘读**
（43 MB 用 31.7 ms ≈ 1.4 GB/s），不是 PCIe。已回退，只留注释。

### 28.3 现在的账：每层 270 ms 里的 110 ms 不是 GEMM

按每层 GEMM 的浮点量（self qkv/o 4.8 + cross 2.5 + ffn 9.7 + audio 2 ≈ 19 TFLOP）
算，bf16 峰值 163 TFLOPS 对应 117 ms；实际 GEMM 部分约 227 ms，即 **51% 峰值**。
FFN 单项 81.2 ms（floor 59）是 73%，self 投影 55 ms（floor 29）是 53%。

所以下一步的主战场不是「算得更快」，而是**每个算子的效率与发射间隙**：
CUDA Graph 把每层几十次发射压成一次、以及让 4096 宽度的投影 GEMM 打到
和 11008 宽度同样的效率。按 85% 峰值算，每层能省 ~40 ms，一个作业 ~31 s。

---

## 29. M9i：投影 GEMM 已经在天花板上，省下的是元素级往返（v3.4，2026-12-01）

§28.3 留了一个判断：「4096 宽度的投影 GEMM 只有 53% 峰值，值得优化」。这一节用
`lcat_gemm_bench` 的 `GB_ALGO`（逐个 `cublasGemmAlgo_t` 扫）和 `GB_LT`（cuBLASLt）
把它查清楚，结论是**这个判断错了**：投影 GEMM 一直是 173 TFLOPS，缺的 47% 是
`self` 桶里混进去的元素级拷贝，不是 GEMM 本身。

### 29.1 投影 GEMM 实测：173 TFLOPS，超过标称峰值

`GB_ALGO=1 GB_AM=35880 GB_AK=4096 GB_AN=4096`（生产形状，1.204 TFLOP/次）：

| 算法 | ms | TFLOPS |
|---|---:|---:|
| `CUBLAS_GEMM_DEFAULT` | 6.94 | 173.4 |
| `CUBLAS_GEMM_DEFAULT_TENSOR_OP` | 6.94 | 173.4 |
| `ALGO0` / `ALGO1` / `ALGO5` | 6.94 | 173.5 |
| `ALGO12` / `ALGO23` | 6.97 | 172.6 |

4090 的 bf16 标称是 165 TFLOPS（fp32 累加），实测 173.4，即**105%**——boost 时钟
比标称高。FFN 的两个形状同样：`m=35880 k=4096 n=11008` 18.50 ms（174.9 TFLOPS），
`m=35880 k=11008 n=4096` 18.75 ms（172.6 TFLOPS）。**没有任何算法余量。**

### 29.2 一个方法论陷阱：候选之间的比较必须先预热时钟

第一版扫描（每个候选 5 次、无预热）给出 `DEFAULT 7.41 / TENSOR_OP 7.41 /
ALGO0 6.94`，看起来是一个 6.3% 的真实差距，于是写了一个「按形状探测一次并缓存
最优算法」的选择器。在生产任务里打开 `LCAT_DIT_GEMM_ALGO_PROBE=1` 之后：

```
gemm-algo m=35880 k=4096 n=4096 -> -1 (6.93 ms)      <- DEFAULT，热态
```

**DEFAULT 在热态下就是 6.93。** 修好基准（先对所有候选跑一遍不计时的预热，
再把 `DEFAULT` 额外放在列表末尾测一次）：

| | 首个 DEFAULT | 末尾 DEFAULT_2 | 其它 |
|---|---:|---:|---:|
| ms | 6.94 | 6.97 | 6.94 |

首尾两次 DEFAULT 相同 → **差距全部来自时钟爬坡**。判别特征是第一版那串
单调下降后走平的数字（7.40 → 7.21 → 6.94 → 6.97 → 6.98）：先测的候选吃到
冷时钟。选择器已回退（它只会带来一次 ~0.4 s 的探测开销），基准的预热保留，
并在源码里写清了原因。**教训：GPU 上任何候选之间的横向比较都必须先预热。**

### 29.3 负结果：cuBLASLt 在窄形状上慢一倍

`GB_LT=1`（`cublasLtMatmulAlgoGetHeuristic` + 128 MB workspace，布局与引擎一致）：

| 形状 | cuBLASLt | cublasGemmEx 最优 |
|---|---:|---:|
| m=35880 k=4096 **n=4096** | **15.41 ms** | 6.94 ms |
| m=35880 k=4096 n=11008 | 19.09 ms | 18.50 ms |

Lt 的启发式在 n=4096 上选到 tile 18 / splitk 1 / 无 workspace 的核，比 cuBLAS
的默认慢 2.2 倍。Lt 的 bias epilogue 确实能把 bias 加法并进 GEMM（bias=1 时
15.32 vs 15.41，几乎免费），但主项差太多，不值得为它改调用路径。**关闭。**

### 29.4 真正省下来的：两处元素级往返

`self` 的 98.5 ms 拆开是「投影 GEMM 29.6 + Sol-Attn 43.3 + 元素级约 26」。
元素级里有两处纯浪费：

1. **q/k/v 把同一份 `d_nm` 转 bf16 三次。** 每次 `dev_linear_wbf16` 内部都会
   `launch_f32_to_bf16`，读 587 MB 写 294 MB。改成先转一次、三个 GEMM 共用。
2. **FFN 的 swiglu 结果以 f32 落盘（35880×11008 = 1.58 GB）再立刻读回来转 bf16。**
   新增 `lcat_cuda_dev_silu_mul_bf16()`，在同一个 store 里 `__float2bfloat16`。
   算术与舍入和原来逐位相同。LoRA 已折叠进权重（§25），所以 W2 的 delta 不活跃，
   `d_g` 干脆不再分配——**顺手把 1.58 GB 显存还给了池子**；若 W2 delta 活跃
   （`g_dit_nolora` 关闭且 LoRA 未折叠）则保留旧的 f32 链。

实测（480×832 / 93 帧 / 48 层 / `mode=sol`，`LCAT_DIT_FINE=1`）：

| 桶 | 改前 | 改后 |
|---|---:|---:|
| self | 98.5 ms | **96.5 ms** |
| ffn | 81.1 ms | **78.0 ms** |
| 单层合计 | 270 ms | **265 ms** |
| 单次前向（稳态） | 13.82 s | **13.5 s** |

前向合计 13.82 → 13.5 s，8 个前向累计 151.8 → 145.6 s。**输出 MP4 与改前逐字节
相同**（`md5 46c8f71ec6d01416954ba0099a86ed09`），`lcat_l5_vae_test` 与
`lcat_m3_test`（4 模式）ALL PASS。

### 29.5 修正 §21/§22：`devdeq` 不是队列背压，是阻塞的 `cudaMemcpy`

§21/§22 用「11 次发射的 CPU 墙钟 0.12 ms、这批内核 GPU 时间 3.03 ms、profiler 报
53 ms」推断出 `devdeq` 是队列背压。那个探针**没有把上传包进去**。把
`load_dev_weight_bf16_into()` 的探针拆成 `up`（两次 `lcat_cuda_dev_upload_bytes`
的墙钟）和 `kernel`（之后到 sync 的时间）后，真实生产跑（`LCAT_DIT_WDEQ_PROBE=1`，
每个矩阵 224 个样本的中位数）：

| 矩阵 | MB | up | kernel | up 带宽 |
|---|---:|---:|---:|---:|
| self_attn.q | 16.0 | 1.48 ms | 0.19 ms | 10.8 GB/s |
| ffn.w1 | 43.0 | 3.88 ms | 0.45 ms | 11.1 GB/s |
| **一层合计** | **301** | **27.6 ms** | **3.32 ms** | **10.9 GB/s** |

`lcat_cuda_dev_upload_bytes` 是**同步的 `cudaMemcpy`**：主机在拷贝完成前一直阻塞，
且与默认流串行，无法和计算重叠。27.6 + 3.3 = 30.9 ms 与 profiler 的 `devdeq`
29 ms 对上了——**这个桶是真实成本，不是背压**。

非驻留层每层 301 MB 的 H2D × 26 层 × 16 前向 ≈ **12.9 s/作业**。§28.2 的 pinned
中转之所以失败也清楚了：可分页路径本身就跑在 10.9 GB/s，已经等于主机 memcpy 的
速度，多一次拷贝只会更慢。

### 29.6 但这个 12.9 s 摘不掉：旁路流预取是负结果

既然 27.6 ms 是主机阻塞，直觉的修法是把拷贝挪到旁路流上，让它和上一层的计算重叠。
实现了 `lcat_cuda_dev_upload_async_begin/add/end/wait/gate` 一组接口，把整层
301 MB 的 I8 在「上一层加载完权重之后」就排进一条非阻塞流，消费层用
`cudaStreamWaitEvent` 接上。缓冲只有一份，所以消费端 dequant 排进默认流之后要
再打一个 gate 事件，下一批才允许开始写——否则旁路流会在 dequant 还在读的时候
覆盖同一块缓冲。

| 版本 | 常驻层 ms | 非驻留层 ms | 单次前向层合计 |
|---|---:|---:|---:|
| M9i 基线 | 250.1 | 275.7 | 12721 ms |
| 预取（无 gate） | 250.3 | **270.3** | 12575 ms |
| 预取（有 gate，正确） | 251.1 | **274.5** | 12708 ms |

无 gate 时非驻留层快了 5.4 ms，加上 gate 之后**全部退回基线**——那 5.4 ms 正是
竞态让 DMA 抢在 dequant 前面跑出来的。**也就是说这个桶确实可以摘掉，但摘掉之后
一分钱都不省。**

原因回到 §21/§22 的结论（它们是对的，只是当时的探针没覆盖上传）：**主机在层循环里
跑在 GPU 前面**。27.6 ms 的主机阻塞期间，GPU 队列里还有上百毫秒已排好的内核在跑，
所以它不进入关键路径。profiler 把这个时间记在 `devdeq` 上，但它不是 GPU 成本。

**结论：已整体回退。** 权重上传这条线到此关闭，第三次被同一个桶误导，这次的判据
很干净——凡是「主机墙钟」为单位的桶，都不能直接当成本；唯一的判据是把它改成异步
之后端到端是否变快。非驻留层比常驻层慢的那 ~25 ms 是 DMA 本身占用显存带宽
（301 MB 写 VRAM），只能靠提高常驻层数消除，而常驻层数受显存悬崖限制
（§28：20 层最优，28 层反而慢 0.9 s/前向）。

---

## 30. M9j：把作业整体量一遍——真正的大头是 VAE 的 `io`，但它被显存卡死（v3.5，2026-12-01）

前面的账都是按「16 步 × 2 段 = 16 次前向」估的。实际生产作业（480×832、93 帧、
48 层、`mode=sol`、`LCAT_M3_SEG=93/OVL=13`）只有 **8 次前向**，整进程墙钟
**≈190 s**。这个数字改变了所有百分比，先把分布钉住：

| 块 | 耗时 | 占比 | 来源 |
|---|---:|---:|---|
| DiT 采样（8 × 13.5 s） | 108 s | 57% | `dit-prof head` |
| VAE 解码（2 × 37.4 s） | 74 s | 39% | `LCAT_VAE_PROF=1` |
| VAE 编码 | 2.05 s | 1% | `LCAT_ENC_PROF=1` |
| 文本/Whisper/封装/模型加载 | ~6 s | 3% | 余量 |

### 30.1 修正：VAE 编码不是 41 s，是 2.05 s

给编码器补了 `LCAT_ENC_PROF=1`（conv / norm / 主机元素级三分项）。生产作业里它
只跑 **一趟、单帧**（`t=1 h=832 w=480 passes=1`）：

```
enc-prof conv 1139.2 ms (30 calls, 38.0 ms each)  norm 328.2 ms  host-ew 586.7 ms
```

合计 2.05 s。**之前记的「编码 41 s」是错的**，这条线索作废。编码器的 conv 仍然是
「主机激活 + 每次调用上传/下载」的结构（`lcat_cuda_vae_conv3d_f32` 内部
`upload_array` 权重再 `cudaFree`），但一趟只有 30 次调用，收益上限就是 2 s，
不值得动。

### 30.2 VAE 解码单段分解：`io` 占 47%

`LCAT_VAE_PROF=1` 单段（37.4 s）：

| 阶段 | 合计 | conv | copy | ew | **io** |
|---|---:|---:|---:|---:|---:|
| mid0 + attn + mid2 | 1.34 s | — | — | — | — |
| up0 | 0.66 s | 0.26 | 0.01 | 0.02 | **0.36** |
| up1 | 4.05 s | 1.84 | 0.04 | 0.12 | **1.98** |
| up2 | 14.92 s | 4.98 | 0.12 | 0.43 | **8.91** |
| up3 | 16.15 s | 7.88 | 0.24 | 0.84 | **6.34** |
| head | 0.06 s | | | | |
| **合计** | **37.4 s** | **15.0** | | | **17.6** |

**`io` 17.6 s/段 = 全作业 35 s（18%）**，比 §27.7 估的 13.7 s 更大。原因是
up2/up3 的中间激活在 `step=8` 下一块就是 `96×8×832×480×4 = 1.23 GB`，12 块
≈ 14.7 GB，下载 + 下一阶段上传各一遍，两段合计 ≈ 88 GB 的 PCIe 往返。

注意 `io` 不是纯传输：`DEV_MARK(s, t_io)` 落在 `up_dev_chunk` 的末尾，所以它
把「空间上采样 + 空间卷积 + 下载」一起吞了。真正常态化的那部分是下载，实测
14.7 GB / 8.9 s ≈ **1.65 GB/s**，远低于 §27.7 测到的 10–21 GB/s，因为目标
是每次新 `malloc` 的 14.7 GB 可分页缓冲，写入全是首次触碰的缺页。

### 30.3 阶段直连被显存卡死（不是被对齐卡死）

§27.7 把直连的障碍记成「t_up 的 `1 + 2*nc` 输出和下一阶段的 `step=8` 不对齐」。
重新核对几何后，**up2 → up3 其实是完全对齐的**：两者 `step=8`、`t=93`、
up2 的输出几何（96ch @ 832×480）正是 up3 的输入几何，块索引 `(a, n)` 一一对应，
sink 契约 `(d, n, a, t, h, w)` 直接可转。

真正的障碍是**两个阶段同时打开装不下**。按 `up_dev_open` 的实际分配算：

| 阶段 | 缓冲 | 大小 |
|---|---|---:|
| up2（in 192, h 416×240, step 8） | cur/nxt/hidden/main/main2/4×ext/sc_buf/patch/patch2/out_chunk | **8.1 GB** |
| up3（in 96, h 832×480, step 8） | 同上 | **20.1 GB** |

up3 单项就 20.1 GB（其中 `out_chunk` 4.9 GB、四个 `*_ext` 合计 6.1 GB），
24 GB 卡上再叠 up2 的 8.1 GB 是 28.2 GB，**必然 OOM**。所以「阶段间设备直连」
这条路在 `step=8` 下对这两个大阶段不可行，要么先把 up3 的缓冲压下去
（`step=4` 可省约 9 GB，但块数翻倍、io 调用翻倍），要么换更省的重叠方式。

### 30.4 解码卷积只有 ~12 TFLOPS，但默认精度是刻意的

up3 的 conv 7.88 s 对应约 92 TFLOP（resblock 96→96@832×480 + 空间 96→96@1664×960，
93 帧），即 **11.7 TFLOPS = bf16 峰值的 7%**。原因不是内核差，而是
`vae_conv3d_sgemm_dev` 默认走 **TF32**（`LCAT_VAE_F32` 可关，`LCAT_VAE_CONV_BF16`
才切 bf16），TF32 本身只有 bf16 一半的速率，而且 im2col 物化要额外读写一遍
`k_total × n_chunk`。

bf16 一直是个可选开关（`LCAT_VAE_CONV_BF16=1`），因为它**有损**：§24.5 记录过
「f32 卷积换 bf16 卷积」的 PSNR 是 42.86 dB。这次把它测清楚了：

| 阶段 | TF32 默认 | bf16 | 变化 |
|---|---:|---:|---:|
| up0 | 0.66 s | 0.58 s | −0.08 |
| up1 | 4.05 s | 3.45 s | −0.60 |
| up2 | 14.92 s | **10.73 s** | **−4.19** |
| up3 | 16.15 s | **11.92 s** | **−4.24** |
| 单段解码 | 37.4 s | **28.5 s** | **−8.9** |
| 两段 | 74.8 s | **57.0 s** | **−17.8** |

数值代价（同代码、同参数，只差这一个开关，比成品 MP4）：
`PSNR y 46.41 dB  u 47.66  v 47.99  average 46.83  min 44.75`。比 §24.5 记的
42.86 dB 好，因为那次还叠了 AVX silu 的扰动。

46 dB 远高于人眼阈值，且 TF32 本身也不是 F32 的精确复现（同样是近似，只是尾数
多两位）。所以**把 bf16 设为默认**，`LCAT_VAE_CONV_BF16=0` 逐位回退到 TF32。
`lcat_l5_vae_test` 仍报 `rms_err 8.78e-07 / cosine 1.000000000`（它走的不是
这条 im2col 路径），`lcat_m3_test` 四模式 ALL PASS。

### 30.5 这一轮之后的位置

| | 改前 | 改后 |
|---|---:|---:|
| DiT 采样 | 108 s | 108 s（GEMM 已在 173 TFLOPS 天花板） |
| VAE 解码 | 74.8 s | **57.0 s** |
| VAE 编码 | 2.05 s | 2.05 s |
| 其他 | ~6 s | ~6 s |
| **整作业** | **≈190 s** | **≈173 s** |

对照原版 126.5 s，仍是 **1.37×**。剩下的差距里，DiT 的 108 s 有 103 ms/层
（≈50 s/作业）是 bf16 GEMM，已在硬件天花板上——**要再往下只能换 int8 MMA**
（§12.3 的结论仍然成立）；VAE 的 57 s 里还有 17.6 s/段的 `io`，而它被
§30.3 的显存上限卡住。

---

## 31. M9k：整作业的真实账目（修正 §30），编码器卡在主机元素级（v3.6，2026-12-01）

### 31.1 §30 的账是 1 段的推算，真实作业是 406 s

§30 按「8 次前向」估出 190 s。用 `bench/run_bench.py` 跑真实作业（480×832、
`mode=sol`、`LCAT_M3_SEG=93/OVL=13`、`audio_5s.wav`），`LCAT_DIT_PROF=1` 数出来的
是 **2 段 × 7 次 = 14 次前向**，整作业 **406 s**：

| 块 | 耗时 | 占比 | 来源 |
|---|---:|---:|---|
| DiT 采样（2 段 × 7 次前向） | 290 s | 71% | `dit-prof head total` |
| VAE 解码（2 段） | 65 s | 16% | `vae_decode_done` |
| VAE 编码（prev 28 + ref 4） | 32 s | 8% | `vae_encode_prev` |
| 文本 / Whisper / 封装 / 加载 | 16 s | 4% | 余量 |
| **整作业** | **406 s** | | |

单次前向：段 0 首次 35.3 s、第二次 20.9 s、稳态 13.5 s；段 1 稳态 15.8 s
（`rows 31200+7800` 只比 `35880+1560` 多 4% token，但 ref token 从 1560 涨到
7800，注意力路由不一样）。

**§30 的 190 s / DiT 108 s / 解码 74 s 都是 1 段外推，作废。** 后面所有百分比
按这张表算。

### 31.2 稳态前向的分项：注意力已经在天花板上

`LCAT_DIT_PROF=1 LCAT_DIT_FINE=1`，稳态前向（48 层合计 13.78 s）：

| 桶 | 每层 | 每次前向 | 备注 |
|---|---:|---:|---|
| `self` | 107 ms | 5.13 s | 投影 29 + sol 注意力 44 + q/k/v 重排 34 |
| `ffn` | 83 ms | 3.97 s | 10.1 TFLOP → 122 TFLOPS（70% 峰值） |
| `cross` | 26 ms | 1.26 s | |
| `audio` | 27 ms | 1.29 s | |
| `mod`+`norm`+`other` | 13 ms | 0.65 s | |
| `head` | — | 0.50 s | |

`LCAT_SOL_PROF=1` 把注意力拆开：`pool+route 12.2 ms`、`pack 2.2 ms`、
`fa2 29.3 ms` = 43.7 ms/层。`LCAT_SOL_PROBE=1` 报**只有 15.1–16.8% 的块被选中**
（`exact 1.66M / 10.95M`），所以 fa2 实际只算 3.45 TFLOP → **118 TFLOPS**，已经在
bf16 天花板上。注意力没有便宜的余量。

### 31.3 首次前向慢 2.4× 是冷的 bf16 权重池（每段重来一次）

`fwd1 31.6 s` vs 稳态 13.8 s，分项差：`self` +7.0 s（2.36×）、`mod` +2.4 s、
`cond` +1.6 s（只出现一次）、`setup` +6.1 s。探针里能直接看到原因：

```
fwd1  ... pool 12240/0 MB          <- bf16 池还不存在
fwd3  ... pool 12215/17246 MB      <- 17.2 GB bf16 权重池已建好
```

第一次前向要现场把 48 层的 bf16 权重池建起来，同时 `mod` 权重的 bf16 缓存、
RoPE 表、cond 激活都是第一次。**每段都要重来一次**，因为
`lcat_dit_release_cache()` 在 VAE 之前把池释放了（24 GB 卡上 I8 池 12.2 GB 与
解码的 ~16 GB 不能共存）。合计 27 s/段 = **54 s/作业**，是当前最大的单块可攻击
目标。旁证：`LCAT_DIT_WDEQ_PROBE` 显示 fwd1 的 `devdeq` 200 ms/层是 CPU 被填满
的发射队列堵住，不是反量化本身变慢——GPU 那时确实在跑更慢。

### 31.4 编码器：28 s 里 11.2 s 是单线程主机 SiLU

`LCAT_ENC_PROF=1`，生产形状（`trim_image=13`、480×832、7 个 chunk、151 次卷积）：

| | conv | norm | host-ew | 合计 |
|---|---:|---:|---:|---:|
| 改前 | 13.9 s | 5.4 s | **11.2 s** | 30.5 s |
| 改后 | 12.0 s | 4.9 s | **1.7 s** | 18.6 s |

- `host-ew` 是 `silu_inplace` + `add_inplace`：纯逐元素，单线程跑在 GB 级激活上。
  改成 `lcat_vae_parallel_ew` 按 16 线程切（`LCAT_EW_THREADS`，低于 64K 元素仍
  单线程）→ **7.1×**。`lcat_vae_rms_norm_f32` 的 `p` 循环也切了线程，但编码器
  走的是 GPU 版，所以没变化。
- `conv` 的 13.9 → 12.0 来自 `vae_bulk_copy`：编码器的激活是 306 MB～2.3 GB，
  超过 `LCAT_VAE_STAGE_MB`（512 MB）就直接裸 `cudaMemcpy`（pageable，~3 GB/s）。
  改成按 512 MB 切片走 pinned 暂存 → ~11 GB/s。同一个函数也被
  `lcat_cuda_vae_rms_norm_f32` 用上了（它每次调用搬 306 MB 上下行，86 GB 总量
  已经在 17.5 GB/s 的 PCIe 上限，所以 norm 没动）。
- `norm` 5.4 s 不动：那是 GPU 版 `lcat_cuda_vae_rms_norm_f32` 的 86 GB 往返，
  已经在 PCIe 上限。要再省只能让编码器整段留在设备上，那是另一个工程。

隔离 A/B（新增 `lcat_enc_bench`，同一进程内交替跑，t=13 480×832）：

```
LCAT_EW_THREADS=1   40.75 s / 41.10 s
默认（16 线程）      30.35 s / 31.13 s        -10.2 s
输出 FNV 41b726e8c0877f1d（两种设置完全一致）  rms 1.013264911
```

一致性：`lcat_vae_encoder_test` 三例的 `max/rms/cos` 与改前逐位相同（`t13` 那个
FAIL 是既有问题，改前改后都是 `max=4.4681e-03`）；`lcat_l5_vae_test` ALL PASS；
整作业输出 MP4 与改前**同一 md5**（`fe7f2a69f87b4b77…`，3612448 字节）。

### 31.5 这一轮之后的位置

| | 改前 | 改后 |
|---|---:|---:|
| DiT 采样 | 290 s | 290 s（未动） |
| VAE 解码 | 65 s | 65 s（未动） |
| VAE 编码 | 32 s | **21 s** |
| 其他 | 16 s | 16 s |
| **整作业** | **406 s** | **≈395 s** |

### 31.6 环境噪声警告：小于 10% 的整作业差异不要信

同一份代码在这次会话里跑出 **406 / 414 / 472 / 487 / 489 / 507 / 551 / 594 /
657 s**。657 s 那次 `text_encode` 从 6 s 涨到 8 s、`vae_decode_done` 从 38 s 涨到
129 s、编码器的 `conv` 从 12.0 s 涨到 17.6 s、`host-ew` 从 1.7 s 涨到 5.2 s——
**整机在变慢，不是 DiT**。所以：

- 任何 <10% 的整作业差异都不可信，必须用隔离基准（`lcat_enc_bench`、
  `lcat_gemm_bench`、`tools/host_memcpy_probe.py`）或同进程交替 A/B。
- §29 那条「冷启动比较让第一个候选看起来慢 5–7%」的教训，在整作业尺度上放大
  成了 50%。

## 32. M9m：逐模块与原版对表——GEMM 已经在峰值，差距全在 GEMM 之外（v3.7，2026-12-01）

这一节的目的是回答一个具体问题：**原版（ComfyUI/Python）能做到的，原生代码能不能做到？**
答案要靠在**同一块卡、同一份权重、同一个形状**上把每个模块单独量出来，而不是拿两个整作业
的总时长做差。

### 32.1 先纠正一个认知：原版快的不是「Python 更快」

「Python 能实现的，原生代码肯定也能实现」这句话在**原理上成立**——Python 的每一次
`F.linear`、`F.conv3d` 最终都落到 cuBLAS/cuDNN/CUTLASS 的 CUDA kernel 上，没有哪一步是
解释器魔法。所以原生代码一定能做到同样的事。

但把这句话直接翻译成「我们把同样的 bf16 GEMM 调快一点就能追上」是**错的**，因为原版算的是
**不同的算术**：

| 路径 | 原版（ComfyUI） | 我们 | 比值 |
|---|---|---:|---:|
| DiT 投影 GEMM | `comfy_kitchen.int8_linear`（INT8 W8A8 + 融合 Hadamard-256）**424.5 TFLOPS**（n=4096）/ **520.9**（n=11008） | bf16 `cublasGemmEx` **160.5 TFLOPS** | **2.6× / 3.2×** |
| DiT 稀疏注意力 | `sol_attn` INT8 MMA，64-token 块 **13.51 ms/层** | bf16 fa2 + fp32 路由 **43.7 ms/层** | **3.2×** |
| VAE | cuDNN 卷积，全流程在显存里 | im2col + SGEMM，激活在**主机内存** | **5.9–6.0×** |

关键事实：**在这块 4090 上，cuBLAS 的 int8 只跑到 180.5 TOPS**（`GB_INT8=1`，各形状
169–183 TOPS），相对 bf16 的 160.5 TFLOPS 只有 1.08×。也就是说**原版那 456 TOPS 不是
cuBLAS 给的**，是 `comfy_kitchen` 里手写（CUTLASS/WGMMA + 融合 epilogue）的 kernel 给的。
原生代码能做到，但**不是包一层 cuBLAS，而是自己写一个 int8 kernel**。

所以正确的结论是两句：
1. 原理上能做到 —— 对；
2. 但**优先级不在这里**。下面量出来的差距里，最大的一块根本不在算术上。

### 32.2 总表：把整作业拆成模块，两边各自计时

原版一侧用 `bench/ref/bench_*.py`（`venv_cu130`，同一块 4090，同一份
`wan_2.1_vae.safetensors`），我们一侧用 `LCAT_DIT_PROF` / `LCAT_VAE_PROF` /
`lcat_gemm_bench`。

| 模块 | 原版 | 我们 | 比值 | 差在哪 |
|---|---:|---:|---:|---|
| DiT 单次前向（37,440 token，48 层） | **5.10 s** | **13.78 s** | 2.70× | GEMM 已到峰值，8.5 s 丢在 GEMM 之外 |
| ├ 投影 GEMM 合计 | ≈1.9 s（INT8） | 5.28 s（bf16 峰值） | 2.8× | 需要手写 int8 kernel |
| ├ sol 注意力 | 0.65 s | 2.11 s | 3.2× | bf16 已到峰值，要 int8 MMA |
| ├ q/k/v 对齐搬用 | 0 | 1.63 s | ∞ | 每层 2×613 MB 分配 + 1.84 GB 拷贝 |
| ├ FFN epilogue | — | 0.93 s | | 70% 峰值，只剩 30% |
| ├ audio 块 | — | 1.29 s | | 未拆 |
| └ 其它（mod/norm/cross/head/发射间隙） | — | 1.86 s | | |
| VAE 解码（93 帧 480×832） | **4.81 s** | **68.4 s** | 14.2× | 46.6 s 是主机内存抖动 |
| VAE 编码（93 帧 480×832） | **3.08 s** | 18.6 s | 6.0× | 同上（已从 30.5 s 降到 18.6 s） |
| 文本 + Whisper + 封装 | ≈4 s | 16 s | 4× | 小头 |
| **整作业** | **104.6 s** | **406 s** | 3.9× | |

原版日志 `comfy_bench.log` 的 `s/it` 直接给了单步时间：稳态 **5.07–5.12 s/it**，
每个 4 步循环的第一步 **5.5–6.0 s/it**（权重冷）。

**前向次数两边其实一样，都是 16 次**（原版 2 段 × 2 个 4 步循环；我们是 2 段 × 8 步）。
§31 里写的「14 次」是错的——`dit-prof` 数出来每段 8 次，见 §32.7。

### 32.2b 真实作业的分段账（`m9m-module-map`）

用 `LCAT_VAE_PROF=1 LCAT_VAE_IO_PROF=1 LCAT_DIT_PROF=1` 跑整作业，按 `gen_progress`
打点算出的分段（这台机器当天偏慢，整作业 804 s，但**比例是稳的**）：

| 阶段 | 秒 | 说明 |
|---|---:|---|
| `text_encode` | 9 | |
| `whisper_encode` | 31 | 之前按 16 s 记的「其它」，实际 Whisper 就占 31 s |
| `vae_encode_ref` | 17 | 参考图编码 |
| `sample_segment` 段 0（8 次前向） | 191 | 首次 59.7 s（含 setup 22.5 s）→ 稳态 14.2 s |
| `vae_decode` 段 0 | 52 | `io` 占 29 s |
| `vae_encode_prev` | 83 | 只编码 13 帧，隔离基准只要 18.6 s |
| `sample_segment` 段 1（8 次前向） | 295 | 首次 84.6 s（含 setup 8.8 s）→ 稳态 16.6 s |
| `vae_decode` 段 1 | 109 | `io` 占 82 s（比段 0 差 3×） |
| `write_mp4` | 8 | |
| **整作业** | **804** | |

由此得到两个**比 §31 更严重**的结论：

1. **DiT 的 486 s 里只有 246 s 是「稳态前向」**，另外 **240 s 是每段重来的冷启动**
   （setup 31 s + 首次前向多出的 82 s + 之后几次逐渐收敛的尾巴 127 s）。
   段 1 的尾巴特别长：`62.8 → 38.7 → 29.0 → 22.8 → 20.1 → 16.6 → 17.4`，
   因为日志里 **`dit weight residency: 22/48 layers I8 on device`**——只有 22 层的
   I8 权重能常驻，其余 26 层每次前向都要 `devdeq`（`88–99 ms/层`）。
2. **VAE 解码的主机抖动会随段数恶化**：段 0 的 `io` 是 29 s，段 1 是 82 s。
   同一个函数、同一份数据，只因为前面多了 52 s 解码 + 83 s 编码，主机工作集就更碎了。

### 32.3 DiT：GEMM 已经 160.5 TFLOPS，8.5 s 丢在 GEMM 之外

先排除「我们的 GEMM 慢」这个假设。生产形状直接量：

```
GB_M=37440 GB_K=4096 GB_N=4096  ->  mean=7.83 ms  160.5 TFLOPS   （峰值 ~167）
```

按这个速率算每次前向的 GEMM 下限：

| | FLOP | 时间 |
|---|---:|---:|
| q/k/v 投影（3 × 4096） | 3.77 TFLOP | 23.5 ms |
| o 投影 | 1.26 | 7.8 ms |
| FFN w1/w3/w2（3 × 11008） | 10.13 | 63.3 ms |
| cross q + o | 2.51 | 15.7 ms |
| **每层** | 17.67 TFLOP | **110.3 ms** |
| **48 层** | **848 TFLOP** | **5.28 s** |

实测 13.78 s − 5.28 s = **8.5 s/次前向**不在 GEMM 上。这 8.5 s 的分项（§31.2 的
`LCAT_DIT_FINE` 数据）：

| 项 | 每层 | 每次前向 | 说明 |
|---|---:|---:|---|
| sol 注意力 | 44 ms | 2.11 s | `pool+route 12.2 + pack 2.2 + fa2 29.3`，bf16 已到 118 TFLOPS |
| q/k/v 对齐搬用 | 34 ms | 1.63 s | 见下 |
| audio 块 | 27 ms | 1.29 s | |
| FFN epilogue（norm + silu-mul + 残差） | 19 ms | 0.93 s | GEMM 3.04 s 之外的部分 |
| mod + norm | 13 ms | 0.65 s | |
| cross 非 GEMM 部分 | 11 ms | 0.51 s | |
| head | — | 0.50 s | |
| 发射间隙 | — | 0.87 s | |

其中 **q/k/v 对齐搬用 1.63 s 是纯粹的浪费**，代码在
`self_attn_dev`（`lcat_dit_full.c:2062`）：

```c
const int64_t pad_elems = total_kv * D;                    /* 37,440×4096×4 = 613 MB */
float *d_qpad = lcat_cuda_dev_alloc((size_t)pad_elems);    /* 每层一次 cudaMalloc */
float *d_sol  = lcat_cuda_dev_alloc((size_t)pad_elems);    /* 再来一次 */
ok = ... lcat_cuda_dev_zero(d_qpad, pad_elems) &&          /* 613 MB memset */
          lcat_cuda_dev_copy(d_qpad + cond_kv*D, d_q, ...) &&  /* 613 MB D2D */
          lcat_cuda_sol_attn_dev(...) &&
          lcat_cuda_dev_copy(d_att, d_sol + cond_kv*D, ...);   /* 613 MB D2D */
```

`sol_attn` 要求 q/k/v token 数相同（都是 64 的倍数），而 q 只有 `rows` 个 token、k/v 有
`total_kv = cond_kv + rows` 个。于是我们每层**分配 2×613 MB、清零 613 MB、拷贝 1.84 GB**，
只为了把 q 前面补上 `cond_kv` 个零 token，算完再切回来。

48 层 × 1.84 GB = **88 GB/次前向的纯 D2D 流量**，再加 96 次 613 MB 的 `cudaMalloc`/`cudaFree`。

**改法**：让 `lcat_cuda_sol_attn_dev` 接受独立的 `q_len` 与 `kv_len`（它本来就按 q 块循环，
只需把 q 的块号偏移 `cond_kv/64`），补零和切回都不需要了。省 1.63 s/次前向 = **23 s/作业**，
且**不改任何数值**。

顺带：`d_kall`/`d_vall`/`d_x`/`d_nm`/`d_q`/`d_k`/`d_v`/`d_att`/`d_o` 每层各分配 613 MB，
即每层 ~6.7 GB 的分配/释放。改成每次前向一个常驻 scratch arena，再省掉发射间隙那 0.87 s 的
一部分。

### 32.4 VAE：解码 68.4 s 里 46.6 s 是主机内存抖动，不是 PCIe

这是本次最意外的发现。隔离基准（生产形状，latent `[16,24,60,104]` → 93 帧 480×832）：

| 阶段 | 合计 | conv | copy | ew | **io** |
|---|---:|---:|---:|---:|---:|
| scale+conv2+conv1+mid0+attn+mid2 | 1.58 s | | | | |
| up0（t=24, 60×104） | 0.48 | 0.18 | 0.01 | 0.02 | **0.26** |
| up1（t=47, 120×208） | 9.20 | 1.62 | 0.11 | 0.25 | **5.70** |
| up2（t=93, 240×416） | 36.48 | 3.61 | 0.27 | 0.87 | **29.03** |
| up3（t=93, 480×832） | 20.50 | 6.11 | 0.26 | 1.05 | **11.61** |
| head | 0.10 | | | | |
| **合计** | **68.4 s** | **11.5 s** | **0.65** | **2.2** | **46.6 s（68%）** |

卷积只占 11.5 s。原版整段解码 4.81 s。**46.6 s 全在 `io` 桶里**。

`LCAT_VAE_IO_PROF=1` 把 `io` 再拆成「主机 memcpy」和「PCIe 传输」两半，结果很刺眼：

```
vae-io up   585.0 MB  cpu   498.7 ms ( 1.12 GB/s)  xfer    30.7 ms (18.17 GB/s)
vae-io up  1170.0 MB  cpu  5230.5 ms ( 0.21 GB/s)  xfer   205.8 ms ( 5.42 GB/s)
vae-io down 1170.0 MB  cpu  2493.8 ms ( 0.45 GB/s)  xfer    91.6 ms (12.18 GB/s)
```

**PCIe 跑 11–22 GB/s（正常），主机侧 memcpy 只有 0.16–1.2 GB/s（慢 20–100 倍）**，而且随着
解码往后推进**越来越慢**（1.12 → 0.25 GB/s）。这是典型的**换页抖动**：

- 本机物理内存 **31.8 GB**（空闲 19.4 GB）；
- 解码器把**整段激活物化在主机内存**：up3 的输入是 93 × 480 × 832 × 96 × 4 B = **14.3 GB**，
  同一时刻 up2 的 7.1 GB 缓冲还在，加上输出 1.7 GB → 工作集超过物理内存；
- 于是 `memcpy` 每读一页都可能触发一次缺页 + 换页，退到 0.2 GB/s。

原版根本不经过主机内存：激活全程在显存里，按时间维分块流式解码，所以 4.81 s。

**改法（按性价比排序）**：

1. **不再把整段激活物化到主机**：`up_dev_chunk` 已经有 `sink` 参数支持设备间交接
   （`lcat_vae_decoder.c:1233`），把 `up0→up1→up2→up3` 全链成设备常驻即可。§15 试过两级
   串联落在噪声里，但当时 `io` 还不是大头；现在 `io` 是 68%，收益完全不同。
   显存账：up3 的 14.3 GB 是 f32，**改 bf16 后 7.1 GB**，24 GB 卡放得下（解码前
   `lcat_dit_release_cache()` 已经把 DiT 池释放了）。
2. **退一步的临时改法**：把主机激活缓冲改成 `VirtualAlloc` + 预触（first-touch）一次，
   避免解码过程中反复缺页。`tools/host_memcpy_probe.py` 量过：新分配 3.07 GB/s，
   预触过 5.98–8.57 GB/s。
3. **再退一步**：主机 memcpy 已经按 `lcat_vae_parallel_ew` 的思路可以多线程切通道
   （现在 `vae_frames_staged` 的 `for (int c...)` 是串行的）。

### 32.5 优先级：先修胶水，再上 int8

按「省下的秒数 ÷ 工程量」排序：

| # | 项 | 省 | 工程量 | 风险 | 需要新算术？ |
|---|---|---:|---|---|---|
| 1 | VAE 全链设备常驻（消掉 46.6 s `io`） | **~85 s/作业** | 中 | 显存（bf16 后 7.1 GB） | 否 |
| 2 | 消掉 q/k/v 补零搬用 | **~23 s** | 小 | 无（纯布局） | 否 |
| 3 | 消掉每段 17.2 GB 权重池重建（§31.3） | **~54 s** | 中 | 显存（与 VAE 抢 24 GB） | 否 |
| 4 | DiT 常驻 scratch arena | ~10 s | 小 | 无 | 否 |
| 5 | 手写 int8 W8A8 GEMM（Hadamard-256 + 动态行量化 + fp32 反量化 epilogue） | **~48 s** | 大 | 数值一致性 | **是** |
| 6 | sol 注意力 int8 MMA | **~20 s** | 大 | 数值一致性 | **是** |

第 1–4 项合计 **~170 s**，全部不涉及新的数值路径，也不改任何输出；第 5–6 项再 **~68 s**。
做完 1–4 就是 **406 → ~236 s**，做完 5–6 才可能摸到原版的 105 s。

注意 3 和 1 会**抢同一块显存**：DiT 的 I8 池 12.2 GB + bf16 池 17.2 GB 与 VAE 的 7.1 GB
不能同时驻留。可行的组合是「I8 池常驻（12.2 GB）+ VAE bf16 链（7.1 GB）」= 19.3 GB，
把 bf16 池改成按层惰性构建；这条要单独验证。

### 32.6 复现命令

```bash
# 原版：同卡同权重同形状
D:/AI/ComfyUI_LongCat-Video-Avatar/venv_cu130/Scripts/python.exe bench/ref/bench_vae.py
D:/AI/ComfyUI_LongCat-Video-Avatar/venv_cu130/Scripts/python.exe bench/ref/bench_vae_enc.py
D:/AI/ComfyUI_LongCat-Video-Avatar/venv_cu130/Scripts/python.exe bench/ref/bench_int8_gemm.py
D:/AI/ComfyUI_LongCat-Video-Avatar/venv_cu130/Scripts/python.exe bench/ref/bench_sol_attn.py

# 我们：生产形状的隔离基准
GB_M=37440 GB_K=4096 GB_N=4096 ./build-cuda/bin/lcat_gemm_bench.exe
VAE_BENCH_T=24 VAE_BENCH_H=60 VAE_BENCH_W=104 LCAT_VAE_PROF=1 LCAT_VAE_IO_PROF=1 \
    ./build-cuda/bin/lcat_vae_bench.exe

# 整作业（含分模块计时）
python bench/run_bench.py --tag m9m-module-map \
    --env LCAT_VAE_PROF=1 --env LCAT_VAE_IO_PROF=1 --env LCAT_DIT_PROF=1
```

`lcat_vae_bench` 的 `VAE_BENCH_T` 是**潜空间**帧数：生产每段是 latent 24（= 93 个 RGB 帧）。
用默认的 93 会得到 latent 93 → 369 帧，激活 4× 超内存，直接掉进主机 fallback（单段 >300 s），
这个坑本身也是 §32.4 那个抖动问题的放大版。

### 32.7 两个被证伪的假设：分配器和权重驻留都不是瓶颈

在动手改之前，先用**隔离基准**把两个最像的原因排掉。新工具是
`lcat_dit_full_test.exe <model> 48`（48 层、生产形状 `DIT_T=24 DIT_H=60 DIT_W=104`、
`DIT_REPEAT=3`），单进程内反复跑同一次前向，不经过 WebUI、不跑 VAE。

**假设 1：每层 2×613 MB 的 `cudaMalloc`/`cudaFree` 是「q/k/v 重排 34 ms/层」的真凶。**

`LCAT_ALLOC_STAT=1` 的结果：

```
alloc-stat malloc 255.5 ms (664 calls)  free 747.4 ms (97 calls)
           pool hit 16319 miss 664 recycle 16440  cap-free 97
           idle 5533 MB live 7900 MB peak 13299 MB
```

3 次前向合计 malloc 0.26 s + free 0.75 s = **1.0 s/3 = 0.33 s/次前向**，而且 664 次分配里
有 16319 次命中池。**分配器不是真凶，`dev_copy`/`dev_zero` 的搬运本身也不是**（1.84 GB/层
按 D2D 带宽算不到 1 ms）。34 ms/层只能来自 `LCAT_DIT_FINE=1` 强制同步后吸进来的队列等待，
即 §19/§21 那个「发射队列堵住」的老问题——**这个桶的归因不可信，不能拿来当靶子**。

**假设 2：只有 24/48 层的 I8 权重常驻显存，剩下 24 层每次前向都要反量化。**

`LCAT_DIT_WRESIDENT=<n>` 可以把驻留层数钉死，交替跑两轮（每轮两次，避开时钟爬坡）：

| 轮次 | `WRESIDENT=24` | `WRESIDENT=48` |
|---|---:|---:|
| 1 | 20.65 s/次前向 | 19.07 s |
| 2 | 19.03 s | 20.34 s |
| **均值** | **19.84 s** | **19.70 s** |

**差 0.7%，在噪声里。** 原因在代码里写着（`lcat_dit_full.c:859-873`）：驻留路径和流式路径
**都要**每层每前向跑一遍 `lcat_cuda_convrot_dequantize_bf16_into`，驻留只是省掉了
safetensors 的读和 H2D。所以「反量化税」不是省不掉的那 2.4 s，它本来就在两条路径上都交。

顺带一个校准：这个隔离基准 48 层跑 **19.7 s/次前向**，而生产作业稳态是 **14.2 s**。
差 39%，因为基准里没有 `LCAT_DIT_*` 那套 WebUI 侧调参，也没有音频块。
**所以这个基准只适合做「同基准内 A/B」，绝对值不能和生产混用。**

### 32.8 修正后的优先级

把 §32.5 按今天的实测重排（`io` 和冷启动的实测值都上调了）：

| # | 项 | 实测依据 | 省 | 工程量 |
|---|---|---|---:|---|
| 1 | VAE 全链设备常驻，主机不再物化整段激活 | 解码 161 s 里 `io` 111 s（段 0 29 + 段 1 82） | **~110 s** | 中 |
| 2 | `vae_encode_prev` 83 s vs 隔离 18.6 s | 编码器本身只要 18.6 s，其余 64 s 在装载 + 去交织 | **~50 s** | 小 |
| 3 | 消掉 DiT 每段重来的冷启动尾巴 | 486 s 里 240 s 是 setup + 首次前向 + 收敛尾巴 | **~150 s**（要先把尾巴归因清楚） | 大 |
| 4 | `whisper_encode` 31 s | 原版同项约 4 s | ~25 s | 中 |
| 5 | 手写 int8 W8A8 GEMM | 456 vs 160.5 TFLOPS | ~48 s | 大 |
| 6 | sol 注意力 int8 MMA | 13.5 vs 43.7 ms/层 | ~20 s | 大 |

第 1、2、4 项加起来 **~185 s**，都不需要新算术；第 3 项是最大的一块，但**归因还没做干净**——
`LCAT_DIT_FINE` 的桶不可信（见 §32.7），要先把 `nsys`/CUDA event 级别的归因补上再动手，
否则很容易像 §32.7 那两个假设一样白改。

**这就是「原版能做、原生能不能做」的完整答案**：能，而且差距的绝大部分不在算术上；
但**每一条都要先有可信的归因**，§32.7 已经用两个负面结果证明了「看起来最像的原因」有多容易错。

---

## 33. M9n/M9o：两处「胶水」改动，端到端 446 → 410 s（v3.8，2026-12-01）

按 §32.8「先修胶水」的顺序做了两项，都走 `perf/*` 分支 + 数值门禁 + A/B 后合并 master。

### 33.1 M9n：Whisper log-mel 按帧并行

`compute_mel` 的 400 点 DFT（3000 帧 × 201 bin × 400 点 ≈ 2.41e8 乘加）和 mel 滤波器组
（7.7e7 乘加）都是单线程、按帧独立。抽出按 `[t0,t1)` 执行的 worker，用
`CreateThread`/`pthread` 切帧；每帧内部累加顺序不变，因此**逐位一致**。

- mel.bin 的 md5：master / 单线程 / 8 线程三者都是 `a3e33e36afc536cee08d367ae78d58cd`。
- 单次 mel：127–131 ms → 22–25 ms（DFT，5.6×），38–39 ms → 8–9 ms（滤波器组，4.3×）。
- **但整作业只省 <1 s**：§32.8 把 `whisper_encode` 的 31 s 记在 mel 上是误判，
  大头在 32 层 transformer。要啃这 25 s 得做权重常驻 + device_b，单独一轮。
- 开关：`LCAT_WHISPER_MEL_THREADS=1` 回退串行；`LCAT_WHISPER_PROF=1` 打印分项。

### 33.2 M9o：up2 → up3 → head 设备直连

up2 输出的 `[96,93,480,832]`（14.3 GB f32）此前落到可分页主机内存再上传，正是 §32.4
的 `io` 大头。用现成的 `vae_stage_sink` 把每个 chunk 直接喂给已打开的 up3 设备阶段；
`up_dev_resblocks` 本来就有 D2D chain copy，算术未动。

**同 step 下逐位一致**：step=6 两路径 fnv 都是 `1d0ca7298d8ad0ed`，
step=8 都是 `e5a56b0bd8e54765`。

**踩到一个新的悬崖**：两个阶段的 scratch 同时驻留时 step=8 的单段解码从 27 s 涨到
**135 s**（负结果，已记录）。因此链式默认把 step 从 8 降到 6；显式设
`LCAT_VAE_STREAM_STEP` 仍优先。默认 step 8→6 不是逐位一致：裸解码输出 PSNR
**67.6 dB**、max abs 0.0203，远优于门禁。

| 配置 | 单段解码 |
|---|---:|
| 旧路径默认 step=8 | 27.1 / 28.6 / 30.5 s |
| 串联默认 step=6 | 20.1 / 21.1 / 21.4 s |
| 同 step=6 旧 / 新 | 30.8 / 20.1 s（1.53×） |

`LCAT_VAE_CHAIN_UP23=0` 回退旧路径。

### 33.3 端到端与画质门禁

同一二进制、同一台机器，只用环境变量关掉两项优化：

| 阶段 | 开 | 关 |
|---|---:|---:|
| `vae_decode_done` 段 0 | 21 s | 45 s |
| `vae_decode_done` 段 1 | 21 s | 44 s |
| **整作业** | **410.2 s** | **446.5 s** |

省 36.3 s（1.089×）。两项优化加起来相对原版 104.6 s 仍是 3.9×——**离对齐还差得远**。
画质：输出规格一致；对 ComfyUI 参考的 PSNR 开 16.6689 / 关 16.6770 dB，
**差 0.008 dB**，通过 ≤1 dB 门禁。五项数值门禁（ops/cuda/l1/dit_align/whisper）全绿。

### 33.4 下一步（按 §32.8 重排）

已验证「胶水」里容易做的两项；剩下的都不再是小改动：

1. DiT 冷启动尾巴 ~150 s——`LCAT_DIT_FINE` 桶不可信，必须先做 CUDA event/nsys 归因；
2. `sample_segment` 两段 309 s——稳态前向 14 s/次是真实算力，靠 int8 才有 2.6–3.2×；
3. whisper transformer ~25 s——权重常驻 + device_b；
4. VAE up1 的 t_up 主机聚合——chunk 契约不对齐，需要单独一轮。

实验记录：`bench/experiments/whisper-mel-threads/`、`bench/experiments/vae-chain-up23/`、
`bench/experiments/m9o-combined/`、`bench/experiments/m9o-ab-off/`。


---

## 34. 阶段归因：差距在 .NET 调用层还是原生实现（2026-12-01）

### 34.1 结论

**差距全部在原生实现里，.NET 包装层不是原因。** 证据：.NET 各 `gen_progress`
阶段区间之和 ≈ 382 s ≈ 作业总时长 383.44 s，没有未归因的缺口；一个 48 层前向
在原生侧只是一次函数调用，FFI 边界是微秒级。

按「封装写 MP4 → Whisper → VAE → DiT」逐项实测：

| 阶段 | Python | .NET | 判定 |
|---|---:|---:|---|
| 写 MP4 | 1.69 s | 2 s | **原生更快，无差距**（归因口径问题） |
| Whisper | 0.65 s | 7 s | 原生实现：逐算子主机往返 |
| VAE 解码 | 10.34 s | 44 s | 原生实现：im2col 物化 + N=96 的 GEMM（见 §36） |
| DiT 采样 | 90.73 s | 317 s | 原生实现：丢掉 int8，bf16 已到 82% 峰值（见 §36.3） |

### 34.2 写 MP4：原生已经更快

`bench/ref/mp4_write_bench.py` 用 ctypes 直接调发行版 DLL 的
`lcatrt_write_mp4`（125 帧 480×832 + AAC + NVENC + faststart）：

```
rep1 623.6 ms   rep2 469.7 ms   rep3 467.8 ms   BEST 467.8 ms
```

同一批真实帧交给 ffmpeg 命令行：nvenc 387 ms / x264 fast 427 ms /
x264 medium（≈ComfyUI 默认）511 ms。**原生 468 ms，比 Python 侧 1.69 s 快 3.6×，
也快于任何命令行组合**，NVENC 选型正确。阶段日志里的 2–3 s 是归因口径：
该区间还含 `lcat_vae_stitch_frames`（150 MB memcpy）与进度事件间隔。
无优化项。

### 34.3 Whisper：每层 166 ms vs Python 2.5 ms

`lcat_whisper_test.exe` + fp16 checkpoint + `WHISPER_LAYERS` 扫描（热缓存）：

| layers | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| ms | 616 | 1101 | 1752 | 3040 | 5770 |

线性拟合：**每层 166 ms + 固定 450 ms**。Python 纯前向 80.6 ms（每层 ~2.5 ms），
每层差 66×。

根因（读码确认）：`lcat_cuda.cu` 有 76 处 `upload_array`/`download_output`，
每个算子都是「pageable H2D → kernel → `finish_kernel()` 全设备同步 → D2H」。
`matmul` 连权重也每次重传（6.5–26 MB/个），每层约 250 MB 主机↔设备流量、
20+ 次同步，且全程 F32（cuBLAS SGEMM 非张量核），权重不驻留。

反证：DiT 与 VAE 的 `upload_array`/`download_output` 调用数是 **0**，
全程设备指针。whisper 是唯一的「主机张量 + 逐算子往返」遗留写法。

### 34.4 VAE：im2col 物化 + N=96 的 GEMM（**已修正**）

> 修正（见 §36）：本节最初写「全文件 bf16/fp16 命中 0 处、走 SGEMM」是错的。
> `vae_conv3d_sgemm_dev` 自 M9j 起默认就走 bf16（`LCAT_VAE_CONV_BF16`，
> 用 `cublasGemmEx(CUDA_R_16BF, COMPUTE_32F)`），F32/TF32 只是回退。
> 真正的瓶颈不是精度，是 im2col 的写放大与 N=96 的 GEMM 形状，实测见 §36。

ComfyUI 的 `vae_dtype` 在 GPU 上取 float16（`model_management.py:1286`），走张量核。
按帧归一化：Python 0.065 s/帧 vs .NET 0.352 s/帧 = 5.4×。
M9o 的设备直连已经把「搬数据」吃掉了，剩下的是 im2col 物化与 GEMM 效率。

### 34.5 DiT：int8 被反量化成 bf16

`lcat_dit_full_test` 48 层 T=32（48360+1560 token）：单次前向 32.4 s，
单层 570 ms = weights 26.5 ms（4.6%，其中 devdeq 26.3）+ attn 0 + rest 542 ms。

token 扫描（8 层，扣 head/setup）：

| T | 4680 | 10920 | 23400 | 48360 |
|---|---:|---:|---:|---:|
| ms/层 | 122.6 | 169.8 | 284.5 | 576.1 |

**次线性**增长 → 注意力（对 token 二次方）不是主项；`LCAT_DIT_ATTN=f32`
A/B 只差 0.7%（6391 vs 6438 ms），注意力占比 < 5%。

单层 GEMM 算力 = 48360 × 673 MFLOP = 32.5 TFLOP，542 ms → **60 TFLOPS**，
只有 bf16 稠密峰值（本机实测 174 TFLOPS）的 34%。原因是权重先整层反量化成
bf16 再走 `cublasGemmEx(CUDA_R_16BF, COMPUTE_32F)`：既丢了 int8 的 1.9× 精度红利，
bf16 段本身也只跑到 34%。1.9 × 2.3 ≈ 4.4×，与实测 3.5–4.8× 吻合。

（§B0 的「cuBLAS int8 无收益 171 TOPS」指 cuBLAS 原生 int8 接口，
不等于 convrot 自研 kernel 的天花板，两者不能混为一谈。）

> 修正（见 §36.3）：本节把「32.5 TFLOP / 542 ms = 60 TFLOPS = 峰值的 34%」当成
> bf16 还有 3 倍余量，是**聚合口径**造成的误判。把单层拆到子段后，
> self-attention 段与 FFN 段各自都在 **142–143 TFLOPS（82% 峰值）**，
> bf16 路线已经到顶。剩下的 1.9× 只能来自 int8 张量核，不能靠调 bf16。

### 34.6 实施顺序（按回收量）

| 优先级 | 阶段 | 现状 | 目标 | 回收 | 手段 |
|---|---|---|---:|---:|---|
| 1 | DiT | 317 s | 130–150 s | ~170 s | int8 convrot 融合 GEMM（60 → 250+ TOPS），取消整层反量化 |
| 2 | VAE | 44 s | 12–15 s | ~30 s | bf16/fp16 conv3d + F32 累加，替代 F32 im2col SGEMM |
| 3 | Whisper | 7 s | 0.3 s | ~6.7 s | 前向整体设备化 + 权重常驻 + bf16 GEMM |
| 4 | 写 MP4 | 2 s | 2 s | 0 | 已优于 Python，不动 |

三项做完预计 150–180 s，与 Python 104 s 收敛到 1.5× 以内；剩余差距来自
token 数（原生 125 帧 vs Python 173 帧）与 kernel 成熟度。

每项都必须先过数值门禁（ops/cuda/l1/dit_align/whisper/l5_vae）再做端到端 A/B。
完整度量与复现脚本：`bench/stage_gap_analysis.log`、
`bench/whisper_model_ab.log`、`bench/ref/mp4_write_bench.py`、
`bench/ref/whisper_ab.py`、`bench/ref/run_ref_staged.py`（`WHISPER_MODEL` 环境变量切换）。

---

## 35. M10a：Whisper 前向整体设备化（已合入）

### 35.1 改动

`native/engine/lcat_whisper.c` 新增 `whisper_layers_dev()`：整栈 32 层全程用设备
指针，只把权重搬进去、把残差流搬出来。`LCAT_WHISPER_DEV=0` 保留旧的
「主机张量 + 逐算子往返」循环做 A/B 与数值基线。

配套新增两个设备端原语（`lcat_cuda.cu`）：
- `lcat_cuda_dev_gelu(x, n, out)`（可原地）
- `lcat_cuda_dev_layernorm_eps(x, gain, bias, rows, dim, eps, out)`

### 35.2 关键坑：LayerNorm 的 eps 不能借用

`lcat_cuda_dev_layernorm` 硬编码 `eps=1e-6`（DiT 用的），而 Whisper 的
`nn.LayerNorm` 默认是 `1e-5`。只改这一个参数，max abs 误差就从 2.79e-01 涨到
1.90（门禁 tol 1.36），看起来像「bf16 精度不够」，实际是 eps 错了。
新增 `_eps` 变体后 DiT 保持 1e-6，Whisper 传 `WH_EPS`。

### 35.3 bf16 权重：试过，否决

| 权重精度 | 上传量/层 | 门禁 | 32 层墙钟 |
|---|---:|---|---:|
| F32 设备 GEMM | 78.6 MB | ALL PASS（max 2.79e-01） | 2653 ms |
| bf16 + 设备 GEMM | 39.3 MB | FAIL（max 4.03, rms 1.05e-2） | 2925 ms |

bf16 **又慢又差**：`lcat_cuda_dev_weight_bf16` 要额外分配一份 F32 暂存再跑转换
kernel，比直接 F32 上传更贵。所以保留 F32 设备 GEMM。

### 35.4 结果

`lcat_whisper_test` + `whisper_large_v3_encoder_int8_convrot`，32 层：

| | 1 层 | 32 层 | 每层斜率 |
|---|---:|---:|---:|
| `LCAT_WHISPER_DEV=0`（旧） | 561 ms | 5143 ms | 147.8 ms |
| `LCAT_WHISPER_DEV=1`（新） | 517 ms | 2613 ms | 67.6 ms |

编码本体 **4.58 s → 2.10 s（2.18×）**。端到端 `whisper_encode` 阶段
**7 s → 5 s**（作业日志秒级分辨率）。

**数值逐位一致**：两条路径打印的 34 层统计（x0 + l0..l31 + final）逐行 diff 为空；
端到端产物 md5 与改动前完全相同（`cca4947ddfade8aa630ac1ca344290dc`），
ffmpeg PSNR = inf。

门禁：whisper（两路）、ops、cuda、l1(sol_attn)、dit_align 全绿。

### 35.5 剩余瓶颈

2.10 s 里绝大部分仍是**每次调用重新读权重**：1.26 GB 从 safetensors mmap 读出、
在主机上 int8→F32 反量化、再做 [out,in]→[in,out] 转置（19.66 M 元素/层），
然后 78.6 MB/层 H2D。下一步（未做）：
- 读原始 I8 + scale（19.66 MB/层），用已有的
  `lcat_cuda_convrot_dequantize_bf16_dev` 在设备上反量化并直接产出 [in,out]，
  省掉主机反量化与转置；
- 或让 cuBLAS 用 `CUBLAS_OP_T` 直接吃 [out,in] 布局，省掉转置。
两项合计预计再省 1~1.5 s。

注意：本作业的整体墙钟（428 s）不能与基线（383 s）直接比 —— 当天机器偏慢
（`sample_segment` 327 s vs 317 s，`vae_encode_prev` 34 s vs 22 s）。
按阶段看，只有 `whisper_encode` 一项发生了变化（7→5 s）。

---

## 36. M10b：VAE im2col 调度重写 + DiT 归因修正（已合入）

### 36.1 先修正 §34.4 的错误结论

§34.4 断言「`lcat_cuda_vae_conv3d_dev` 全文件 bf16 命中 0 处、一律 SGEMM」。
读代码后发现相反：`vae_conv3d_sgemm_dev`（`lcat_cuda.cu:2959`）自 M9j 起
**默认 bf16**，`LCAT_VAE_CONV_BF16=0` 才回退 TF32。所以「换成 bf16 卷积」
这条建议在 M9j 就已经做完了，§34.6 的第 2 项优先级建立在错误前提上。

真正的时间分布要靠 `LCAT_VAE_CONV_PROF=1`（把 conv 拆成 im2col / GEMM / scatter）
才看得见。第一次跑出来的结果就已经说明问题：

| 形状 | 调用数 | im2col | GEMM | scatter |
|---|---:|---:|---:|---:|
| 96→96 K=2592（up3 resblock） | 96 | 4137 ms | 2679 ms | 167 ms |
| 192→192 K=5184（up2 resblock） | 96 | 2074 ms | 1292 ms | 88 ms |
| 96→3 K=2592（head） | 16 | 821 ms | 443 ms | 11 ms |
| 384→384 K=10368 | 68 | 543 ms | 674 ms | 23 ms |

**im2col 比它喂的那次 GEMM 还贵。** 每个 conv 调用的列矩阵写入量 =
`K × n_total × 2 B`，96×27×480×832 一次就是 16.6 GB，实测只有 382 GB/s。

### 36.2 原因：每个元素七次整数除法

`lcat_vae_im2col_bf16_kernel` 从一个扁平下标反解 `(ic, dt, dy, dx)` 和
`(ot, oy, ox)`，其中 `k = idx / n_count`、`n = idx % n_count` 是 **64 位**除法，
后面还有三次 `/kw`、`/kh`、`/kt` 和两次 `/out_w`、`/out_h`。
按 8.28 G 元素/调用算，等于 215 个 lane-cycle/元素 —— 纯整数运算，跟带宽无关。

新调度（`lcat_vae_im2col_bf16_tiled_kernel`）：

- `blockIdx.y` = 卷积核下标 `k` → 反解只做一次，且对整块是均匀值；
- `blockIdx.z` = 帧号 `ot`，`blockIdx.x` = `ox` 的分块；
- `oy` 退化成普通循环变量，热循环里**一次除法都没有**。

关键细节：一个 n-chunk 在 `(ot, oy)` 上是一段连续行，所以必须在块内先把行区间
夹紧，并且把 grid 的 z 维收缩到该 chunk 真正覆盖的帧。第一版漏了这两点，
每个 chunk 仍然铺满整个 grid、480 行里只有 62 行有用（约 62× 空转），
结果比旧调度还慢（35 s vs 21.4 s）—— 修正后才拿到收益。

### 36.3 结果

| 形状 | im2col 改前 | 改后 | |
|---|---:|---:|---:|
| 96→96 K=2592 | 4137 ms | 2800 ms | −32% |
| 192→192 K=5184 | 2074 ms | 1408 ms | −32% |
| 96→3 K=2592 | 821 ms | 573 ms | −30% |
| 192→96 K=1728 | 414 ms | 312 ms | −25% |
| **合计** | **8.3 s** | **5.7 s** | ≈850 GB/s，接近 HBM 上限 |

解码（`VAE_BENCH_T=24`，60×104 → 93 帧 480×832）：**21.4 s → 19.9 s**。

一致性：**逐位相同**。tap 顺序、边界处理和 bf16 舍入都没动，
`lcat_vae_bench` 输出哈希 `fnv=1d0ca7298d8ad0ed`、rms 0.3209、max 1.1973 与改前一致；
`lcat_l5_vae_test` cosine 1.000000000、max 4.77e-6 不变。
`LCAT_VAE_IM2COL=flat` 可切回旧调度做 A/B。

### 36.4 顺带修掉的两个误读

1. `LCAT_VAE_IO_PROF` 现在打印每次搬移的 `(channels, frames, offset, n)` 几何。
   之前 `up2` 的 io 里那 16 条 `27.4 MB @ 0.35 GB/s` 被当成 up2 的输出下载，
   实际是 **head 的 3 通道 RGB 写出**（`C=3 T=93`）—— up2 的输出根本没落主机，
   M9o 直连给了 up3。没有几何信息就分不清是谁的账。
2. `up_dev_chunk` 里 `up_flag` 分支的逐帧空间上采样原本落在 io 桶里，
   看起来像传输时间。加一条 `DEV_MARK(s, t_conv)` 后可见它其实是 96 次
   单帧 3×3 GEMM，约 615 ms。

### 36.5 DiT 归因修正：bf16 已经到 82%，余量在 int8

`LCAT_DIT_FINE=1` 在真实尺寸（`DIT_T=24 DIT_H=60 DIT_W=104`，35880+1560 token，
d=4096 / ffn=11008 / 32 头）下把单层拆开：

| 子段 | ms/层 | 算力 | 占 bf16 峰值 |
|---|---:|---|---:|
| self（QKV+attn+O 整段） | 197 | 28.0 TFLOP / 0.197 s = 142 TFLOPS | **82%** |
| ffn（SwiGLU 三矩阵） | 71 | 10.1 TFLOP / 0.071 s = 143 TFLOPS | **82%** |
| cross | 25 | ~0.96 TFLOP → 38 TFLOPS | 22% |
| cond（仅首次前向，缓存命中后跳过） | 95 | — | — |
| mod | 8 | — | — |
| other | 35 | 未插桩区间 | — |

结论：§34.5 的「60 TFLOPS = 34%，bf16 还有 2.3 倍」是**聚合口径**的误判——
它把 cross/cond/mod/other 这些访存受限的子段摊到了总量上。分开看，
两个主段都已经贴着 bf16 稠密峰值跑，**再调 bf16 没有空间**。

因此 DiT 的 ~170 s 只能来自 int8 张量核（330 TOPS，1.9× 精度红利）：
QKV/O 投影、FFN 三矩阵、attention 的 QK^T/AV 都是可以走 W8A8 的 GEMM。
按 250 TOPS 估算，self 197→120、ffn 71→42，单层 430→300 ms，
DiT 317→225 s 量级。这需要写 convrot 融合的 int8 GEMM（权重保持 I8 常驻、
kernel 内按 tile 反量化），属于独立的大改动，尚未开始。

次一级、成本低得多的是 `other` 的 35 ms/层（≈27 s）：它是 `total` 减掉所有
已插桩区间后的残值，说明 `block_two_stream` 里还有一段没被计时覆盖。
LoRA 增量已经用 `LCAT_DIT_NOLORA=1` A/B 排除（self/ffn 基本不变）。

---

## 37. M10c：DiT head 三段链设备化（已合入）

### 37.1 问题：为 9.6 MB 结果搬了 3.1 GB

head 是前向里最后一段纯主机链：

```c
lcat_cuda_layernorm_f32(&x_noise, NULL, NULL, EPS, &hnorm);   /* 上传+下载 613 MB */
lcat_cuda_affine_f32(&hnorm, hmod+DIM, hmod, &hada);          /* 上传+下载 613 MB */
linear_fwd(&hada, &hmw, &hmb, &hout);                        /* 再上传 613 MB */
```

`lcat_cuda_layernorm_f32` / `lcat_cuda_affine_f32`（`lcat_cuda.cu:2321/2354`）
都是 `upload_array → kernel → finish_kernel → download_output` 的形态，
而 `linear_fwd` 又要把激活重新上传一次。结果是：为了得到 `[noise_len, 64]`
（9.6 MB），在 `[noise_len, 4096]`（613 MB）上往返了四次。

实测（35880+1560 token，DIT_T=24 DIT_H=60 DIT_W=104，8 层）：

    head 607.2 / 575.0 / 587.2 / 605.5 ms

head 只占 48 层里的 1 层，却是整个 block 里最不划算的一段 ——
16 次前向约 9 s 花在几乎不存在的算术上。

### 37.2 改法

`head_project_dev()`：激活只上传一次，layernorm → affine → 投影全部走设备指针，
只下载 `[rows, 64]` 结果。

    589 ms -> 110 ms（5.3x），每次前向省约 480 ms

### 37.3 一致性：逐位相同，用 dump 对比而不是容差

两个陷阱：

1. **不能用 `lcat_cuda_dev_linear`（cublasSgemm，F32）。**
   第一版就是这么写的，数值上比参考路径**更准**，因此必然不逐位相同。
   `linear_fwd` 默认走 `lcat_cuda_matmul_bf16`，所以设备侧必须用
   `lcat_cuda_dev_linear_wbf16`：同样的 `cublasGemmEx(CUDA_R_16BF,
   COMPUTE_32F)`，同样的 `lcat_add_bias_kernel`。
2. **layernorm/affine 必须是同一套 kernel 和同样的 block 形状。**
   `lcat_cuda_dev_layernorm_eps` 与 `lcat_cuda_affine` 恰好就是
   `lcat_layernorm_kernel<<<rows,256>>>` 和 `lcat_affine_kernel<<<ceil(n/256),256>>>`，
   与主机路径完全一致。

验证方式：`LCAT_DIT_DUMP` 跑一次 3 层前向，主机链与设备链各出一份 dump，
`diff -rq` 报告 **26 个张量全部一致**（含 `head_out` 与最终 latent）。

### 37.4 拒绝/回退路径

设备链任何一步失败（显存不足、形状不符、`w->shape` 不是 `[4096,64]`）
都返回 0 当作「拒绝」，调用方静默走主机链 —— 不会把能跑的前向变成失败。
`LCAT_DIT_HEAD=0` 固定主机链做 A/B。

### 37.5 顺带确认的两件事

- **handoff 是有效的**：`LCAT_DIT_DUMP` 会强制 `allow_handoff=0`，
  每层 total 从 502 ms 涨到 1624 ms（含权重也退回主机路径），
  说明设备常驻激活确实在省 PCIe，不存在「handoff 名存实亡」的问题。
- **每层仍有约 658 MB 的 PCIe 传输**（`LCAT_XFER_STAT=1`，28 次调用，
  ~4.5 GB/s）。已排除：权重（`weights 0.3 ms`，I8 常驻命中）、
  RoPE 表（M8e 起设备常驻）、`x_noise`（handoff 生效）。
  剩余来源未定位，且它没有表现为 `other` 残值（`other` ≈ 0.1 ms），
  说明被计入了某个已插桩子段。若后续要再挖 DiT，这是第一条线索。

### 37.6 追查结论：658 MB 是常驻预热，不是每层泄漏（2026-12-01 补充）

给 `xfer_account` 加了来源标签和逐次打印（`LCAT_XFER_VERBOSE=1`）后，
按层聚合的结果是：

    L0  dev_upload_bytes 16 MB x24 = 384 MB   <- 48 层 I8 权重预热，只发生一次
    L0  dev_upload_bytes 43 MB x9  = 387 MB
    L0  dev_upload      1121 MB    x1        <- RoPE 表，每次前向一次
    L0  dev_upload       560 MB    x1        <- 激活，每次前向一次
    L11 dev_download     560 MB    x1        <- 该段最后一次前向的 keep=0
    L1..L10 / L13..      24.4 MB   x4        <- 稳态，只有 cond 流

所以 658 MB 是**第一层的常驻预热 + RoPE 上传被摊到了 L0 头上**，
稳态每层只有 **97.9 MB（36 次调用，55 ms，1.9 GB/s）**，全部是 cond 流
（`cond_len * 4096 * 4` = 24.4 MB 的四份拷贝）。之前那次测到的 658/97.9/658
交替，是因为那个 run 的 pool 只有 3083 MB、bf16 权重没能跨层缓存。

顺带确认 `other` 这个残值**不可信**：计时器之间有重叠，缓存命中的层里
`other` 会算成负数（-8.4 ~ -10.9 ms）。所以「`other` 35 ms/层 = 27 s」
这个推断作废，DiT 的可靠数据只有直接测到的
self 197 / ffn 71 / cross 25 / mod 8 ms。

**真正的 20 s 在权重反量化上**：48 层时 bf16 权重池装不下（每层 405 MB，
48 层 19.4 GB），于是每层都要重跑 `lcat_convrot_dequantize_bf16_into`，
实测 `weights 26.5 ms/层（devdeq 26.3）`。8 层时池装得下，`devdeq` 就是 0.0 ms。
607 MB 的搬运跑 26 ms 只有 23 GB/s，说明 kernel 本身还有很大空间。

---

## 38. M10d：权重常驻上限 60% → 90%（已合入）

### 38.1 60% 这个数是过期的

`dev_resident_plan` 把常驻集上限卡在整卡的 60%，依据是 M1/A3 测到的悬崖：
「16 或 24 层常驻跑 295–307 ms/层，32 层崩到 6.6 s/层、48 层崩到 8.6 s/层，
悬崖在 ~15 GB live」。但那次测到的其实是**M9o 之前的激活工作集**——
块间设备直连、head 融合、共享 bf16 池之后，那部分已经没了。

在当前代码上重测（48 层前向，DIT_T=24 DIT_H=60 DIT_W=104，各 5 次）：

    WRESIDENT=24（旧默认）  16371 16771 16779 16796 17840 ms
    WRESIDENT=48           15130 15345 15646 15665 15692 ms

48/48 常驻时整机 live ≈ 21 GB（12.96 GB I8 + 池 + 激活峰值），完全不崩。

### 38.2 省下来的是什么

60% 的上限让 24 层留在流式路径上，每层每次前向都要重传 270 MB 的 I8：

    24 层 × 270 MB = 6.5 GB pageable PCIe / 前向 ≈ 1.2 s

上限改到 90% 后，本机 `min(空闲-8 GB, 90%卡-8 GB)` 给出 48/48。
**空闲显存检测仍然在起作用**，小卡或忙碌的机器会自动退化成更少的层数，
不会去换页；`LCAT_DIT_WRES_PCT` 保留旧值可达。

一致性：逐位相同。6 层前向在 WRESIDENT=24 与 48 下各出一份 `LCAT_DIT_DUMP`，
26 个张量 `diff -rq` 无差异。门禁 dit_align / dit_full 均 ALL PASS。

### 38.3 顺带把「每层 43 ms 反量化」这条线索关掉

`LCAT_DIT_WDEQ_PROBE=1` 把 devdeq 拆成 launch 与 gpu：

    dit-deq layer 47  launch   0.00 ms  gpu   5.39 ms

**launch 0.00 ms，gpu 5.4 ms。** 也就是说 43 ms 里绝大部分是 CPU 侧把 I8
staging 进 `d_q` 的循环，而常驻之后这一步没有了，真正的反量化 kernel 只花
5.4 ms（607 MB / 5.4 ms = 112 GB/s）。所以这条线索的剩余价值是
`(5.4-1.5) × 48 × 16 ≈ 3 s`，不是 20 s —— 之前那个估算把 CPU staging 算进去了。

### 38.4 本轮三项合起来的实测

    项目                    改前        改后      节省/次前向
    VAE im2col 调度        21.4 s      19.9 s    （每次解码 1.5 s）
    DiT head 设备化        589 ms      110 ms    0.48 s
    DiT 权重常驻上限        16.37 s     15.13 s   1.24 s
    ------------------------------------------------------------
    DiT 每次前向合计                            1.72 s × 16 = 27.5 s/作业

### 38.5 DiT 现在的账面

48 层前向 15.13 s = 315 ms/层，其中 self 197 + ffn 71 + cross 25 + mod 8
+ 反量化 5.4。self 与 ffn 都已在 bf16 稠密峰值的 82%，**bf16 侧已经到顶**。
DiT 与 Python 之间剩下的 ~150 s 全部是 bf16 对 int8 的差距，
唯一出路是 convrot 融合的 W8A8 GEMM（330 TOPS 峰值，目标 250+）。
这是下一轮的主项，也是唯一剩下的大项。

---

## 39. M11a：ConvRot int8 W8A8 —— 先证明 Python 到底在做什么，再证明 cuBLAS 走不通

### 39.1 读 Python 源码得到的确定结论（不再是推断）

前几轮一直把"Python 比我们快 2.7×"归给"int8 张量核"，但从没确认过
Python 的 DiT 到底走哪条路。这次逐层读通了：

1. `comfy/ops.py:1542 mixed_precision_ops(...)` 的 `full_precision_mm`
   只有 **audio encoder / sd1_clip / gpt_oss / ming_image** 传 True
   （`comfy/audio_encoders/audio_encoders.py:29` 等）。**DiT 没传**。
2. 于是 `forward()` 里 `_use_quantized = True`；而
   `QUANT_ALGOS["int8_tensorwise"]["quantize_input"] = False`
   （`comfy/quant_ops.py:239`），所以走 `weight_only_quant=True` 分支。
3. 该分支里 `CastBiasWeightContext(self, dtype=self.weight.dtype, ...)`
   传的 dtype 是 **int8**，`comfy_kitchen/tensor/base.py:_handle_to` 里
   `needs_dtype = target_dtype != qt._params.orig_dtype` → bf16 == bf16 →
   **返回同一个 QuantizedTensor，不反量化**。
4. 接着 `F.linear(input, weight_qint8, bias)` 被
   `@register_layout_op(torch.ops.aten.linear.default, TensorWiseINT8Layout)`
   接管，转给 `torch.ops.comfy_kitchen.int8_linear(...)`
   （`comfy_kitchen/tensor/int8.py:337`）。
5. `int8_linear` 的数学（`comfy_kitchen/backends/eager/quantization.py:985`）：

       x_rot = _rotate_activation(x, H_norm, 256)   # 分组 Hadamard，在线做
       xs    = rowmax|x_rot| / 127
       xq    = round(x_rot / xs)                    # int8
       acc   = xq @ wq^T                            # int32 张量核
       y     = acc * (xs[:,None] * ws[None,:]) + bias

   其中 `ws` 是**逐输出通道** `[N]` 的 scale（不是沿 K 的 per-block），
   这条把上一轮"per-256-block scale 无法直接做 int8 GEMM"的顾虑直接消掉。
6. 真正跑的快路是 CUDA 后端的 `cutlass_int8_dequant`
   （`comfy_kitchen/backends/cuda/__init__.py:2300+`），即
   **CUTLASS int8 GEMM + 融合反量化 epilogue**，不是 cuBLAS。

所以 Python 的 DiT 确实是 W8A8，而且旋转是在线做的。原生是"反旋转回 bf16
再跑 bf16 GEMM"，这就是差距的结构性来源。

### 39.2 原生实现（已合入，`lcat_w8a8_test` 可复现）

新增原语（`native/engine/lcat_cuda.cu`）：

| 函数 | 作用 |
|---|---|
| `lcat_cuda_dev_rotquant` | 融合「256 分组 Hadamard + 逐行 int8 量化」，一行一个 block，x 只读一遍 |
| `lcat_cuda_dev_gemm_i8` | `cublasGemmEx` + `CUDA_R_8I` + `CUBLAS_COMPUTE_32I` |
| `lcat_cuda_dev_scale_i32` | `acc * (xs*ws) + bias`，可原地 |
| `lcat_cuda_dev_linear_w8a8` | 三者串联 |
| `lcat_cuda_i8_transpose_into` | `[n,k]` 权重载荷 → `[k,n]` GEMM 操作数 |
| `lcat_cuda_dev_download_bytes` | `dev_upload_bytes` 的对称接口 |

踩坑记录（都花了时间，写下来省下一轮）：
- 蝴蝶变换产出的是**未归一化**的 H，即归一化旋转的 16 倍。第一版忘了 1/16，
  结果整体放大 16×；而且 int8 码**完全一致**（只依赖比值），所以"码全等"
  并不能证明结果对——必须比对反量化后的输出。
- 1/16 不要乘到数值上再量化（那样要过两遍行），折进 scale 即可：
  `qscale = rowmax/127`，`xs = qscale/16`，`inv = 1/qscale`。这样码和
  scale 同时精确。

### 39.3 数值验证（`lcat_w8a8_test verify`，m=4096 k=4096 n=4096）

    rotquant vs 主机蝴蝶+参考量化器   0/262144 码不同，scale 相对误差 0.00e+00
    w8a8 vs 同一反量化权重上的 f32 GEMM
        cos 0.999962567  mean|e| 7.34e-03  max|e| 6.15e-02  peak 5.84

达到计划 §8 定的 int8 门槛（单层 cos ≥ 0.9995）。

### 39.4 关键负结论：cuBLAS int8 在 4090 上付不起这个账

    m     k      n        int8 GEMM      bf16 GEMM     W8A8 全链
    4096  4096   4096     162.9 TOPS     150.0 TFLOPS  0.90× bf16
    4096  4096   11008    165.5 TOPS     149.8 TFLOPS  0.90×
    4096  11008  4096     167.9 TOPS     141.8 TFLOPS  1.00×

cuBLAS 的 int8 只跑到 330 TOPS 峰值的 **50%**，对 bf16 只有 1.1×，而
旋转+量化+缩放三趟正好把这点收益吃干净。这是 §10.4（B0 探针，171 TOPS）
在真实形状 + 真实缩放下的复现——上一轮还只是探针，这次是完整链路，所以
**cuBLAS int8 这条路可以彻底关掉**。

对照：ComfyUI 的 int8 吞吐来自 CUTLASS + 融合 epilogue，不是 cuBLAS。
要真吃下这块，原生必须自己写同级别 kernel：
`mma.sync.aligned.m16n8k32.s8.s8.s32`，128×128×64 tile，cp.async 三级流水，
Hadamard 旋转折进 A 瓦片装载、per-channel scale 折进 epilogue。
目标 250–280 TOPS（峰值的 75–85%），届时 self+ffn 268 ms/层 → 150–180 ms，
单次前向 15.13 → 10.5 s 左右。

### 39.5 本轮没做接入的原因

原语本身是自洽、可测、和 Python 数学一致的，但**接进 DiT 只会变慢**
（0.90×）。在没有自研 kernel 之前把 `LCAT_DIT_W8A8` 接到 self/ffn 上是
负收益，所以这批代码只作为 kernel 的参考实现落地，不加开关、不被调用。
下一步就是 §39.4 末尾那个 kernel。

---

## 40. M11b：把单层真正拆开 —— 注意力占 76%，投影已经贴着峰值

### 40.1 先修仪表：之前那个 "attn 0.0 ms" 是仪表坏了

`g_dit_attn_ms` 只在 `dit_self_attention()`（**主机路径**）里累加，
设备路径 `self_attn_dev()` 走 `lcat_cuda_attention_tc_dev` /
`lcat_cuda_sol_attn_dev`，从来没碰过这个计数器。所以 §34 里
"attn 0.0 ms → 注意力占比 < 5%" 不是测出来的，是计数器没接。

这一轮把设备链拆成四个桶，并且**在每个边界显式 `lcat_cuda_dev_sync()`**：
所有设备 GEMM 都是异步的，不同步的话时间戳只量到 launch，真正的计算会被
下一个桶吃掉（第一版就是这样，量出 "qkv 1.3 ms"，而它其实是 28 ms）。

顺带修了一个会计错误：`other = total - load - attn - self - ...` 里
`attn` 是 `self` 的子集，重复扣减让 `other` 每层都是负数。现在不扣 attn。

### 40.2 单层真实构成（DIT_T=24 H=60 W=104 → 35880+1560 token，48 层，第 1 层起为稳态）

    桶              ms/层   算力                  占 bf16 峰值
    qkv（norm+cast+3 GEMM） 28.3   3.6 TFLOP → 127 TFLOPS   73%
    rms+rope                 7.4   -                        -
    oproj                    9.4   1.2 TFLOP → 128 TFLOPS   74%
    稠密注意力             148.2   23.0 TFLOP → 155 TFLOPS  89%
    --------------------------------------------------------------
    self 合计              195.4
    ffn                     70.5   9.7 TFLOP → 138 TFLOPS   79%
    cross                   25.4
    mod                      7.4
    other                   36.5
    --------------------------------------------------------------
    单层                    ~315 ms

**结论一：投影和 FFN 都已经在 73–79% 峰值，bf16 侧没有空间。**
这直接给 §39 的 int8 GEMM 判了死刑的补充证据：能省的上限是
(28.3+9.4+70.5) × (1-1/1.1) ≈ 10 ms/层，而不是 150 s。

**结论二：注意力是唯一的大项，占单层 47%（148/315），占 self 的 76%。**

### 40.3 但测试台从来没开过 SOL —— 之前所有单层数字都是稠密注意力

`lcat_sol_attn_options` 由调用方注入，生产路径 `src/lcatrt.c:432`
（mode "sol"，tau=1.3, token_aug=256, start 0.15, dense_blocks=0,1,46,47,
min_tokens=12288）是**开着的**；而 `lcat_dit_full_test` 从来没设过
`opts.sol_attn`，所以它一直在跑稠密注意力。

**§38 那个 "单次前向 15.13 s / 315 ms 每层" 是 SOL 关闭时的数字，
不是生产数字。** 拿它去和 Python（开 SOL）的 113 ms/层比，是拿稠密比稀疏。

这一轮给测试台加了 `DIT_SOL=1`（复刻生产默认值），同一台机器连续 A/B
（8 层，取稳态层，第 0/1 层被 dense_blocks 强制稠密所以排除）：

    DIT_SOL=0  attn  183.1  189.6  217.6  252.3  259.4  260.5  263.5 ms
    DIT_SOL=1  attn   63.1   67.4   84.5   85.1   86.8   87.2        ms

**SOL 把注意力从 ~217 ms 打到 ~85 ms（2.6×），每层省约 130 ms。**
（这台机器漂移很大，绝对值区间宽，但比值稳定。）

于是单层应该是 ~258 ms 而不是 315 ms，48 层 ≈ 12.4 s/前向。
注意这是"测试台已经常驻权重"的数字，端到端还要加权重流送。

### 40.4 修正后的优先级

SOL 打开后单层的账：

    桶            ms/层   占单层
    attn（SOL）      85     33%   ← Python 用 INT8 sol_attn，约可再打一半
    ffn              70     27%   ← int8 最多 10%
    qkv              45     17%   ← int8 最多 10%
    cross            25     10%
    rms+rope+oproj   26     10%
    mod               7      3%
    -------------------------------------------------
    合计            ~258

1. **INT8 sol_attn**（85 → ~40）：约 45 ms/层 = 2.2 s/前向 = 35 s/作业。
   这是现在最大的一项，而且 Python 走的就是这条路
   （`comfy_kitchen` 的 `sol_attn` 是 INT8 内核）。
2. **INT8 FFN/QKV**：合计最多 10 ms/层 ≈ 8 s/作业，且需要自研 CUTLASS 级
   int8 GEMM（§39.4）—— 投入产出比最差，应排在最后。
3. cross 25 ms 与 rms+rope 26 ms 需要单独拆桶再判断。

### 40.5 下一步

按上面的排序，先做 INT8 sol_attn：把 QK^T 和 PV 换成 int8 张量核，
路由（centroid 打分、tau 阈值、sink/对角强制）保持 F32 不变——
路由必须和 Python 一致，否则选块不同，结果会偏。数值门禁用
`lcat_l1_test` 的 sol_attn suite 加"与 F32 SOL 的 cos ≥ 0.9995"。

---

## 41. M11c：Sol-Attn 路由的访存是 8 倍放大 —— 已修；但度量被占用打断了

### 41.1 先说纪律问题：这一轮的计时不可信

17:57 起，同一张卡上跑着一个用户侧训练任务
（`e2e.train_v9 --stage finetune`，占 51% 利用率 + 5.9 GB）。
之后所有 GPU 采样都是被污染的：同一份代码连续三次跑，
`sol-prof pool+route` 在 **8.0–54.7 ms** 之间跳，`fa2` 在 **30.8–93.9 ms** 之间跳。
这与用户在上一轮明确要求的"先跑完 A 再跑 B，不要同时跑"是同一个问题，
所以**这一轮不发布任何端到端性能数字**，只提交代码级确定的改动。
需要等卡空下来重测。

### 41.2 代码级确定的发现（不依赖计时）

**（1）Python 的 int8 快路是 CUTLASS，不是 cuBLAS。**
`comfy_kitchen/backends/cuda/__init__.py` 里 `int8_linear` 的通用路径走
`_C.cutlass_int8_dequant`（融合反量化 epilogue），M=1/2 另有 GEMV 专用核。
cuBLAS 的 int8 在 4090 上只有 ~165 TOPS（§39.4），cuBLASLt 更差；
CUTLASS 才能到 265–374 TOPS。这决定了自研 kernel 的目标值。

**（2）`sol_attn` 的开销结构**（`LCAT_SOL_PROF=1` 拆出来的）：
`pool+route` → `pack`（K/V 转 bf16）→ `fa2`（块稀疏注意力）。
`LCAT_SOL_PROBE=1` 显示 **exact 块只占 15–17%**，即路由本身是对的、
确实只算了一小部分块。

**（3）路由 kernel 的访存是 8 倍放大（已修，`5945382`）。**
`sol_route_kernel` 原本让每个线程负责一个 key block，再串行走 128 个维度：

    const float *kcp = kc + sol_bidx(n, h, 0, H);
    for (int d = 0; d < SOL_D; ++d) dot += sqc[d] * (kcp[d] - skmean[d]);

相邻 lane 相距 128 个 float，每次 4 字节读都落进独立的 32 字节 sector，
放大 8 倍；而 `kc` 总共只有 9.6 MB，本来就该在 L2 里。
改成"一个 warp 负责一个 key block、点积按 lane 切分"（`d = lane, lane+32, ...`）
之后访存完全合并，归约从 128 步串行累加变成一次 shuffle 树。

**数值完全不变**：`lcat_l1_test` 的 dit sparse vs dense `max_diff`
改前改后都是 `6.480465e-01`，sol_attn 整套门禁通过。
所以这是一个纯收益改动，不需要靠计时来成立。

### 41.3 下一步（等卡空出来之后）

1. **重测**：`LCAT_SOL_PROF` / `LCAT_SOL_PROBE` 拿干净的 pool+route / pack / fa2 三段，
   再和 Python 的 `sol_attn` 全量 14.5 ms 对比（那个数也是被污染的，要重测）。
2. **fa2 段**：15–17% 的块稀疏下，bf16 FA2 的理论量级是几 TFLOP；
   若实测只有 36–78 TFLOPS，说明 tile 调度还有空间。
   最终目标是 INT8 QK^T/PV（Python 走的就是这条），但路由必须保持 F32 一致。
3. **GEMM 侧**：只有在自研 CUTLASS 级 kernel 能到 250+ TOPS 时才值得动
   （cuBLAS 165 TOPS 的那条路已经在 §39.4 关掉）。
   投影 + FFN 合计 108 ms/层，是 int8 能碰的最大一块。

### 41.4 顺带修好的两个仪表问题

- `LCAT_DIT_FINE` 下每个计时边界现在都 `lcat_cuda_dev_sync()`；
  不同步的话时间戳只量到 launch（第一版量出 "qkv 1.3 ms" 而真实值是 28 ms）。
- `other` 不再重复扣减 `attn`（`attn` 是 `self` 的子桶），之前每层都是负数。
- 测试台加 `DIT_SOL=1` / `DIT_SOL_AUG=<n>`：之前它**从来没开过 SOL**，
  而生产路径（mode "sol"）是开的，所以历史上的"每层 315 ms"是稠密注意力的数字。

---

## 42. M11d：Whisper 权重反量化搬到 GPU —— 每层 71.2 → 36.7 ms

### 42.1 §35.5 的待办，落地的这一项

§35.5 把 Whisper 剩下的 2.10 s 归给了「每次调用重新读权重」：1.26 GB 从
safetensors mmap 读出、**在主机上** int8→F32 反量化、再做 `[out,in]→[in,out]`
转置（19.66 M 元素/层），最后 78.6 MB/层 H2D。

`LCAT_WHISPER_PROF=1` 拆开确认了这个归因是对的：

    wh-prof layer  0  total 33.0  lin 12.3  attn 19.4  rest 1.3
    wh-prof layer  7  total 30.4  lin 10.8  attn 18.2  rest 1.4

其中 `lin` 就是那 67.6 ms 里除 GEMM 之外的部分。算术本身在主机上是
`(float)q * (scale * 0.0625)` 再做四趟蝴蝶，19.66 M 元素 × 约 3.4 ns。

### 42.2 改动

设备端**早就有**这个蝴蝶（`lcat_convrot_dequant_kernel`，M8i 起给 DiT 用），
缺的只是一个「输入是设备指针、输出写进调用方缓冲区」的入口 ——
已有的 `lcat_cuda_convrot_dequantize_device()` 收的是**主机**指针并自己上传。
所以新增：

| 接口 | 作用 |
|---|---|
| `lcat_cuda_convrot_dequantize_f32_into(q, scales, rows, cols, transpose, out)` | 设备 int8+scales → 设备 F32，无 malloc 无同步 |
| `lcat_st_read_convrot_raw(h, name, &q, &scales, &rows, &cols)` | 只读原始载荷与 scale 旁路，不反量化 |

`whisper_dev_weight()` 现在把 19.66 MB 的 int8 直接传上去、让 GPU 反量化、
然后立刻释放主机缓冲。`LCAT_WHISPER_WDEQ=0` 保留旧的主机路径做 A/B。

### 42.3 一个试过又退回的选择：CUBLAS_OP_T

第一版让设备反量化写**自然布局** `[out,in]`（写侧完全合并），GEMM 用
`CUBLAS_OP_T` 直接吃，省掉转置那一步。实测（`lcat_linear_nt_test`）：

    m=1500 k=1280  n=1280   bitdiff 0/1920000      max|d| 0.000e+00
    m=1500 k=1280  n=5120   bitdiff 7283219/7680000 max|d| 1.103e-06
    m=1500 k=5120  n=1280   bitdiff 1819221/1920000 max|d| 9.835e-07

**OP_T 与原 OP_N 路径不是逐位一致**（cuBLAS 对不同 trans 选不同的分块，
累加顺序不同），差 1.2e-6。这会把整个改动从「逐位一致」降级成「数值等价」，
只换来约 0.1 s。不值得，于是改成 `transpose=1`：设备反量化直接写出
`lcat_f32_transpose()` 当年在主机上产出的那块缓冲区，后面的
`cublasSgemm` 看到完全相同的操作数 → 全链逐位一致。

那个 OP_T 原语和它的测试已经删掉，结论留在本节。

### 42.4 度量（空载 GPU，int8_convrot checkpoint，32 层）

    LCAT_WHISPER_WDEQ=0   1 层 497/502 ms   32 层 2703/2757 ms
    LCAT_WHISPER_WDEQ=1   1 层 454/442 ms   32 层 1591/1579 ms
    每层斜率              71.2 ms  ->  36.7 ms
    编码本体              2.70 s   ->  1.59 s   (1.70×，每作业省 1.11 s)

### 42.5 数值：逐位一致

两条路径打印的 34 个张量逐行相同（`l31_out max 2.7911e-01 /
rms 6.4141e-04 / cos 0.999999992`，改前改后一模一样），门禁 ALL PASS，
余量 4.9×（tol 1.36 对 max 0.279）。

### 42.6 剩下的 36.7 ms 在哪

    attention 19.4   linears 11.0   rest 1.3

**注意力占 61%，而且不是算力受限，是延迟受限。** `LCAT_ATTN_TILE=2048` 大于
kv_seq(1500)，所以整个序列只有一个 tile：PV 那一步退化成每个线程一条
**1500 次依赖累加**的链，每次从全局读 V 且步长 6 KB：

    for (int jj = 0; jj < count; ++jj) a += tile_s[jj] * vb[(int64_t)jj * stride];

11.5 GFLOP 跑 19.4 ms = 0.7 TFLOPS。修法是把 V 分块搬到 shared（累加顺序
仍是 j 递增，可保持逐位一致），K 同理做转置合并访问；或者直接对齐 Python
用 F16 flash attention（Python 的 audio encoder 走 SDPA，本来就是 F16）。
这一项留到下一轮，本轮不掺进来。

---

## 43. M11e：M10d 的常驻上限 0.90 是生产环境的真实回归 —— 改回 0.60

### 43.1 怎么发现的

§42 落地后第一次跑端到端，作业在 `sample_segment` 里卡了 **25 分钟没出结果**，
而历史基线是 383 s。症状很有辨识度：

    utilization.gpu 100 %   memory.used 24058 / 24564 MB
    power.draw      100 W   clocks.sm   2715 MHz

SM 满占用、功耗只有 100 W（上限 450 W）、显存顶到 98% —— 这是
**WDDM 把显存换页到系统内存**的特征，不是算力问题。

### 43.2 定量：四个上限值的端到端对照

空载 GPU，`LCAT_DIT_WRES_PCT` 只改一个数，其余完全相同（480×832，125 帧，8 步）：

| WRES_PCT | 常驻层 | peak VRAM | 总时长 | 采样(两段) |
|---:|---:|---:|---:|---|
| 50 | 17 | 23718 MB | **362.0 s** | 131.6 + 150.2 |
| 60 | 20 | 23718 MB | 364.1 s | 131.5 + 154.5 |
| 75 | 31 | 24112 MB | 401.1 s | 152.2 + 170.8 |
| 90 | 45 | 24058 MB | >1500 s（换页） | — |

50% 与 60% 等价（差 2 s，在噪声内），75% 已经慢 37 s，90% 直接不可用。

### 43.3 为什么 §38 的 A/B 没发现

M10d 的 A/B 是在 `DIT_T=24 H=60 W=104`（35880+1560 token）上做的，
那个形状的整个 live set 在 48/48 常驻下也放得下 —— 所以它测到了
"避免 I8 重传"的收益（16.37→15.13 s），**但从来没走到悬崖边上**。
生产形状是 49920 token，非权重的活动集就有 ~17.4 GB，
留给 I8 常驻的空间是"总共减去它"，50–60% 就是全部可用区间。

教训：**资源上限类参数不能只在"装得下"的形状上 A/B**。
这次的判据应该是"峰值 VRAM 占卡的比例"，而不是单次前向时间。

### 43.4 改动

`dev_resident_plan()` 里 `frac` 0.90 → 0.60，注释里把上面这张表和
"为什么 M10d 的推理对那个形状成立、对生产形状不成立"写清楚。
`LCAT_DIT_WRES_PCT` 仍然可以覆盖（1..90）。

### 43.5 顺带的收获

改回之后端到端 **383.4 s → 362.0 s（-21.4 s）**，其中：
- Whisper 编码 7 s → 5 s（§42，编码本体 2.70 → 1.59 s）
- 其余来自 M10b（VAE im2col）/ M10c（head 设备链）在本形状上的累积

峰值显存 23718 MB，与基线一致 —— 没有用显存换时间。

---

## 44. M11e-2：§41 的"8 倍访存放大"判断是错的，M11c 已撤销

### 44.1 怎么发现的

端到端跑完后对比产物 md5：

    M10a 基线（net-cold-warm，两次）      cca4947ddfade8aa630ac1ca344290dc
    M11d 之后（50% / 60% / prof 三次）    84e4518d0d1afa049e5a979013ec1354

三次不同配置的产物**彼此一致**（确定性没问题），但和基线不同。
也就是说 M10a 之后有一处**真实的数值改动**，而当时每一处都声称"逐位一致"。

逐项排查，唯一嫌疑是 §41 的 `sol_route_kernel`：它把点积从

    for (int d = 0; d < SOL_D; ++d) dot += sqc[d] * (kcp[d] - skmean[d]);

改成了"一个 warp 一个 key block、点积按 lane 切分 + shuffle 归约"。
**累加顺序变了**，`dot` 的最后几位就变了，阈值附近的块会翻转
`exact[e] = (s > t)`，稀疏模式随之改变，输出必然不同。

### 44.2 而且原来的性能前提本身是错的

§41 说"相邻 lane 相距 128 个 float，每次 4 字节读落进独立 32 字节 sector，
放大 8 倍"。这个推理漏了一点：**同一个线程是连续读 128 个 float 的**，
第 d+1 次访问落在第 d 次刚取回的同一个 sector 里，L1 直接命中。
所以唯一被取回的字节数并没有放大 8 倍，只是**每一条指令的事务数**从 4 变成 32。
结论：这条改动既没有它所声称的收益，又破坏了数值一致性。

（§41.3 里"`max_diff_vs_dense` 改前改后都是 6.480465e-01，所以逐位一致"
这个证据也不成立：那个测试的输入里没有块落在阈值附近，
所以它能通过并不能证明生产路径上的选块不变。**单个聚合指标不能当作逐位一致的证据。**）

### 44.3 处理

`git apply -R` 把 5945382 的 kernel 改动整段撤回，`lcat_l1_test` 仍是
`max_diff_vs_dense = 6.480465e-01`，端到端产物 md5 回到
`cca4947ddfade8aa630ac1ca344290dc` —— 与 M10a 基线逐字节相同。

`DIT_SOL_AUG`（测试台 token_aug 可覆盖）保留，那部分没有数值影响。

### 44.4 教训

1. **"逐位一致"必须用产物哈希或全张量 diff 证明**，不能用单个 max/rms 聚合值。
2. 做性能归因时，"每指令事务数"和"实际取回字节数"要分开算；
   线程内连续访问会复用 sector，不能按 lane 间距直接推放大倍数。

---

## 45. M11f：路由点积走 shared 中转 —— 逐位一致，端到端 419.0 → 386 s

### 45.1 目标

§44 撤销 M11c 之后，`sol_route_kernel` 回到"一个线程一个 key block、
串行累加 128 个 float"。这个写法的**字节数**没有放大（线程内连续读复用
sector），但**每一条 warp 指令的事务数**是 32 而不是 4：固定 d 时 32 个
lane 相距 512 字节。

### 45.2 做法

只改访存，不改算术：

- 每次把 `SOL_KC_GROUP = 32` 个 key block 的整行 `float4` 合并搬到 shared，
  搬运是 coalesced 的；
- 搬完之后仍然**一个线程算一个 key block**，`for (d = 0; d < 128; ++d)`
  的累加顺序和参考完全一致，所以 `colmean` 与 `exact` 位图逐位相同；
- 行内 padding 到 132 float（528 字节）：`float4` 对齐保持，同时把行起点
  摊到 4 个 bank 上，避免 32 个线程塌到同一个 bank。

M11c 的错误是"把点积按 lane 切分 + shuffle 归约"，那会改累加顺序；
M11f 的错误前提是"每指令事务数就是放大倍数"，但正确的前提（事务数确实
从 4 涨到 32）不影响能不能用 shared 中转把它修掉 —— 修掉之后
`colmean` 的写回也变成 coalesced 的。

### 45.3 度量（空载 RTX 4090，480×832，mode=sol，48 层，单次）

    tag                     数值路径              md5                               端到端
    m11e-route-revert       串行（§44 撤销后）   cca4947ddfade8aa630ac1ca344290dc  419.0 s
    m11f-route-shared       shared 中转          cca4947ddfade8aa630ac1ca344290dc  381.2 s
    m11f-route-shared-r2    shared 中转（复现）  cca4947ddfade8aa630ac1ca344290dc  390.8 s

两次复现差 9.6 s（2.5%），常驻层数一样（20/48 → 22/48），所以是磁盘/页缓存
的run-to-run 噪声，不是配置差异。取两次均值 386 s，相对串行版省 **33 s（8%）**，
md5 三次全等。

作为对照，被撤销的 M11c（warp 归约）是 364.1 s，md5 `84e4518d…` ——
它更快但数值不同，不能收。M11f 在保持逐位一致的前提下拿回了其中约 2/3。

### 45.4 教训

性能前提错了不等于优化方向错了。§41 把"每指令事务数"当成了"字节放大"，
结论（要修）是对的，论证（为什么）是错的；§44 撤销时把两者一起否掉了。
重新分开看之后，只保留"用 shared 中转消除事务数放大、但不碰累加顺序"
这一半，收益和一致性就同时拿到了。

---

## 46. M11g：单层账本的读法修正，以及 int8 GEMM 的重新评估

### 46.1 之前的单层数字为什么互相矛盾

`lcat_dit_full_test` 报 326 ms/层，端到端稳态只有 266 ms/层。差 60 ms
不是噪声，是**测试台不走 cond 缓存**：`cond` 桶在生产里第 2 步起就是 0
（cond K/V 已缓存），在测试台每次前向都重新算一遍，正好 66 ms/层。

修正后的生产账（35880+1560 token，20/48 层常驻）：

    桶              ms/层   占比
    self（SOL）       92     35%   qkv 28.3 / rms+rope 7.4 / oproj 9.2 / attn 45-49
    ffn               70     27%
    weights           37     14%   H2D 24.6 + 反量化 kernel
    other             29     11%   未归因
    cross             25     10%
    mod                5      2%
    ------------------------------
    合计             266

### 46.2 权重流送拆开：24.6 ms 是 PCIe，不是 kernel

`lcat_wdeq_bench` 加了 C/D 两条路径（只 H2D / 只 kernel）：

    path B（H2D + kernel）   29.7 ms/层
    path C（只 H2D）         24.6 ms/层   269.5 MB → 10.9 GB/s
    path D（只 kernel 发射）  0.1 ms/层

所以"37 ms/层反量化"里 2/3 是 pageable `cudaMemcpy`。之前把它当成
kernel 慢，方向就错了 —— 要修的是传输（pinned + 预取），不是 butterfly。

### 46.3 int8 GEMM 的账要重算

§39.4 的结论"cuBLAS int8 只有 162 TOPS，不如 bf16 的 150 TFLOPS"里，
162 TOPS 是 **49%** 而不是 2.5%：4090 的 660 TOPS 是带稀疏的，
dense int8 峰值是 330 TOPS。也就是说 int8 的天花板是 bf16 的 2 倍，
cuBLAS 只拿到一半。生产形状上 bf16 已经跑到 127 TFLOPS（77% 峰值），
所以自研 int8 kernel 若能到 220-250 TOPS，投影类算子还能再快 1.7-1.9 倍。

顺带：ConvRot 的权重布局是 `[n,k]`（k 连续），正好是 mma 需要的
TN 形式，自研 kernel 不需要 cuBLAS 那条 `i8_transpose_into`。

（§46.3 的实测见后续小节。）

### 46.4 实测：自研 int8 MMA 到 280-327 TOPS，且与 cuBLAS 逐位相同

`lcat_cuda_dev_gemm_i8_mma`（`build-cuda/bin/lcat_i8mm_test.exe`，空载）：

    m=35880  k=4096   n=4096    cuBLAS 133.5 TOPS   mma 280.2 TOPS   2.10x
    m=35880  k=4096   n=11008   cuBLAS 170.2 TOPS   mma 282.1 TOPS   1.66x
    m=35880  k=11008  n=4096    cuBLAS 181.4 TOPS   mma 326.5 TOPS   1.80x

327/330 = 99% dense 峰值。整数累加是精确的，所以和 cuBLAS 的比对是**相等**
而不是容差：三形状 0/2097152、0/5636096、0/2097152 个 int32 不同。

实现要点：
- ConvRot 权重是 `[n,k]`、k 连续，正好是 `mma` 需要的 TN 形式，
  cuBLAS 那条 `i8_transpose_into` 也不再需要；
- 128×128 block，BK=64，8 warp 4×2（warp tile 32×64），两级 cp.async；
- shared 行距 64 → **80** 字节：cp.async 的目标必须 16 字节对齐（68 会
  直接 `misaligned address`），而 80 同时把 A fragment 的 8 个行组 × 4 个
  列组映到 32 个 bank 上各一次，fragment 读完全无冲突；
- `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32` —— 注意类型
  串是四个限定符 `s32.s8.s8.s32`，写成 `s8.s8.s32` ptxas 会报
  "Unexpected instruction types"，而且**所有架构都报**，不是 arch 问题。

### 46.5 接入 DiT 的账（下一步）

按上面的实测换算到单层：

    桶          bf16 现状    int8 预期    依据
    qkv           28.3        ~12.9       3 x 1.20 TFLOP @ 280 TOPS
    oproj          9.2         ~4.3
    ffn           70.6        ~32.9       3.24+3.24+3.24 TFLOP
    cross q/o      ~17         ~8.6
    rotquant         0         ~5          激活读 0.59-1.58 GB/次
    --------------------------------------------
    合计          133         ~64

单层 266 → ~197 ms，前向 12.8 → ~9.5 s，作业 362 → ~270 s（-25%）。

而且这还顺带解决两件事：
1. 权重不必再反量化成 bf16，`devdeq` 那 12 ms/层消失；
2. 常驻预算从"每层 270 MB int8 + 每次反量化"变成"每层 270 MB int8
   直接用"，同显存能常驻的层数翻倍，流送的 24.6 ms/层也一起掉。

**为什么这一轮没直接接进去**：现在 `lcat_dev_weights` 的 15 个槽全是 bf16，
residency / 流送 / 三个设备链都按 bf16 布局写死。只接 FFN 会让每层多出
一份 int8 副本（270 MB），常驻层数反而从 20 掉到 12 —— 必须 11 个矩阵一起
换成 int8 才划算，那是一次跨 `devw`、`dev_resident`、`dev_wpool`、
`self_attn_dev`、`cross_attn_dev`、`ffn_dev_run_normed` 的改动，得单独一轮
做，并且用产物比对（而不是 md5，因为数值会变）来验收。

验收口径也要换：int8 激活量化会改变输出，**不能再用 mp4 md5 当门禁**。
替代门禁是两层：
1. 单元级：int8 linear 对 f32 参考 cos ≥ 0.9999（M11a 实测 0.99996）；
2. 端到端：对 Python 参考输出的逐帧 PSNR/SSIM，而不是对自己的 bf16 产物。
   注意 Python 的 DiT 本来就是 W8A8，所以这一步是**更接近**参考而不是偏离。

## 47. int8 接入后的真实账本（M11h 验收）

### 47.1 两个被推翻的读数

M11h 接入后第一次剖析读出「qkv 42.1 ms（bf16 是 28.3）」「attn 45 → 68」，
一度以为 int8 在 qkv 上反而变慢。两个都是计量假象：

**qkv 42.1 是首帧冷启动。** `lcat_dit_full_test` 一次运行会跑 4 个前向阶段
（填 cond 缓存 / int8 缓存 / int4 缓存 / 复算），第一个阶段的第 0 层是
`qkv 172.8 / 185.9 ms`（首次触碰权重与页），同阶段第 1-3 层是 `42.2`，
而**后续阶段的稳态是 19.3**。拿第一阶段的数当稳态，就得到 42.1。

**attn 45 → 68 是稠密层与稀疏层混看。** SOL 的 `dense_blocks = "0,1,46,47"`，
所以 `attn` 只有两个值：稠密层 146 ms、稀疏层 45-46 ms，**与 bf16/int8 无关**
（int8 不碰注意力，它跑的是 f32）。同一个 run 里既有 146 也有 45，取到哪个
取决于看的是哪一层。

教训与前几轮一致：剖析读数必须先确认「第几层 / 第几个前向阶段」，
否则 2× 的差异可以完全由阶段不同造成。

### 47.2 稳态逐桶对照

`DIT_T=24 DIT_H=60 DIT_W=104`（35880+1560 token）、`DIT_SOL=1`、
`LCAT_DIT_WRES_PCT=60`、4 层，取最后一个前向阶段的第 1-3 层：

| 桶 | bf16 | int8 | 变化 |
|---|---|---|---|
| qkv | 28.3 | **19.3** | −32% |
| oproj | 9.2 | **6.1** | −34% |
| cross q/k/v/o | 25.3 | **19.1** | −24% |
| ffn（常驻层） | 70.5 | **55.7** | −21% |
| ffn（流送层，含 H2D） | 128.4 | **111.8** | −13% |
| rms+rope | 7.4 | 7.4 | 持平 |
| attn 稠密（0/1/46/47） | 146.2 | 147.2 | 持平 |
| attn 稀疏 | 45.8 | 45.2 | 持平 |
| mod | 6.2 | 6.2 | 持平 |
| cond | 67 | 66 | 持平 |
| 输出 rms | 18535.402374 | 18535.259665 | 相对差 7.7e-6 |

四个 GEMM 桶全线变快，没有任何一桶变慢。§46 的预期是 qkv ~12.9，
实测 19.3 —— 差在 §46 只算了 GEMM，而这一桶还含 layernorm + affine +
三次 `scale_i32`，以及 `dev_xs` 之外的同步开销。

### 47.3 linear 的分解（`lcat_i8mm_test`，空载）

| 形状 (m=35880) | GEMM | rotquant | scale_i32 | 三者合计 | 分项之和 |
|---|---|---|---|---|---|
| k=4096 n=4096 | 4.29 | 0.81 | 1.28 | 6.09 | 6.37 |
| k=4096 n=11008 | 10.92 | 0.80 | 3.42 | 15.12 | 15.14 |
| k=11008 n=4096 | 9.91 | 2.14 | 1.28 | 13.29 | 13.32 |

`rotquant` 与 `scale_i32` 都跑在 **920 GB/s**，已经是这张卡的纯带宽上限
（读 f32 + 写 int8，读 int32 + 写 f32，都是无复用流式），没有优化空间。
GEMM 之外的开销不是"浪费"，是绕不开的 4 字节搬运。

所以 qkv 的 3 × 6.09 = 18.3 与实测 19.3 吻合，**int8 路径没有隐藏成本**。

### 47.4 测试台的一个坑

`lcat_i8mm_test` 第一次加 rotquant/scale_i32 计时时段错误，原因是把
`lcat_cuda_dev_alloc` 返回的**设备指针**当主机数组直接写：

```c
float *d_x = lcat_cuda_dev_alloc((size_t)m * k);
for (size_t i = 0; i < m * k; ++i) d_x[i] = 0.01f;   /* segfault */
```

必须走 `lcat_cuda_dev_upload` 经主机暂存。这类错误在 CUDA 上不报编译
警告（类型都是 `float *`），只在运行时炸。

### 47.5 音频四个矩阵（M11h 收尾）

音频块是最后一块 bf16 保留地。`lcat_dit_audio_dev_w` 增加
`q_w8/kv_w8/proj_w8/mod_w8` + 四组 scale，`ads_linear()` 按哪一对非空分派。
四个形状的 k 分别是 4096 / 768 / 4096 / 512，都是 256 的倍数，
Hadamard 分组与 `I8MM_BK=64` 都满足。

复用 `xcast` 当 int8 暂存：bf16 需要 rows*k*2 字节，int8 只要一半，一次分配
两用；int32 累加器仍别名 f32 输出。

以 f32 主机参考为基准（`lcat_audio_test`）：

| 权重路径 | cos | dev_rms | host_rms |
|---|---|---|---|
| bf16 | 0.999999445 | 0.01387 | 0.01387 |
| int8 | 0.999995051 | 0.01386 | 0.01387 |

顺带修了测试台的一个隐患：`lcat_dit_audio_dev_w aw;` 从来没清零，
结构体加了指针成员之后，那四个新字段会被当成有效指针读。

### 47.6 bf16 vs int8 的全张量一致性

`DIT_T=24 H=60 W=104`、`DIT_SOL=1`、8 层、同一输入，把两路的最终
噪声预测落盘比对（`LCAT_DIT_DUMP`，2396160 个 f32）：

| 指标 | 值 |
|---|---|
| bf16 rms | 11.488122 |
| int8 rms | 11.488230 |
| max abs diff | 2.900524 |
| rms diff | 0.550824 |
| **相对 rms** | **4.80e-02** |
| cosine | 0.998854816 |
| p99 abs diff | 1.446894 |

**4.8% 不是 bug，是激活量化的真实误差。** 逐行 `rowmax/127` 量化，
若一行 rms 为 σ、峰值约 3σ，量化噪声 std ≈ 3σ/440 ≈ 0.68%σ；
一层约 4 个 GEMM，8 层约 32 次累加，随机游走 √32 × 0.68% ≈ 3.8%，
与实测 4.8% 同量级。单层 GEMM 级 cos 是 0.99996（M11a），
放大来自深度而非某一处实现。

结论：**这个差异是 W8A8 方案的固有代价，不是接线错误。** 而且 Python 参考
本身就是 W8A8（`comfy_kitchen.int8_linear`），所以 bf16 才可能是偏离参考的
那一路 —— 判定要看对参考的 PSNR/SSIM，不能看 bf16 vs int8。

## 48. int8 端到端：核心更快，但被 LoRA 吃掉

### 48.1 三个前向的实测

`lcat_e2e_run`（新加的无头跑批工具，走 `lcatrt_generate` 公共 ABI）跑同一份
输入（`face.jpg` + `audio_5s.wav`，seed 42，480×832，mode sol，8 步），
取 `dit-prof head` 的稳态单次前向：

| 配置 | 稳态前向 | 全作业 |
|---|---|---|
| bf16（LoRA 已 fold） | **12.88 s** | — |
| int8 + 逐块 LoRA delta | 14.34 s | 387.1 s |
| int8 + `LCAT_DIT_NOLORA=1` | **10.65 s** | 328.3 s |

三个数放一起，结论很硬：

1. **int8 的 DiT 核心确实更快：10.65 vs 12.88 s = 1.21×。** 这与 §47.2
   的逐桶账本一致（qkv −32%、oproj −34%、cross −24%、ffn −21%）。
2. **但 int8 下 LoRA 无法 fold，逐块 delta 吃掉 3.69 s/前向（77 ms/层）。**
   14.34 − 10.65 = 3.69 s，把 1.21× 的优势全部赔掉，净值反而慢 11%。

`lora-stat delta calls 18432 fold calls 0` 就是这个状态的直接证据；
bf16 那一路是 `fold calls 48`、delta 为 0。

### 48.2 为什么 int8 不能复用 bf16 的 fold

`lora_fold_impl` 是拿 beta=1 的 bf16 GEMM 直接写进 bf16 权重槽。
int8 路径根本没有 bf16 槽（`devw->w1/w2/...` 全 NULL），fold 无处落地，
所以 `folded == 0`，`dev_lora` 必须保留 —— 这是 §46 里那个静默丢 adapter
bug 的修复所保护的路径。

要真正拿到 1.21×，必须给 int8 做一套自己的 fold：

```
q'[n,j] = round( (q[n,j]*ws[n] + (up[n,:] · down[:,j])) / ws'[n] )
ws'[n]  = max_j | q[n,j]*ws[n] + (up@down)[n,j] | / 127
```

`up@down` 是一个 `[out,rank] × [rank,in]` 的 f32 GEMM，rank 通常只有 4，
一次就够；真正的成本是逐行求 max 再重量化，约 100 MB/矩阵的流量。
关键点：**adapter 在整次作业里是常量，所以这只需要在常驻/首次装载时做一次，
不是每前向做一次** —— 一次性代价 ~1.2 ms/层，折合 58 ms/作业，可以忽略。

这一轮没做，因为它是「新增一个重量化 kernel + 一次性 fold 缓存」的独立改动，
且会引入第二层量化误差（fold 后再量化一次），需要单独度量与验收。

### 48.3 一致性验证的结果与它的局限

对 Python 参考（`ref-m11h`，173 帧 6.92 s）取前 125 帧与本地产物比对：

| 产物 | PSNR y | PSNR avg | SSIM y | SSIM all |
|---|---|---|---|---|
| bf16 | 14.688 | 16.389 | 0.4873 | 0.6225 |
| int8 | **14.824** | **16.527** | **0.4923** | **0.6276** |

方向上 int8 在四个指标上**全部略优于 bf16**，与「Python 参考本身是 W8A8、
所以 int8 更接近它」的预期一致。

但绝对值很低（PSNR 14.7 dB、SSIM 0.49），说明**这个指标在端到端层面
没有判别力**：本地产物 125 帧、参考 173 帧，分段续写策略不同，首帧处理不同，
这些结构性差异远大于 int8 与 bf16 的数值差异。所以 §46 提的
「逐帧 PSNR/SSIM 对参考」不能当 int8 的门禁。

**真正的门禁只能是张量级**，也就是 §47.6 那组数：相对 rms 4.8%、cos 0.99885，
叠加单层 GEMM 级 cos 0.99996（M11a）。端到端 PSNR 只能作为「没有崩坏」的旁证。

### 48.4 现状与建议

`LCAT_DIT_I8` 默认关闭，所以现在的默认路径没有任何回归。
但 int8 也还没有拿到它应有的收益。下一步只有一件事值得做：
**int8 的一次性 LoRA fold**（§48.2），做完 int8 前向应该是 10.65 s 量级，
对 bf16 的 12.88 s 是 1.21×，作业 387 → ~330 s。

在那之前，int8 不应设成默认。

## 49. int8 的一次性 LoRA fold（M11i）

### 49.1 为什么必须做

§48 的结论是 int8 核心快 1.21×，但 fold 不了 LoRA，逐块 delta 吃掉 3.69 s/前向。
`lora_fold_impl` 把 delta 写进 bf16 权重槽，而 W8A8 路径根本没有 bf16 槽。

### 49.2 ConvRot 的权重不是 `q*sc`

第一版内核直接按 `v[j] = q[j]*sc + alpha*d[j]` 写，单元测试立刻打脸：
**连基线反量化都不对**（max |d| 0.626）。`lcat_dequant_run` 的真相是

```
dst[i] = q[i] * (sc[row] * 0.0625);   /* 1/16 折进 scale */
lcat_convrot_hadamard_256(dst + g);   /* 每个 256 组一次未归一化蝶形 */
```

即存的是 `H_norm(q*sc)`，不是 `q*sc`。H_norm 是正交对称的 Sylvester-Hadamard
（`H^T = H`，且 `H² = I`），所以折叠的代数很短：

```
W'     = W + alpha*d
q'*sc' = H^T W' = q*sc + H^T(alpha*d) = q*sc + H_norm(alpha*d)
```

delta 必须过一遍同一个蝶形。这一步没做，误差是 100% 级别的（cos 0.06）。

### 49.3 rank 是 128，不是 4

第一版内核按"rank 很小"设计，逐行重算 delta，并用 `r <= 64` 做守卫。
实际 checkpoint 是 `loras/dmd_lora_rank128` 与 `opsd_lora_rank128` ——
**rank = 128**，所有 fold 全部被守卫拒绝，日志只有 `(0/10)`，
而 delta 计数一个没少。r=128 下逐行重算的代价也站不住：
`down` 是 r*k 的矩阵，每行重读一遍，L2 流量 = n × 2 × r × k × 4 B，
4096² 的矩阵就是 17 GB，约 3.4 ms/矩阵。

### 49.4 最终方案：反量化 → f32 GEMM → 重量化，分块

```
chunk 512 行
  dequant_f32_into(q+off, sc+off, rows, k, 0, W)   /* W = 有效权重 */
  linear(up+off, rows, r, down, k, NULL, D)         /* D = up@down */
  scale_add(W, D, alpha, rows*k)                    /* W += alpha*D */
  requant_kernel(W, q+off, sc+off, rows, k)         /* 逆旋转 + 逐行求 max + 取整 */
```

分块是为了压住暂存：最宽的矩阵 k=11008，整块 [n,k] f32 双缓冲要 360 MB，
而这台卡已经在 60% 权重常驻上跑。512 行把这一对压到 45 MB。

`lcat_cuda_dev_lora_fold_bf16` 不能复用：它折的是 bf16 权重槽的 `[in,out]`
布局，而 ConvRot 载荷是 `[n,k]`。给反了方向，误差 0.27（cos 0.96）。

单元测试（`lcat_fold_i8_test`，n=512 k=1024 r=8）：

| 检查 | 结果 |
|---|---|
| 反量化基线 vs 主机参考 | **max abs diff = 0（逐位相同）** |
| fold 后 vs f32 参考 | rel rms 4.77e-3，cos 0.999988626 |
| 一次全新 int8 量化约 | 1.4e-2 rel rms |

fold 的误差比"重新量化一遍"还小 3 倍，因为 delta 改变了行 max，
新旧两次量化误差部分抵消。注意 **max abs 不能用半 LSB 做门禁**：
残差在旋转域里，半 LSB 的分量经 H_norm 反变换后会叠加成 256 项。

### 49.5 端到端结果

同一输入、48 层、8 步、sol 模式，稳态单次前向：

| 配置 | 前向 | 全作业 |
|---|---|---|
| bf16（fold 进 bf16） | 12.88 s | — |
| int8 + 逐块 delta | 14.34 s | 387.1 s |
| int8 + `NOLORA` | 10.65 s | 328.3 s |
| **int8 + int8 fold** | **10.92–11.08 s** | **336.2 s** |

fold 只花 0.27–0.43 s/前向（流送层每次 H2D 后都要重折，常驻层只折一次）。
相对 bf16 是 **1.17×**，相对"int8 + delta"是 **1.31×**。

日志证据：`dit-lorafold-i8 layer N (10/10)`，768 个层-前向全部满折。

### 49.6 代价：多一次量化

| 对比 | PSNR y | SSIM all |
|---|---|---|
| bf16 vs int8(delta) | 38.34 | — |
| bf16 vs int8(fold) | **31.10** | 0.952 |

fold 版本比 delta 版本离 bf16 更远 7 dB。这是 fold 的固有代价：
delta 路径只在 checkpoint 的 int8 上叠加 f32 增量，fold 路径则把
`W + alpha*d` **重新量化**一次。对 DMD/OSPD 这种大幅修改权重的 bypass
adapter，第二次量化的损失不可忽略。

所以 int8 现在有三档，取舍明确：

- **bf16**：保真基线，12.88 s/前向
- **int8 + fold**（`LCAT_DIT_I8=1`）：10.92 s，快 1.17×，多一次重量化
- **int8 + delta**（`LCAT_DIT_I8=1 LCAT_DIT_LORAFOLD=0`）：14.34 s，比 bf16 还慢

`LCAT_DIT_I8` 仍然默认关闭：1.17× 是真的，但它换来的是权重精度的一档下降，
这属于需要产品侧决定的取舍，不该由默认值替用户决定。

---

## 50. P0 落地：VAE Encoder 设备化、RoPE 压缩、LoRA 常驻、UMT5 缓存

依据 `docs/PERF_GAP_DEEP_ANALYSIS.md` 的 P0 清单，本轮只做组件级改造与
功能正确性验证（GPU 被其它任务占用 5.9 GB，未做定量计时；端到端成绩待空载
后补测）。

### 50.1 VAE Encoder 整链设备化（P0-1）

`lcat_vae_encoder.c` 之前只有 conv/norm/attention 三个算子走 GPU，而且每次
调用都要 Host→Pinned→Device→Sync→Device→Host 往返；13 帧 overlap 的
`vae_encode_prev` 因此搬运约 84 GB 激活。现在：

- 权重（含 gamma/bias）在 `lcat_wan21_vae_encoder_load` 时一次性上传，
  `enc_conv`/`enc_resblock`/`enc_attn` 各带一份 `d_*` 指针；
- 激活（`enc_act`）、feat_cache（`enc_slot`）、时间维拼接、deferred 帧、
  latent 累积全部常驻显存，算子直接走 `lcat_cuda_vae_*_dev`；
- 新增 `lcat_cuda_vae_pad_hw_dev`：`ZeroPad2d((0,1,0,1))` 的右/下补零在
  device 上完成，不再把 [96,T,H,W] 拉回主机；
- 每段只剩两次 PCIe：输入 RGB 上传、输出 latent 下载。

`LCAT_VAE_CPU=1` 仍走原来的主机参考路径，两条路径都通过测试。

**门禁**：`lcat_vae_encoder_test` 三个用例 cosine 0.9999992~0.9999998，
但 `t13_h32_w32` 的 max abs 4.82e-3 仍超过测试里 2e-3 的门限。这是**改造前
就存在**的：M9j 把 `vae_conv3d_sgemm_dev` 默认切到 bf16 之后，同一用例在
原始代码上实测 max abs 4.47e-3（同样 FAIL）。设备化只把主机端的 silu/add
换成了 GPU 版本，误差量级不变。若需要恢复 2e-3，可用
`LCAT_VAE_CONV_BF16=0`（实测 max 5.06e-4）。

### 50.2 RoPE 表 32× 压缩（P0-2 前半）

`build_rope` 原来按 `[tokens, 4096]` 存 cos/sin，把同一份 128 维旋转在 32 个
head 上重复了 32 份，单段 32k token 时占 1.58 GB 显存 + 1.58 GB 主机内存。
现在表是 `[tokens, 128]`（49 MB），kernel 增加 `head_dim`/`heads` 两个参数，
按 `(row / heads) * head_dim + pair*2` 取角度：

- 设备链（`lcat_cuda_dev_apply_rope_heads`）：q 是 `[tokens, 4096]` 扁平视图，
  传 `heads=1, head_dim=128`；
- 主机链（`lcat_cuda_apply_rope_heads_f32`）：q 是 `[tokens, 32, 128]`，
  传 `heads=32, head_dim=128`；
- 旧的 `lcat_cuda_apply_rope_f32` / `lcat_cuda_dev_apply_rope` 保持
  "每行一份"语义不变，音频 1-D RoPE 等调用方零改动（这一点踩过一次坑：
  直接改旧函数的语义会让 `lcat_audio_test` 的 dev/host 对比从 cos 0.999999
  掉到 0.998）。

**验证**：`lcat_dit_align_test` 设备链输出与改造前**逐位一致**
（max 1.431198e-01、cos 0.999990437，与基线完全相同）；`LCAT_DIT_DEV=0`
主机链 cos 0.999991013 通过；`lcat_audio_test` / `lcat_dit_test` 通过。
显存侧回收约 1.5 GB，`dit_act_peak_estimate` 的 d_pe_cond 项同步修正。

### 50.3 LoRA：整 adapter 常驻 + 停止常驻层原地折叠（P0-3）

- `g_lora_gpu_cache` 从"只缓存 1 层"改成 `[48 层][10 模块]`，切换 layer 不再
  释放/重传 ~25 MB。一个 adapter 全量常驻约 1.1 GB，切换 DMD↔OPSD 时整体
  释放重传（每段一次）。
- 修掉 M11i 的原地双折 Bug：常驻 int8 权重跨过 DMD→OPSD 切换后仍带着上一个
  adapter，旧代码清空 `fold_mask` 后再折一次，得到 `W + DMD + OPSD`。现在
  **常驻层一律不原地折叠**，改走无损的 bf16 bypass delta；只有每次前向都会
  从 checkpoint 重新上传的流送层才折叠（折叠对象永远是原始权重）。
  每层仍然保持"全折或全不折"的原子性，`fold_mask`/`fold_adapter` 两个字段
  随之删除。

**验证**：`lcat_fold_i8_test` ALL PASS（fold vs f32 参考 cos 0.9999886）；
`lcat_dit_align_test` 在 bf16 / `LCAT_DIT_I8=1` 两条路径上、带
`H6_LORA=dmd` 时都能跑通（LoRA 打开后输出 rms 14.35 vs 关闭 14.13，说明
adapter 确实生效），int8+delta 的 cos 0.99943 与 bf16 的 0.99983 同一量级，
不再出现 §49.6 的 7 dB 塌陷。

### 50.4 UMT5 prompt embedding 进程级缓存（P0-4 前半）

`gen_longcat` 每次生成都重跑 UMT5-XXL（6~10 s）。现在按
`(model_path, prompt, max_len)` 缓存最后一份 `[max_len, 4096]` F32 embedding
（约 8 MB 主机内存），命中时直接拷贝。token id / mask 在本文件里只写不读，
所以可以整段跳过编码。

### 50.5 本轮未做（与文档评估不一致或风险过高）

- **Whisper 换 FP16/bf16 Tensor Core**：代码里已有过尝试记录——bf16 权重会把
  门禁的 max abs 推到 2.58（容差 1.36），所以 M10 之后刻意保留 F32 device
  GEMM。要提速需要另找精度补偿手段，不能简单切 bf16。
- **UMT5 整链设备化**：涉及 24 层逐层 host 乒乓的重写，收益 6~10 s，建议在
  P1 与 BF16 激活一起做。
- **`self_attn_dev` 的缓冲复用 / 去掉 `d_qpad`+`d_sol`**：可再省 ~6 GB 显存和
  ~2.5 GB/层 HBM 拷贝，但需要改 `sol_attn` 的 `q_offset` 接口，风险高于本轮
  其它项，留到 P1 与 BF16 激活一起做。（已提前在 §51 完成。）
- **VAE Decoder cuDNN 9 路线**：P1-3。

### 50.6 待补测

GPU 空载后需要补：`rep1/rep2` 端到端耗时与 `peak_gpu_mem_mb`，重点看
(1) `vae_encode_prev` 是否从 22~29 s 掉到 1~1.5 s；(2) 常驻层数是否因
RoPE 省下的 1.5 GB 提高；(3) LoRA 常驻后 bf16 delta 是否回到 ~0.3 s/前向。

> **显存提示**：设备化后 encoder 的峰值激活是 FP32（13 帧 480×832 时
> resblock 同时持有 hidden/main/shortcut 三个全分辨率缓冲，约 8 GB）。
> DiT 缓存在每段结束已释放，正常情况下放得下；若在低显存机器上遇到 OOM，
> `LCAT_VAE_CPU=1` 可回到原来的主机路径（慢但只吃内存）。把 encoder 激活
> 降到 BF16 是 P1 的自然延伸，可直接砍一半。

## 51. P0 补：`self_attn_dev` 缓冲复用与 Sol-Attn 去 pad

§50.5 把「去掉 `d_qpad`+`d_sol`」列为留待 P1 的项。这一项其实不需要等 BF16
激活，只要给 Sol-Attn 的 device 入口加一个 `off` 参数就能做，本轮补上；顺手
把 self 链的缓冲从 7 个行宽降到 3 个。

### 51.1 self 链 7 → 3 个行宽缓冲

之前 `self_attn_dev` 同时持有 `x, nm, q, k, v, att, o` 七个 `[rows, 4096]`
F32 缓冲。实际上：

- `nm` 在 Q/K/V 投影和 LoRA delta 读完之后就死了，`att` 可以直接落在它上面；
- `q` 在注意力 kernel 读完之后就死了，`o`（o-projection 输出）可以直接落在它上面；
- `k`/`v` 不再单独分配，Q/K/V 投影直接写进 `d_kall`/`d_vall` 的 noise 尾部
  （`[cond | noise]` 布局），缓存下来的 cond 半段照旧上传。

于是链上只剩 `x, nm/att, q/o` 三个行宽缓冲，每层也少两次 `rows*D` 的
D2D 拷贝（原来要把 noise K/V 从 `d_k`/`d_v` 复制到 `d_kall`/`d_vall`）。
48k 行时省约 3.1 GB 显存。

### 51.2 Sol-Attn 的 `off` 参数

`lcat_cuda_sol_attn_dev` 原来要求 q 和输出都是 `[total_kv, heads, 128]`，
调用方为此要 `calloc` 一个 `total_kv*D` 的 q pad（cond 段全零）、把 noise
q 拷进去、算完再把 noise 段拷出来。现在入口多一个 `off`：

- `dq`/`dout` 只放 `T - off` 行 query，`dk`/`dv` 仍是 `T` 行；
- `sol_pool_kernel` 对 `t < off` 的行按零累加，`sol_fa2_bf16_d128_kernel`
  对 `row < off` 取零 q、不写输出，`sol_out_kernel` 直接整块 return；
- 三个 kernel 的输出下标都改成 `t - off`。

因为「零」的语义和旧 pad 完全一致，而被跳过的行输出本来就会被丢弃，所以结果
**逐位不变**。调用方现在直接传 `d_q` 和 `d_att`，`d_qpad`/`d_sol` 两个
`total_kv*D` 缓冲和三次 memset/copy 一起消失，48k 行时再省约 1.6 GB 显存。

### 51.3 验证

- `lcat_l1_test` ALL PASS：`dit gated vs dense` cos 1.000000000、
  `dit sparse` 输出有限且与 dense 有差异（说明路由确实生效）。这条用例走的
  就是 `self_attn_dev` 的 sol 分支，是本次改动的直接回归测试。
- `lcat_dit_align_test`：max 1.431198e-01 / cos 0.999990437，与 §50.2 的基线
  **逐位相同**；`LCAT_DIT_I8=1 H6_LORA=dmd` 时 cos 0.999428320，也与改造前
  完全一致。
- `lcat_audio_test`、`lcat_dit_test` 通过。

仍未做：UMT5 整链设备化、Whisper 精度方案、VAE Decoder cuDNN 路线（P1-3），
以及空载后的 `rep1/rep2` 端到端计时。

## 52. P0-3 补：LoRA delta 的激活只 cast 一次

§50.3 做完了 LoRA 权重常驻和双折 Bug，但 `lcat_cuda_dev_lora_bf16_add` 仍然
每次调用都把 `x` 从 F32 cast 成 BF16。一个 DiT block 里：

| 分组 | 读同一份激活的模块 | 旧 cast 次数 |
| --- | --- | --- |
| self-attn | q, k, v ← `d_nm` | 3（冗余 2） |
| cross-attn | k, v ← `d_ctx` | 2（冗余 1） |
| ffn | w1, w3 ← `xs` | 2（冗余 1） |

也就是每 block 4 次多余的 `[rows,4096]` F32→BF16 转换。M9f 已经量过这个
转换本身和一次 GEMM 同量级（8192 行 4.6 ms），所以它并不是可以忽略的常数项。

做法：

- `lcat_cuda_dev_lora_bf16_add_pre(x_bf16, ...)`：接受已经 cast 好的 bf16
  激活，只做两次 `cublasGemmEx`；原来的入口变成「cast 一次 + 调用 pre」。
- `lcat_lora_delta_dev_shared(ctx, layer, mods[], nmods, x, rows, outs[], ...)`：
  一个组内共用一个 stack 作用域的 `lora_cast`（`buf/rows/in_dim/valid`），
  第一次遇到该激活时 cast 一次并复用。作用域是栈上的，所以不存在「同一指针
  内容已被覆盖」的失效问题——这一点是必须的：P0-2 之后 `d_att` 就是
  `d_nm`，若用「上次 cast 的指针」做全局缓存，self.o 的 delta 会读到 q/k/v
  时的旧 cast。
- 调用点按组改写：self q/k/v、cross k/v、ffn w1/w3 各一次共享调用；
  cross q、self o、ffn w2 仍是单模块（它们本来就没有同组伙伴）。

**验证**：`lcat_dit_align_test` 在 `H6_LORA=dmd` 下 bf16 cos 0.999832038、
`LCAT_DIT_I8=1` cos 0.999428320，与改动前**逐位相同**（cast 用的还是同一个
kernel，只是次数少了，所以本来就应当逐位相同）；`lcat_j5_test` ALL PASS
（`lora-dmd-dev` / `lora-opsd-dev` 走的就是这条新路径）；`lcat_l1_test`
ALL PASS。端到端收益待空载后计时。

顺带把 down GEMM 的中间 `h` 直接写成 BF16（`C=CUDA_R_16BF`），省掉一次
`[rows,128]` 的 F32→BF16 转换、一次 kernel launch 和 24 MB scratch。注意这条
**不保证逐位一致**：cuBLAS 对 bf16 输出可能选不同的 kernel，累加顺序会变。
实测 bf16 对齐路径不变（cos 0.999832038，因为它走的是权重 fold，根本不进这段
代码），`LCAT_DIT_I8=1` 的 delta 路径从 cos 0.999428320 变为 0.999439473
（max 1.2468 → 1.2306），即略微更接近参考；`lcat_j5_test` 的
`lora-dmd-dev` 结果一位不变（1.0851e-05）。

## 53. P0-4 补：UMT5 整链设备化（以及一条与文档判断不符的实测）

§50.4 只做了 prompt 缓存（热态 0 s），冷态仍然是逐算子 Host 乒乓：24 层 × 7 个
Linear，每个都「上传激活 → F32 SGEMM → 下载结果」。

本轮把整条链搬到设备上：

- `umt5_linear_dev()`：ConvRot int8 直接反量化成设备上的 F32 `[in,out]`，
  喂 `lcat_cuda_dev_linear`，用完立刻释放，所以 5.7 GB 反量化权重仍然不常驻；
- `umt5_layers_dev()`：`x / norm / q / k / v / attn / ao / norm2 / h0 / h1 /
  gated / ffn` 全部常驻，每层只剩一次相对位置 bias 的 H2D（seq=512 时 67 MB）；
- 新增两个设备原语：`lcat_cuda_dev_attention_bias`（把
  `lcat_attention_bias_kernel` 直接暴露给设备指针）和
  `lcat_cuda_dev_gelu_mul`（T5 gated FFN 的 `gelu_tanh(a)*b`）；
- 主机循环原样保留为 `LCAT_UMT5_CPU=1` 的参考路径，也是
  `LCAT_UMT5_DUMP` 逐算子 dump 的唯一来源（设备链只 dump `x_in` 和
  `block_NN`）。

**验证**：`lcat_umt5_test` 两条路径的 ComfyUI 对齐 cos 都是 0.999999986
（门限 0.999），embedding RMS 与非零个数一致。

**但是**：文档里「冷态 6~10 s → ~1.5 s」的估计不成立。基准用的提示词只有
13 个 token（`seq = active = 13`），此时激活只有 13×4096，逐算子乒乓总共
不到 3 MB，真正的大头是每层读取并反量化 ~193 MB ConvRot（24 层合计 4.6 GB）。
热态实测：设备链 5.34 / 4.95 s，主机链 5.77 s —— 只有 ~10%，不是 4~6×。
设备化的价值在长 prompt（seq=512 时乒乓是 2.8 GB）和更干净的代码结构；要真正
把冷态压到 1.5 s，需要让 4.6 GB int8 权重常驻或缓存反量化结果，那是显存决策，
不是代码搬运。（GPU 仍在共享，数字待空载复测。）

## 54. Whisper fp16 vs int8_convrot：效果 / 显存 / 性能 A/B（组件级，非端到端）

### 54.1 问题与路径定义

用户要求比较：

- `whisper_large_v3_encoder_fp16.safetensors`
- `whisper_large_v3_encoder_int8_convrot.safetensors`

并明确禁止把 int8_convrot 走成 ComfyUI 当前那种「GPU 反量化回 F32 + 普通
`cublasSgemm`」的未优化方式。因此这里对比三条路径：

| 编号 | checkpoint | 权重消费方式 | 开关 |
|---|---|---|---|
| A | fp16 | 无 ConvRot payload，.load_f32 后上传 F32 + `lcat_cuda_dev_linear` | `LCAT_WHISPER_I8MMA=0` |
| B | int8_convrot | raw int8 上传 → GPU 上 `lcat_cuda_convrot_dequantize_f32_into` → F32 SGEMM（基线，仅作对照） | `LCAT_WHISPER_I8MMA=0 LCAT_WHISPER_WDEQ=1` |
| C | int8_convrot | raw int8 + per-row scale **不反量化**；激活走 `lcat_cuda_dev_rotquant`；`lcat_cuda_dev_gemm_i8_mma_fused` 在 MMA 写回时融合 `xs×ws+bias` | `LCAT_WHISPER_I8MMA=1` |

C 才是用户要求的 int8_convrot 专用优化路径；B 是被排除的对照基线。C 默认关闭，
因为当前数值门禁未通过（见 54.4）。

实现落点：`native/engine/lcat_whisper.c` 新增 `whisper_i8mma_enabled()`、
`whisper_i8w`、`whisper_dev_weight_i8()`、`whisper_dev_bias_for()`；`DEV_LIN`
宏在 W8A8 分支里直接上传 int8 权重和 scale，不再让 F32 权重进入 GPU。
`LCAT_WHISPER_MEMPROF=1` 会在层边界和权重上传后采样显存峰值；
`native/tests/lcat_whisper_test.c` 增加 encode 墙钟计时、CUDA 显存前后值和
`LCAT_WHISPER_TEST_DUMP` 输出导出。

### 54.2 测量条件

- 机器 RTX 4090 24 GB；测试开始时另有 PID 70640 占用约 5.9 GB，随后释放。
  这里的 `WHISPER_MEM` 用「进程内相对基线」统计，按进程隔离共享 GPU 影响。
- `lcat_whisper_test`，`WHISPER_LAYERS=32`，输入为 `h7_ref/audio.bin`，
  参考为 `h7_ref/x0.bin` / `l*.bin` / `final.bin`。
- 首轮全部命中冷文件缓存，A/B/C 分别为 6907 / 6782 / 1196 ms；A/B 的
  6.8–6.9 s 是权重文件冷读，不是算子差异。表中性能取热缓存 rep2/rep3。
- 分层统计用 `LCAT_WHISPER_PROF=1`，该模式每层同步，只用于比较算子分项，
  不代表最优端到端延迟。

### 54.3 效果（32 层，热缓存）

| 路径 | x0 | final | l31_out | 结论 |
|---|---|---|---|---|
| A fp16 | max 2.3003e-03, cos 0.999999998 | max 1.9896e-01, tol 2.7199e-01, rms 5.8760e-04, cos 0.999999711 | max 2.7911e-01, tol 1.3651e+00, rms 6.4141e-04, cos 0.999999992 | **ALL PASS** |
| B int8 dequant+F32 | 与 A 完全相同 | 与 A 完全相同 | 与 A 完全相同 | **ALL PASS** |
| C int8 W8A8 专用 | 与 A 完全相同 | max 4.7735e+00, tol 2.7199e-01, rms 3.2036e-02, cos 0.999141109 | max 4.9781e+00, tol 1.3651e+00, rms 3.0403e-02, cos 0.999982639 | **SOME FAIL** |

1 层结论一致：A/B 的 `l0_out` max 1.9654e-03 / cos 0.999999996 OK；
C 的 `l0_out` max 2.6097e-02 / rms 2.3119e-03 / cos 0.999989017 FAIL。

为了排除「C 接线错误」的可能，用 `LCAT_WHISPER_TEST_DUMP` 导出 B 和 C 的
全部层输出后直接相减：

```text
x0      max=0.000000e+00 rms=0.000000e+00 cos=1.000000000
l0_out  max=2.610147e-02 rms=2.311044e-03 cos=0.999989024
l31_out max=4.975311e+00 rms=3.032139e-02 cos=0.999982730
final   max=4.769898e+00 rms=3.190181e-02 cos=0.999148316
```

C 与 B 的差异和 C 与 fp16 参考的差异几乎相同，说明误差来自**激活 int8 量化
本身**（`rotquant` 逐行 scale），不是设备链、scale 或 Hadamard 方向接错。
`rotquant` 的 1/16 归一化与 ConvRot 反量化权重一致（见 §39.2 / §39.3），
这里不是那个已知坑的复现。

### 54.4 显存

`WHISPER_MEM peak_delta` 是从进入 `whisper_layers_dev()` 到峰值之间的设备
显存增量；`cuda_used_delta` 是 encode 结束、设备 buffer 回到池后的净增量。

| 路径 | 权重文件 | 峰值显存增量 | encode 后净增 | 说明 |
|---|---:|---:|---:|---|
| A fp16 | 646,390,100 B (~616 MiB) | 150 MiB | 164 MiB | load_f32 后按 F32 上传，逐层释放 |
| B int8 dequant+F32 | 646,390,100 B (~616 MiB) | 150 MiB | 164 MiB | 上传 1 B/元素 int8，再在 GPU 物化 4 B/元素 F32 |
| C int8 W8A8 | 646,390,100 B (~616 MiB) | **132 MiB** | **146 MiB** | 只上传 int8 + 每行 scale，无 F32 权重物化 |

C 比 A/B 少约 **18 MiB 峰值（-12%）**。绝对值不大是因为 Whisper encoder 一次
只保留一层权重，显存主要由常驻激活占据（1500×1280 / 1500×5120 的多个 F32
buffer）；收益来自消掉逐层 F32 权重临时量。三个 checkpoint 文件大小相同，
因此「模型文件大小」不能代表运行时显存。

### 54.5 性能

热缓存 32 层整体墙钟（含文件读取、mel 前端、attention、D2H）：

| 路径 | encode_ms rep2 / rep3 | 备注 |
|---|---:|---|
| A fp16 | 1181.2 / 1170.4 | B 的对照 |
| B int8 dequant+F32 | 1225.6 / 1197.9 | 与 A 基本持平，没有体现 int8 优势 |
| C int8 W8A8 | 1196.2 / 1186.1 | 与 B 接近，I/O 与 attention 掩盖了 GEMM 收益 |

拆开分层统计（3 次平均，单位 ms）：

| 路径 | 32 层 total | Linear 合计 | Attention 合计 |
|---|---:|---:|---:|
| A fp16 | 1005.0 | 390.5 | 568.7 |
| B int8 dequant+F32 | 983.7 | 375.3 | 567.0 |
| C int8 W8A8 | 964.2 | **339.2** | 585.6 |

C 的 Linear 比 B 快 **9.6%**（375.3 → 339.2），比 A 快 **13.1%**
（390.5 → 339.2）；这是专用 int8 MMA + 融合 epilogue 带来的真实算子收益。
但 attention 在 C 上多约 18.6 ms（可能是测量抖动或共享 GPU 干扰），
把整体收益压到约 2–4%。因此结论是：**W8A8 路径确实加速了投影 GEMM，
但在这个 32 层 Whisper encoder 里还不足以显著改变端到端耗时。**

### 54.6 结论与决策

1. **效果优先**：fp16 checkpoint 和 int8_convrot 的 dequant+F32 路径都通过现有
   门禁，且数值一致；int8_convrot 专用 W8A8 路径未通过，主要失败在 `final`
   （cos 0.999141 < 0.99999，max 4.77 > tol 0.27）。
2. **显存**：专用 W8A8 峰值少 18 MiB（-12%），方向正确但幅度有限。
3. **性能**：专用 W8A8 的 Linear 分项快 9.6–13.1%，整链只快 2–4%；
   ComfyUI 当前 dequant+F32 路径在这台机器上相对 fp16 没有可测收益。
4. **决策**：C 保持 opt-in（`LCAT_WHISPER_I8MMA=1`），不设为默认。它证明
   int8_convrot 专用算子路径可用且有算子级收益，但在放宽 Whisper 数值门禁
   或通过下游视频 PSNR/SSIM 证明可接受之前，不能替代 fp16 / dequant 路径。
5. 本轮是组件级 A/B，不是完整视频生成性能测试；端到端 rep1/rep2、PSNR/SSIM
   与空载 GPU 复测仍然待做。
