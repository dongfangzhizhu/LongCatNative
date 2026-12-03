# Python / PyTorch 到原生 C/CUDA 迁移与极致优化复用手册

> **沉淀来源**：`LongCatNative`（`ComfyUI_LongCat-Video-Avatar` 完整原生迁移与 `v0.1.0` 性能反超实战：从初版 `3,525 s` → 排查基线 `383.4 s / 451.2 s` → 最终 `113.3 s 冷 / 98.9 s 热`，端到端冷热双反超 ComfyUI `116.3 s / 103.8 s`，Windows & Linux 双平台画质 `PSNR 39.5–40.0 dB` 验证通过）。
>
> **适用对象**：后续任何需要将 Python / PyTorch / ComfyUI 推理管线（扩散模型、视频生成、语音编码、VAE、超分、LLM、多模态管线）迁移至 **纯 C/C++ + CUDA + .NET/Go/Rust 宿主封装** 的项目。

---

## 1. 架构与工程骨架（可直接复用的顶层设计）

### 1.1 稳定、薄而可演进的 C ABI 边界
- **纯 C11 头文件 + JSON 入出参**：对外仅暴露少量生命周期与业务入口（`create / destroy / device_info / model_info / generate / cancel / free_string`），复杂参数一律用 UTF-8 JSON 字符串传递。
  - **收益**：后续新增算法旋钮（如稀疏注意力参数、LoRA 权重、缓存策略）**无需破坏二进制 ABI**，`.NET P/Invoke`、`ctypes`、Rust FFI 均可零摩擦复用。
- **所有权与回调约定清晰**：
  - 句柄由 `create` 分配、`destroy` 释放，上层宿主（如 C#）用 `SafeHandle` 托管防泄漏。
  - 返回字符串由原生堆分配，调用方统一通过 `free_string` 释放；`last_error` 返回借用指针。
  - 进度回调返回 `int`（非 0 表示协作式取消），让长推理任务可安全中断。

### 1.2 双构建模式：零依赖 CPU-Fallback + 高性能 CUDA
- **构建时解耦**：通过 CMake 选项（如 `-DLCAT_ENABLE_CUDA=OFF`）切换 `*_cuda.cu` 与 `*_cuda_stub.c`。
  - CI（GitHub Actions `windows-latest` / `ubuntu-latest` 无 GPU 环境）可直接编译并打包跨平台 NuGet/SDK 所需的便携原生库（零 CUDA 运行时依赖）。
  - GPU 生产环境开启 CUDA 编译，按 `NATIVE_DIR → 程序目录 → runtimes/<rid>/native/` 优先级加载 GPU 版动态库。
- **重型三方库运行时动态加载（cuDNN 等）**：
  - 不在链接期硬绑定 `cudnn64_9.lib` / `libcudnn.so`，而是通过 Windows `LoadLibraryA` / Linux `dlopen` 按需加载符号；缺失时自动优雅回退到内置 CUDA/F32 实现。

### 1.3 “一切优化皆可回退”开关纪律
- **硬规则**：每一个激进优化（INT8 量化、SageAttention2、算子融合、异步预取、跨段缓存、NVENC）都必须配一个环境变量开关（默认开启，置 `0` 立即回退参考路径）。
- **价值**：线上或回归测试一旦发现画质抖动、特定卡型异常或性能反退，可在 10 秒内通过环境变量二分定位到具体算子，无需重新编译。

---

## 2. 迁移与验证方法论（先保正确性，再冲极限性能）

### 2.1 四级数值对齐验证金字塔
在写任何融合算子之前，先从 PyTorch/ComfyUI 导出确定性参考输入/输出（`.bin`），建立自动化回归链：

| 层级 | 验收标准 | 目的 |
|---|---|---|
| **L1 算子单测** | GEMM/Norm/RoPE/Attn 与参考 `max_diff ≈ 0` 或 `cos ≥ 0.999999` | 拦截索引越界、scale 符号、layout 转置错误 |
| **L2 单模块 / 多层对齐** | 单 Encoder、VAE、2–4 层 DiT 与 PyTorch `cos ≥ 0.9995` | 拦截跨层精度漂移、KV 布局或残差累加错误 |
| **L3 缓存不变性单测** | 开启/关闭 KV 缓存、权重常驻、异步预取后 `max_abs_diff == 0.0` | 证明调度与缓存优化严格比特级等价 |
| **L4 端到端画质 + 评分门禁** | 完整视频 `PSNR ≥ 35 dB`、`SSIM ≥ 0.95`、显存 `≤ 预算`、自动脚本打分 | 防止局部提速却导致整体画质崩坏或热态换页 |

### 2.2 共享 GPU / 显存受限时的拆解开发策略
当测试机 GPU 短期被其他服务占用（例如被占 6 GB 显存）无法跑全量 24 GB 基准时，不要停工等待：
1. **单模块独立压测**：拆开单独优化并验证 Whisper、UMT5、VAE、独立 GEMM/Attention 基准（仅占 1–4 GB 显存），用真实延迟 + 精度闭环推进代码提交。
2. **缩层数验证流水线**：用 2–6 层 DiT + 强制流送开关验证异步预取、双流同步、缓存命中与比特级一致性。
3. **空载集中联调**：待 GPU 完全空闲后，统一跑 **至少 2 轮（`rep 1` 冷态 + `rep 2` 热态）** 生产分辨率端到端基准。

### 2.3 必须规避的测试陷阱
- **小形状 A/B ≠ 生产形状结论**：在 `35K` token 下安全的显存策略，到生产 `50K` token 或连续两轮任务时可能直接撞上显存悬崖（案例：常驻率 90% 在小形状提速，在生产形状触发 WDDM 换页暴跌至 `> 1500 s`）。
- **必须测冷态 + 热态两轮**：很多内存池泄漏、显存碎片、缓存未清理问题只在 `rep 2` 才暴露（本项目中原基线 `rep 1 = 383 s`，但 `rep 2` 退化到 `451 s`）。

---

## 3. 七层性能优化实战路线（按投入产出比排序）

实践表明，原生化后若比 PyTorch 慢，**前 70% 的差距通常不是“手写汇编不够牛”，而是数据搬运、冗余计算与显存管理失误**。建议严格按以下 7 层逐级推进：

### 第 0 层：先查“死算、冗余同步与内存池 Bug”（最高 ROI，零风险）
- **排查清单**：
  1. 缓存命中分支是否仍在算不需要的下游层？（案例：`cond_cache` 命中后仍重复计算 `x_cond` 的 FFN 与 LoRA，修复后立省 **26.6 s**、**103 GB PCIe**、**672 次 FFN** 与 **1,344 次同步**！）
  2. 显存池上限是否因估算错误导致每步反复 `cudaMalloc/cudaFree`？（案例：池上限 Bug 修复后激活峰值从 `8.86 GB → 2.41 GB`。）
  3. 权重元数据扫描是否误把整个多 GB 文件读入内存？（案例：Linux 64 位下 `parse_safetensors_header` 误读整张 15.9 GB 文件，改为仅读 8 字节头长 + JSON 头后耗时从 OOM/卡死降至 `1 ms`。）
  4. 循环里是否有隐式 `cudaDeviceSynchronize()` 或逐元素回读 CPU 标量？

### 第 1 层：消灭 Host↔Device 与 Disk↔Host 搬运瓶颈
- **零拷贝 `mmap` 读权重**：对 `safetensors` 使用只读内存映射直接拿张量指针，彻底消除 `malloc + fread + free` 的主机内存拷贝与页抖动（UMT5 冷态 **6.61 s → 1.91 s**，Whisper **4.80 s → 1.13 s**）。
- **连续 GPU Slab + 合并上传**：不要对每层 10+ 个小矩阵（如 LoRA A/B、Norm、Bias）逐个 `cudaMalloc` + `cudaMemcpy`。将所有 LoRA 权重打成一个连续大块（如 `1.07 GB` Slab），每层只做 1 次 Pinned 上传；小参数（共几 MB）一次性常驻 GPU。
- **跨步 / 跨段 / 跨作业缓存**：
  - 段级不变的 Text Cross-Attn K/V 缓存（`cross` 提速 **2.0×**）。
  - 句柄级缓存已加载并转换好的模型（如 Wan2.1 VAE Decoder 跨段/跨作业保活，消除第 2 段和热态的加载开销，且 FP16 转换完立刻释放无用 F32 权重再省 `410 MB`）。
- **Step 0 延迟异步填充 + 双流 Pinned 预取**：
  - **痛点**：推理开始前同步灌入 12–15 GB 权重会阻塞冷态首步 `6+ 秒`。
  - **解法**：初始化阶段仅分配显存槽位（`~30 ms`）；Step 0 边计算第 `L` 层，后台工作线程（Windows `CreateThread` / Linux `pthread`）通过独立非阻塞拷贝流 `g_copy_stream` + Pinned 暂存区异步填充第 `L+1` 层权重。
  - **实测效果**：冷态初始化从 **`6.38 s → 0.61 s`**；超显存的流送层 H2D 等待从 **`22–26 ms → 0.0 ms`**（与计算 100% 重叠，Windows 与 Linux 实测均为 `0.0 ms`）。

### 第 2 层：显存预算与规避 WDDM / WSL2 换页悬崖
- **识别显存换页的黄金指纹**：`nvidia-smi` 显示 **GPU 利用率 100%，但功耗仅 ~100 W（远低于满载 350–450 W）**，且单层耗时突增 10–30× —— 这就是 Windows WDDM / WSL2 正在把显存换页到系统内存！
- **核心原则：“宁可常驻 85% + 异步零等待流送 15%，绝不硬塞 100% 踩换页悬崖”**：
  - 将常驻预算同时受限于 `min(total_vram * 0.70 - margin, free_vram - margin - 3 GB)`。
  - 留足 ~2.5–3.0 GB 安全余量，既保证空载 24 GB 下零换页（峰值 `21.42 GB`），又能在共享 GPU 场景自动收缩常驻层数并通过异步预取无缝接管。
- **WSL2 专项注意**：WSL2 内的 `cudaMemGetInfo` 不会扣除 Windows 宿主机进程占用的显存，且 `/mnt/c`（9P 桥接）冷读大文件仅 ~100–150 MB/s；生产 Linux 评测务必把模型放在原生 ext4 分区并确保独占 GPU。

### 第 3 层：全链低精度激活（BF16/FP16）压缩 HBM 带宽
- 将 DiT/Transformer 跨层激活全面切为原生 BF16（或 FP16），只在极少数敏感归约（Softmax、Norm 统计量、外层累加器）内部保持 FP32。
- **双收益**：激活显存占用直接腰斩（为权重常驻腾出数 GB 空间），同时所有带宽受限算子（残差加、Norm、RoPE、打包 KV）的 HBM 读写量直接减半。

### 第 4 层：算子融合（干掉全序列中间张量）
优先融合那些**读写全序列 `[Seq, Dim]` 激活**的记忆墙算子：
- `RMSNorm + 3D RoPE` 合并为单次 kernel launch（实测 **2.64×** 加速）。
- `LayerNorm + AdaLN + Hadamard/Rotation + INT8 量化` 单遍融合（彻底消除全序列归一化中间缓冲区，同时少写回一次 HBM）。
- `SwiGLU + Rotation + INT8 量化` 融合（消除 FFN 门控大张量）。
- **GEMM Epilogue 融合（王牌优化）**：把 `Linear(W8A8) + Bias + LoRA-Up(BF16)` 融进同一个 I8MMA kernel 的写回尾声 —— 零额外 SMEM、零额外寄存器，单作业省去 **7,680 次 `lora_up` GEMM** 与 **~5–7 TB HBM 读写**！

### 第 5 层：针对目标架构手写核心 Tensor-Core Kernel（反超 PyTorch 的关键）
当通用库（cuBLAS / 原生 PyTorch）无法表达自定义量化格式或融合尾声时，手写 SM80/SM89 PTX MMA kernel 可直接反超官方库：
1. **SM89 v2 INT8 MMA (`mma.sync.aligned.m16n8k32.s8`)**：
   - 关键四件套：**XOR 无 Bank 冲突 SMEM Swizzle** + **`ldmatrix.m8n8.x4`** + **3 阶段 48 KB `cp.async` 流水（每轮仅 1 次 `__syncthreads`）** + **8 行 L2 CTA Swizzle**。
   - 实测在 RTX 4090 上达到 **494–509 TOPS**（达到 cuBLAS INT8 `170–182 TOPS` 的 **2.7–3.0×**），且与参考结果 `0/5.6M` 比特级一致。
2. **SM89 SageAttention2（`INT8 QK` + 两级 `FP16/FP32 PV`）**：
   - 对 K 做 Smooth-K 分块量化，Q 做逐行 INT8 量化，QK 走 `660 TOPS` INT8 MMA，PV 走 `330 TFLOPS` FP16 MMA 并在外层用 FP32 累加消除长序列 FP16 漂移。
   - 实测在 `35,880 × 37,440` 序列上从 `146.7 ms`（155 TFLOPS BF16 FA2）压到 **`82.9 ms`（257 TFLOPS，1.77×）**，精度反而略优于 BF16 FA2。
3. **稀疏注意力紧凑索引**：
   - 将稀疏块掩码改为 **head-major 连续内存布局**，在 CTA 共享内存中压出紧凑活跃块列表 `s_ex_list[]`，把每行扫描从 `O(N_blocks)` 降到 `O(N_active)`。
4. **反面教训（同样宝贵，避免踩坑）**：
   - **并非越合并越快**：我们在稀疏 `sol_attn` 中尝试把 `BR=64` 合并为 `BR=128` 2-Block 共享 sink，结果因 union-mask 引入 warp 空转，且 SMEM 涨到 30 KB 导致 SM 占用率从 **3 CTA/SM 跌至 2 CTA/SM**，实测反而每步慢了 `+40 ms`！**铁律：任何微架构改动必须用逐层/逐帧 profile 说话，负收益立即回滚。**

### 第 6 层：善用成熟厂商库（该借力时绝不重复造轮子）
- 对于 **3D 因果卷积 / 复杂多尺寸卷积（如 Wan2.1 3D VAE）**，cuDNN 9 的 NDHWC FP16 Tensor Core 启发式引擎极难手写超越。
- 动态接入 cuDNN 9 后，93 帧 3D VAE 解码从 **`45.1 s → 4.0 s/段`（5.7×–11×，反超 ComfyUI 23%）**。

---

## 4. Windows ↔ Linux 跨平台避坑清单（血泪实战总结）

以下全部是在 `LongCatNative` 双平台真机实测中真实踩过并修复的跨平台地雷，后续迁移可直接对照排雷：

| # | 踩坑现象 | 根因 | 标准解法 |
|---|---|---|---|
| 1 | Linux 下调用 FFmpeg 管道全部失败 (`exit=-1, bytes=0`) | Windows `_popen` 需要 `"rb"/"wb"`，但 **Linux glibc `popen()` 遇到 `"rb"/"wb"` 直接返回 `EINVAL` + `NULL`** | 定义平台宏 `LCAT_POPEN_RB`（Win `"rb"` / Linux `"r"`）和 `LCAT_POPEN_WB`（Win `"wb"` / Linux `"w"`） |
| 2 | Linux 下模型发现卡死或触发 OOM | 64 位下 `malloc(file_size)` 试图把整张 15.9 GB safetensors 读进内存只为解析 364 KB JSON 头 | `parse_safetensors_header` 严禁读全文件；用 `fopen` + `fread(8)` + 校验上限 + `fread(hlen)` |
| 3 | Windows MSVC+NVCC 编译通过，Linux GCC+NVCC 报 hard error | `goto cleanup;` 跨越了带初始化的局部变量声明（MSVC 仅报 `#546-D` 警告，GCC 直接报错） | 所有涉及 `goto cleanup;` 的函数一律将局部变量声明提前到首个 `goto` 之前 |
| 4 | Linux `dlopen("libcudnn.so.9")` 报 `Cannot load symbol cublasLtCreate` | 系统默认 `/lib/.../libcudnn.so.9` 是 CUDA 12 版本，而程序链接了 CUDA 13 (`libcublasLt.so.13`) | 确保 `LD_LIBRARY_PATH` 中的 cuDNN 9 与编译期 CUDA 主版本一致，并同时 `dlopen` `libcudnn.so.9` 与 `libcudnn_cnn.so.9` |
| 5 | Linux 下 `-DLCAT_ENABLE_CUDA=OFF` 或 Windows CPU CI 链接报大量未定义符号 | 开发 CUDA 特性时忘了同步往 `*_cuda_stub.c` 补齐 CPU 空桩 | 将双平台 `-DLCAT_ENABLE_CUDA=OFF` 编译 + smoke 测试纳入每次发版前的必跑门禁 |
| 6 | Linux 线程预取缺失导致性能落差 | 仅实现了 Win32 `CreateThread / CreateEvent`，`#else` 分支直接降级同步拷贝 | 用轻量 `pthread_t + pthread_mutex_t + pthread_cond_t` 实现对等后台预取线程，保持双平台 `0.0 ms` 流送等待 |
| 7 | Linux GCC 报 `-Wrestrict` 警告 | `snprintf(err, sizeof(err), "prefix: %s", err)` 源与目标缓冲重叠属于 C 未定义行为 | 使用独立临时缓冲或直接返回原始错误 |
| 8 | `.NET` 在 Linux 下加载到旧版 `liblcatrt.so` | 仓库旧构建残留 `dist/linux-x64/liblcatrt.so` 在 `NativeLibraryResolver` 查找顺序上优先于 `LD_LIBRARY_PATH` | 显式设置 `LCATRT_NATIVE_DIR` 指向目标原生库目录，并保持 `dist/` 不被 Git 跟踪 |

---

## 5. 新项目 Python → 原生迁移复用执行清单

启动下一个 Python/PyTorch 原生迁移项目时，直接按此 5 阶段推进：

- [ ] **阶段 0：基线与金标准冻结**
  - 固化 PyTorch 参考脚本、固定随机种子、导出各模块输入/输出 `.bin` 与参考 MP4/WAV；记录参考引擎冷态/热态耗时与峰值显存。
- [ ] **阶段 1：C ABI 骨架 + 功能全通（先求对，不求快）**
  - 定义版本化 JSON C ABI、`*_cuda_stub.c`、跨平台宏（`POPEN_RB/WB`、`LoadLibrary/dlopen`、Win32/`pthread`）、`mmap` safetensors 读取器；跑通 L1–L4 数值对齐。
- [ ] **阶段 2：Profile 驱动的搬运与冗余清零（第 0–3 层）**
  - 给每个阶段和每层打轻量时间戳日志（`*_PROF=1`）；清除死算、修显存池、切 BF16 激活、上连续 Slab + 跨步/跨段缓存 + 延迟异步常驻与双流预取。
- [ ] **阶段 3：热点算子融合与 Tensor-Core 冲刺（第 4–6 层）**
  - 按耗时占比从大到小攻坚（GEMM/LoRA 融合 → Attention Sage2/FA2 → 3D Conv 接 cuDNN 9 → 小算子融合）；每改必测单测 + 生产全量双轮 + 保留回退开关，负收益立即回退。
- [ ] **阶段 4：双平台交叉核验与自动化发包**
  - 分别验证 Windows & Linux 的 CUDA E2E（冷/热耗时 + 显存 + 画质对比）及 `-DENABLE_CUDA=OFF` CI 构建；验证宿主 SDK（`.NET` / NuGet）打包并打 tag 自动触发 OIDC 发布。
