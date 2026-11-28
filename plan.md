# LongCatNative 项目规划与任务状态

> 目标：把 `ComfyUI_LongCat-Video-Avatar` 的四种生成模式改写为 **Python-free** 的
> C/CUDA 推理引擎 + .NET P/Invoke 封装 + .NET WebUI，最终 `Generate(dry_run=false)`
> 能真正产出 MP4。全程保持公共 C ABI（`include/lcatrt.h`）向后兼容。
>
> 维护规则：**每完成一个任务，先在本文把状态改成 `[x]`，再做 git commit。**

## 状态图例

| 标记 | 含义 |
|---|---|
| `[x]` | 已完成，且有可复现的验证记录 |
| `[~]` | 进行中 / 部分完成（功能可跑，但存在已知缺口） |
| `[ ]` | 未开始 |
| `[!]` | 阻塞（依赖未解决） |

---

## A. 工程骨架与构建体系

- [x] A1 仓库初始化（git、`.gitignore`、`.gitattributes`，work/ 缓存排除）
- [x] A2 CMake 双平台构建：Windows MinGW / MSVC+NVCC、Linux WSL gcc
- [x] A3 公共 C ABI `include/lcatrt.h`（JSON in/out、进度回调、取消、媒体工具）
- [x] A4 构建脚本：`build.cmd` / `build-native.cmd` / `build-native-cuda.cmd` / `build.sh` / `run-webui.*`
- [x] A5 NuGet 打包（win-x64 / linux-x64 native + header）
- [x] A6 第三方声明 `THIRD_PARTY_NOTICES.md`（cJSON、h3 ConvRot 算法 MIT）
- [x] A7 本规划文件 `plan.md`

## B. 原生运行时 `src/`

- [x] B1 `lcatrt_create/destroy/last_error/version/build_info`
- [x] B2 `lcatrt_device_info`（nvidia-smi 真实 GPU/显存）
- [x] B3 `lcatrt_model_info`（9 项权重发现、64 位文件大小）
- [x] B4 `lcatrt_probe_media` / `lcatrt_trim_audio`（ffprobe/ffmpeg）
- [x] B5 `lcatrt_pipeline_info`（四种模式、六分辨率阶段计划）
- [x] B6 `lcatrt_generate` 工作线程、进度回调、取消、dry-run 诚实 TODO
- [x] B7 `lcatrt_kernel_selftest`（ConvRot + CPU 参考算子自检）
- [x] B8 `lcatrt_cuda_info`（编译/运行时/设备/错误状态）
- [x] B9 `lcatrt_tensor_info`（safetensors 张量可加载性验证）
- [x] B10 `lcatrt_encode_text`（M2 UMT5 文本编码，additive ABI）

## C. .NET SDK `dotnet/src/LongCatNetRuntime`

- [x] C1 `DllImportResolver` + `NativeMethods` P/Invoke 层
- [x] C2 `SafeHandle`、Options/Request/Result、异常映射
- [x] C3 进度回调、异步 `GenerateAsync`
- [x] C4 NuGet 包 `LongCatNetRuntime.0.1.0.nupkg`
- [x] C5 `LongCatSmoke` 集成测试
- [x] C6 `LcatRuntime.EncodeText` 封装

## D. .NET WebUI `dotnet/src/LongCatNetRuntime.WebUI`

- [x] D1 ASP.NET Core 宿主 + 静态前端资源
- [x] D2 对齐 Gradio：四模式、六分辨率、seed、BypassLoRA、超分、方案 A 底片、双人、日志
- [x] D3 作业队列、进度、取消、历史、上传 API
- [x] D4 `/api/config`、`/api/status`、`/api/health`、`/api/model/refresh`
- [x] D5 `/api/tensor/info`、`/api/media/probe`
- [x] D6 `/api/text/encode`（返回形状/统计，不回传 8MB 原始张量）
- [x] D7 真实出片后移除 dry-run 默认值并接入播放器/下载
  WebUI 原本默认勾选「计划模式」，让 `Generate(dry_run=false)` 的真实出片能力
  被隐藏。现在 `WebUiOptions.DryRunDefault` 与 `GenerateApiRequest.DryRun`
  默认改为 `false`，前端 checkbox 默认不勾选且标签改为「仅查看执行计划」，
  配置读取使用 `!!cfg.dry_run_default`，服务启动日志与内核状态提示同步说明
  模式 1/2/3 默认真实出片、模式 4 仍会明确返回 UNSUPPORTED。已有 dry-run
  计划查看、播放器/下载链路保持不变，用户仍可显式勾选进入只读计划模式。
  .NET Release 构建通过。本项只移除 dry-run 默认值，不代表模式 4 已真实出片。
- [x] D8 前端增加 M2 编码器自检按钮与数值对齐报告
  新增 `POST /api/text/selftest`（`TextSelftestRequest` / `RuntimeHost.TextSelftest`）：
  后台线程跑固定提示词的 UMT5-XXL 24 层前向，只回传统计数字不回传 8 MB 张量。
  返回 `[1,maxLen,4096]` 形状、finite、RMS/min/max、activeRows、耗时、首 8 个值；
  当 `referencePath` 指向 ComfyUI F32 conditioning dump 时，服务端逐元素算
  cosine/maxAbs/RMS 误差并给出 verdict；另附 G2/G5/G6a/G6b 开发期记录的
  对齐里程碑（明确标注非本次重测）。前端在生成按钮旁加「M2 编码器自检」
  按钮与报告面板，显示实时统计和「对齐/已知偏差」判定。
  实测无参考：`[1,64,4096] finite=true rms=0.092469 activeRows=13`，
  首值与 `umt5_native.bin` 一致；带 64 行 ComfyUI 参考：
  `cosine=0.156329 maxAbs=11.039 rmsErr=0.092906 verdict=divergent`，
  如实暴露 G6b 全 24 层深残差偏差而非伪造通过。
  同时修正 `appsettings.json` 中仍为 `true` 的 `DryRunDefault`，与 D7 的默认
  真实出片约定一致；`/api/config` 实测返回 `dry_run_default=false`。
  `node --check app.js` 与 .NET Release 构建通过；WebUI 实测两个端点均 HTTP 200。

## E. M0 — 权重契约

- [x] E1 safetensors 头部解析、F16/BF16/F32/I8 dtype、64 位偏移
- [x] E2 9 项权重发现与真实大小（主模型 15.97GB）
- [x] E3 真实权重读取单测（3480 tensors）

## F. M1 — 基础算子与 CUDA 层

- [x] F1 ConvRot Hadamard-256 + 反量化（从 h3 MIT 干净移植）
- [x] F2 CPU 参考算子：matmul / rmsnorm / rope / swiglu / attention
- [x] F3 `lcat_ops_test`（含真实权重逐行反量化验证）
- [x] F4 CUDA ConvRot dequant、F32 matmul（cuBLAS SGEMM）、RMSNorm、RoPE、SwiGLU、attention
- [x] F5 `lcat_cuda_test` GPU↔CPU 数值对齐（最大误差 < 3e-6）
- [x] F6 T5 注意力 kernel（relative bias + padding mask）
- [x] F7 Gated GELU kernel
- [x] F8 safetensors mmap / 流式权重加载（降低 5.3GB 模型冷启动时间）
  `native/engine/lcat_tensor.c/.h` 在 `lcat_st_open()` 后只读整文件映射
  （Windows `CreateFileMapping`/`MapViewOfFile`，Linux `mmap`），
  `read_data_range()` 命中映射时走 `memcpy`，否则保留原
  `fopen/fseek/fread/fclose`（`pread`）回退路径；`lcat_st_close()` 统一释放
  映射。映射失败或非 64 位范围静默降级，不影响正确性。新增环境变量
  `LCAT_ST_NO_MMAP=1` 关闭映射以便 A/B 对照。
  新增 `native/tests/lcat_f8_test.c`：先用独立 `FILE` 直读同一 safetensors
  字节区间作为正确性参照，逐张量比较 FNV 哈希（覆盖 F32 与原始字节路径），
  再只对库读取计时 3 轮以隔离 per-tensor fopen 开销。
  实测 1.27 GB Whisper 权重、200 张量/201 MB × 3 轮：
  mmap `138 ms`，legacy `298 ms`（约 2.2×），两条路径哈希全等；
  CPU-only mmap `110 ms`，同样 ALL PASS。
  CMake、CUDA/CPU-only 两套构建脚本加入 `lcat_f8_test`；
  CUDA 全量构建 + ops/tokenizer 回归、CPU-only 构建 + smoke/K1 回归通过，
  `LCAT_K5_ONLY=3` 真实出片回归 ALL PASS（10 帧/0.4 s、64×64、27708 bytes）。
- [x] F9 数值稳定性收敛（见 G6b/G6c/G6d）：已随 G6d 收敛。最终 embedding 对
  ComfyUI cosine **0.999999989**（max 1.575e-04、rmsErr 4.7e-06、refRms
  3.1e-02），24 层逐层 cosine 均为 1.000000000。历史路径：0.156（F16
  subnormal bug）→ 0.403（G6c 修复）→ 0.99999999（G6d 逐层 rel bias 修复）。
  G8 的流式权重路径不改变数值，仅为性能优化。

## G. M2 — UMT5 文本编码器

- [x] G1 SentencePiece protobuf 解析、Unigram Viterbi、metaspace 预处理
- [x] G2 `lcat_tokenizer_test`：中英文 token ID 与参考实现一致
- [x] G3 UMT5 24 层 forward（4096/64 头×64、FFN 10240、T5 RMSNorm、gated GELU、padding mask）
- [x] G4 修复线性权重转置、relative bucket 折半、3-D 输出形状校验
- [x] G5 `lcat_umt5_test`：真实权重、形状/有限性/padding 全通过
- [x] G7 ABI / .NET / WebUI 集成（B10、C6、D6）
- [x] G6a bit-level 反量化诊断：原生 `wi_0` 与 ComfyUI 反量化结果
  4194 万元素最大绝对误差 5.96e-07、RMS 误差 3.66e-08 → 权重加载不是偏差来源
- [x] G6b **数值对齐收敛（已收敛）**：最终 embedding 对 ComfyUI
  cosine=0.999999989、max=1.575e-04、rmsErr=4.7e-06（refRms 3.1e-02），
  24 层逐层 cosine 全部 1.000000000。收敛过程留下两条被证伪的旧结论，
  记录如下以免后人重走：
  (1) 曾归因于「q/k/v GEMM 累加顺序被 24 层残差放大，必须逐 bit 复刻
  cuBLAS/PyTorch kernel」——G6c 用 F16 subnormal 解码 bug 证伪；
  (2) 曾归因于「ComfyUI int8_convrot 量化 GEMM 自身的低精度累加（每层
  ~0.2% 量化噪声）」——G6d 用逐算子真值证伪。**真因是 G6d 的逐层
  relative attention bias**。
- [x] G6d **逐层 relative attention bias（G6b 真因，已修复）**
  重新用 nn.Module forward hook 抓 ComfyUI `encoder.block.1` 逐算子真值
  （`work/g6b_truth/`：ln1/q/k/v/o/ln2/wi0/wi1/wo 各 512×D），在 float64 下
  逐段复算，定位到**唯一**偏离环节是 attention：
  - RMSNorm、`q/k/v`、`wi_0/wi_1`、`wo` 与真值 cosine=1.000000000、
    max 6.6e-07…1.9e-06 —— 即「I8 ConvRot 反量化 + 普通 F32 GEMM」就是
    ComfyUI 的真实算术，**不存在 int8 激活量化、也不存在 fp16 中间态**
    （实测激活 512×4096 中仅 0.02% 可被 binary16 精确表示，且
    `T5.forward` 用 `out_dtype=kwargs.get("dtype", torch.float32)` 取 fp32）。
    据此推翻 G6b 里「需复刻 comfy_kitchen 量化核累加」的判断。
  - attention 单独复算只得 cos=0.998529（max 487）。根因：`t5.py` 的
    `T5Stack` 传 `relative_attention_bias=((not relative_attention) or (i == 0))`，
    而 `relative_attention = (model_type != "umt5")`，UMT5 下该式对**全部
    24 层**为真；`T5Attention.forward` 只要该模块存在就调 `compute_bias()`
    覆盖上一层传下来的 `past_bias`。**原生引擎只加载
    `encoder.block.0...relative_attention_bias.weight` 并 24 层复用**，
    这是残余 gap 的真因。改用 block 1 自己的表后 attention cos 立刻
    1.000000000（max 5.7e-04）；logit 缩放仍为 1（`k*sqrt(4096/64)` 与
    SDPA 的 `1/sqrt(64)` 相消），padding mask 必须保留。
  修复：`lcat_umt5.c` 把 rel bias 的加载/构建移入层循环，每层读
  `encoder.block.%d.layer.0.SelfAttention.relative_attention_bias.weight`
  并重建 `[heads, seq, seq]`；`past_bias` dump 改为逐层 `past_bias%02d`。
  验证：24 层逐层 cosine 全部 1.000000000（绝对误差随 ComfyUI 残差流
  增长而增大，rmsErr 从 2.3e-03 到 1.1e-01，相对误差恒 ~1e-5，属 F32
  累加顺序差异）；最终 embedding cosine 0.402580 → 0.999999989。
  `lcat_umt5_test` 增加 golden 回归：内嵌 ComfyUI 参考的 8×64=512 个
  浮点值，要求 cosine ≥ 0.999（共享表的旧代码只得 0.303620，必定失败）。
- [x] G6c **F16 subnormal 解码 bug（G6b 真因之一，已修复）**
  定位并修复 `native/engine/lcat_tensor.c` 的 `half_to_float()`：`exp==0` 且
  `mant!=0`（次正规数）分支把 F32 偏置指数写成 `exp - shift + 127`，正确值
  应为 `113 - shift`。该错误让所有 F16 subnormal 被放大 2^14 倍
  （0x0001: 5.96e-08→9.77e-04，0x0197: 2.43e-05→0.397），且是确定性的，
  在 UMT5 24 层的 layer_norm / final_layer_norm 权重固定列反复出现
  （全模型共 41 个 F16 subnormal，集中在 24 个 layer_norm + final + rel-bias），
  逐层污染 hidden state 并被残差链累积。G6a 之前只验证了 I8 ConvRot 反量化，
  未覆盖 F16 权重加载路径，故遗漏。
  交付 `native/tests/lcat_g6b_test.c` + `lcat_g6b_test` target（CMake 与两套
  构建脚本）：用独立软件 IEEE-754 half 解码器逐元素校验 UMT5 全部 F16 张量
  （24×2 layer_norm + final_layer_norm + relative_attention_bias）。
  实测 `checked=202752 subnormals=41 bad=0 worst_abs_err=0 ALL PASS`。
  修复后用当前 CUDA 构建重导 `work/g6b_fixed`：final 前 64 行 vs ComfyUI
  cosine 0.156329 → 0.402580，norm1 col1536 从 -0.265363 修正为 -0.000002
  （与 float64 参考一致，max 4.2e-07）。
  回归：`lcat_ops_test` / `lcat_cuda_test` / `lcat_tokenizer_test` 全 PASS；
  `lcat_umt5_test` 仍 shape [1,512,4096]/finite/ALL PASS（首值随修正改变为
  0.001643/-0.031012/0.023567，属修复后的正确值）。本项修复的是真实 bug，
  不代表 G6b 已完全收敛（剩余 gap 见上条）。
- [x] G8 编码性能优化（100 秒/次 → 5.17 秒/次，目标 < 10 秒）
  先加 `LCAT_UMT5_TIMING=1` 阶段计时定位瓶颈：196.20 s 中
  `linear_read+transpose=175.46 s`、`cuda_calls=15.79 s`，即 I8 ConvRot
  Hadamard 反量化（5.3 GB→21 GB F32）才是主要开销，而非 GEMM。
  三级优化：① `lcat_tensor.c` 的 `lcat_convrot_dequantize` 按行拆分到
  16 个工作线程（默认 16，`LCAT_DEQUANT_THREADS=1` 可回退单线程），
  算术保持不变 → 108.46 s；② `lcat_umt5.c` 只在 mask 的有效前缀
  （13/512 行）上跑 24 层，输出仍为完整 `[1,512,4096]` 并零填充 padding，
  `LCAT_UMT5_FULL_PAD=1` 可回退全宽 A/B；③ 新增
  `lcat_cuda_convrot_dequantize_device()`（在设备上反量化并转置成 row-major
  `[in,out]`）+ `lcat_cuda_matmul_f32_device_b()`，UMT5 线性层直接流式
  消费设备权重，不再落回主机 F32，也不做主机转置/21 GB 往返；
  `LCAT_UMT5_NO_DEVICE_WEIGHTS=1` 可回退主机路径。
  实测 `lcat_umt5_test`：`elapsed=5.17 s`（GPU 外部仍有训练任务占用），
  shape `[1,512,4096]`、RMS=0.032693、首值 0.001677/0.014496/-0.037974
  与优化前逐项一致；`LCAT_UMT5_TIMING` 细分
  `total=4.663 s cuda_calls=4.602 s`，ALL PASS。
  CUDA 全量构建（102 targets）与 ops/cuda 对齐测试通过；CPU-only 全量构建
  通过（`lcat_cuda_stub.c` 补齐新 API，POSIX 侧链接 Threads::Threads）；
  优化后重跑 `lcat_m3_test`，四模式全量单进程仍 ALL PASS（mode 1/2
  32×32、mode 3 64×64、mode 4 512×512，均 10 帧/0.4 s H.264/AAC，退出码 0）。
  G6b 数值偏差与本优化正交，
  未因流式权重路径而改变。

## H. M3 — LongCat DiT（13.6B / 48 层）

- [x] H1 审计 ComfyUI `model_longcat.py` 计算图与权重命名（见 `docs/DIT_AUDIT.md`）
- [x] H2 DiT 单层 forward：4096 维、32 头、SwiGLU 11008、adaLN 512→6×dim
  交付 `native/engine/lcat_dit.c/.h`：time embedding（sinusoidal 256→512→512，与 ComfyUI
  cosine=1.0、最大误差 3.05e-05）、LayerNorm+adaLN、self-attn（per-head RMSNorm+3D RoPE
  44/42/42）、text cross-attn（K/V seq 独立）、bias-free SwiGLU FFN、两处 gated residual。
  CUDA 补 layernorm/affine/add_bias/gated_residual/silu/apply_rope kernel 与 CPU stub。
  修复：`silu_f32` 参数个数、`build_rope` 内 cos/sin 遮蔽数学函数、`linear_fwd(&context)`
  指针层级、`apply_rope` 的 k 元素数校验、`out` 未以 x 初始化、cross-attn v 用错 q 的 seq、
  FFN 无 bias、time embedding 频率指数 2i/128→i/128。
  `lcat_dit_test` 真实权重 smoke：shape [4,4096]、finite、非零、ALL PASS；
  modulation 与参考 cosine=1.0（rms=14.68 属 checkpoint 在 t=1.0 的真实行为，非 bug）。
  全部 6 套 CUDA 测试 + CPU-only 构建通过。数值对齐整体留待 H6。
- [x] H3 扩展到 48 层 + cond/noise 两阶段 + cond_cache + ref/speaker mask
  交付 `native/engine/lcat_dit_full.c`：`lcat_dit_forward` 完整图——patch_embedding
  Conv3d(16→4096,k=1,2,2)、[ref|cond|noise] 分帧、text_embedding(GELU tanh+零行 mask)、
  时间调制，逐层流式加载权重（单层~1.1GB，48 层不常驻）、cond 流（ref/cond 分段
  self-attn + FFN + post-RoPE K/V cache）、noise 流（拼接 cond K/V + text cross-attn
  + FFN + ref_mask 分段）、head（x0-noise 取负）→[16,T,H,W]。
  `lcat_dit_cond_cache` 跨采样步复用 cond K/V；cache hit 时跳过 cond 流重算。
  修复 4 个真 bug：无 cache 时 cond K/V 被丢弃、noise 帧 RoPE 位置用 0+Tc 而非
  Tc+f、patch_embedding 的 [16,T,H,W] 通道主序 stride（H*W→T*H*W）、cond 替换
  前 Tc 帧后 noise 应取 x[:,Tc:]。
  数值对齐：patch_tokens 与 ComfyUI cosine=1.0/max diff 5.2e-08；time emb/modulation
  已在 H2 验证 cosine=1.0。`lcat_dit_full_test` 2 层 + 48 层真实权重 ALL PASS
  （48 层输出 finite、cache 复用 max diff=0，8m10s）。speaker_masks 明确报错，
  留待 H4 音频链路。全部 6 套 CUDA 测试 + CPU-only 构建通过。
- [x] H4 音频 cross-attn 与 `audio_modulation` / `MultiTalkAudioProjModel` 接口
  交付 `native/engine/lcat_dit_audio.c/.h`：`MultiTalkAudioProjModel` + `project_audio_frames`
  窗口选择、`speaker_attn_map`/`speaker_positions`（mask 行数可多于音频说话人数，含背景行）、
  逐帧 audio cross-attn（q/k 独立 1D RoPE、k RMSNorm）与 audio adaLN/零音频 guidance；
  `lcat_dit_options` 新增 `audio_embed`/`audio_strength`/`speaker_masks_count`，
  `lcat_dit_forward` 在 text cross-attn 之后、FFN 之前接入音频分支。
  CUDA 新增 relu、1-D RoPE、speaker attention map kernel（含 CPU stub）。
  修复 `load_linear` 把 bias 名拼成 `xxx.weight.bias` 的旧 bug（DiT 全部 Linear bias 此前被静默跳过）。
  `lcat_audio_test` 对 ComfyUI 参考向量：投影 98304 元素 max=1.69e-02/rms=5.60e-03
  （F32 51k 项累加）、speaker map max=2.98e-08、q_pos max=1.91e-06、k_pos 完全一致；
  端到端 1 层 raw 音频 + speaker masks + 0.5 guidance：shape/finite 通过，
  cond cache 复用 max diff=0，strength 0.5 vs 1.0 输出 max diff=0.131。
  H2/H3 回归与 CPU-only 构建均通过。
- [x] H5 `lcat_dit_forward` 接入引擎函数表
  `lcat_engine.h` 新增 `dit_forward_full` 槽与 `lcat_engine_ops()`，
  `lcat_engine.c` 仅暴露已实现的算子（粗粒度 `dit_forward` 仍为 NULL），
  `lcat_engine_available()` 保持 0 直到 M6 真实出片；todo JSON 把已完成的单步 DiT
  改为仍待办的 `dit_sampler`（DMD/OPSD 8 步）。
  `lcat_ops_test` 通过表分发验证参数校验路径；Windows CPU/CUDA 两套构建与测试通过。
- [x] H6 单步 noise pred 与 ComfyUI 数值对齐
  交付 `work/reference_dit_step.py`：从 ComfyUI 计算图 transcribed 出 F32 参考实现，
  使用真实 ConvRot 反量化权重与固定输入（同一批 `.bin` 由 C 测试读取），支持
  `H6_LAYERS` 控制深度、`H6_DEVICE` 选择 CPU/CUDA 参考、`H6_OUT` 分离输出目录。
  新增 `native/tests/lcat_dit_align_test.c`：读取参考输入/`noise_ref.bin`，调用
  `lcat_dit_forward`，逐元素比较 max abs / RMS / cosine，并单独比较 time embedding
  两行（sigma 与 t=0）。1 层：`max=5.81e-03, rms=2.20e-03, ref_rms=14.11,
  cosine=0.999999988`；2 层：`max=6.11e-03, rms=2.16e-03, ref_rms=10.44,
  cosine=0.999999984`，均 ALL PASS。
  修复 4 个真 bug：输出 `[16,T,H,W]` 的通道 stride 写成 `16*H*W`（应为 `T*H*W`）；
  `build_rope` 把 sin 数组填成 cos/sin 交错值且 LayerNorm  kernel 漏减均值；
  参考脚本先前把 block/head modulation 的 `SiLU -> Linear` 写反、head patch
  permute 漏掉 `pt` 维导致 2×2 patch 转置。修正前 noise pred cosine 仅 0.64，
  修正后逐元素收敛到 F32 GEMM 累加噪声量级。
  G6b 影响：H6 两侧使用完全相同的 context 字节，DiT 数值与 UMT5 深残差偏差解耦；
  G6b 仍作为文本编码器的独立未收敛项保留。
  Windows CUDA / CPU-only 构建通过；`lcat_cuda_test`、`lcat_dit_test`、
  `lcat_dit_full_test`（1 层）、`lcat_audio_test`、`lcat_ops_test` 与 CPU smoke 全通过。

## I. M4 — 音频链路

- [x] I1 Whisper large-v3 编码器（fp16 / int8_convrot 反量化）
  交付 `native/engine/lcat_whisper.c/.h`：`lcat_whisper_encode` 完整实现 16 kHz
  log-mel（400 点 DFT + Slaney filterbank）、Conv1d/Conv2d（im2col + SGEMM）、
  positional embedding、32 层 encoder（LayerNorm + 20 头 self-attn + exact GELU
  FFN）、final LayerNorm，并支持 `[layers+2,1500,1280]` 的 all_layers 输出。
  权重按层流式读取，`lcat_tensor` 自动把 I8 ConvRot 权重反量化为 F32；新增
  `lcat_cuda_gelu_f32`（erf 公式）与 CPU stub，CMake/构建脚本加入 whisper 测试目标。
  原版 ComfyUI 评估：默认 `manual_cast` 直接加载 int8 权重会把 `weight_scale` /
  `comfy_quant` 当成 unexpected key，数值不可信；加入 state-dict 量化元数据检测并
  使用 `mixed_precision_ops(..., full_precision_mm=True)` 后正常。`FP16` 与
  `INT8-FULLMM` 余弦 0.999636、峰值显存约 5.4 GiB（低于 FP16 的 7.4 GiB），热编码
  0.43~0.54 s，因此已把 ComfyUI 默认
  `models/audio_encoders/whisper_large_v3_encoder_fp16.safetensors` 替换为
  int8_convrot 内容，原文件保留为 `.bak`（此替换在 LongCatNative 仓库外完成）。
  新增 `work/reference_whisper.py`：从 ComfyUI 执行图转录 F32 参考，通过
  `torch.ops.comfy_kitchen.dequantize_int8_convrot_weight` 反量化真实权重，
  固定读取 `work/h7/audio.npy`，导出 mel / conv / 每层 hidden / final。
  新增 `native/tests/lcat_whisper_test.c`，逐元素比较 max abs / RMS / cosine。
  1 层：x0 `max=2.3003e-03 rms=5.5105e-05 cos=0.999999998`，final
  `max=4.2071e-03 rms=9.6312e-05 cos=0.999999989`，l0
  `max=1.9654e-03 rms=4.9123e-05 cos=0.999999996`。
  32 层：x0 同上，final `max=1.9728e-01 rms=5.8418e-04 ref_rms=7.7308e-01
  cos=0.999999715`；l20~l31 因深残差动态范围放大（ref max abs≈1.1e3、ref_rms≈5.1）
  max≈2.78e-01，但 RMS 误差 `<6.5e-04`、cosine `>=0.999999992`，不是发散。
  测试容差改为“固定基线 + 参考最大幅值 0.1%”，并新增 cosine 下限
  （x0≥0.999999、final/layers≥0.99999），避免单纯放宽绝对值而削弱检查。
  1 层与 32 层均 ALL PASS；32 层完整编码约 10.8 s（RTX 4090）。
  回归：Windows CUDA 全量构建 + `lcat_ops_test` / `lcat_cuda_test` /
  `lcat_tokenizer_test` 全通过；CPU-only 构建 + smoke / ops 测试通过；
  H6 1 层/2 层 noise pred、H2、H3（1 层）、H4 回归全部 ALL PASS。
- [x] I2 Whisper hidden → MultiTalk 音频 conditioning 投影对齐
  核对 ComfyUI 实际计算图后修正原任务描述：`50` 是 Whisper 的 **50 Hz 帧率**，
  不是输出 token 数。`comfy_extras/nodes_wan.py` 先把 33 层 hidden 组成
  4 组 8 层均值 + final LayerNorm（共 5 层特征），用 `align_corners=True`
  从 50 Hz 线性插值到 25 Hz（1500→750 帧），再由 `get_audio_embeds` 取每帧
  ±2 邻域得到 `[frames,5,5,1280]`；`MultiTalkAudioProjModel` 最终输出
  `[latent_frames,32,768]` context token（非 50）。
  交付 `lcat_whisper_audio_features`（`native/engine/lcat_whisper.c/.h`）：
  支持 `[L,1500,1280]` / `[1,L,1500,1280]` 输入，输出 `[frames,5,5,1280]`，
  可作为 `[1,frames,5,5*1280]` 直接送入 H4 的 `lcat_dit_audio_project`。
  新增 `work/reference_i2.py`：从 I1 的 F32 层输出转录同一计算图，在真实 DiT
  权重上运行 `project_audio_frames`，导出 `feat_ref` / `embed_ref` / `proj_ref`。
  新增 `native/tests/lcat_i2_test.c`，9 帧窗口端到端对齐：features
  `n=288000 max=2.3842e-06 rms=5.5348e-08 cos=1.000000000`；projection
  `n=73728 max=1.6689e-06 rms=1.5461e-07 cos=1.000000000`，
  shape `[9,5,5,1280] -> [1,3,32,768]`，ALL PASS。
  修复一个真 bug：插值源/目标曾共用只按 750 帧分配的缓冲区，却按 1500 帧源
  下标读取导致段错误；改为独立的 `src_planes` / `res_planes` 后消失。
  CMake 与两套构建脚本加入 `lcat_i2_test` 目标；CUDA 全量构建与基础测试、
  CPU-only 构建、I1 1 层/32 层回归均通过。
- [x] I3 双人音频 concat（after 模式）
  按 ComfyUI `project_audio_features` 的 `torch.cat(audio_emb.split(1), dim=2)`
  转录：两位说话人先各自投影为 `[latent_frames,32,768]`，再沿 token 维拼成
  `[latent_frames,64,768]`（speaker1 在前、speaker2 在后；背景行只存在于
  `speaker_masks`，不占音频 token）。
  交付 `lcat_audio_concat_after`（`native/engine/lcat_dit_audio.c/.h`），接受
  `[frames,32,768]` 或 `[1,frames,32,768]`，输出 `[1,frames,64,768]`。
  新增 `work/reference_i3.py`：用同一份 I1 F32 hidden 构造 speaker1，speaker2
  取确定性 0.5 倍副本，从真实 DiT 权重生成 `embed_ref_s1/s2`、`proj_ref_s1/s2`
  与 `concat_ref`。
  新增 `native/tests/lcat_i3_test.c`，9 帧窗口端到端对齐：
  `embed_ref_s1 max=2.3842e-06`、`embed_ref_s2 max=1.1921e-06`、
  `proj_ref_s1 max=1.6689e-06`、`proj_ref_s2 max=1.9073e-06`，
  `concat n=147456 max=0.0000e+00 rms=0.0000e+00 cos=1.000000000`，
  shape `[1,3,64,768]`，ALL PASS。
  CMake 与两套构建脚本加入 `lcat_i3_test`；CUDA 全量构建与基础测试、
  CPU-only 构建、I2 与 H4 回归均通过。
- [x] I4 音频编码器单测
  新增 `scripts/test-audio.cmd`，一次性运行 I1（1 层 + 32 层 Whisper）、I2
  （hidden → MultiTalk 投影）、I3（双人 concat after）与 H4（speaker map /
  positions / audio cross-attn）回归；参考数据由仓库外 ComfyUI 脚本离线生成，
  原生测试本身不依赖 Python。
  实测套件输出 `[OK] audio encoder suite passed`：1 层 Whisper
  `final max=4.2071e-03 cos=0.999999989`；32 层 `final max=1.9728e-01
  rms=5.8418e-04 cos=0.999999715`，全层 OK；I2 features/projection 与 I3
  concat 均 ALL PASS；H4 投影 `max=1.192e-06`、speaker map `max=2.980e-08`、
  q_pos `max=1.907e-06`，端到端 shape/finite/cache 复用通过。
  `lcat_whisper_test` / `lcat_i2_test` / `lcat_i3_test` 已加入 CUDA 与
  CPU-only 两套构建目标，Windows 双平台构建均通过。

## J. M5 — 8 步采样与 LoRA

- [x] J1 `BasicScheduler(simple, steps=8)` + `SplitSigmas(step=4)`
  交付 `native/engine/lcat_sampler.c/.h`：`lcat_sigma_simple` 按长猫 flow 模型
  `shift=7.0` 的 1000 步 sigma 表实现 ComfyUI `simple_scheduler`，
  `sigma_i = t*7 / (1 + 6*t)`、`t=(i+1)/1000`，`steps=8` 输出 9 个 sigma；
  `lcat_sigma_split` 按 `sigmas[:step+1]` / `sigmas[step:]` 切分，`step=4`
  时两段各 5 个值且共享 `sigma[4]`。
  新增 `work/reference_j1.py` 直接从 ComfyUI `LongCatVideo` 的
  `model_sampling` 与 `calculate_sigmas(..., "simple", 8)` 导出 reference，
  避免手工猜测调度表。新增 `native/tests/lcat_j1_test.c` 逐元素对齐：
  `sigmas = [1.0, 0.98, 0.95454544, 0.92105263, 0.875, 0.80769229,
  0.7, 0.5, 0.0]`；split1/split2 在 `0.875` 处重叠。
  测试 `sigmas/split1/split2` 三项均 `max=0.0000e+00 rms=0.0000e+00 ALL PASS`，
  验证 overlap 与长度（5+5）。CMake、CUDA/CPU-only 构建脚本加入
  `lcat_sampler.c` 与 `lcat_j1_test`；两套构建与 CUDA 基础测试通过。
- [x] J2 OPSD 4 步（`add_noise=True`, cfg=1）
  交付 `lcat_sigma_predict_fn` 与 `lcat_sample_opsd4`：在 `lcat_sampler.c/.h`
  中用 J1 的 split1（`[1.0, 0.98, 0.95454544, 0.92105263, 0.875]`）
  做 CONST/FLOW Euler。初值 `x = sigma_0*noise + (1-sigma_0)*latent`，
  每步调用 velocity 回调并按 `x += v*(sigma_next-sigma)` 更新，
  最后按 ComfyUI `KSAMPLER.sample()` 补上 `inverse_noise_scaling`，
  即 `x/(1-0.875)`（×8）；该缩放使输出可直接作为 DMD 阶段的 latent 输入。
  新增 `work/reference_j2.py` 调用 ComfyUI `sample_euler` 生成参考；
  调试发现参考最初漏掉 `inverse_noise_scaling`，造成固定 8 倍差
  （`got=-0.8755699` vs `ref=-0.1094462`），补齐后差值归零。
  `native/tests/lcat_j2_test.c` 对齐结果：
  `opsd4 n=16 max=0.0000e+00 rms=0.0000e+00 ALL PASS`。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_j2_test`；两套构建及
  CUDA/CPU 测试均通过。
- [x] J3 DMD 4 步（`add_noise=False`, cfg=1）
  交付 `lcat_sample_dmd4`：复用 J2 的 CONST/FLOW Euler 内核，但走
  `SplitSigmas(step=4)` 的第二段 `[0.875, 0.80769229, 0.7, 0.5, 0.0]`。
  按 `SamplerCustom(add_noise=False)`，`Noise_EmptyNoise` 为零噪声，
  `CONST.noise_scaling(0.875, 0, latent)` 给出初值 `x0 = 0.125*latent`；
  末段 sigma 为 0，因此 `inverse_noise_scaling` 是恒等变换，输出即最终 latent。
  新增 `work/reference_j3.py` 调用 ComfyUI `LongCatVideo` 的 `model_sampling`
  与 `sample_euler` 生成参考，完整保留 `noise_scaling` /
  `inverse_noise_scaling` 调用顺序。`native/tests/lcat_j3_test.c` 对齐结果：
  `dmd4 n=16 max=7.4506e-09 rms=1.8771e-09 ALL PASS`。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_j3_test`；两套构建及
  CUDA/CPU 测试均通过。
- [x] J4 Euler sampler
  把 J2/J3 共用的内部 Euler 循环提炼为公开 `lcat_sample_euler`：
  `lcat_euler_options` 携带 `add_noise` 与可选 `lcat_euler_step_fn`，
  可对任意 sigma 段执行 CONST/FLOW Euler，并在每步 denoiser 之后、
  Euler 更新之前回调，参数含 `step/sigma/sigma_next/x/velocity`，
  与 ComfyUI `sample_euler` 的 callback 时机一致，供 J7 日志复用。
  `lcat_sample_opsd4` / `lcat_sample_dmd4` 改为薄封装，分别用
  `{add_noise=1}` 与 `{add_noise=0}` 调用通用接口，确保单一实现。
  新增 `native/tests/lcat_j4_test.c`：用硬编码 S1/S2 sigma 段直接调
  `lcat_sample_euler`，同时验证两段数值与 J2/J3 参考一致，且
  step callback 均被调用 4 次、sigma 序列与期望完全一致。
  结果 `euler-opsd max=0.0000e+00`、`euler-dmd max=7.4506e-09`、
  两段 `step log count=4 OK`，`ALL PASS`；J2/J3 回归仍全绿。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_j4_test`；两套构建与测试通过。
- [x] J5 LoRA rank128 模块表（DMD/OPSD）+ BypassModelOnly
  新增 `native/engine/lcat_lora.c/.h`：解析两张 rank128 LoRA safetensors
  头部（各 1440 tensors），为 DMD/OPSD 各构建 48 层 × 10 模块表
  （`self_attn.q/k/v/o`、`cross_attn.q/k/v`、`ffn.w1/w2/w3`），
  记录 rank、alpha、in/out dim 与完整权重键名。
  `lcat_lora_ctx` 同时持有两张卡，`lcat_lora_set_active()` 只切换
  active adapter 与 strength（工作流 DMD=1.0、OPSD=0.5），底模不重载，
  对应 ComfyUI `LoraLoaderBypassModelOnly` 语义。
  `lcat_lora_delta()` 实现 bypass 增量
  `up(down(x)) * (strength * alpha / rank)`，F32 累加。
  新增 `work/reference_j5.py` 用真实 BF16 权重生成参考；
  `native/tests/lcat_j5_test.c` 验证两卡各 480 模块、模块元数据
  （alpha=64、rank=128、4096→4096）与 DMD/OPSD delta：
  `lora-dmd max=2.7940e-09`、`lora-opsd max=5.2387e-10`，`ALL PASS`。
  本任务范围为模块表与切换/增量内核；把 delta 挂到 DiT 线性层及
  LoRA 权重常驻/换入策略留待 J6/K6 的采样与显存调度阶段。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_lora.c` 与 `lcat_j5_test`；
  两套构建与测试均通过。
- [x] J6 分段采样：93 帧/段、overlap 13、25 fps
  新增 `native/engine/lcat_segment.c/.h`：`lcat_segment_plan()` 按真实工作流
  子图的数学表达式生成分段表。默认 `length=93`、`overlap=13`、`fps=25`，
  `stride=length-overlap=80`，迭代数
  `max(1, ceil((duration*25 - overlap) / stride))`；每段
  `frame_offset = i*stride`、`noise_seed = base_seed + i`（mod 2^64）、
  首段 `trim_frames=0`、后续段裁掉按 4 帧对齐后的 overlap（13）。
  调度表同时给出 `target_frames = ceil(duration*fps)` 与
  `total_frames = overlap + count*stride`，供 K3 overlap 拼接使用。
  新增 `work/reference_j6.py` 直接读取工作流 JSON 中的
  `ComfyMathExpression` 节点字符串并求值，而非手写公式。
  `native/tests/lcat_j6_test.c` 覆盖 5 个时长（含 6.92s 整除边界、
  8s/20.5s 非整除及 64 位 seed 溢出）：
  `case0..case4` 全部 `OK`，`ALL PASS`。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_segment.c` 与 `lcat_j6_test`；
  两套构建与测试均通过。
- [x] J7 逐步 sigma / noise pred 与 ComfyUI 日志对齐
  核对 ComfyUI `sample_euler` 回调参数后确认：`callback` 收到当前 `x`、
  `sigma_hat` 与 denoiser 输出 `denoised`；LongCat 为 CONST/FLOW，回调里的
  velocity 应按 `v = (x - denoised) / sigma_hat` 还原。新增
  `work/reference_j7.py`：用同一个 16 元素噪声/latent 分别执行 OPSD
  （`sigmas[:5]`，真实噪声）与 DMD（`sigmas[4:]`，零噪声）段，记录每步
  `sigma_hat/x/v` 到 `j7/opsd.txt`、`j7/dmd.txt`，并额外导出
  `noise.bin` / `latent.bin`，确保原生测试与 ComfyUI 使用完全相同的初值。
  新增 `native/tests/lcat_j7_test.c`：从 `lcat_sigma_simple(8)` +
  `lcat_sigma_split(4)` 得到两段 sigma，调用 J4 的 `lcat_sample_euler`
  与 `lcat_euler_step_fn`，逐步比较 sigma、当前 x 与 velocity，而不只是核对
  最终输出。对齐结果：OPSD `steps=4/4 sigma=0.0000e+00 x=0.0000e+00
  v=8.9407e-08 OK`；DMD `steps=4/4 sigma=0.0000e+00 x=3.7253e-09
  v=3.7253e-09 OK`，均 ALL PASS（残差为参考文本 9 位小数与 F32 累加量级）。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_j7_test`；CUDA 全量构建和
  `lcat_ops_test` / `lcat_cuda_test` / `lcat_tokenizer_test` 基础测试通过，
  J1–J6 全部回归通过；CPU-only 构建和 smoke / ops / J4 / J7 测试通过。

## K. M6 — Wan2.1 VAE 与真实出片

- [x] K1 Wan2.1 VAE（z_dim=16，非 Wan2.2 的 48）
  新增 `native/engine/lcat_vae.c/.h`：`lcat_vae_probe()` 只读 safetensors
  头部即可识别 ComfyUI 的 Wan2.1 VAE 分支，校验 `conv2.weight` 推导出的
  `z_dim=16`、`decoder.head.0.gamma` 的 `dim=96`、输入输出通道 3、
  时间/空间上采样 4×/8×、194 个 BF16 张量，并明确拒绝 Wan2.2 专属的
  `decoder.upsamples.0.upsamples.0.residual.2.weight` 布局键。
  新增 `work/reference_k1.py`：按 `comfy/sd.py` 的 Wan2.1 判定分支从真实
  权重推导 ddconfig，实例化 `comfy.ldm.wan.vae.WanVAE` 后核对全部 194 个
  key 与 shape，导出 `k1/vae_info.txt`。
  `native/tests/lcat_k1_test.c` 对真实
  `vae/wan_2.1_vae.safetensors` 的探针结果与 ComfyUI 参考逐项比较：
  `tensor_count=194`、`bf16_tensors=194`、`z_dim=16`、
  `latent_channels=16`、`dim=96`、`image_channels=3`、
  `conv_out_channels=3`、`upscale_temporal=4`、`upscale_spatial=8`、
  `wan22_layout=0`，全部 OK，并验证缺失路径会返回错误；ALL PASS。
  调试中确认 attention 的 `to_qkv` 是 4-D Conv2d 权重、decoder 内部
  dim=384（head 的 96 是 2×2 unpatchify 后通道），已据此修正探针校验。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_vae.c` 与 `lcat_k1_test`；
  CUDA 全量构建与基础测试、CPU-only 构建与 smoke / J7 回归均通过。
- [x] K2 conv3d / group_norm CUDA kernel
  按 ComfyUI 实际 `comfy/ldm/wan/vae.py` 修正任务表述：该 VAE 的归一化层是
  channel-first `RMS_norm`，不是 group_norm。
  新增 `native/engine/lcat_vae_ops.c/.h`：`lcat_vae_conv3d_f32()` 支持
  PyTorch `[O,I,KT,KH,KW]` 权重、front-only temporal padding、对称空间
  padding 与任意时间/空间 stride；`lcat_vae_rms_norm_f32()` 按
  `F.normalize(x, dim=1) * sqrt(C) * gamma` 对齐。
  新增 `lcat_cuda_vae_conv3d_f32()` / `lcat_cuda_vae_rms_norm_f32()`
  及 CPU-only stub；CUDA 版采用逐输出元素/逐像素 kernel，显式上传、同步、
  回拷，错误通过 last-error 上报。
  新增 `work/reference_k2.py`：用 PyTorch F32 `F.conv3d` / `F.normalize`
  生成三种 VAE 实际形态的参考——3×3×3 causal、3×1×1 stride-2
  time_conv、1×1×1 latent conv——以及 `[8,5,6,7]` RMSNorm。
  `native/tests/lcat_k2_test.c` 对齐结果：
  `conv_res` CPU/GPU `max=4.7684e-07/2.3842e-07`，
  `conv_time` `1.1921e-07/1.1921e-07`，
  `conv_point` `5.9605e-08/5.9605e-08`，
  `rms` `3.5763e-07/4.7684e-07`，全部 OK，ALL PASS。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_vae_ops.c` 与 `lcat_k2_test`；
  CUDA 全量构建与基础测试通过，CPU-only 构建及 K2 测试通过。
- [x] K3 latent → RGB 解码，分段 overlap 拼接
  新增 `native/engine/lcat_vae_decoder.c/.h`：加载 Wan2.1 VAE 的
  `conv2.*` + `decoder.*` 权重（BF16→F32），按 ComfyUI
  `comfy/ldm/wan/vae.py` 转录完整 decoder：16 通道 latent 先做 Wan21
  `process_out`（mean/std），再经 16→384 Conv3d、两个 384 通道
  residual block、单头空间 attention、四段 upsample（3×3×3 causal、
  3×1×1 time_conv、2D nearest-exact + Conv2d）、96 通道 head，输出
  `[3, 4T-3, 8H, 8W]`。整段因果卷积等价于参考的 1+2+2… feat_cache 流式
  解码；`LCAT_VAE_DUMP` 可导出逐阶段激活用于诊断。
  新增 `lcat_vae_stitch_frames()`：按 J6 调度表把各段解码帧拼接，首段全保留，
  后续段裁掉 `trim_frames`（overlap=13 时为 13），总数与
  `schedule.total_frames` 一致。
  新增 `work/reference_k3.py`：从 ComfyUI `WanVAE` 加载真实权重，在同一个
  `[1,16,3,2,2]` latent 上以 F32 解码并导出 `rgb_ref.bin`（输出
  `[1,3,9,16,16]`）；同时用 forward hook 导出各阶段激活。
  `native/tests/lcat_k3_test.c` 对齐结果：RGB `n=6912 max=3.2485e-06
  rms=6.2168e-07 cos=1.000000000 OK`；J6 8 秒三段拼接
  `frames=253 n=3036 max=0.0000e+00 OK`，ALL PASS。
  调试中定位并修正一个真结构错误：曾按 h3 的 Wan2.2 实现加入 `dupup`
  残差捷径，但 Wan2.1 `Resample` 直接返回空间 Conv2d 输出；移除后
  up0~up3 的 cosine 从 0.76~0.95 收敛到 1.0。
  CMake、CUDA/CPU-only 构建脚本加入 `lcat_vae_decoder.c` 与
  `lcat_k3_test`；CUDA 全量构建及 K1/K2/K3/J7/CUDA 回归通过，
  CPU-only 构建与 K3 测试通过。
- [x] K4 FFmpeg 写 MP4（h264 + 音轨）
  新增可加性 C ABI `lcatrt_write_mp4(handle, output, rgb_f32, frames, width,
  height, fps, audio_path, error, error_size)`，`LCATRT_ABI_VERSION` 仍为 1。
  输入是 K3 VAE 解码后的 `[frames,3,H,W]` F32（范围 [-1,1]），native 端
  clamp/量化成 RGB24，经 `ffmpeg -f rawvideo -pix_fmt rgb24 -i pipe:0`
  写入 stdin，以 libx264 + `yuv420p` + CRF 18 编码 MP4。可选音轨走
  `-c:a aac -af apad -t frames/fps`，短音频补静音、长音频截断，确保封装
  时长与视频帧严格一致。`lcatrt_probe_media()` 的 ffprobe 字段新增
  `nb_frames`，便于真实文件验证。
  `include/lcatrt.h`、`src/lcatrt.def`、.NET `NativeMethods/LcatRuntime/
  RuntimeHost` 同步补齐；`src/lcat_media.c` 复用现有 `ff_path()` 解析
  ffmpeg/ffprobe 路径。
  新增 `native/tests/lcat_k4_test.c`：生成 32×24、10 帧、25 fps 渐变帧，
  并写出 0.8 秒 WAV 验证音轨截断。CUDA/CPU-only 两次全量构建通过；
  `lcat_k4_test` 在无音轨和有音轨两种情况下均 ALL PASS，ffprobe 校验
  `codec_name=h264`、`width=32`、`height=24`、`nb_frames=10`、
  `duration=0.400000`，有音轨含 AAC audio stream；非法帧数、奇数宽、
  缺失音频均按 `LCATRT_ERR_INVALID_ARGUMENT` 拒绝。
  `lcatrt_smoke`/J7/K1/K2/K3 回归 ALL PASS，.NET Release 构建通过。
- [x] K5 模式 1/2 端到端出片，`Generate(dry_run=false)` 返回真实 MP4
  `gen_run()` 将 premium/sol 的 `umt5+whisper+dit_forward+wan_vae_decode`
  分派给新增的 `gen_longcat()`：ffmpeg 解码参考图/音频 → UMT5 文本编码 →
  Whisper large-v3 音频编码 → MultiTalk 投影 → J6 分段计划 →
  OPSD4+DMD4 采样 → Wan2.1 VAE 解码 → overlap 拼接 → K4 MP4 写入。
  新增 `lcat_media_decode_image()` / `lcat_media_decode_audio()`，结果 JSON
  在 `dry_run:false` 时如实列出 VAE encoder 近似、LoRA delta/sol_attn 未注入、
  UMT5 G6b 与 Whisper 30 s 窗口缺口（sol_attn 后在 L1 中完成模式 2 接入）。
  调试中修复两个真 bug：Wan2.1 第二个 up block 的 `BLOCK_IN[1]` 应为 192，
  此前按 384 从上一块输出多读一倍，2×2 latent 下数值仍对齐但 8×8 会堆破坏；
  K5 的 DiT 调用必须设置 `num_speakers=1`，否则单说话人音频投影无法进入
  cross-attn。另将 `lcat_engine_available()` 改为 1 并更新 TODO/selftest 文案，
  smoke 与 ops test 同步到新的真实出片状态。
  新增 `native/tests/lcat_k5_test.c`：32×32、25 fps、0.4 s、两段生成，
  对 mode 1/2 都验证 `status:ok`、`dry_run:false`、`video/mp4`，并用 ffprobe
  校验 `h264`/`aac`/`32×32`/`nb_frames=10`/`duration≈0.4s`。
  CUDA 全量构建与 K5 真出片测试 ALL PASS，CPU-only 全量构建及 smoke/K3/K4
  回归通过，.NET Release 构建通过；实测两个 MP4 均约 9.8 KB。
- [x] K6 24GB 显存调度：DiT 与 VAE 不常驻同时
  新增内部 `k6_vram_plan()`：读取 `lcatrt_device_info()` 的真实显存预算，
  按 DiT 权重文件与文档化的 9.5 GB VAE 运行时张力估算常驻集合。RTX 4090
  实测预算 24564 MB，DiT 15234 MB，VAE 9728 MB，激活余量 2048 MB；
  三者同时需要 27010 MB，明确标记 `exclusive_required:true`，换入换出后的
  峰值驻留为 17282 MB，低于预算。策略名 `dit_streaming_vae_ephemeral`
  随真实生成结果以 additive JSON 的 `vram_plan` 字段返回，dry-run 不变。
  执行侧把 VAE decoder 从分段循环外移到每段采样结束之后才加载，并在
  `lcat_wan21_vae_decode()` 返回后立即释放，下一段采样前 VAE 不再驻留；
  UMT5/Whisper/DiT 权重仍按 safetensors 逐层流式读取。新增 `vae_load` /
  `vae_release` 进度与 phase 时间点，`lcat_k5_test` 对两段都验证成对出现，
  同时检查 `vram_plan` 与驻留策略。
  CUDA 全量构建 + K5/K6 真出片测试 ALL PASS（两模式 MP4 仍是 10 帧/
  0.4 s/H.264/AAC），CPU-only 构建与 smoke/K3/K4 回归通过，
  .NET Release 构建通过。

## L. M7 — 增量模式

- [x] L1 模式 2 sol_attn（tau=1.3、token_aug=256、dense_blocks=0,1,46,47）
  核对 `comfy_kitchen` 的 eager/CUDA 参考与 `LongCatSolAttention` 节点后确认：
  `token_aug=256` 是每查询块的额外 token 路由数；编译核按行直方图分箱选
  择，而 eager 参考完全忽略该参数。start_percent=0.15 经 ComfyUI
  `percent_to_sigma`（FLOW shift=7，t=0.85）得 `sigma_start=0.975409836`，
  end_percent=1.0 → `sigma_end=0`，因此 OPSD 首步 sigma=1.0 仍走 dense。
  交付 `native/engine/lcat_sol_attn.c/.h`：64-token 分块、块均值 K / 求和 V
  代理、tau-sigma 阈值路由、对角±1 与 sink 块强制精确、未路由块按长度加权
  的池化项参与同一 softmax、`token_aug` 整块路由（F32 近似）；
  `lcat_sol_attn_should_use()` 按 sigma / token 数 / dense_blocks 位掩码门控。
  CUDA 新增 pool / stats / route / out 四个 kernel 与 CPU stub；诊断并修复
  out kernel 分母被 128 线程重复累加的真 bug（修复前输出只有参考的 1/128）。
  接入 `lcat_dit_options.sol_attn`：`lcat_dit_forward` 的 noise self-attn 在
  非 dense 层先前置 cond_len 个零查询行使块对齐，令前 `ceil(cond_len/64)`
  个 key 块成为 sink，只取回 noise 输出行；`lcatrt.c` 模式 2 从请求读取
  `sol_tau/sol_token_aug/sol_start_percent/sol_min_tokens`（默认
  1.3/256/0.15/12288），结果 JSON 新增 `sol_attn` 配置并更新
  `conditioning_note`，模式 1 保持 dense。
  新增 `work/reference_l1.py`：用 `ck.sol_attn` 的 eager F32（token_aug=0）
  与 CUDA bf16（token_aug=0/256）在固定 q/k/v（T=192/384、H=4、128 维，
  sink=[0,2)）上导出参考，并从 ComfyUI `LongCatVideo` 的 model_sampling
  导出 sigma 窗口。
  `native/tests/lcat_l1_test.c` 对齐结果：CPU/CUDA F32 vs eager
  `max=2.24e-07/1.64e-07, cos=1.000000000`；vs 编译核 INT8
  `max=2.06e-03/1.69e-03, cos>=0.999975`；token_aug=256 的 F32 整块路由
  vs 编译核 `max=1.32e-02/7.24e-03, cos>=0.999757`（非逐位一致，已在结果
  JSON 标注）；门控 8 例（dense 层、sigma 边界、min_tokens）全 OK。真实权重
  单层 DiT 集成：dense_blocks 强制时与 dense 输出
  `max=0.0000e+00`，开启路由后输出 finite 且确实改变
  （`max_diff=4.69e+01`，tau=3.0 压力参数）。
  CUDA / CPU-only 两套构建与 L1 测试均 ALL PASS；ops / cuda / tokenizer /
  J7 / K1 / K4 与 H2、H3、H4、H6 DiT 回归全绿；.NET Release 构建通过。
  K5 端到端测试在本机 VAE 解码阶段崩溃（用改动前的 DLL 复现同样崩溃），
  属既有环境问题而非 L1 回归；L1 已用真实权重单层 DiT 直接验证接入路径。
- [x] L2 模式 3 RealESRGAN x2 超分
  核对 `spandrel.architectures.ESRGAN.__arch.RRDBNet` 与其 `block.py` 后确认真实
  图：`pixel_unshuffle(2)` → `conv_first` → `ShortcutBlock(23 RRDB + conv_body)`
  → 两次 nearest-up2 + conv → `conv_hr` → `conv_last`；每个 RRDB 含 3 个
  `ResidualDenseBlock_5C`，RDB 的 conv1~conv4 使用 LeakyReLU(0.2)，conv5 在
  `CNA` 模式下**不激活**，RDB 残差 0.2、RRDB 整体还有第二次 0.2 残差。
  离线脚本 `work/reference_l2.py`（仓库外 work/ 缓存，和其他参考数据一致）把
  `.pth params_ema` 导出为 702 个 tensor 的
  `RealESRGAN_x2plus.safetensors`，并从与原生 RGB24 路径完全一致的
  `uint8/255` 量化输入导出 F32/RGB24 参考。
  交付 `native/engine/lcat_realesrgan.c/.h`：safetensors 加载 351 组 conv
  weight/bias、F32 CPU 与 CUDA 3×3 conv、pixel_unshuffle、nearest-up2、
  concat、LeakyReLU、RRDB/RDB 残差链和 `lcat_realesrgan_upscale_rgb24()`；
  `lcat_cuda.h/.cu` 新增 `lcat_cuda_conv2d_f32()`，CPU-only 构建补 stub，
  CMake 与两套构建脚本加入 `lcat_l2_test`。
  调试并修复 4 个真 bug：CUDA conv 中 256 个线程各自计算完整 `acc` 再 reduce
  （输出被放大 256 倍，深网络变 NaN），改为按 `C*3*3` tap 分片；`ShortcutBlock`
  残差曾错误地放在每个 RRDB 内并移动已释放内存，改为 23 个 RRDB 后只加一次；
  RDB conv5 被多余地激活；RRDB 整体 0.2 残差漏接（此前 23 层累计放大到
  `1.44e+13`）。参考输入也从未量化的 F32 改为量化 RGB24，消除 RGB 对照的
  伪失败。
  新增 `native/tests/lcat_l2_test.c`：先做 CUDA conv 逐元素自检
  `max=1.862645e-08`，再对 32×24→64×48 固定帧对齐 spandrel F32：
  `n=9216 max=1.263618e-05 rms=1.134013e-06 cos=1.000000000`；
  RGB24 取整后 `max_byte=0 mismatch(>1)=0/9216`。
  运行时接线：新增 `lcat_media_decode_video()` 用 ffprobe 读取几何/fps 并经
  ffmpeg 解码为平面 RGB24；`lcatrt.c` 的 mode 3 先走 mode 2 的 sol 快速底片，
  再解码/超分/重编码 H.264+AAC，结果 JSON 新增 `super_resolution`
  （backend/scale/model/frames）和 mode 3 `conditioning_note`，输出路径为
  `<base>_sr2x.mp4`，`width/height` 报告放大后的尺寸。`lcat_engine.c` 的
  SR todo 更新为 FP16 与流式批处理两个剩余优化项；build info 现在声明
  modes 1/2/3 均可真实出片。
  K5 端到端测试扩展 mode 3，并用 `LCAT_K5_ONLY=3` 支持单模式回归：
  32×32 底片超分到 64×64，`status:ok`、`dry_run:false`、10 帧/0.4 s、
  H.264+AAC、27708 bytes，`upscale_decode/esrgan_forward/upscale_encode`
  阶段均出现，`[ALL PASS]`。同时修正 `k5_phase()` 的 `clock_t`/秒单位混用，
  mode-3 阶段时间戳不再为负。
  CUDA 全量构建、L2/L1/ops/cuda 回归、CPU-only 全量构建与 smoke、
  .NET Release 构建均通过。质量缺口：当前 RRDBNet 是 F32 且每次 conv
  逐帧上传/下载，FP16 tensor-core 与批量流式管道仍待优化；G6b UMT5
  全栈偏差仍独立于本任务。
- [x] L3 模式 4 MuseTalk 1.5 唇形同步 UNet
  核对 `musetalk_fast.py` 实际使用的 diffusers `UNet2DConditionModel` 与
  `musetalk.json`：`in_channels=8`、`out_channels=4`、`cross_attention_dim=384`、
  `attention_head_dim=8`、通道 `[320,640,1280,1280]`、每层 2 个 resnet、
  前 3 个 down block 带下采样、up block 各 3 个 resnet；输入
  `[B,8,32,32]` + `[B,50,384]` + 单个 timestep，输出 `[B,4,32,32]`。
  离线脚本 `work/reference_l3.py`（仓库外 work/ 缓存）把 `unet.pth` 导出为
  686 tensor 的 `unet.safetensors`，在 TF32 关闭的 CUDA F32 上固定 sample/
  audio，导出 t=0/100 的最终输出与 conv_in、down0~3、mid、up0~3、
  conv_norm_out/conv_out 以及首块细粒度激活。
  交付 `native/engine/lcat_musetalk.c/.h`：safetensors 加载并把 Linear/Conv
  权重在加载时预转置为 row-major `[K,N]`；conv 用 im2col + GEMM，attention
  复用 `lcat_cuda_attention_f32`，CPU-only 走 F32 回退；完整实现 sinusoidal
  time embedding + 两层 time MLP、GroupNorm/SiLU、ResNet2D、Transformer2D
  （self/cross attn、GEGLU、proj_in/out）、downsample/upsample、mid block、
  skip 拼接、conv_norm_out/conv_out。`CMakeLists.txt` 与两套构建脚本加入
  `lcat_musetalk.c` 与 `lcat_l3_test`；`lcat_engine.c` 的 MuseTalk TODO 改为
  F32 UNet 已落地、FP16 与前后向混合仍待办。
  调试并修复 7 个真 bug：CUDA helper 自行分配输出但调用方仍用旧指针；
  Conv 输出停留 token-major 未转回 planar；cross-attn 的 K/V 张量误用 query
  长度 1024 而实际只有 50 个 audio token，导致越界读触发段错误；GEGLU 按
  展平张量对半切而不是按 token 的特征维切；三个 downsampler 曾全部放到
  第 4 个 down block 之后；上采样 skip 张量被提前 free 造成双重释放；
  time embedding 在第一个 Linear 之前误加 SiLU（diffusers 是
  Linear→SiLU→Linear）。诊断期间用 `LCAT_MT_DEBUG` / `LCAT_MT_DUMP` 做
  阶段级定位，不改默认行为。
  新增 `native/tests/lcat_l3_test.c`：对真实 3.2 GB UNet 权重与 diffusers
  F32 参考逐元素比较。最终对齐 `t=0 max=3.10e-06 rms=4.09e-07`、
  `t=100 max=1.97e-06 rms=4.07e-07`，两者 `cos=1.000000000`，均 OK。
  CUDA 全量构建、L3/L2/L1/ops/cuda/tokenizer/J7/K1/K4 回归通过；
  CPU-only 全量构建通过，L3 测试按设计 SKIP（CPU 全图对 850M 参数参考帧
  过慢）；.NET Release 构建通过。
  边界：本任务只交付唇形同步 UNet 算子与数值对齐；模式 4 完整出片仍需
  SD-VAE base-clip 缓存、Whisper 50 fps 分块、68 点/ jaw mask、前后向混合
  与 NVENC 管道（见 kMuseTodo，后续 L5/M3 处理）。
- [x] L4 双人 SAM3 文本掩码分离（若需外部模型则明确边界）
  核对 `longcat_avatar_2speakers.json` 与 ComfyUI `SAM3_Detect` 后确认：真实
  双人链路用 `sam3.1_multiplex_fp16.safetensors` 对 `"woman"` / `"man"` 文本提示
  生成两张 mask，经过 `MaskPreview` 进入 `LongCatAvatarToVideo.mode.mask_1/mask_2`；
  ComfyUI 再把 mask 按 nearest-exact 缩放到渲染尺寸、按 nearest 降到
  `(height//16,width//16)`，二值化后拼成 `[speaker1,speaker2,background]`
  的 `speaker_masks`。该 checkpoint 当前未安装，且完整文本检测/SAM decoder/
  CLIP 文本编码/1008² 预处理无法在 Python-free 原生工程内即时复刻，因此明确
  边界为外部预处理；原生端只消费已生成的 mask。
  交付 `mask_1_path` / `mask_2_path` 两个 additive 请求字段（公共 C ABI 仍为
  v1）：`lcat_media_decode_speaker_mask()` 用 FFmpeg gray + nearest 解码到目标
  渲染尺寸，再用与 `F.interpolate(..., mode="nearest")` 一致的下采样索引取到
  DiT mask 网格；`lcat_speaker_masks_build()` 生成三通道 F32。runtime 的
  `gen_longcat()` 现在读取 `audio2_path`，两路 Whisper large-v3 编码后各自
  生成 `[frames,5,5,1280]`，拼成 `[2,frames,5,5*1280]` 交给
  `lcat_dit_audio_project()`，输出 `[2,frames,32,768]`；
  `k5_predict_ctx` 同步设置 `num_speakers=2`、`speaker_masks` 与
  `speaker_masks_count`，由 H4 的 speaker attention map / positions 和音频
  cross-attn 消费。短的第二路音频补静音，长音频按主音轨 30 s 窗口截断；
  缺少 `audio2_path` / 任一 mask 在推理前明确返回 `LCATRT_ERR_INVALID_ARGUMENT`。
  `lcat_pipeline_plan()` 在 dual 阶段参数中列出三份外部输入、mask 通道顺序与
  `sam3_boundary`；生成结果新增 `dual_speaker` 对象，报告路径、mask 网格、
  外部边界与 `planned_external_mask_boundary` / `consumed_by_dit_audio_attention`
  状态。`lcat_engine_todo_json()` 为模式 1/2/3 增加 `sam3_text_detector`
  外部边界说明。.NET `LcatGenerateRequest`、WebUI `GenerateApiRequest`、前端双人
  面板同步增加两张 mask 的上传与透传。
  新增 `native/tests/lcat_l4_test.c` 与 `lcat_l4_test` target：用 PGM 掩码验证
  4×4 speaker 网格的逐像素最近采样、`[1,1,0,0]/[0,0,0,1]/[0,0,1,0]` 三通道
  语义、dry-run 的 SAM3 边界声明，以及缺少第二音频/第二 mask 的显式错误；
  CUDA 与 CPU-only 两套构建均通过，测试 ALL PASS。
  回归：CUDA 全量构建 + L4/I3/H4/L1/L2 测试、`LCAT_K5_ONLY=3` 真出片
  （10 帧/0.4 s、H.264/AAC、27708 bytes）、CPU-only 全量构建 + L4/smoke/ops、
  .NET Release 构建均通过。模式 4 MuseTalk 仍不含 68 点/jaw mask；本任务不
  声称原生实现 SAM3 检测器。
- [x] L5 四种模式全部真实出片，WebUI 去掉 dry-run 默认
  在 L5a/L5b/L5c 三个子任务之上完成整体验收：模式 1/2/3 由 OPSD4+DMD4 +
  Wan2.1 VAE + FFmpeg 链路真实出片，模式 4 由 Whisper tiny → MuseTalk UNet →
  SD-VAE → Lanczos4+mask paste → FFmpeg 链路真实出片。D7 已把 WebUI 默认改为
  `dry_run=false`，「仅查看执行计划」改为显式勾选；L5c 已接入 face cache 上传。
  四模式逐项 ffprobe 校验：模式 1/2 为 32×32/10 帧/0.4 s、模式 3 为
  64×64/10 帧/0.4 s、模式 4 为 512×512/10 帧/0.4 s，均为 H.264/AAC。
  统一回归 `lcat_m3_test` 与独立 `lcat_k5_test` / `lcat_l5c_mp4_test` 均 ALL PASS。
  - [x] L5a SD-VAE（AutoencoderKL）decoder 原生移植与 diffusers 数值对齐
    交付 `native/engine/lcat_sd_vae.c/.h` 与 `native/tests/lcat_l5_vae_test.c`：
    F32 decoder 全图——conv_in、mid 双 ResNet+AttnBlock、4 个 up block
    （GroupNorm32/SiLU/ResNet/nearest 2×+conv）、conv_norm_out/conv_out、
    RGB24 量化；2-D/4-D 权重在加载时统一转置成 matmul-ready `[K,N]`。
    核对 MuseTalk 真实链路后修正参考导出 `work/reference_l5_vae.py`：必须用
    `AutoencoderKL.from_pretrained(sd-vae/)`（MuseTalk 自身的加载方式），
    不能用 `from_single_file()`——后者静默丢弃 GroupNorm affine 权重
    （weight=1/bias=0），会产生假偏差。
    调试并修复 5 个真 bug：conv/linear bias 名替换漏写终止 NUL 导致所有 bias
    未加载；4-D/2-D 权重未转置；VAE AttnBlock 在新版 diffusers 中是 nn.Linear
    而非 1×1 Conv2d；注意力张量平面/行主序混用；alias 张量双重释放。
    `LCAT_SD_DEBUG` / `LCAT_SD_DUMP` 仅用于阶段诊断，默认关闭。
    实测对 MuseTalk 1.5 真实 sd-vae 权重与修正后的 diffusers F32 参考：
    decoder `n=196608 max=4.768372e-06 rms_err=8.782962e-07
    ref_rms=9.912426e-01 cosine=1.000000000`；RGB24
    `196608 bytes mismatch=4 mismatch>1=0`，首像素 `[98,90,74]` 完全一致；ALL PASS。
    CUDA 全量构建 + L5a 对齐通过，CPU-only 增量构建、smoke 与 ops 回归通过。
  - [x] L5b MuseTalk Whisper tiny 音频编码器 + 50 fps conditioning 与 pe
    交付 `native/engine/lcat_whisper_tiny.c/.h` 与 `native/tests/lcat_l5b_test.c`。
    通过宏覆盖几何（WH_DIM=384 / WH_HEADS=6 / WH_LAYERS=4 / WH_MELS=80 /
    WH_FF=1536）复用 I1 的 Whisper large-v3 算子实现，`LCAT_WHISPER_TINY_ONLY`
    排除 I2 投影代码，避免重复实现；large-v3 32 层回归未受影响。
    按 `musetalk_fast.py` 真实链路：hidden states 取 5 个平面，顺序为
    conv+pos、layer0、layer1、layer2、final LayerNorm——transformers 的
    `output_hidden_states` 会丢弃最后一层 raw state，因此 repack 源索引为
    `[0,1,2,3,5]`。`lcat_musetalk_audio_chunks()` 实现 30 s/16 kHz 分段、
    `audio_fps=50`、pad_left/right=2、每帧 10 token × 5 平面 = 50 维，
    并叠加 MuseTalk 的 sin/cos positional encoding，输出 `[frames,50,384]`。
    调试中发现两个假偏差：hidden 平面顺序错（取了最后 raw layer 而非 final
    LN）、参考导出布局错（`[1500,5,384]` 而非 native 的 `[5,1500,384]`），均已修正。
    实测对 MuseTalk 1.5 真实 whisper 权重与 `work/reference_l5b.py` 的
    transformers F32 参考（2 s / 32000 samples 音频）：
    `hidden n=2880000 max=2.586365e-03 rms=4.402774e-06 cos=1.000000000`，
    `final n=576000 max=5.769730e-04 rms=4.863573e-06 cos=1.000000000`，
    `prompts n=960000 max=1.013279e-04 rms=4.251081e-06 cos=1.000000000`；ALL PASS。
    CUDA 全量构建与数值对齐通过；large-v3 32 层回归
    （`LCAT_WHISPER_REF=.../h7_ref WHISPER_LAYERS=32`）cos=0.999999992，ALL PASS；
    CPU-only 构建可编译通过，但 Whisper encode 依赖 CUDA kernel，运行 L5b 测试
    会明确报错，不声称 CPU-only runtime 通过。
  - [x] L5c 人脸预处理外部边界 + blending，mode 4 端到端真实 MP4
    交付 `native/engine/lcat_face_blend.c/.h`、`native/tests/lcat_l5c_test.c`、
    `native/tests/lcat_l5c_mp4_test.c`，并在 `src/lcatrt.c` / `src/lcat_pipeline.c`
    接通 mode 4 真实推理链。人脸关键点（68 点）、BiSeNet jaw 掩码与 SD-VAE
    底片 latent 属外部预处理边界（与 L4 的 SAM3 一致），由 repo 外的
    `work/reference_l5c.py` 产出版本化 `LCFACE1` 缓存；native 侧完整校验
    header/box/crop/mask 与每张 8×32×32 latent，再执行 Lanczos4 缩放
    （对齐 cv2.INTER_LANCZOS4：固定 4 lobe 半径、BORDER_REFLECT_101）与
    PIL `get_image_blending()` 同款 mask paste。
    真实链路：`lcat_media_decode_video` 解底片 → Whisper tiny（L5b）→
    MuseTalk UNet（L3，t=0）→ SD-VAE decoder（L5a，逐帧 batch=1，
    latent÷0.18215）→ 交错 RGB24 转 planar → `lcat_face_blend` →
    `lcat_media_write_mp4`，正/倒序循环取 latent 与 L5b 的 50 fps prompt。
    修掉一个真 bug：`audio_in.data` 与 `pcm` 别名导致 cleanup 双 free
    （进程退出 127），现仅 `free(pcm)`。
    边界数值验证（CUDA + CPU-only 两套构建均通过）：
    `latents n=8192 max=0 cos=1.000000000`；
    `blend bytes=786432 diff=495 diff>1=0 max=1`；
    `resize bytes=34200 diff=1691 diff>1=7 max=2`；ALL PASS。
    mode 4 真实 MP4（CUDA 构建，0.4 s / 16 kHz 驱动音频 → 10 帧）：
    `lcat_l5c_mp4_test` rc=0，输出 512×512 H.264/AAC、nb_frames=10、
    duration=0.400000、98297 bytes，抽取首帧非黑（min=0/max=255/mean≈111）；
    `[OK] L5c real mode-4 MP4 suite passed`。
    缺失 `face_cache_path` / `base_video_path` / `audio_path` 在触碰任何权重前
    以 `LCATRT_ERR_INVALID_ARGUMENT` 明确拒绝；dry-run 结果含
    `face_preprocess_boundary` 与 `mask_paste`。
    WebUI/SDK：`LcatGenerateRequest.FaceCachePath` 序列化为 `face_cache_path`，
    模式 4 上传 face_cache.bin 的控件与校验已加入；.NET Release 构建 0 warning/0 error。
    CPU-only 构建可编译 l5c 全部 target；真实 mode 4 MP4 依赖 Whisper CUDA kernel，
    与 L5b 一致，仅 CUDA 构建运行。回归：CUDA L5a/L5b、CPU smoke/ops ALL PASS。

## M. 验证与交付纪律

- [x] M1 README / ROADMAP / ENGINE_TODO 文档
- [x] M2 每阶段 Windows + Linux 双平台编译与 smoke
- [x] M2b 人工测试交接文档 `docs/MANUAL_TEST.md`：启动方式、四模式逐步操作与
  预期结果、边界与负向用例、可复跑回归命令。配套修正交付脚本：`run-webui.cmd`
  改为优先加载 `dist\win-x64-cuda\lcatrt.dll`（原先固定指向 CPU-only 的
  `dist\win-x64`，导致 WebUI 无法真实出片）并在缺失时告警；`build.cmd` 摆库时
  同样优先 CUDA 版本；`lcatrt_device_info` 的 `note` 由过期文案
  "inference kernels are native TODO." 改为 "native C/CUDA."；
  `LongCatSmoke` 里"真实生成必须抛 Unsupported"的过期断言改为真实出片 +
  `ProbeMedia` 校验 h264/aac。
- [x] M3 四模式端到端回归测试（真实 MP4、帧数/时长正确）
  交付 `native/tests/lcat_m3_test.c` 与 `scripts/test-all-modes.cmd`：在单个进程中
  以 `dry_run=false` 依次执行模式 1/2/3/4（支持 `LCAT_M3_ONLY` 筛选），每次都经
  `lcatrt_probe_media()` 校验
  `codec_name=h264/aac`、`width/height`、`nb_frames=10`、`duration≈0.4 s`。
  模式 1/2 输入为测试生成的渐变 PPM + 220 Hz WAV；模式 3 在低分底片上再跑
  RealESRGAN x2 并校验 `super_resolution.scale=2` 与 `esrgan_forward` 阶段；
  模式 4 消费仓库外 `LCFACE1` 缓存（`LCAT_M3_FACE_DIR` 可覆盖），校验
  `mode:"schema_a"`、`face_preprocess_boundary` 与外部边界声明。
  实测：模式 1/2 `32×32/10 帧/0.400000 s/9821 bytes`；模式 3
  `64×64/10 帧/0.400000 s/27708 bytes`；模式 4
  `512×512/10 帧/0.400000 s/98297 bytes`，全部 H.264/AAC，ALL PASS。
  支持 `LCAT_M3_ONLY=1234` 模式过滤；CMake 与 CUDA/CPU-only 两套构建脚本加入
  `lcat_m3_test` target，CUDA 全量构建（102 targets）与基础测试通过。
  四模式全量单进程复跑亦 ALL PASS（54 min 37 s，期间 GPU 被外部训练任务占用，
  仍逐模式输出正确的尺寸/帧数/时长，退出码 0）；另外分两次进程运行的
  `LCAT_M3_ONLY=123` 与 `LCAT_M3_ONLY=4` 也都 ALL PASS，证明 M3 输出与
  L5c 独立 MP4 测试一致。
- [x] M4 发布说明与最终验收清单
  交付 `docs/RELEASE_NOTES.md`：记录发布范围（ABI v1 additive）、实测构建环境、
  四模式真实出片数据表、关键算子数值对齐摘要、平台/集成验证、外部边界与未收敛项
  （G6b/G8/F9、SAM3/68 点/jaw mask 外部预处理、F32 近似、显存估算口径、小样本回归
  规模），以及可勾选的最终验收清单和复现命令。同步刷新 `README.md` 的交付状态
  （不再声称“骨架/不支持出片”）、四模式回归脚本说明与验证记录；
  `docs/ROADMAP.md` 的 M0–M7 进度、`docs/ENGINE_TODO.md` 的状态提示保持一致。
  .NET `LongCatNative.sln` Release 构建 20.1 s 成功（0 warning/0 error）；
  CUDA 全量构建与基础测试、四模式回归均通过。剩余 G6b/G8/F9 在清单中明确
  标记为未验收通过项，不冒充完成。

## M8. 交付人工测试前发现的两项未完成质量项

> 2026-11-27 复核"是否已完成迁移、能否正常出片"时，代码层面 86/86 已完成，
> 但下面两项**没有完成**，且都会影响人工测试的观感结论。列出来是为了不让
> `[x]` 的勾选掩盖事实。

- [x] M8a **LoRA 增量已挂到 DiT 前向**
  `lcat_lora.c` 的模块表与 bypass 增量 `up(down(x))*strength*alpha/rank` 本身
  已在 `lcat_j5_test` 与参考对齐（`lora-dmd max=2.8e-09`、`lora-opsd max=5.2e-10`）。
  此前全仓库只有该测试调用 `lcat_lora_delta()`，`lcat_dit_full.c` 未调用，
  `src/lcat_pipeline.c` 只把 `use_bypass_lora` 回显进计划/结果 JSON，
  四种模式的采样实际跑在基模权重上。
  现交付：
  - `lcat_lora_delta_cuda()`：同一语义改用设备端 F32 GEMM（down/up 转置后两次
    `lcat_cuda_matmul_f32`），保留原 float64 主机实现给 J5 做参考对比。
  - `linear_lora_fwd()` 注入 `block_two_stream` 的 9 类投影：self_attn q/k/v/o、
    cross_attn q/k/v、ffn w1/w2/w3。**cross_attn.o 不注入**——LoRA 文件恰好
    48×9×3=1440 个 tensor，模块表里没有它，与 ComfyUI 的目标模块一致。
  - `k5_generate` 在采样前按阶段切换 adapter：OPSD 4 步用 OPSD，DMD 4 步用
    DMD（对齐 `LoraLoaderBypassModelOnly`，基模 15.9 GB 从不重载）；
    `use_bypass_lora=false` 可显式关闭，`true` 且 LoRA 缺失时报
    `LCATRT_ERR_MODEL` 而不是静默降级。
  - 结果 JSON 的 `todo` 删除 `lora_bypass` 一条（已实现）。
  验证（`work/reference_dit_lora.py`，单层单步、真实 int8 权重 + 真实 LoRA）：
  `noise pred cosine=0.999999988`（DMD，max 5.9e-03）、
  `cosine=0.999999988`（OPSD，max 6.0e-03），与不带 LoRA 的基线（0.999999988）
  同量级，即差异来自 int8 反量化而非 LoRA 路径。
  该测试的判别力已核实：完全忽略 LoRA 时对 LoRA 参考只有 `cosine=0.999803`、
  `max=9.95e-01`（相对 L2 2.6%），故 `H6_LORA` 模式下阈值收紧到 0.9999。
  `lcat_j5_test` 增加 GPU 路径校验（`lora-dmd-gpu max=4.7e-09`、
  `lora-opsd-gpu max=9.3e-10`）；`DOTNET SMOKE ALL PASS`，真实出片 386 s。
- [x] M8b **完整 48 层/93 帧段/512 token 端到端已跑通并纳入回归（443 s）**
  `dit_layers` 默认 48、`segment_frames` 默认 93、`text_max_len` 默认 512，
  但 `lcat_k5_test` 与 `lcat_m3_test` 全部传 `dit_layers=2`、
  `segment_frames=9`、`text_max_len=160`，因此**此前没有任何自动化用例跑过
  完整深度端到端**。本次用 .NET SDK（`LcatGenerateRequest` 当时无法表达这三个
  字段，已补 `DitLayers`/`Fps`/`SegmentFrames`/`TextMaxLen`）以默认值实测：
  32×32、0.4 s 音频，运行 54 min 27 s 仍未产出 MP4（进程持续推进、CPU/GPU
  均在活动，非死锁），遂中止。
  **已定位并修复第一处**（`LCAT_DIT_PROF=1` 逐层计时，4 层 × 1 token）：
  每层 4.1 s 里 **3.8 s 是主机端 `lcat_f32_transpose`**——权重在文件里是
  `[out,in]`，GEMM 需要 `[in,out]`，而原实现是逐行跨列写的朴素循环
  （每次写跨越一整行，全 cache miss）。`lcat_tensor.c` 改成 32×32 分块 +
  16 线程后：每层权重 4.1 s → **0.55 s（7.5×）**，逐层总耗时 4.8 s → 0.99 s，
  输出 rms 与改前逐位相同（99.141359），ops/cuda/tokenizer/j5/k2/k3/umt5 全过。
  按 48 层 × 8 步外推，仅权重部分从 ~26 min 降到 ~3.5 min。
  **第二处已定位并修复注意力核（6.1×）。** 把 `lcat_dit_full_test` 的 latent
  尺寸改成可配（`DIT_T/DIT_H/DIT_W`）后逐点实测单层 compute（权重部分已排除）：
  | tokens | 旧核 | 新核 |
  |---|---|---|
  | 1 | 0.35 s（全是权重上传的固定开销） | 0.42 s |
  | 1024 | 0.94 s | 0.57 s |
  | 4096 | **10.0 s** | **1.64 s** |
  | 8192 | （二次方外推 ~40 s） | 6.0 s |
  原因：`lcat_attention_f32_kernel` 每个 block 负责一个 (query, head)，为了
  max / sum / 加权和 **把 `q·k` 重算三遍**，而且输出阶段是
  `for d = tid; d < dim` 的循环、每个输出维度都把全部 key 重扫一遍，等于
  `seq × dim` 次点积而不是 `seq` 次。改成 tile（2048 key）+ online-softmax：
  每个 key 的分数只算一次、写进共享内存供三个阶段复用，tile 之间按
  flash-attention 的方式重标定 running max/sum，共享内存与 seq 无关。
  `lcat_cuda_test` 的 GPU/CPU 注意力对齐仍 PASS，H6 的 noise pred cosine
  仍是 **0.999999988**（max 5.82e-03）。
  **第三处已定位并修复：自注意力改走 bf16 tensor core（5–6×）。**
  参考实现的 checkpoint 里 48 个 block 都带
  `blocks.N.self_attn.comfy_attention.config = {"attention": "comfy_kitchen_int8"}`，
  即参考跑的是 int8 tensor core；我们经 cuBLAS 只能拿到 bf16，是等价路线里
  精度更高的一档。新增 `lcat_cuda_attention_tc_f32`（`lcat_cuda.cu`）：
  q/k/v 打包成 bf16 `[heads, seq, dim]` → 每个 query tile（2048 行）两遍扫
  key tile，`cublasGemmEx(CUDA_R_16BF, COMPUTE_32F)` 算 `S = K^T·Q`、
  `O = V·P`，中间用 F32 做 online softmax（`m`/`l` 常驻显存，`d_acc` 累加）。
  布局要点：行主序 `S[rows,cols] = Q·K^T` 等于列主序 `K^T·Q`，K 需 `OP_T`
  且 `lda = dim`（`ld >= k`，不是 `>= rows`；写成 `OP_N/OP_N` 会被 cuBLAS
  以 "parameter 9 illegal" 拒绝），K 存成行主序后列主序 C 恰好就是行主序 S。
  `LCAT_DIT_ATTN=f32` 可钉住全精度核，`LCAT_ATTN_TC_TRACE=1` 打点。
  **过程中修掉两个真 bug：**
  1. 噪声流自注意力的 K/V 是 `[cond | noise]` 拼接，`kv_seq != seq`，
     原实现直接 `return "expects self-attention"` 回退到 F32 核——trace 显示
     每次前向只进 1 次 tc。改成 `qseq`/`kseq` 各自带 stride、`klimit` 分开算、
     每个 query tile 单独 memset `d_acc` 后，每层 3 处全部命中。
  2. `lcat_attn_ml_kernel` 里 `l[row] = l[row] * corr + tsum;` 是**无同步的
     读-改-写**，128 个线程并发执行。首个 key tile 时 `corr == 0` 恰好幂等，
     所以 `seq=1024`（单 tile）看起来正常；一旦 `kseq > 2048`（4096 分两 tile）
     第二个 tile 的 `corr != 1`，后到的线程读到已被改写的 `l`，结果**每次运行
     都不同**（实测 rms 4662.87 / 4662.92 / 4663.03，cache 复用 diff 4.1/4.75/4.05）。
     改成只由 `threadIdx.x == 0` 更新后，三次运行逐位一致、`max abs diff = 0`。
     （F32 核没有这个问题，因为 `m`/`l`/`acc` 是每线程寄存器副本。）
  实测单层（`LCAT_DIT_PROF=1`，2 层，取 layer 0/1）：
  | tokens | f32 attn | tc attn | 提速 |
  |---|---|---|---|
  | 4096 | 502 / 868 ms | 117 / 113 ms | **~6.0×** |
  | 8192 | 1062 / 1102 ms | 202 / 216 ms | **~5.2×** |
  数值：同尺寸下 f32 vs tc 逐元素 **cosine 0.999999914**、rms 9.1060 vs 9.1068
  （0.008%）、max abs 2.9e-02（相对 rms 9.1 约 0.3%），是 bf16 注意力量级的
  噪声，比参考的 int8 更精细；`lcat_cuda_test` GPU/CPU 对齐 PASS，H6 对齐
  `noise pred cosine = 0.999999988` 不变。
  **瓶颈已经转移，不再是注意力。** 同一份逐层计时把单层拆成三段
  （4096 token）：`weights` 486–577 ms、`attn` 113–117 ms、
  `rest` 1267–1498 ms。按 FLOPs 反推 `rest` 只有约 **1 TFLOPS**
  （4090 bf16 峰值 165 TFLOPS），差距来自两处架构性差异，而不是某个核写得慢：
  - **权重每层每步都从磁盘重读 + 主机端转置 + 每次 matmul 重新 H2D。**
    `load_f32` 直接 `lcat_st_read_f32` 读文件，`lcat_cuda_matmul_f32` 拿主机
    指针当权重。48 层 × 8 步 = 384 次 × 约 388 MB ≈ 149 GB，光磁盘 0.8 GB/s
    就是 186 s/段，PCIe 再走一遍。参考实现是**加载时反量化一次、int8 常驻显存**
    （约 9.3 GB，24 GB 显存放得下），全程零重读。
  - **线性层走 F32 SGEMM。** 参考全程 int8/bf16 tensor core。
  结论：要进 60–70 min 区间，必须按参考的做法做「权重常驻显存 + tensor core
  线性层」，见新增的 M8e。注意力这一项已经不再是首要矛盾。
  - **完整深度端到端已验证（M8b 完成）**：给 `lcat_k5_test` 加
    `LCAT_K5_LAYERS/SEGMENT/TEXTMAX` 覆盖（默认仍是 2/9/160，不影响
    既有回归），在 GPU 空闲下跑 `LCAT_K5_LAYERS=48 LCAT_K5_SEGMENT=93
    LCAT_K5_TEXTMAX=512 LCAT_K5_ONLY=1`：mode 1 真实出片 MP4
    **ALL PASS，wall 443 s**（8 步 × 48 层 DiT 约 429 s，VAE 32×32
    解码约 2 s）。WDEQ=0（host 权重）对照同配置 543 s，两者 MP4
    **逐字节相同**（MD5 f0699430…），证明 device 权重路径在全深度下
    数值正确且快 18%。
  - **过程中修复一个真实 device 越界 bug**：`cross_attn_dev` 的 bf16
    GEMM scratch 原按 `rows*D` 分配，但 cross k/v 投影的 m 是 `ctx`
    （text token）；长段（93 帧）下 `ctx > rows`，`dev_linear_wbf16`
    的 f32→bf16 转换写出界，表现为 `cudaMemcpy(dev_upload): an illegal
    memory access`。用 `compute-sanitizer` 定位到
    `lcat_f32_to_bf16_kernel` 越界 84,993 字节，改为按 `max(rows,ctx)*D`
    分配 scratch。该 bug 只在长段 + device 权重路径暴露，2 层/9 帧
    回归从未触发。
  - **仍未达标（不阻塞本项验收）**：443 s 里 DiT 约 53.6 s/步，参考
    日志是 5.13 s/步（约 10×）；本机 32×32 小几何 token 少，M8e 的
    37k-token device 优化在此收益有限，真实分辨率的每步耗时见 M8e。
- [x] M8c **Wan2.1 VAE 解码 GPU 化**（原为纯 CPU，占 WebUI 全链路 80%）
  原状态：`lcat_vae_decoder.c`（651 行）与 `lcat_vae_ops.c` 中
  `cuda`/`gpu`/`device` 出现次数为 **0**，K2/K3 交付的是主机端 F32 实现；
  实测有界配置下单段解码 7 min 03 s、占整体 80%，按像素线性外推 480×832
  单段 >10 小时。
  本次交付（`native/engine/lcat_cuda.cu` + `lcat_vae_decoder.c`）：
  - K2 早已写好但从未被调用的 `lcat_vae_conv3d_kernel` /
    `lcat_vae_rms_norm_kernel` 接入解码路径，并按 MACs ≥ 1e7 走
    im2col + SGEMM（`lcat_vae_im2col_kernel` / `lcat_vae_conv_scatter_kernel`，
    列矩阵按 256 MB 分块，96×27×480×832 一层不需要多 GB 暂存）；
  - 新增单头逐帧空间注意力 device 实现（gather → softmax → scatter，
    `1/sqrt(C)` 缩放、共享内存 max/sum 归约）。分数 GEMM 必须写成
    `dk(OP_T) × dq(OP_N)` 且 `lda=ldb=channels`：这样在 tokens > channels 时
    仍然合法，且 cuBLAS 写出的列主序 C 正好是行主序 S。前两版分别得到
    cos=0.999402 / 0.999789，就是因为 S 被转置、softmax 归错了轴；
  - 预留 `lcat_cuda_vae_*_dev` 全设备常驻 API（alloc/upload/download/conv3d/
    rms_norm/attention/nearest2x/silu/add/copy/zero），供后续流式解码使用；
  - `LCAT_VAE_CPU=1` 固定走主机参考路径，`LCAT_VAE_CHUNK=n` 按帧分块
    （内存兜底），`LCAT_VAE_PROF=1` 输出分段计时。
  正确性：`lcat_k2_test` 三个 device kernel max ≤ 5.96e-08；`lcat_k3_test`
  在 GPU / `LCAT_VAE_CHUNK=2` / CPU 三条路径上都是 cosine **1.000000000**
  （max 2.03e-06 / 2.74e-06 / 2.74e-06，与参考的 FP32 噪声同量级）。
  速度：64×64（latent 8×8、T=3）GPU 0.5 s vs CPU 422.5 s = **845×**，
  输出完全一致（rms 0.3921 / max 0.7979）；真实 480×832（latent 60×104、
  T=13 → 49 帧）整段解码 **344 s**；.NET 端到端有界冒烟 386 s → **212 s**。
  真实分辨率下的绝对耗时仍未解决，见 M8d。
- [x] M8d **真实分辨率 VAE 解码改为 feat_cache 流式，消除主机内存换页（480×832/49 帧 283 s → 180 s）**
  分段计时（`LCAT_VAE_PROF=1`，480×832、T=13）：
  up3 **242 s（70%）**、up2 68 s、up1 17 s、head 13 s、middle+attn 1.3 s。
  up3 与 up2 的 FLOPs 完全相同（各 2.9e13 MACs），却慢 4 倍：up3 在
  480×832 下单层激活就是 7.5 GB，整段 resblock 同时存活
  act/dst/shortcut/hidden/main ≈ 33.7 GB，超过本机 32 GB 物理内存，
  时间花在换页而不是计算（同一份 kernel 在 64×64 上 845×，在 480×832 上
  只有个位数倍）。
  已试过并否决：按帧分块（`LCAT_VAE_CHUNK`）。3 个 resblock × 2 个 causal
  卷积串联需要 **12 帧**左侧上下文，chunk=8 时要重算 2.5 倍 —— 实测
  chunk=8 → 446 s、自动分块 → 481 s，都慢于整段 344 s。分块仅作为长片段
  的内存兜底保留（93 帧段整段需 ~64 GB，必然 OOM，此时必须设
  `LCAT_VAE_CHUNK`）。
  正确做法：照参考实现的 streaming decode，每个卷积缓存最近 2 帧
  输入（feat_cache）、分块推进。既无重复计算，工作集也只有
  chunk+2 帧 × 每层通道，可让 480×832 回到与 FLOPs 相称的量级
  （理想 ~3 s，含每层 PCIe 往返估计 30~60 s）。
  - **已实现（待真实分辨率性能验收）**：`lcat_vae_decoder.c` 新增
    `vae_cache2`（每卷积最近 2 帧输入缓存）、`upblock_run_stream()`
    与 `head_run_stream()`。up2/up3 的 3×2 causal 卷积各自保留
    feat_cache，head 的 96→3 causal 卷积同样缓存；up0/up1 有
    temporal upsample，仍走整段路径（只占约 5%）。默认开启，
    `LCAT_VAE_STREAM=0` 回退旧整段/分块路径，`LCAT_VAE_STREAM=up|head`
    可单独 A/B，`LCAT_VAE_STREAM_STEP=8` 控制每次推进帧数。
  - 正确性：`LCAT_VAE_STREAM=0/1` 的 K3 均对齐 ComfyUI F32 参考
    （on: max 2.74e-06、rms 3.61e-07、cos 1.000000000），K2 全 PASS；
    CPU/GPU 两条路径都通过。`LCAT_VAE_CPU=1` 也可跑流式路径。
  - 端到端：K5 模式 1 在默认流式下 ALL PASS（40.8 s，同轮 off 为
    45.6 s，但 GPU 被外部进程占用，数字仅供参考）。
  - **真实分辨率 GPU A/B 已完成（GPU 空闲，24 GB 全部可用）**：
    `VAE_BENCH_H=60 VAE_BENCH_W=104 VAE_BENCH_T=13`（480×832/49 帧）
    整段 `LCAT_VAE_STREAM=0`：wall **283 s**，其中 up3 **208.7 s（74%）**、
    up2 42.1 s、up1 12.1 s、head 16.0 s；流式 `LCAT_VAE_STREAM=1`：
    wall **180 s（1.57×）**，up3 **102.2 s**、up2 49.5 s、up1 11.5 s、
    head 14.0 s。up3 减半正是 feat_cache 消除 12 帧重复上下文换页的收益；
    两者 rms/max 完全相同（0.3045 / 1.1625，均 finite）。
    K3 在 GPU 空闲下复测 OFF/ON 均 ALL PASS（on max 2.74e-06、
    cos 1.000000000），K2 全 PASS。按本项验收条件（up3/head 从
    242/13 s 降下来）已满足，标 `[x]`。
  - **仍未完成（不阻塞本项）**：180 s 仍高于 FLOPs 相称的 30–60 s。
    **M8l 已证伪原假设**：卷积 GEMM 不是瓶颈——新增 `LCAT_VAE_CONV_PROF`
    逐卷积分段计时显示，237 个卷积的 im2col+gemm+scatter 合计仅
    7.7 s（其中 GEMM 仅 0.2 s）；真正的瓶颈是 host 逐元素算子
    （`LCAT_VAE_PROF` 显示 silu 41 s、add 6 s）与 host↔device 往返。
    bf16 tensor core GEMM 实测无端到端收益（GEMM 本就 0.2 s）且把 K3
    max 误差从 2.7e-06 抬到 4.8e-03，已改回默认 F32 精确路径。
    详见 M8l 记录。
- [x] M8e **激活值每算子往返 PCIe 已消除：三条链 device 常驻，单层 14.4 s → 410 ms（35×）**
  M8b 的逐层拆解（4096 token）显示注意力降到 113 ms 后，单层剩下
  `weights` 486–577 ms + `rest` 1267–1498 ms。按参考实现的真实配置
  （`longcat_avatar_single_speaker.json`：768×512、length 93、overlap 13；
  `patch_size=(1,2,2)` 且 latent 为 `[1,16,24,64,96]` → **36 864 token/步**，
  与本地 37 440 token 的探针同量级）核对：
  | | 参考（实测日志） | 本地（37 440 token） |
  |---|---|---|
  | 单步（48 层） | **5.13 s**（`comfyui_cu130.log` 的 4 步进度条） | **705 s** |
  | 单层 | 107 ms | 14.7 s |
  参考自己也是 `Model storage policy: fast_disk=True`，即同样从磁盘流式读权重，
  所以差距不在权重常驻，而在**计算路径**。
  `LCAT_GEMM_PROF=1` 把单个 GEMM 拆开（m=31 200、k=n=4096）：
  | malloc | upload | gemm | download |
  |---|---|---|---|
  | 2–5 ms | **82–124 ms** | **7.6–19.2 ms** | **80–155 ms** |
  GEMM 本身已是 **约 105 TFLOPS**（4090 bf16 峰值 165），没有优化空间；
  92% 的时间是激活值的 H2D/D2H。单层约 25 个 GEMM + 19 个逐元素算子，
  每个都 `upload_array` → 算 → `download_output` 一次，即
  **每个算子 613 MB 上传 + 613 MB 下载**，累计约 30 GB PCIe/层，
  正好对应实测 `rest` 10.4 s。
  参考的做法是整块常驻显存（dynamic VRAM loading），算子之间零往返。
  已做：
  - `lcat_cuda_matmul_bf16`（bf16 tensor core + F32 累加，`LCAT_DIT_GEMM=f32`
    可钉住全精度）；单层 `rest` 11.4 → 10.4 s，`lcat_dit_align_test`
    的 noise pred cosine 不变（0.999999988）；
  - `LCAT_GEMM_PROF=1` 的 malloc/upload/gemm/download 四段计时；
  - **device 常驻算子层已落地**（`lcat_cuda_dev_*`，参照 `lcat_cuda_vae_*_dev`
    范式）：alloc/free/upload/download/copy/sync、`dev_linear`（F32 与 bf16
    权重两种）、`dev_weight_bf16`（一次性上传权重并保留 bf16）、
    rmsnorm、layernorm、affine、silu、silu_mul、gated_residual、
    attention，全部 device→device，CPU-only 构建有对应 stub。
  - 新增 `lcat_dev_ops_test`（CMake 目标）：同一 31 200×4096×4096 矩阵乘
    分别走主机往返与 device 常驻，结果 **max abs 0.000e+00、cosine
    1.000000000**（逐位一致），耗时 **390.8 ms → 27.2 ms（14.4×）**。
  - **三条主链已全部 device 常驻**（`LCAT_DIT_DEV=0` 可整体回退主机路径）：
    - `ffn_dev_run`：w1/w3 → SwiGLU → w2 → gated residual；
    - `cross_attn_dev`：norm3 → q/k/v → rmsnorm → attention → o → residual；
    - `self_attn_dev`：norm1 → adaLN → q/k/v → rmsnorm → RoPE →
      `[cond|noise]` 注意力 → o → gated residual，K/V 拼接改为设备拷贝，
      注意力走新增的 `lcat_cuda_attention_tc_dev`。
    新增 device 算子：`dev_add`、`dev_apply_rope`、`dev_alloc_bytes`，
    以及 `attn_tc_dev_core`（把 tc 注意力拆成 device 入参核心 +
    两个薄包装，避免自注意力链要么退回 F32 核、要么搬三个 511 MB 算子）。
  实测 37 440 token 单层（逐层计时，累计）：
  | 阶段 | 单层耗时 | 相对最初 |
  |---|---|---|
  | 起点（F32 全主机） | 14 400 ms | 1.00× |
  | + FFN 常驻 | 10 470 ms | 1.38× |
  | + 交叉注意力常驻 | 9 260 ms | 1.55× |
  | + 自注意力常驻 | **5 055 ms** | **2.85×** |
  输出 rms 与主机路径完全一致（19 810.447115），
  `lcat_dit_align_test` 的 noise pred cosine 仍 0.999999988。
  当前 5 055 ms 的构成：weights（读盘+转置）约 620 ms、
  tc 注意力约 2 300 ms、其余约 2 100 ms。
  待办（按投入产出排序）：
  1. ~~**注意力本身成了最大项**（约 2.3 s/层）。两遍扫 key 的设计让 QK^T 算了
     两遍，等效只有约 13 TFLOPS；改成单遍 flash（累加器按 corr 重标定）
     或加大 tile / 减少每 tile 同步，预期降到 ~1.5 s~~
     **已由 M8h 完成**：单遍 flash 路径默认启用，参考 token 规模下稳态
     883.6 → 716.2 ms（19%），完整路径的权重/主机段仍是更大项；
  2. ~~**权重常驻**：每层仍有约 1.07 GB 的 bf16 权重 H2D（bf16 全量 27 GB 放不下
     24 GB，需 int8 常驻 + 逐 matmul 反量化到 bf16 分块），外加 620 ms 读盘~~
     **主体已由 M8j 完成**：11 个大权重改为 I8 直读 + 设备端反量化，跳过
     主机 butterfly / 转置 / F32 H2D，cache 命中时权重 616→284 ms；
     **M8k** 又用 staging pool 消除逐层分配，进一步降到约 227 ms；
     全量 48 层常驻因 15.8 GB 权重 + 激活超出 24 GB 仍不可行，
     跨采样步常驻需流式调度；
  3. ~~RoPE 的 cos/sin 每层重传 1 GB，应在 forward 层算一次、设备常驻~~
     **已由 M8g 完成**；
  4. ~~LoRA delta 融合进 device 输出缓冲（现在 LoRA 生效时三条链都会回退到主机
     路径，采样阶段因此拿不到上述收益）~~ **已由 M8f 完成**；
  5. ~~收敛后重测单层~~ **已测**：`LCAT_DIT_PROF=1 DIT_T=64 DIT_H=16
     DIT_W=16 DIT_LORA=dmd DIT_REPEAT=2`（与参考 36 864 token 同量级的
     4 096-token 单流探针），冷启动单层 737/715 ms，cond cache 命中
     稳态单层 **410 ms**（weights 158 = devdeq 139 + host 19，attn ~0，
     rest 252），输出 rms 5614.875649 逐位一致、ALL PASS。相比 M8e
     起点 14 400 ms 累计 **35×**，相比三条链常驻时的 5 055 ms 为 12×。
     原最大项 attn 已降到 ~0 ms、weights 降到 158 ms，剩余 rest
     252 ms 是 FFN/投影的 bf16 GEMM 本身（约 105 TFLOPS，已接近 4090
     bf16 峰值 165 的 64%，无大优化空间）。
  - **状态**：M8e 列出的 5 项优化全部交付，标 `[x]`。剩余的绝对耗时差距
    （本机 32×32 小几何 53.6 s/步 vs 参考 768×512 的 5.13 s/步）来自
    输入几何不同（token 数差约 9×）与 host 权重流式读盘，不是同一测量；
    真实分辨率的单步时间已在 M8o 按 768×512 对应 latent 几何重测。
---

## M8f. device 常驻链注入 bypass LoRA（已兑现 M8e 第 4 项，真实采样默认受益）

- [x] M8f **LoRA delta 融合进 device 常驻链，LoRA 激活时不再回退主机**
  问题：真实出片默认 `use_bypass_lora=1`（`src/lcat_pipeline.c` 的
  `lcat_json_bool(req, "use_bypass_lora", 1)`），而 M8e 的三条 device 常驻链
  入口全部带 `(!lora || lora->active < 0)` 门禁 —— LoRA 一激活就回退主机
  `linear_lora_fwd`，M8e 的 2.85× 加速在采样阶段**完全没生效**。这是 M8e
  待办里标注的"最大未兑现项"。本次交付：
  - `lcat_lora_delta_dev()`（`lcat_lora.c/.h`）：device 上的
    `out += up(down(x))*strength*alpha/rank`，down/up 权重主机转置后一次性
    H2D，两次 GEMM 用 `lcat_cuda_dev_linear`（F32 SGEMM）以匹配主机
    `lcat_lora_delta_cuda` 的累加精度（H6_LORA 阈值 0.9999），最后用新算子
    `lcat_cuda_dev_scale_add()`（`lcat_cuda.cu/.h` + CPU stub）把 F32 缩放
    折进 device 输出。模块不存在视为成功 no-op（cross_attn.o 无 LoRA）。
  - `ffn_dev_run` / `cross_attn_dev` / `self_attn_dev` 三条链接收 `lora/layer`
    并在各线性输出后原地注入 delta：FFN 的 w1/w3（silu_mul 前）与 w2
    （gated_residual 前）；self 的 q/k/v（rmsnorm/RoPE 前）与 o；cross 的
    q/k/v（rmsnorm 前，o 无模块保持基模）。三处调用点移除 LoRA 门禁，
    `LCAT_DIT_DEV=0` 仍可整体回退主机参考路径。
  - 数值验证：`lcat_j5_test` 新增 `lora-dmd-dev`/`lora-opsd-dev`，与主机
    `delta_cuda` **逐位一致**（max 4.66e-09 / 9.31e-10）。H6_LORA 单层对齐
    DMD `cosine=0.999987213`、OPSD `cosine=0.999983665`，均 ALL PASS
    （远高于 plan.md M8a 记录的"忽略 LoRA 时 0.999803"，证明 delta 生效；
    与主机路径 0.999999988 的小差异来自 bf16 device GEMM，与无 LoRA 时
    设备路径 0.999991 同量级，非本次引入）。
  - 性能 A/B（`lcat_dit_full_test` 新增 `DIT_LORA=dmd|opsd` + `DIT_REPEAT`）：
    8192 token、LoRA 开启，device 首层 `rest` 395–539 ms vs 主机 664–784 ms
    （约 1.6×），单层 total 883–945 ms vs 主机 1136–1194 ms；16384 token
    同为 device 426 ms vs 主机 701 ms。**M8f 之前这两条路径都是主机数字，
    即真实采样此前拿不到任何 device 收益。**
  - 集成：K5 模式 1 真实出片（默认 `bypass_lora:true`）ALL PASS，73 s 产出
    32×32/10 帧 H.264/AAC MP4；修正 `lcatrt.c` 三处过时 `conditioning_note`
    （不再声称"LoRA 未注入 / G6b 有 gap"，M8a/G6d/L1 均已兑现）。
  - 回归：CUDA 全量构建（含全部 39 个 target）、ops/cuda/tokenizer/dev_ops/
    j1–j7/g6b/f8/k4 全 PASS；H6_LORA DMD/OPSD 单层、2 层参考仅支持 1 层
    （主机路径 2 层同样 0.942，属参考数据限制而非回归）；.NET Release
    0 warning/0 error。CPU-only：改动的 5 个 C 文件经 stub 语法检查全通过；
    完整 CPU 构建仍受本机 msvcrt gcc 缺 `timespec_get` 的既有工具链问题阻断
    （未改动行 36/54，非本次引入）。

- [x] M8g **RoPE cos/sin 表设备常驻，去掉每层 1 GB 上传**（M8e 第 3 项）
  `build_rope()` 在 `lcat_dit_forward` 里构建 pe_noise 后即一次性 H2D 到
  `d_pe_noise`，经 `block_two_stream` 传给 `self_attn_dev`；后者不再为
  每层各分配/上传 `d_cos`/`d_sin`，直接以常量指针别名
  `d_pe_noise` / `d_pe_noise + rows*D`，`done` 不再释放（所有权归 forward，
  两条 cleanup 路径都释放）。上传失败时 `d_pe_noise=NULL`，`self_attn_dev`
  明确报错回退主机路径（仍持有 pe_noise），`LCAT_DIT_DEV=0` 同样回退。
  定量证据（`native/tests/lcat_rope_bench.c`，参考几何 noise_len=32768、
  dim=4096）：cos+sin 表 **1024 MiB/层**，单次 H2D `129.3 ms`，优化前
  2×48 次/forward = **12 415 ms/forward**，优化后 1 次 = 258.7 ms
  （48× 节省）。这在此前是纯 PCIe 开销。
  数值：H6_LORA DMD `cosine=0.999987213`、OPSD `0.999983665`、无 LoRA
  `0.999991743`，与优化前**逐位相同**。回归：ops/cuda/tokenizer/dev_ops/
  j5/j1/j7/k4 全 PASS，K5 模式 1 真实出片（默认 LoRA）ALL PASS；
  CMake 与两套构建脚本注册 `lcat_rope_bench`；CPU-only stub 语法检查通过。
---

## M8h. tc attention 改为单遍 flash 累加（已兑现 M8e 第 1 项）

- [x] M8h **QK^T 每个 key tile 只算一次，在线重标定 F32 累加器**
  问题：`attn_tc_dev_core` 虽然把 Q/K/V 和三条主链都留在 device 上，但
  softmax 仍要两遍扫 key：第一遍算 running max / exp sum，第二遍重新做
  QK^T 再乘 V。参考几何 37 440 token 下注意力核心实测约 2.2 s/层，
  两遍 QK^T 是其中可消除的一半。
  本次交付：
  - 新增单遍 flash 路径并设为默认：`lcat_attn_ml_onepass_kernel` 在折叠
    `(m, l)` 的同一次 launch 里用 block-reduced 的 `corr` 就地重标定
    F32 PV 累加器（`acc *= corr`），不再单独分配 `d_corr` 或启动 rescale
    kernel；`lcat_attn_exp_onepass_kernel` 写未归一化的
    `P = exp(S - new_m)`（仍为 bf16），最终由
    `lcat_attn_scatter_onepass_kernel` 除以 `l` 写回 `[seq, heads, dim]`。
    因果遮蔽与 `[cond|noise]` 不等长 K/V 语义保持不变。
  - `LCAT_ATTN_TC_ONEPASS=0` 保留原来的两遍路径做 A/B 与回退；
    `LCAT_ATTN_TC_TRACE=1` 会打印当前模式。只改 CUDA 核心，C ABI 不变。
  - 新增 `native/tests/lcat_attn_bench.c` + `lcat_attn_bench` target
    （CMake 与两套构建脚本均已注册）：直接计时
    `lcat_cuda_attention_tc_dev`，避开权重读盘、LoRA、VAE 与 FFmpeg 噪声。
    稳态结果（32 heads × 128 dim，warmup 后 3 reps）：
    37 440/37 984 token **883.6 → 716.2 ms（19% 更快）**，
    16 384 token 172.0 → 172.4 ms、8 192 token 147.4 → 147.2 ms（噪声内）。
    冷启动单次（37 440 token）2236.2 → 1728.9 ms；小几何与整机
    `lcat_dit_full_test` 仍由权重加载/`rest` 主导，端到端 A/B 波动掩盖收益，
    因此只把核心微基准作为验收依据。
  - 数值：bf16 中间概率的归一化时点不同，允许与两遍路径有细微差异。
    H6 单层对齐（onepass）：无 LoRA `cosine=0.999989348`、
    DMD `0.999986820`、OPSD `0.999989712`，全部 ALL PASS；
    微基准首值与 RMS 与两遍同量级（37 440 token 的 rms 同样为
    0.004811）。`lcat_cuda_test`、`lcat_j5_test`、`lcat_dev_ops_test`
    回归通过；K5 模式 1 真实出片（默认 bypass LoRA）ALL PASS，
    75.1 s 产出 32×32/10 帧 H.264/AAC MP4；.NET Release 0 warning/0 error。
---

## M8i. 设备端 ConvRot → bf16 权重转换（M8e 权重常驻的第一步）

- [x] M8i **ConvRot int8/scales 可在 device 上直接转成 DiT 可用的 bf16 权重**
  M8e 剩余首项要求「int8 常驻 + 逐 matmul 反量化到 bf16」。完整常驻缓存
  还需重构 `block_two_stream` 的权重所有权，本次先交付可独立验收的
  算术/布局基础：
  - `lcat_cuda.cu/.h` 新增 `lcat_cuda_convrot_dequantize_bf16_dev()` 与
    主机包装 `lcat_cuda_convrot_dequantize_bf16()`：沿用
    `lcat_convrot_dequant_kernel` 的 F32 H256 蝶形运算（`scale*1/16`
    fold 顺序完全一致），只在最终 store 处写 `__nv_bfloat16`，并支持
    `transpose=1` 输出 `[in,out]` 的 GEMM 布局。device 变体接收常驻的
    int8/scales 指针、无主机 staging、无同步，后续 GEMM 由流顺序保证可见；
    CPU-only stub 与 CMake/两套构建脚本同步补齐。
  - 新增 `native/tests/lcat_convrot_bf16_test.c`：用 512×4096 的确定性
    int8 权重 + F32 scales，分别走「主机反量化 → 主机转置 → bf16 上传」
    与新「设备反量化 → bf16 转置输出」，再用同一个
    `lcat_cuda_dev_linear_wbf16` 计算 128×4096×512 乘积。线性输出
    **max abs diff = 0.000000e+00**，证明 bf16 位型与旧路径逐位一致。
  - 回归：`lcat_cuda_test` / `lcat_j5_test` / `lcat_dev_ops_test` 全 PASS；
    CPU-only 侧 stub 与新测试 `gcc -fsyntax-only` 通过。
  - **尚未完成**：把 48 层 int8/scales 一次性载入并保持为 device 常驻
    缓存，再让 `ffn_dev_run` / `cross_attn_dev` / `self_attn_dev` 消费
    该缓存；这一步会消除每层约 1.07 GB bf16 H2D 与 620 ms 读盘，
    是 M8e 权重项的最终验收条件。
---

## M8j. DiT 权重设备端反量化（兑现 M8e 权重项的主要开销）

- [x] M8j **11 个大模型权重从 I8 直接反量化为 device bf16，跳过主机端
  butterfly / 转置 / F32 H2D**。
  M8i 留下的最终验收要求「48 层 int8 常驻缓存」。先用 safetensors 头核实
  了可行性：`blocks.*` 的 I8 权重本体为 **15.785 GB**，加上规模化激活
  （37 440 token 下自注意力链约 10 GB）已超过 24 GB 显存，因此**全量
  48 层常驻在当前硬件上不可行**（参考机器的 9.3 GB 与本机 checkpoint
  规模不同）。改为兑现这项开销的真正来源：每层每步重复付出的
  「620 ms 主机 dequant + 1.07 GB F32 H2D + F32→bf16 转换」。
  - `native/engine/lcat_dit_full.c` 新增 `load_dev_weight_bf16()`：用
    `lcat_st_read_bytes` 读 raw I8 + `.weight_scale`，交给 M8i 的
    `lcat_cuda_convrot_dequantize_bf16(..., transpose=1)` 在 GPU 上一次
    完成 F32 butterfly + 转置 + bf16 落盘。I8 payload 约 0.27 GB/层，
    比原来的 1.07 GB F32 H2D 少 4×。
  - `dev_weights_load()` 每层一次性构建 11 个 bf16 矩阵
    （self q/k/v/o、cross q/k/v/o、ffn w1/w2/w3），由
    `self_attn_dev` / `cross_attn_dev` / `ffn_dev_run` 借用（借用期间不
    释放，统一在 `cleanup` 由 `dev_weights_free` 回收）。cond cache
    命中时对应 host F32 矩阵完全不再物化；cond cache 未命中时 cond 流
    仍需 host F32，两条路径并存且互不污染。
  - `LCAT_DIT_WDEQ=0` 保留旧 host-weight 路径用于 A/B；
    `LCAT_DIT_PROF=1` 的 `weights` 拆成 `host` 与 `devdeq` 两段。
  - 数值：H6 无 LoRA `cosine=0.999989348`、DMD `0.999986820`、
    OPSD `0.999989712`，与 M8h 逐位一致；WDEQ=0/1 的两次 forward
    `rms=927.605948` 完全相同、cond cache reuse diff=0；
    `lcat_cuda_test` / `lcat_j5_test` / `lcat_dev_ops_test` /
    `lcat_convrot_bf16_test` / `lcat_attn_bench` 全 PASS；
    K5 模式 1 真实出片 ALL PASS（65.0 s，较 M8h 的 75.1 s 快约 13%）；
    .NET Release 0 warning/0 error；CPU 侧 `gcc -fsyntax-only`（对既有
    `timespec_get` 打 shim）通过。
  - 性能（`LCAT_DIT_PROF=1 DIT_T=64 DIT_H=16 DIT_W=16 DIT_LORA=dmd`）：
    cond cache 命中的第 2 次 forward，单层 `weights` 由 **616.7 ms 降到
    284.3 ms（2.2×）**，其中 host 616.7→29.5 ms、device dequant
    0→254.8 ms；单层 total 1370.6→746.7 ms（1.8×）。端到端小几何
    仍由权重与 `rest` 主导，不夸大收益。
  - **仍未完成**：M8e 权重项的极致形态——把 int8/scales 跨采样步
    常驻于 device（不重复 H2D、也不重复 device butterfly）。本机
    15.8 GB I8 权重规模下需配合激活流式调度或分段常驻，单独做全量
    常驻会 OOM。M8k 已先兑现其中可落地的部分（逐 forward staging pool，
    消除每层 `cudaMalloc/cudaFree`），跨采样步常驻仍需流式调度。
---

## M8k. DiT 权重设备端 staging pool（消除 M8j 的逐层分配）

- [x] M8k **一次 forward 预分配 I8/scales staging 与 11 个 bf16 输出矩阵，
  逐层复用，消除 M8j 每层 33 次 `cudaMalloc/cudaFree`**。
  M8j 已把权重从主机 butterfly 搬到 device，但 `load_dev_weight_bf16()`
  对 11 个矩阵各自执行 `cudaMalloc(I8) + H2D + cudaMalloc(scales) + H2D
  + cudaMalloc(bf16 out) + kernel + cudaFree`，每次 forward 约 48×11×2
  次分配/释放。`lcat_wdeq_bench` 先隔离出这项开销：预分配 staging
  由 116.2 ms/层降到 56.1 ms/层（2.07×），确认方向后再接线主路径。
  - `native/engine/lcat_cuda.cu` / `.h` / `lcat_cuda_stub.c` 新增
    `lcat_cuda_convrot_dequantize_bf16_into()`：把 butterfly + 转置 +
    bf16 写入调用方已有的 device buffer，完全不再分配输出。
  - `native/engine/lcat_dit_full.c` 新增 `lcat_dev_wpool`：按全部层
    的最大 shape 一次分配 1 个 I8 staging、1 个 scales staging 和 11 个
    bf16 输出矩阵；`dev_weights_load_into()` 每层只做两次 H2D 与一次
    kernel，三条 device 链继续借用同一组指针。`LCAT_DIT_WPOOL=0`
    回退 M8j 的逐层分配路径，`LCAT_DIT_WDEQ=0` 仍回退 host-weight 路径。
  - `native/tests/lcat_wdeq_bench.c` 同步改为预分配 11 个 bf16 输出并
    调用 `_into()`；实测 path A **122.5 ms/层**，path B **50.9 ms/层**，
    **2.41×**，省 **71.7 ms/层**，与微基准预期一致。
  - 数值：`LCAT_DIT_WPOOL=0/1` 输出 `out.bin` 逐字节相同，
    `max abs diff = 0.0`，`rms=5614.875649`，cond cache reuse diff=0；
    `lcat_cuda_test` / `lcat_convrot_bf16_test` / `lcat_j5_test` /
    `lcat_dev_ops_test` 全 PASS；K5 模式 1 真实出片 ALL PASS
    （46.5 s）；CPU 侧 `gcc -fsyntax-only`（对既有 `timespec_get`
    打 shim）通过，CUDA 增量构建 0 error（仅既有 nvcc #546-D 警告）。
  - 性能（`LCAT_DIT_PROF=1 DIT_T=64 DIT_H=16 DIT_W=16 DIT_LORA=dmd`，
    cond cache 命中）：单层 `devdeq` 由 **256–257 ms 降到 199–203 ms**，
    `weights` 由 **283–287 ms 降到 225–229 ms（约 1.25×）**；小几何
    端到端 mean 2296.2→2241.8 ms，`rest` 仍占主导，不夸大整体收益。
  - **仍未完成**：int8/scales 跨采样步常驻仍未实现。15.8 GB 权重 +
    真实激活超过 24 GB，需要配合激活流式调度或分段常驻；M8b/M8d
    的端到端瓶颈也仍未解决。
---

## 里程碑依赖

```
A 工程骨架 → B 运行时 → C .NET / D WebUI
      ↓
E M0 权重 → F M1 算子 → G M2 文本编码 → H M3 DiT → I M4 音频
                                                   ↓
                                        J M5 采样 → K M6 VAE 出片 → L M7 四模式
```

## 当前焦点

H2（单层）+ H3（48 层双流）+ H4（音频链路）+ H5（引擎函数表）+ H6（单步数值对齐）
+ I1（Whisper large-v3 编码器）+ I2（Whisper hidden → MultiTalk 投影）
+ I3（双人 concat after）+ I4（音频套件）+ J1（sigma/split）
+ J2（OPSD 4 步）+ J3（DMD 4 步）+ J4（通用 Euler）
+ J5（rank128 LoRA 模块表 / BypassModelOnly）
+ J6（93 帧/段、overlap 13、25 fps 分段表）
+ J7（逐步 sigma / noise pred 日志）
+ K1（Wan2.1 VAE 权重契约）
+ K2（VAE causal Conv3d / RMSNorm kernel）
+ K3（Wan2.1 VAE latent → RGB 与分段拼接）+ K4（FFmpeg h264 + 音轨封装）
+ K5（模式 1/2 端到端真实 MP4）+ K6（24 GB 显存调度）
+ L1（模式 2 sol_attn 块稀疏注意力与门控）
+ L2（模式 3 RealESRGAN x2 RRDBNet 与 RGB24 decode/upscale/encode 管道）
+ L3（模式 4 MuseTalk 1.5 UNet 与 diffusers F32 逐元素对齐）
+ L4（双人 SAM3 外部 mask 边界、双 Whisper 音频投影与三通道 speaker_masks）
已交付：time embedding、modulation、patch embedding、音频投影与 speaker
位置均与 ComfyUI 参考向量对齐；H6 的 1 层/2 层 noise pred、I1 的 1 层/32 层
Whisper 输出、I2 的特征与投影、J1 的 sigma/split、J2/J3/J4 的采样、
J5 的 LoRA 增量、J6 的分段表、J7 的逐步日志、K1 的 VAE 配置、K2 的卷积/
归一化算子、K3 的 RGB 解码/拼接、K4 的真实 MP4 写入、K5 的
`Generate(dry_run=false)` 模式 1/2 端到端出片、K6 的 DiT/VAE 互斥驻留、
L1 的 sol_attn（eager F32 逐元素对齐、门控与真实权重 DiT 接入）与
L2 的 RealESRGAN x2（spandrel F32/RGB24 逐元素/逐字节对齐、模式 3 真实 MP4）
与 L3 的 MuseTalk 1.5 UNet（diffusers F32 t=0/100 逐元素对齐）、L4 的
双人外部 SAM3 mask 消费与双音频投影、L5a 的 SD-VAE decoder（真实权重
cosine=1.0、RGB24 逐字节对齐）、L5b 的 MuseTalk Whisper tiny 编码器与
50 fps conditioning/PE（hidden/final/prompts cosine=1.0）、L5c 的人脸预处理
外部边界与 Lanczos4+mask paste blending（blend diff>1=0）、模式 4 端到端
真实 MP4（512×512 H.264/AAC/10 帧）、M3 的四模式回归（逐模式 ffprobe
校验 codec/尺寸/帧数/时长）、M4 的发布说明/验收清单与 G8 编码加速
（196 s → 5.17 s）均已验证。L5 父任务已关闭，WebUI 默认真实出片。
数值对齐质量项 G6b 与依赖它的 F9 已关闭。收敛由两次真实 bug 修复构成：
G6c 修正 `half_to_float()` 的 F16 subnormal 偏置指数（127-shift 应为
113-shift，2^14 倍放大，污染 24 层 layer_norm），全局 cosine 0.156 → 0.403
（`lcat_g6b_test` 41 个 subnormal 全 PASS）；G6d 用 nn.Module hook 抓取
ComfyUI `encoder.block.1` 逐算子真值并逐段 float64 复算，证明
「I8 ConvRot 反量化 + F32 GEMM」就是 ComfyUI 的真实算术（q/k/v/wi0/wi1/wo
全部 cosine=1.000000000），唯一偏离的 attention 源于**每个 block 有独立的
relative attention bias**，而原生引擎 24 层复用了 block 0 的表。改为逐层
加载后，24 层 cosine 全部 1.000000000，最终 embedding cosine
**0.999999989**（max 1.575e-04）。`lcat_umt5_test` 已内嵌 ComfyUI 参考切片
做 golden 回归（阈值 0.999）。`docs/RELEASE_NOTES.md` 验收清单同步更新。

M8a 已补齐：rank128 DMD/OPSD LoRA 现按 `LoraLoaderBypassModelOnly` 语义
注入 DiT 前向的 9 类投影（self_attn q/k/v/o、cross_attn q/k/v、ffn w1/w2/w3；
`cross_attn.o` 不在 LoRA 表中故保持基模），采样时 OPSD 4 步 / DMD 4 步
各自切换 adapter 而不重载基模。`lcat_lora_delta_cuda()` 用设备端 F32 GEMM
实现同一语义，原 float64 主机实现保留给 J5 做参考。验证：`work/reference_dit_lora.py`
生成 ComfyUI 单层单步参考，native 带 LoRA 的 noise pred cosine
**0.999999988**（DMD max 5.9e-03 / OPSD max 6.0e-03）；忽略 LoRA 时对同一
参考只有 0.999803、max 9.95e-01，故 `H6_LORA` 模式阈值收紧到 0.9999。

M8f 已补齐：bypass LoRA delta 现在由 `lcat_lora_delta_dev()` 在 device 上
注入三条常驻链（FFN w1/w2/w3、self q/k/v/o、cross q/k/v），LoRA 激活时不再
回退主机 —— 真实出片默认开 LoRA，M8e 的 device 优化自此首次在采样阶段生效。
`lcat_j5_test` 的 `lora-*-dev` 与主机 `delta_cuda` 逐位一致；8192 token 下
device/主机 compute 部分约 1.6×。K5 模式 1 真实出片（默认 LoRA）ALL PASS。

M8c 已补齐：Wan2.1 VAE 解码从纯 CPU 改为 GPU。conv3d（小层走朴素 kernel、
大层走 im2col + SGEMM）、RMSNorm、逐帧空间注意力都有 device 实现，
`LCAT_VAE_CPU=1` 仍可固定走参考路径。三条路径（GPU / 分块 / CPU）对
ComfyUI 参考都是 cosine 1.000000000；64×64 上 845× 加速（0.5 s vs
422.5 s，输出逐位一致），真实 480×832/49 帧整段 344 s，.NET 端到端有界
冒烟 386 s → 212 s。

**M8 / 性能全部收口**：
- M8b：完整 48 层/93 帧段/512 token 端到端跑通，443 s、真实出片 MP4
  ALL PASS，WDEQ 0/1 输出逐字节相同；过程中用 sanitizer 定位并修复
  `cross_attn_dev` 的 bf16 scratch 越界 bug（只在长段 ctx>rows 时触发）。
- M8d：VAE 真实分辨率改 feat_cache 流式，480×832/49 帧整段 283 s →
  流式 180 s（up3 208.7→102.2 s），K2/K3/K5 全 PASS，真实分辨率 GPU A/B 完成。
- M8e：三条主链 device 常驻，5 项待办全部交付（M8f LoRA device 注入 /
  M8g RoPE 常驻 / M8h 单遍 flash / M8j I8 设备端反量化 / M8k staging pool），
  单层 14.4 s → 410 ms（35×），收敛后重测 ALL PASS。

**后续独立优化课题（不阻塞任何已交付项）**：
- ~~真实分辨率（768×512、36 864 token）下的 DiT 单步时间重测~~
  **已由 M8o 完成**：cache 稳态 103.5 s/步，计时均值 128.5 s/步，
  与参考 5.13 s/步仍差 20–25×，详见 M8o。
- ~~VAE up2/up3 卷积 F32 SGEMM → bf16 tensor core~~ **已由 M8l 证伪**：
  GEMM 仅占 0.2 s，不是瓶颈；真正瓶颈是 host 逐元素算子与 host↔device 往返。
  正确方向是把整个流式 resblock device 常驻（conv/norm/silu/add/cache 全在
  device，每 chunk 只在末尾下载一次），沿用 M8e DiT 三条链的经验。
  **该方向已在 M8m 实施并验收**。
- ~~int8/scales 权重跨采样步 device 常驻~~ **已由 M8p 实施并 A/B**：
  11 个大权重（12.94 GB I8）可全 48 层常驻，稳态权重 7.5 s → 0.9 s；
  因一次性上传 ~33 s，仅长采样摊薄，默认 opt-in，详见 M8p。

## M8l. VAE 解码瓶颈重新定位（证伪"GEMM 是瓶颈"，保留诊断工具）

- [x] M8l **用分段计时重新定位 VAE 真实分辨率解码瓶颈，纠正过时的优化方向**。
  M8d 交付后 remaining 课题假设 up3 的 102 s 来自 F32 SGEMM，本轮实测证伪：
  - 新增 `LCAT_VAE_CONV_PROF`（`lcat_cuda.cu` 的 `vae_conv3d_sgemm_dev`）：
    逐卷积分出 im2col / gemm / scatter 三段。480×832/49 帧下 237 个卷积
    合计 im2col 4.5 s + gemm **0.2 s** + scatter 3.0 s = 7.7 s。
    **GEMM 根本不是瓶颈**（单个 up3 conv 的 gemm 仅 2.3 ms）。
  - 新增 `LCAT_VAE_PROF` 的 HOST 累计行：silu 41 s、add 6 s（单线程 host
    逐元素循环，作用于 96×n×480×832 的张量）。这些算子与 GPU conv/norm
    分处两端，数据每步 host↔device 往返。
  - **bf16 tensor core GEMM 实验**：新增 `LCAT_VAE_CONV_BF16=1`（默认关闭），
    im2col 直接输出 bf16、权重一次转 bf16、cublasGemmEx F32 累加。实测
    端到端无收益（183 s vs F32 180 s，因 GEMM 本就 0.2 s），且 K3 max
    从 2.74e-06 抬到 4.84e-03（逼近 5e-3 阈值）。已改回默认 F32 精确路径，
    bf16 仅作显式 opt-in 保留供 GEMM-bound 形状将来使用。
  - **host silu/add 并行化实验（已回退）**：16 线程把 silu 41→4.9 s、
    add 6→2.2 s，但端到端反而 181 s vs 单线程 174 s——host 逐元素循环与
    GPU 计算在流水线中重叠，多线程抢 CPU/带宽且每 chunk 建线程，得不偿失。
    已回退为串行循环（保留计时）。
  - 验证：K3 默认 F32 max 2.74e-06/cos 1.0、K2、K5 模式 1 真实出片全 PASS；
    CUDA 增量构建 0 error；CPU stub 语法检查通过。
  - **结论 / 下一步**：VAE 真实分辨率解码的正确优化是把整个流式 resblock
    搬 device（conv/norm/silu/add/cache2/frame_slice/tail 全 device 常驻，
    权重 load 时一次上传，每 chunk 末尾只下载一次），而不是换 GEMM 精度
    或并行 host 算子。这是一个独立的大改造，未在 M8l 实施。

## M8m. VAE 流式 resblock 全 device 化（M8l 结论落地）

- [x] M8m **把 up2/up3 的整个流式 resblock 留在 device，真实分辨率解码 4× 加速且输出一致**。
  - `lcat_vae_decoder.c`：
    - `vae_conv` / `vae_resblock` / `vae_attn` / decoder 增加 `d_*` 权重指针；
      `decoder_upload_weights()` 在 load 时一次性上传约 484 MB F32 权重，
      任一上传失败即关闭 device 路径并继续走已验证的 host path。
    - 新增 `upblock_run_stream_dev()`：feat_cache 常驻 VRAM，norm/silu/add/
      conv3d/nearest2x/frame shuffle 全部 device 端执行；ping-pong 激活避免
      每个 resblock 重新上传。
    - **布局修正**：扩展 causal 输入按 `[C,2+n,H,W]` 步长，而 norm/silu/cache
      更新要求紧凑 `[C,n,H,W]`。新增 `hidden/main/main2` 紧凑中间缓冲，并显式
      用 `lcat_cuda_vae_frames_copy_dev()` 完成 cache build/update 与
      `frame_tail`，解决了 K3 首轮 cos 0.7478 的错位。
    - **显存修正**：49 帧 up3 若把整段输入/输出常驻 device，仅两块就约 15 GB，
      加扩展缓冲和 6 个 cache 超过 24 GB，实测触发分页并退化到 504 s。
      改为每 chunk 用 `cudaMemcpy2D` 从 host 按通道 gathered 上传/下载，
      device 只保留 chunk 级 scratch，端到端回到 41 s。
    - 默认启用 device 路径；`LCAT_VAE_STREAM_DEV=0` / `off` 可回退到 M8d
      host streaming。单个 stage 的 device 分配失败会静默回退，不改变输出。
  - `lcat_cuda.cu` / `lcat_cuda.h` / `lcat_cuda_stub.c`：新增
    `lcat_cuda_vae_frames_copy_dev()` 和
    `lcat_cuda_vae_upload_frames_strided()` /
    `lcat_cuda_vae_download_frames_strided()`；CPU stub 同步补齐。
  - **数值验证**：
    - K3（`LCAT_VAE_STREAM_DEV` 默认 / `=1`）：max 2.62e-06、rms 3.63e-07、
      cos 1.000000000，ALL PASS；`=0` host path 仍为 2.74e-06 / ALL PASS；
      K2 卷积/_norm_/attention 全项 ALL PASS。
    - K5 模式 1：host 41.9 s、device 36.9 s，两版 MP4 **逐字节一致**
      （SHA256 `bc39522812e953fbfe6853a0712d77a5d75811b48256147d000e0f027aa781ce`）。
  - **真实分辨率 A/B**（480×832 / 49 帧，`lcat_vae_bench`）：
    host streaming 166.7 s → device 41.2 s（约 **4.0×**）；
    up2 47.4 s → 6.4 s，up3 93.6 s → 8.5 s；
    HOST 累计 silu 39.9 s → 6.8 s、add 4.0 s → 0.36 s。
    head 当时仍为 11.4 s，已在 M8n 继续 device 化到 1.84 s。
  - CUDA 增量构建 0 error；临时 `stream_dev` 诊断输出已清理。

## M8n. VAE head 全 device 化（M8m 收尾）

- [x] M8n **把 96→3 head 的 norm/silu/cache/conv/tail 也留在 device，解码再降至 31 s**。
  - `lcat_vae_decoder.c` 新增 `head_run_stream_dev()`：复用 M8m 的 device
    权重（`d_head_gamma` / `head.d_*`）和 `cudaMemcpy2D` 分块上传下载；
    feat_cache、扩展 causal 输入、RGB 尾部均为 device 张量，每 chunk 只
    下载一次紧凑 `[3,n,H,W]` RGB 块。
  - 调用点 device 优先，失败静默回退到 M8d `head_run_stream()`，再回退
    `head_run_chunked()`。修复回退分支误用外层 `ok=1` 导致两条路径都不执行
    的问题（K3 host 回退曾出现 SOME FAIL，已修正为强制选择一条 head 路径）。
  - **数值验证**：K3 默认/device max 2.62e-06、cos 1.0；`LCAT_VAE_STREAM_DEV=0`
    host 回退 max 2.74e-06、cos 1.0；K2 ALL PASS。
  - **真实分辨率 A/B**（480×832 / 49 帧）：M8m 41.2 s → M8n **31.3 s**；
    head 11.44 s → 1.84 s，HOST 累计 silu 6.8 s → 3.1 s。整段 rms/max
    与 host 路径完全相同（0.3045 / 1.1625）。
  - K5 模式 1 device 36.9 s，MP4 与 host 基线逐字节一致（同一 SHA256）。
  - CUDA 增量构建 0 error；`LCAT_VAE_STREAM_DEV=0` 回退路径已重新验收。

## M8o. 参考几何 DiT 单步时间重测（消除几何口径争议）

- [x] M8o **按参考 latent 几何实测 48 层单步时间，确认差距不是几何口径造成的**。
  - 命令：`DIT_T=24 DIT_H=64 DIT_W=96 DIT_LORA=dmd DIT_REPEAT=2
    LCAT_DIT_PROF=1 lcat_dit_full_test.exe <int8_convrot 模型> 48`。
    36 864 token/步 = `T * (H/2) * (W/2)`，对应参考 768×512、
    `patch_size=(1,2,2)` 的噪声流；带真实采样默认的 dmd LoRA。
  - 3 次前向（前 2 次计入 `DIT_REPEAT` 计时，第 3 次验证 cond cache）：
    | 前向 | 耗时 | 说明 |
    |---|---|---|
    | 1 | 137.9 s | 冷启动并填充 cond K/V cache |
    | 2 | 113.2 s | cache 已填充，计入计时 |
    | 3 | 103.5 s | 纯 cache 稳态，未计入计时 |
    harness 报告 `total 257.1 s / reps=2 / mean 128.5 s`。
  - 与参考日志 `comfyui_cu130.log` 的 **5.13 s/步** 对比：本机 cache 稳态
    仍慢约 **20×**，计时均值慢约 **25×**。此前“32×32 小几何 token 少 9×”
    的解释不成立，必须在算法/调度层面继续收敛。
  - `LCAT_DIT_PROF` 稳态单层构成：total 约 **2.1 s**，weights 152–157 ms
    （host 18–20 + devdeq 133–139），attn **0 ms**，其余 **1.95–2.05 s**
    占约 93%。M8f/g/h/j/k 已消除 PCIe 往返、attention 和权重转换开销，
    当前瓶颈是 36 864 token 下 FFN/投影的 bf16 GEMM 本身（`rest`）。
  - 输出 `[16,24,64,96]` finite、rms 656.614216，cond cache 复用
    max abs diff = 0，ALL PASS；未运行 host 回退 A/B（该几何下预计更慢）。
  - 证据日志：`work/dit_ref_geom.log`。下一步不再是 VAE 或 PCIe 往返，
    而是 GEMM 分块/调度与跨步权重常驻（见 M8p 评估）。

## M8p. int8/scales 跨采样步 device 常驻（opt-in，已实施并 A/B）

- [x] M8p **实现 48 层大权重 I8/scales 常驻，验证收益与显存可行性，默认保持 opt-in**。
  - `lcat_dit_full.c` 新增 `lcat_dev_resident` / `dev_resident_init()`：
    在 forward 前把 11 个大 ConvRot 矩阵（self/cross q,k,v,o + ffn w1/w2/w3）
    的 I8 原始字节和 F32 scales 一次读盘并上传 device。每层
    `dev_weights_load_into()` 改为直接调用 device butterfly kernel 写入共享
    bf16 pool，不再做 safetensors 读盘、H2D 和 cudaMalloc。
    上传失败（显存不足/模型不匹配）自动禁用常驻并回退 M8k staging 路径。
  - 显存预算：模型全部 I8 权重 15.75 GB + scales 21 MB；11 个大矩阵
    48 层为 **12.94 GB I8**（bf16 全量会到 25.87 GB，放不下）。常驻后
    激活仍有约 11 GB 余量，参考几何 48 层实测未 OOM。
  - **A/B**（`LCAT_DIT_WRESIDENT=1`，同 M8o 参考几何 / 48 层 / dmd LoRA）：
    | | 基线 | 常驻 |
    |---|---|---|
    | harness 计时均值 | 128.5 s/步 | **120.0 s/步** |
    | cache 稳态单步 | 103.5 s | **97.5 s** |
    | 稳态 48 层权重 | 7.5 s | **0.9 s** |
    | 稳态单层权重 | 152–157 ms | **约 19 ms** |
    稳态主体 `rest` 仍约 1.95–2.05 s/层，说明常驻只消去权重段，
    未触及 GEMM 计算瓶颈。
  - 一次性上传约 33 s；短跑（2 层 K5）反而 36.9 → 41.8 s，长采样
    8 步以上才能摊薄。因此**默认关闭**，`LCAT_DIT_WRESIDENT=1` 显式开启，
    `=0/off` 明确关闭。K5 模式 1 常驻 MP4 与 host 基线逐字节一致。
  - 验证：权重常驻确认日志 `dit-prof weight residency: 48 layers I8/scales on device`；
    输出 rms 656.614216、cond cache diff 0、ALL PASS；默认 DiT 小几何
    与 K5 回归 ALL PASS；证据日志 `work/dit_wresident.log`。
  - 结论：跨步权重常驻能稳定省掉约 6.6 s/步，但不是 M8o 20× 差距的主因；
    剩余优化必须转向 36 864 token 下的 GEMM 分块/调度。

## M8q. 36 864 token GEMM 瓶颈定位与 attention launch 优化

- [x] M8q **量化 GEMM 实际算力，证伪"分块/调度还有大空间"的假设，消除
  attention 逐 tile 同步，补充可复用的硬件算力基准工具**。
  - **决定性实验**：新增 `native/tests/lcat_gemm_bench.c`（CMake target
    `lcat_gemm_bench`），在同一 4090 上直接测 cublas bf16 GEMM：
    | 形状 | 实测算力 |
    |---|---|
    | m=8192 k=4096 n=11008（FFN w1） | **163.3 TFLOPS** |
    | m=35328 k=4096 n=4096（self qkv/o） | **163.9 TFLOPS** |
    | strided batched QK，heads=32 rows=2048 k=128 | 53.6 TFLOPS |
    前两者已达 RTX 4090 bf16 tensor core 峰值（约 165 TFLOPS），**GEMM
    本身没有优化空间**；这也反证了早期 "GEMM 只有 5–7 TFLOPS" 的结论是
    计时公式把累计时长当单次、除以 total 造成的统计错误。
  - **证伪的三条优化假设**（实测均无效或更慢）：
    1. `CUBLAS_COMPUTE_32F_FAST_16BF` / `FAST_TF32`：与默认 `COMPUTE_32F`
       算力完全一致（163 TFLOPS），无收益。
    2. attention head-batched（`cublasGemmStridedBatchedEx`，一次提交 32
       head）：head_dim=128 的小 K 使 batched tile 只有 53 TFLOPS，参考
       几何 6 层 17.36 s vs 逐 head 16.05 s，**慢约 8%**，已回退；代码
       不保留。
    3. device scratch 池化（复用 `cudaMalloc`）：header 偏移方案与部分
       指针运算路径冲突导致段错误；且 cudaMalloc 并非瓶颈，已回退。
  - **确认有效的微优化**：删掉 attention core 中每个 head×query tile 的
    两次 `cudaDeviceSynchronize()`（37k 几何下每层约 1152 次同步），改为
    整个 tile 网格后同步一次。所有 kernel 与 cublas 调用都在默认 stream
    上顺序执行，共享 scratch 不会被并发覆盖，数值不变。另把 scratch
    从每层 `cudaMalloc` 改为进程级 grow-only 缓存（约 900 MB/层）。
  - **A/B**（参考 latent 几何 24×64×96、6 层、dmd LoRA、WRESIDENT=1，
    `timing reps=2`）：M8p 基线 16.46 s → **16.04 s**（约 2.6%，在同
    几何测量噪声内但方向一致）。attention 单独基准 613 → 616 ms 持平。
  - **验证**：K3 `max 2.62e-06 / cos 1.0`、K2 ALL PASS、DiT 输出
    rms 18950.737124 与基线逐位一致、cond cache diff 0；`LCAT_DIT_FINE=1`
    可打印 self/cross/ffn 三段耗时（诊断开关，默认关闭）。
  - **结论**：DiT 单步剩余 20–25× 差距的根源已确认不在 GEMM 算力、不在
    PCIe 往返、不在权重 dequant、不在 attention launch，而在 36 864 token
    下 attention 的 O(N²) 化学计量（head_dim=128 的小 K 使 batched GEMM
    只有 53 TFLOPS）与逐层约 45 个小 kernel 的串行调度。要再数量级提速
    需重写为 warp-level flash attention（MMA + 片上 softmax），属独立大
    改造，未在 M8q 实施。当前优化已达现有 cublas 路径的硬件上限。

## M8r. 设备 scratch 池化与剩余调度开销收敛

- [x] M8r **评估 warp-level flash attention 的收益上限，定位并消除
  device 链剩余的 cudaMalloc/cudaFree 开销；默认启用有上限的 pointer-stable
  scratch pool**。
  - **flash attention 路线评估（未落地，不提交半成品）**：本机同时存在
    cuDNN 9.17/9.8，但 Graph SDPA 的部署依赖与 API 成本较高；手写 wmma
    原型的 accumulator rescale / fragment row 映射风险高，两个原型均未提交。
    用 `lcat_gemm_bench` 实测 QK `m=2048,k=128,n=2048` 66.7 TFLOPS、
    PV `m=2048,k=2048,n=128` 66.0 TFLOPS；结合 M8q 的 613 ms attention
    中约 414 ms 是 GEMM、约 200 ms 是 softmax/HBM 中转，融合的理论上限
    约 1.5×，不是数量级收益。因此本次不引入高风险 kernel。
  - **分配开销实测**：新增 `LCAT_ALLOC_STAT=1`，累计
    `lcat_cuda_dev_alloc` / `lcat_cuda_dev_alloc_bytes` /
    `lcat_cuda_dev_free` 的 host 时间与调用次数。参考几何
    （24×64×96、6 层、dmd、WRESIDENT=1、3 次 forward）关闭池时：
    `malloc 701.6 ms / 3210 calls`、`free 2072.4 ms / 3177 calls`，
    合计约 2.77 s。
  - **pointer-stable scratch pool**：`lcat_cuda.cu` 用 host 侧
    `ptr -> {bytes, in_use}` 表复用设备缓冲，**不改变返回的指针**，
    修正 M8q 失败的“header 偏移”方案；未知指针仍直走 `cudaFree`。
    `LCAT_DEV_POOL=0/off/false/no` 可恢复旧行为。6 层 A/B：
    `malloc 110.7 ms / 192 calls`、`free 0 ms / 0 calls`，
    `hit 3018 / miss 192 / recycle 3177`；harness mean
    **15.76 s → 13.49 s（约 14.4%）**，输出 rms 18950.737124、
    cond cache diff 0，与基线逐位一致。
  - **显存上限与 WDDM 分页问题**：无上限池在 38/44/48 层 +
    WRESIDENT=1 下会与常驻权重、cond cache 叠加触发 WDDM 分页
    （38 层第 2 次 forward 从约 2.0 s/层升到 4.3 s/层）。新增
    `LCAT_DEV_POOL_CAP_MB`（默认 **4096**，0 = 不限），在归还缓冲时
    释放最大的空闲块直到 idle 回到上限内。修复后 38 层第 2 次 forward
    回到 2.06 s/层；48 层最终 A/B（同构建、4 GB 上限）：
    池开启 131.9 s/步 vs 关闭 132.8 s/步，无回归；短链/默认路径收益
    来自 6 层的 14% 与 K5 小几何。
  - **验证**：参考几何 6 层 `ALL PASS`；48 层 4 GB 上限输出
    rms 656.614216、cond cache diff 0、`ALL PASS`；K3
    `max 2.62e-06 / rms 3.63e-07 / cos 1.0`、K2 ALL PASS、
    dev-ops/convrot-bf16/attn-bench 全 PASS；K5 模式 1 默认池模式
    MP4 SHA256 `bc39522812e953fbfe6853a0712d77a5d75811b48256147d000e0f027aa781ce`
    与池关闭时逐字节一致；CPU stub `gcc -fsyntax-only` 通过。
  - **结论**：当前 cublas 路径下，能安全落地的调度收益已收敛；更大的
    加速必须来自算法级改造（完整 warp-level flash attention 或非
    O(N²) 注意力），不应为有限收益引入高风险 kernel。常用诊断开关：
    `LCAT_ALLOC_STAT=1`、`LCAT_DEV_POOL_CAP_MB`、`LCAT_DIT_FINE=1`。

## M8s. 分桶测量 → 融合归一化 / 权重常驻预算化 / 激活接力 / 单遍 softmax

- [x] M8s **把 `rest` 从"最大未知项"拆成可归因的分桶，再逐项消除；参考几何
  单层 1680.7 ms → 778.2 ms（2.16×），输出 rms 16184.724521 与 cond cache
  diff 0 逐位不变。**
  - **先测后改**：M8q/M8r 把 `rest`（total − weights − attn − self − cross −
    ffn）当作一个黑箱，参考几何下它是 1518 ms，比任何单条链都大。新增
    `g_dit_mod_ms / cond / norm / kv / audio` 五个互斥分桶（`LCAT_DIT_FINE=1`
    打印两行），一次实测就定位到 `norm` 单桶 **332 ms**——那只是 1 次
    `lcat_cuda_layernorm_f32` + 1 次 `lcat_cuda_affine_f32`。
  - **`LCAT_XFER_STAT=1`（新增）**：在 `lcat_cuda_dev_upload/download` 内累计
    字节与墙钟，直接打印每层 PCIe 流量与达成带宽。基线实测
    **4241 MB / 458 ms / 8.7 GB/s**（pageable 同步 `cudaMemcpy`）。
    这条数据把"带宽不足"和"流量冗余"两个不同病因分开：当时两者同时成立。
  - **融合 norm2 + adaLN2 进 FFN（`ffn_dev_run_normed`）**：原路径把归一化激活
    物化到 host 再交给 `ffn_dev_run` 二次上传。融合后 `d_x` 全程留在设备内，
    一条链内完成 LayerNorm → adaLN → SwiGLU → gated residual。该链
    **573 ms → 176 ms**，`norm` 桶归零。数值等价（同一组设备 kernel，
    只是去掉 host 往返）。
  - **权重常驻改为预算驱动且默认开启**：M8p 的 `LCAT_DIT_WRESIDENT` 是
    all-or-nothing 开关，默认关闭，profile 恒为 "0 layers resident"。
    改为先校验并汇总每层 I8+scales 字节数，再用 `cudaMemGetInfo` 减去
    `LCAT_DIT_WRES_MARGIN_MB`（默认 8000）得到预算，**能放几层放几层**；
    未常驻的层自动回落流式路径，因此任意层数都正确；分配失败时保留已
    常驻的前缀层而不是全放弃。48 层 I8 载荷约 12.94 GB，24 GB 卡放得下。
    `weights` 桶 **154 ms → 18 ms**。
  - **设备内激活接力（`lcat_dev_act`）**：self-attn / cross-attn / FFN 读写同一个
    noise 激活，却各自 upload+download 一次。改为链间传设备指针：self 交棒给
    cross，cross 交棒给 FFN，只在入口上传、出口下载。带音频时 cross 之后必须
    回落到 host（audio block 是 host 实现），因此退化为两跳。
    `LCAT_DIT_XFER` 实测 **3432 MB → 1200 MB**。所有权约定：接收方接管缓冲并
    负责释放，交棒时清空来源槽位——首版漏了这一步，导致 FFN 释放后
    `cleanup` 二次释放，第二次 forward 在 head 报 `invalid argument`。
    `LCAT_DIT_DUMP` 存在时自动关闭接力，保证对齐测试仍能看到每个中间张量。
  - **单遍 online-softmax 融合**：`ml_onepass` 与 `exp_onepass` 两个 kernel 各读
    一遍 S 分块。合并为 `lcat_attn_ml_exp_onepass_kernel`（块内先归约 tile max、
    按 corr 缩放 acc、再算 exp 并写 P，一次读 S）。数学完全等价；
    `lcat_attn_bench`（36 864 / 36 928）**593.8 ms → 483.2 ms**，
    checksum rms 0.005584 不变。该链已处于 HBM 带宽上限
    （S/P 流量约 523 GB @ ~1 TB/s），剩余收益只能来自真正的 flash attention。
  - **参考几何分层实测**（24×64×96 = 36 864 token，2 层，稳态）：

    | 桶 | 基线 | M8s | 说明 |
    |---|---:|---:|---|
    | total | 1680.7 | **778.2** | 2.16× |
    | weights | 156.6 | 18.4 | 预算化常驻 |
    | self | 774.2 | 597.7 | 单遍 softmax + 免往返 |
    | cross | 132.2 | 28.4 | 激活接力 |
    | ffn | 243.5 | 125.5 | 融合归一化 + 免往返 |
    | norm | 332.4 | 0.0 | 融合进 FFN |
    | mod | 25.0 | 24.1 | — |
    | PCIe | 4241 MB | 1200 MB | 4241→1200 |

  - **回归**：`lcat_dit_full_test` ALL PASS（rms 16184.724521、cond cache
    diff 0）；`lcat_dit_align_test` cosine 0.999990849；`lcat_i2_test`、
    `lcat_k1`–`k5`、`lcat_m3_test` 四模式真实出片全部 ALL PASS；
    `lcat_dev_ops_test` / `lcat_cuda_test` / `lcat_ops_test` ALL PASS；
    `lcat_attn_bench` checksum 不变。
  - **结论**：分桶测量把优化从"猜最大项"变成"按实测排序"。下一步的
    数量级收益只剩两条路：真正的手写 flash attention（self 仍占 77%），
    以及把 audio block 设备化以把激活接力从两跳压到一跳。两者都需要新的
    kernel，不建议在没有分桶数据的前提下动手。

## M9. 收口对齐残余差异（VAE encoder / LongCatCache / video_frame_offset）

目标：把 `docs/PARITY.md` §3 里三项"已知算术差异"变成等价实现。顺序上
先做 VAE encoder（唯一会改变出片条件的项），再补缓存与音频偏移。

### M9a. Wan2.1 VAE encoder

参考实现 `WanVAE.encode` 不是一次性卷积整段，而是把输入切成 `1 + 2 + 2 + …`
帧的分块，逐块跑 `Encoder3d` 并带 `feat_cache`；`Resample(downsample3d)` 还会
把自己的输出**延迟一块**交接给下一块。因此整段卷积**并不等价**：首帧输出看到
的是"两个零填充 + 第 0 帧"的三帧窗口，而后续帧每次只吃两帧输入。

- `native/engine/lcat_vae_encoder.c` 完整复刻该调度：
  - `feat_cache` 槽位按遍历顺序编号，只有走缓存路径的 `CausalConv3d` 占槽；
    1×1 `shortcut` 在参考里是 `self.shortcut(old_x)` 调用、不带缓存，**不占槽**。
    `downsample3d` 占连续两槽（time_conv 缓存 + 延迟输出）。
    全量一趟推进到 26；在 `downsamples.5` 中断停在 11、在 `downsamples.8`
    中断停在 17——与参考插桩值一致。
  - 缓存统一存"两帧、前面补零"：参考的 `padding_needed = max(0, 2-cache_frames)`
    总是补在前面，所以定长两帧前补零与变长缓存逐位等价。
  - `downsample3d` 的 `x.shape[2]==1 and not final` 会 stash 并返回 `None`，
    `Encoder3d.forward` 随即整体返回 `None`——该块不产出任何帧，且后续层
    不再推进 `feat_idx`。这条"整块作废"语义是 t=9→3、t=13→4 的关键。
  - 空间下采样是 `ZeroPad2d((0,1,0,1))`（**只补右/下**）再 3×3 stride2，
    不是对称填充；`time_conv` 的 `padding=(0,0,0)` 意味着 `pad_front=0`。
    这两处若沿用 `read_conv` 的默认（对称 pad / `pad_front=2`）会整体错位。
- `k5` 改为：加载 encoder → 把 ffmpeg 的 interleaved RGB 反交错成 `[3,1,H,W]`
  → `lcat_wan21_vae_encode` → 释放；结果作为 `cond_latents` 传入
  `lcat_dit_forward`（此前传 `NULL`）。删除 `k5_make_image_latent` /
  `k5_blend_image`。
- 采样器约定：DiT 用 `cond` 覆盖 x 的前导帧并只预测 `T-Tc` 帧，条件帧上的
  速度恒为 0，所以采样结束后要把条件帧**写回**参考 latent（ComfyUI 的
  `denoised[:, :, :Tc] = cond_latents` 在最后一步自然收敛到同一结果）。
- 校验：`work/vae_encoder_reference.py` 用真实 `WanVAE` 生成 golden，
  `lcat_vae_encoder_test` 三例（t=1 / t=13 / t=5，含非方形）
  **max 3.4e-6、rms 4.4e-7、cos 1.000000000**；`LCAT_VAE_CPU=1` 亦通过。

### M9b. LongCatCache 等价能力

先纠正一处文档错误：参考侧 `LongCatCache` **没有任何磁盘持久化**，它只是把
`{"device": ..., "dtype": ...}` 塞进 `transformer_options`，用显存/内存复用
干净条件帧的逐块输入。真正的缺口是——本侧虽有 `lcat_dit_cond_cache`
（跨步复用、`diff = 0`），但 `k5` 从未创建它，等于一直跑参考的 `off`。

- `k5` 按 `lat_h/2 * lat_w/2` 建缓存并挂到 `lcat_dit_forward`；新增请求字段
  `longcat_cache`（`auto`/`gpu`/`cpu`/`off`）与 `longcat_cache_dtype`
  （`default`/`int8`/`int4`）。本侧缓存统一驻留主机内存，三个驻留取值等价，
  只有 `off` 改变行为（每步重算条件流）。
- `dtype` 真正落地：K/V 行宽 4096，按 256 元素分块做 Hadamard 旋转 + 分块
  absmax 缩放，存 int8 或打包 int4，读出时逐层反量化到单层 scratch（因此
  常驻成本就是量化后的大小）。Hadamard 四次 4 点蝶形在 256 元素上自乘为
  `256*I`，所以反量化后再做一次同样的旋转并除以 256 即可还原。
- 校验：`lcat_dit_full_test` 新增两条用例，int8 相对 rms 偏差 **0.0016**、
  int4 **0.0067**；F32 路径仍为 **diff 0**。

### M9c. video_frame_offset

参考侧 `get_audio_embeds(encoded, off, off+length)`，并把音轨用**末帧重复**
补到 `max([off+length] + [e.shape[0] …])`。本侧原先反其道而行：窗口越界时把
`start` 往回挪到 `total-frames`，等于换了音频内容。

- 请求新增 `video_frame_offset`，叠加到分段 `frame_offset`（`i * (segment -
  overlap)`，与参考的 `iteration * (length - overlap)` 一致）。
- `lcat_whisper_planes_window` 允许 `frame_end > total`；逐帧取样本来就把
  `src` 钳在 `[0, total-1]`，正好就是"末帧重复"。

### 回归

`lcat_vae_encoder_test` ALL PASS（CUDA / CPU 双路径）；`lcat_dit_full_test`
ALL PASS（F32 diff 0、int8 0.0016、int4 0.0067）；`lcat_k5_test` 模式 1 真实
MP4 通过；`.NET` Release 0 warning / 0 error。

## M10. audio block 设备化（把激活接力从两跳压到一跳）

M8s 收尾时 `LCAT_DIT_FINE=1` 的单层分桶是 `self 18.3 / cross 14.1 / ffn 40 /
audio 175 / cond 96 / mod 32`（合计 283 ms）。**audio 是最大单项**，而它几乎
不花在算术上：每个 block、每个采样步都要把约 184 MB 的 ConvRot 权重
（`q_linear` 4096×4096、`kv_linear` 8192×768、`proj` 4096×4096、
`audio_modulation.1` 12288×512）从 safetensors 读出来，在 CPU 上反量化并转置，
再走 F32 CUDA-core matmul 和 `lcat_cuda_attention_f32`。同时因为
`act.keep = allow_handoff && !has_audio`，有音频时激活必须在 cross-attn 之后
落回主机、FFN 再抬上去——每个 block 多两次 25 MB 级 PCIe 往返。

### M10a. 设备端音频链

- `lcat_dit_audio.c` 新增 `lcat_dit_audio_block_dev()`：逐帧
  `LayerNorm → q_linear → q_norm(RMSNorm) → 1-D RoPE → 交叉注意力 →
  proj → LayerNorm(无 affine) → audio_modulation 的 scale/shift →
  gated_residual`，全部落在 `lcat_cuda_*_dev` 原语上，激活原地更新。
- 四张 ConvRot 矩阵进权重常驻池（`LCAT_DIT_DEVW_BASE=11` →
  `COUNT=15`，仅当本次前向带音频时计入预算与槽位），所以每层只剩一次
  bf16 蝶形反量化，不再读盘、不再 H2D。
- 新增两个内核：`lcat_cuda_dev_split_kv`（`kv_linear` 的
  `chunk(2, -1)` 分块抽取）与 `lcat_cuda_dev_lerp`
  （`y[1].lerp_(y[0], audio_strength)`）。
- `act.keep` 改为 `allow_handoff && (!has_audio || audio_dev_ready)`：设备链
  真的能跑时才把激活留在卡上，否则保持旧的落回行为。设备链一旦接手，中途失败
  是**致命**而非静默回退——回退会在主机侧把 gated residual 叠加两次。
- 顺带修掉一个**既有的 RoPE 缺陷**：主机侧 `apply_1d_rope` 把同一个交错数组
  同时填进 cos 和 sin 表，正弦槽里装的是余弦，旋转退化成剪切。改成每个配对
  位置重复自己的值后，独立探针的最大误差从 7.07e-01 降到 5.96e-08。

### M10b. 顺带修掉的分配池所有权错配

加 4 个常驻槽位后 `lcat_m3_test` / `lcat_k5_test` 在**第二个分段**开始报
`illegal memory access`。`LCAT_DIT_WRESIDENT=0` 通过、`LCAT_DEV_POOL=0` 通过，
`compute-sanitizer` 定位到 `lcat_convrot_dequant_bf16_kernel` 向一个
16 777 216 字节的块写了 17 563 648 字节。

根因不在 M10，而是 M8k 遗留：staging pool 的 15 个 bf16 槽位是用
`lcat_cuda_dev_alloc_bytes()`（池化分配）拿的，`dev_wpool_free` 却用
`lcat_cuda_free_device()`（裸 `cudaFree`）释放。池表因此留着一个
`in_use=1` 的僵尸条目；`cudaMalloc` 随后把同一地址再分配一次，池里就有两条
同指针记录。`dev_pool_enforce_cap` 把僵尸条目当空闲块 `cudaFree` 掉之后，
真正的主人还在往里写。修法两处：

- `dev_weights_free_ex(dw, pooled)` 区分所有权，`dev_wpool_free` 走池化释放；
- `dev_alloc_impl` 在新建条目时丢弃同指针的陈旧记录（CUDA 不会把活地址分配
  两次，所以这一定是错配留下的），池自愈。

### M10c. 结果

`lcat_k5_test` 模式 1、真实 48 层权重、2 层常驻（`LCAT_DIT_FINE=1`）：

| 桶 | M9 | M10 |
|---|---:|---:|
| audio | 170.0 ms | **6.3 ms** |
| 单层 total | 283 ms | **107 ms** |

audio **约 27×**，单层 **2.6×**；激活接力由"cross→主机→FFN"两跳变为
"cross→audio→FFN"一跳。

### 回归

`lcat_dit_full_test`（F32 diff 0、int8 0.0016、int4 0.0067）、
`lcat_audio_test`（设备音频块 vs 主机参考链 `cos=0.999999445`、max 2.6e-04；
设备 RoPE vs 主机表 max 5.96e-08）、`lcat_k5_test` 模式 1/2/3、
`lcat_m3_test` 四模式真实出片、`lcat_l1_test` sol_attn、`lcat_i2/i3`、
`lcat_j1..j7`、`lcat_k1..k4`、`lcat_l5_vae/l5b/l5c/l5c_mp4`、
`lcat_vae_encoder_test`、`lcat_tokenizer/umt5`、`lcatrt_smoke` 全部 ALL PASS。

既有的两处失败与本次改动无关（在 HEAD 上逐一复现）：`lcat_whisper_test` 末层
`final` cos=0.17、`lcat_l4_test` 的 `mask_2_path` 校验顺序。
