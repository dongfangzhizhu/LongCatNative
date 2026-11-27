# 人工测试交接说明（.NET WebUI）

> 版本：`plan.md` 86/86 任务全部 `[x]`，无 `[!]` / `[~]` / `[ ]` 项。
> 本文件给人工测试用：怎么启动、怎么跑四种模式、每一步该看到什么。
> 自动化回归见第 6 节，可先跑一遍再动手点界面。

## 1. 交付内容与已验证范围

四种生成模式（对应 ComfyUI 参考实现的四个工作流）均由 **Python-free** 的
C/CUDA 引擎实现，经 .NET P/Invoke 暴露，WebUI 只是它的前端：

| 模式 | 说明 | 引擎链路 |
|---|---|---|
| `premium`（模式 1） | 单图 + 音频，OPSD4→DMD4 采样，Wan2.1 VAE 解码 | UMT5 → DiT 48 层 → VAE → FFmpeg |
| `sol`（模式 2） | 同上，`sol_attn` 块稀疏注意力 + 门控 | 同上 + L1 稀疏注意力 |
| `lowres_sr`（模式 3） | 低分辨率生成后 RealESRGAN x2 超分 | 同上 + L2 RRDBNet |
| `schema_a`（模式 4） | MuseTalk 1.5 唇形同步（512×512） | Whisper tiny → MuseTalk UNet → blend → FFmpeg |

自动化已确认（本轮实跑，非引用历史记录）：

- 原生四模式回归 `lcat_m3_test`：每个模式都以 `dry_run=false` 出片，ffprobe 校验
  `h264`+`aac`、帧数 10、时长 0.400 s；模式 3 的超分阶段输出 64×64（2×）。
  **注意**：该回归为压缩工作量，请求里带 `dit_layers=2`、`segment_frames=9`、
  `text_max_len=160`（`dit_layers` 默认是 48），因此它验证的是链路完整性，
  不是完整深度下的性能与显存行为。
- .NET 侧：解决方案 Release 构建 0 警告 0 错误；`LongCatSmoke` 走
  `LcatRuntime.GenerateAsync` 真实出片并用 `ProbeMedia` 校验 `h264`/`aac`。
  默认用有界配置（`ditLayers=2`/`segmentFrames=9`/`overlapFrames=1`/`textMaxLen=160`），
  设 `LCAT_SMOKE_FULL=1` 才跑完整 48 层 / 93 帧段 / 512 token。
- **WebUI HTTP 全链路已实跑通过**：`POST /api/upload` 上传图/音 →
  `POST /api/generate`（64×64、`sol`、有界配置）→ 作业 `completed` →
  `work/outputs/<id>/result.mp4`，ffprobe 校验 `h264`+`aac`、64×64、10 帧、
  0.400 s；`GET /files/outputs/<id>/result.mp4` 返回 200 `video/mp4`（20141 bytes）；
  `GET /api/history` 正常记录。
- UMT5 文本编码器对 ComfyUI 最终 embedding cosine **0.999999989**，24 层逐层
  `1.000000000`（`lcat_umt5_test` 内置 golden 阈值 0.999）。
- 关键算子逐项对齐记录见 `docs/RELEASE_NOTES.md` 第 4 节。

**尚未验证 / 需要人工确认**：

1. 画面与口型的观感质量、不同人脸与音频的鲁棒性、长音频分段、以及完整 48 层在
   480×832 长片段下的显存换入换出稳定性。
2. **完整深度（48 层 / 93 帧段 / 512 token）不可用**，见第 6 节实测表；
   另见 `plan.md` M8b（DiT 每步每层重新反量化+上传）与 M8d（真实分辨率
   VAE 解码受主机内存限制，480×832/49 帧 344 s）。
3. 自动化只能证明"结构正确、数值对齐、能出合法 MP4"，不能证明"好看、像参考"。

**已补齐的一项（此前列为边界，现已实现）**：rank128 DMD/OPSD LoRA 已按
ComfyUI 的 `LoraLoaderBypassModelOnly` 语义注入 DiT 前向——9 类投影逐层加
`up(down(x))*alpha/rank`，采样时 OPSD 4 步用 OPSD、DMD 4 步用 DMD。
单层单步对 ComfyUI 参考 cosine **0.999999988**。`use_bypass_lora=false`
可显式关掉；默认 `true` 时若 LoRA 文件缺失会在生成前报错而不是静默降级。

**已补齐的第二项**：Wan2.1 VAE 解码已从纯 CPU 改为 GPU（conv3d 走
im2col + SGEMM、RMSNorm 与逐帧空间注意力都有 device 实现）。
`lcat_k3_test` 在 GPU / 分块 / CPU 三条路径上对 ComfyUI 参考都是
cosine **1.000000000**；64×64 解码 0.5 s（CPU 422.5 s，845×）；
真实 480×832/49 帧整段 344 s。`LCAT_VAE_CPU=1` 可回退参考路径，
`LCAT_VAE_PROF=1` 打印分段耗时。端到端有界冒烟（2 层/9 帧段）从 226 s 降到 **67.8 s**。

## 2. 前置条件

1. **必须用 CUDA 构建**。Whisper、MuseTalk、VAE、DiT 都依赖 CUDA kernel；
   `dist\win-x64` 是 CPU-only 版本，只能跑算子与边界测试，真实出片会失败。

   ```bat
   scripts\build-native-cuda.cmd    :: 输出 dist\win-x64-cuda\lcatrt.dll
   ```

2. .NET 8 SDK 与 ffmpeg 在 PATH 上。WebUI 用 `ffmpeg` / `ffprobe` 封装 MP4。

3. 权重就位（不在仓库内）：

   | 用途 | 默认路径 |
   |---|---|
   | DiT / LoRA / VAE / 文本编码器 | `C:\AI_Models\LongCat\` |
   | MuseTalk 1.5 | `C:\AI_Models\MuseTalk\`（可用 `--musetalk-dir` 覆盖） |

   权重不全会让 `/api/status` 的 `core_ready` / `lora_ready` / `sr_ready` /
   `musetalk_ready` 变成 `false`，界面顶部横幅会直接标出来。

## 3. 启动

```bat
scripts\build.cmd          :: 原生 + .NET 全量构建，并把原生库摆到托管 exe 旁边
scripts\run-webui.cmd      :: 默认 http://127.0.0.1:7868
```

`run-webui.cmd` 会优先使用 `dist\win-x64-cuda\lcatrt.dll`，并在控制台打印
`[INFO] native library: dist\win-x64-cuda (CUDA)`。**如果看到
`[WARN] CUDA native library not found`，说明还在用 CPU-only 库，请先执行
`scripts\build-native-cuda.cmd`。**

浏览器打开 `http://127.0.0.1:7868`，顶部应显示 GPU 名称、ABI 版本、CUDA 徽标。

## 4. 手工测试步骤

### 4.1 健康检查（30 秒）

1. 顶部 GPU 名称非空，`CUDA` 徽标为绿色。
2. `dryRun` 开关先保持**打开**，点「生成」——应立即返回阶段计划（`dry_run=true`），
   用于确认参数与权重发现无误。
3. 观察 `statusBox` 的四项 ready 标记。

### 4.2 模式 1 `premium`（建议首个真实用例）

1. 模式选 `premium`，分辨率选 `480×832 竖屏`。
2. 上传一张人脸图（正脸、清晰）、一段语音（wav/mp3，建议 3–6 s 起步）。
3. `dryRun` 关闭，`baseClipSec` 设 4–6，`seed` 固定 42 便于复现。
4. 点「生成」，观察进度条与阶段日志。
5. 预期：产出 H.264 + AAC 的 MP4，分辨率等于所选值，帧率 25 fps，
   时长 ≈ `baseClipSec`，界面可直接播放/下载。

### 4.3 模式 2 `sol`

同样输入，模式切 `sol`。预期输出时长/分辨率一致，画面与模式 1 接近但不逐像素相同
（`sol_attn` 是块稀疏近似，`sol_tau` 默认 1.3）。对比两段视频确认口型仍跟随音频。

### 4.4 模式 3 `lowres_sr`

模式切 `lowres_sr`，打开 `sr`（超分后处理）。预期：先出低分辨率片段，再出
`*_sr2x.mp4`，尺寸为所选分辨率的 2×。

### 4.5 模式 4 `schema_a`（MuseTalk）

这一模式需要**外部预处理产物**，native 端只消费，不负责生成：

- `base_video_path`：底片视频；
- `audio_path`：驱动音频；
- `face_cache_path`：`LCFACE1` 版本化缓存（68 点关键点 + BiSeNet jaw mask +
  SD-VAE 底片 latent），由仓库外脚本产出。

界面上对应「底片视频」与「人脸缓存」两个上传位。仓库内已有一份可复用的样例缓存
（`work\l5c\`：`base.mp4` / `audio_short.wav` / `face_cache.bin`），可直接用于验证：

1. 模式选 `schema_a`，分辨率 512×512。
2. 上传上面三个文件。
3. 生成，预期得到 512×512、口型与 `audio_short.wav` 同步的 MP4。

若缓存与底片视频不匹配（帧数/尺寸不一致），引擎会报错而不是静默出片——这是预期行为。

### 4.6 边界与负向测试

| 场景 | 预期行为 |
|---|---|
| 不传图/不传音频 | 明确报错，不产生半成品文件 |
| `dryRun` 打开 | 返回阶段计划，不占显存、不出片 |
| 生成中点「取消」 | 作业转为 `cancelled`，进程不崩 |
| 队列连续提交两个作业 | 依次执行，历史记录里都能看到 |
| 权重缺失 | `/api/status` 对应 ready=false，生成前即报错 |
| `overlap_frames >= segment_frames` | 入口即报 `overlap_frames (N) must be smaller than segment_frames (M)`，不再跑到 VAE 拼接阶段才崩 |

## 5. 运行时长预期（实测，请据此安排）

同一台 RTX 4090 / 24 GB，0.4 s 音频、10 帧：

| 配置 | 实测 |
|---|---|
| 有界（2 层 / 9 帧段 / 160 token），32×32，走 .NET SDK | 405 s（6.7 min） |
| 有界（同上），64×64，走 WebUI HTTP API | 1046 s（17.4 min） |
| 默认配置（48 层 / 93 帧段 / 512 token），32×32 | 54 min 27 s **仍未产出 MP4**，人工中止 |

**VAE 已不再是纯 CPU。** 64×64 那次里单段解码占 7 min 03 s（总时长 80%），
原因是 `lcat_vae_decoder.c` 当时是纯 CPU 实现。现在 conv3d（im2col + SGEMM）、
RMSNorm、逐帧空间注意力都走 CUDA：同一份权重下 64×64 解码 0.5 s（CPU
422.5 s，**845×**），真实 480×832/49 帧整段 **344 s**，端到端有界冒烟
386 s → **212 s**。数值上与 ComfyUI 参考仍是 cosine 1.000000000。

**真实分辨率的剩余瓶颈是主机内存，不是算力**（见 `plan.md` M8d）：480×832 下
up3 单层激活 7.5 GB，整段 resblock 同时存活约 33.7 GB > 32 GB 物理内存，
up3 因此占掉 242 s（70%）。同一批 kernel 在 64×64 上是 845× 加速，在
480×832 上只有个位数倍，就是这个原因。彻底解法是参考实现的 feat_cache
流式解码（每层缓存最近 2 帧），尚未实现。

**这是本次交接最需要你决策的一点**（见 `plan.md` M8b / M8d）：默认配置目前
不具备可用性（DiT 每步每层重新反量化+上传是主因，VAE 次之），且真实分辨率
（480×832）的完整链路从未被端到端验证过。

建议的人工测试顺序：

1. 先用有界配置（界面上把「DiT 层数 / 段长 / 文本长度」填 2 / 9 / 160，
   或调 API 传 `ditLayers`/`segmentFrames`/`textMaxLen`）在 64×64 跑通四种模式，
   确认界面、上传、进度、取消、播放、下载、历史都对（约 15–20 min/模式）。
2. 再单独排一次默认配置，只跑模式 1，把实际耗时与显存曲线回填到上表。

## 6. 产物位置

- WebUI 输出：`<work-dir>\outputs\`，界面通过 `/files/outputs/<name>` 提供播放。
- 上传：`<work-dir>\uploads\`。
- 历史：`<work-dir>\history.json`。

默认 `--work-dir` 由 `run-webui.cmd` 指向仓库的 `work\`。

## 7. 可复跑的自动化回归

```bat
:: 原生四模式端到端（需要 CUDA 构建）
set LCAT_M3_OUT_DIR=work\m3
set LCAT_M3_FACE_DIR=D:\AI\convert\digitalhuman\work\l5c
build-cuda\bin\lcat_m3_test.exe

:: .NET 全链路（真实出片 + ProbeMedia 校验）
dotnet run --project dotnet\tests\LongCatSmoke -c Release

:: 算子与数值对齐
build-cuda\bin\lcat_ops_test.exe
build-cuda\bin\lcat_cuda_test.exe
build-cuda\bin\lcat_tokenizer_test.exe
build-cuda\bin\lcat_g6b_test.exe
build-cuda\bin\lcat_umt5_test.exe
```

## 8. 已知边界（不是缺陷）

1. **模式 4 的预处理在仓库外**：68 点关键点、BiSeNet jaw mask、底片 latent、
   以及模式 3 双人 SAM3 文本掩码都由外部检测器产出，native 只消费版本化缓存。
2. **精度策略**：DiT/VAE/RealESRGAN/MuseTalk 走 F32（与参考实现逐元素对齐），
   未启用 FP16 tensor-core 与批量流式管道；这是精度优先的取舍。
3. **UMT5 残差流**：ComfyUI 参考本身的残差流在 24 层内会增长到 rms ~1e4，
   原生引擎与之逐层 cosine 1.000000000、相对误差 ~1e-5，属 F32 累加顺序差异，
   不影响最终 embedding（cosine 0.999999989）。
