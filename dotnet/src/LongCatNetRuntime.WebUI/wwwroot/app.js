'use strict';

const I18N = {
  en: {
    langBtn: '中文',
    detecting: 'Detecting...',
    cudaDetecting: 'CUDA Detecting...',
    btnRefresh: 'Refresh',
    titleMain: 'LongCat Avatar Ultra-Fast Studio',
    subtitleMain: 'LongCat 1.6 Premium Quality · Bypass LoRA Resident Acceleration · SM89 FlashAttention-2 & sol_attn · 2× RealESRGAN · MuseTalk 1.5 Ultra-Fast Lip-Sync',
    statusLoading: 'Loading runtime environment & engine status...',
    lblMode: 'Generation Mode',
    lblRefImage: 'Reference Portrait (Required for Modes 1/2/3)',
    dropImage: 'Click or drag to upload image',
    lblAudio: 'Full Speech Audio (Supports 2+ min)',
    dropAudio: 'Click or drag to upload audio',
    lblResolution: 'Resolution',
    lblSeed: 'Seed',
    lblBaseClipSec: 'Base Clip Duration (s, 4–20)',
    chkBypass: 'Bypass LoRA Resident Acceleration',
    chkSr: 'Enable 2× RealESRGAN Super-Resolution',
    chkDryRun: 'Plan Only (dry-run, no inference or MP4 output)',
    accSchemaA: 'Schema A (Ultra-Fast Talking Head) · Reuse Base Clip for <1 min Generation of 2-min Video',
    lblBaseVideo: 'Existing Motion Base Clip (Skips LongCat when uploaded)',
    dropBase: 'Click to upload base video',
    hintBaseVideo: 'If omitted, LongCat 1.6 automatically generates a 4–20s short motion clip, then MuseTalk 1.5 drives the full audio.',
    lblFaceCache: 'Face Preprocess Cache (Required for Mode 4)',
    dropFaceCache: 'Click to upload face_cache.bin (external 68-pt + jaw mask + SD-VAE)',
    hintFaceCache: 'Mode 4 facial landmarks, BiSeNet jaw masks, and SD-VAE base latents are precomputed externally; the native engine validates and consumes this cache for Lanczos4 blending.',
    accPrompt: 'Prompt (Leave blank to use default workflow description)',
    lblPrompt: 'Positive Prompt',
    phPrompt: 'Describe the scene, subject motion, and camera framing, e.g.: A female anchor sitting in a broadcast studio, speaking directly to the camera, medium close-up, fixed camera... (leave blank for default)',
    hintPrompt: 'Negative prompt is omitted because the 8-step distilled workflow runs at cfg=1 (unconditional branch is never evaluated).',
    accMulti: 'Multi-Speaker Dialogue Mode (Modes 1/2/3 only)',
    chkDual: 'Enable Multi-Speaker Mode (2–3 audio tracks + optional SAM3 masks)',
    chkDualConcat: 'Sequential Turn-Taking Audio Concat (matches ComfyUI AudioConcat; unchecked = parallel amix)',
    dropAudio2: 'Click to upload Speaker 2 audio',
    dropAudio3: 'Click to upload Speaker 3 audio (optional)',
    dropMask1: 'Click to upload Speaker 1 mask (external SAM3, optional)',
    dropMask2: 'Click to upload Speaker 2 mask (external SAM3, optional)',
    dropMask3: 'Click to upload Speaker 3 mask (external SAM3, optional)',
    lblAudioStrength: 'Audio Strength (1.0 = training default, 0 = silent)',
    hintMulti: 'When masks are omitted, default spatial routing from nodes_wan.py is used: left/right halves inset 10% for 2 speakers, or vertical thirds inset 10% for 3 speakers.',
    accAdvanced: 'Advanced Acceleration (LongCatCache / sol_attn)',
    lblCache: 'Condition Frame Cache',
    optCacheAuto: 'auto (Automatic)',
    optCacheGpu: 'gpu (VRAM Resident)',
    optCacheCpu: 'cpu (RAM Resident)',
    optCacheOff: 'off (Disabled)',
    lblCacheDtype: 'Cache Precision',
    optDtypeDefault: 'default (F32)',
    optDtypeInt8: 'int8 (Half Memory)',
    optDtypeInt4: 'int4 (Quarter Memory)',
    lblSolStart: 'sol_attn Start Ratio',
    btnGenerate: 'Generate Video',
    btnCancel: 'Cancel',
    btnSelftest: 'M2 Encoder Self-Test',
    tipSelftest: 'Run UMT5 encoder on a fixed prompt and display shape, finiteness, RMS, and alignment report',
    stageTitle: 'Output',
    noJob: 'No job yet',
    placeholder: 'Waiting for generation...',
    ready: 'Ready',
    lblLog: 'Execution Log & Timing',
    modes: {
      premium:   'Mode 1: LongCat 1.6 Premium Quality (8-step Dense, lossless speedups)',
      sol:       'Mode 2: LongCat 1.6 Balanced Acceleration (8-step + sol_attn sparse attention)',
      lowres_sr: 'Mode 3: LongCat 1.6 Fast Low-Res + 2× SR (384×672 → 768×1344)',
      schema_a:  'Mode 4: Ultra-Fast Lip-Sync · Schema A (LongCat base clip + MuseTalk 1.5)'
    },
    resolutions: {
      '480x832': '480×832 Portrait (Default)',
      '832x480': '832×480 Landscape',
      '768x512': '768×512 Landscape',
      '512x768': '512×768 Portrait',
      '384x672': '384×672 Portrait (Fast)',
      '672x384': '672×384 Landscape (Fast)'
    },
    cudaReady: (dev) => `CUDA: ${dev || 'device ready'}`,
    cudaNoDev: 'CUDA compiled (no device available)',
    cudaFallback: 'CUDA: CPU fallback build',
    bannerFallback: 'Notice: This build does not include CUDA kernels. Check "Plan Only (dry-run)" to inspect pipeline stages, or install a CUDA-enabled lcatrt native library for real video generation.',
    initFailed: (m) => `Initialization failed: ${m}`,
    statusConnected: (name, d, t, a, ld, lo, v, u, mt) =>
      `Connected | ${name} | DiT:${d} UMT5:${t} Whisper:${a} LoRA:${ld}/${lo} VAE:${v} 2×SR:${u} MuseTalk1.5:${mt}`,
    statusError: (m) => `Failed to read backend status: ${m}`,
    uploadFailed: (m) => `Upload failed: ${m}`,
    planTitle: 'Execution Plan (dry-run)',
    planCols: ['#', 'Stage', 'Weight', 'Engine Op', 'Params'],
    planPending: (ops) => `Pending kernels: ${ops}`,
    errNoAudio: 'Please upload speech audio first',
    errNoImage: 'Please upload a reference portrait image',
    errNoFaceCache: 'Mode 4 requires uploading face_cache.bin (external face preprocess cache)',
    jobPrefix: (id) => `Job ${id}`,
    submitFailed: (m) => `Submit failed: ${m}`,
    genFailed: (m) => `Generation failed: ${m || 'Unknown error'}`,
    pollFailed: (m) => `Polling failed: ${m}`,
    cancelSent: 'Cancellation requested',
    refreshed: 'Status refreshed',
    stRunning: '<strong>Running M2 encoder self-test...</strong><p class="muted">UMT5-XXL 24-layer forward pass takes a few seconds, please wait.</p>',
    stTitle: 'M2 / UMT5-XXL Encoder Self-Test Report',
    stShape: 'Tensor Shape',
    stFinite: 'Finiteness',
    stFiniteOk: '<span style="color:var(--ok)">All finite ✓</span>',
    stFiniteBad: '<span style="color:#f2919a">Contains NaN/Inf</span>',
    stRms: 'RMS / min / max',
    stRows: 'Active Token Rows',
    stElapsed: 'Elapsed',
    stFirst8: 'First 8 Values',
    stAlign: 'Live Alignment',
    stAligned: '<span style="color:var(--ok)">Aligned</span>',
    stDivergent: '<span style="color:#f2919a">Divergent</span>',
    stNoRef: 'No ComfyUI reference tensor provided; showing live run statistics only.',
    stMilestonesTitle: 'Recorded Development Milestones (provenance, not re-measured):',
    stMilestoneCols: ['Item', 'Metric', 'Note'],
    stDone: 'M2 self-test completed',
    stFailed: (m) => `Self-test failed: ${m}`
  },
  zh: {
    langBtn: 'EN',
    detecting: '检测中…',
    cudaDetecting: 'CUDA 检测中…',
    btnRefresh: '刷新状态',
    titleMain: 'LongCat Avatar 极速全能版',
    subtitleMain: 'LongCat 1.6 顶配画质 · Bypass LoRA 常驻加速 · SM89 FlashAttention-2 与 sol_attn · 2× RealESRGAN 超分 · MuseTalk 1.5 极速口播',
    statusLoading: '运行环境与引擎状态读取中…',
    lblMode: '选择生成模式',
    lblRefImage: '人物参考图（模式 1/2/3 必选）',
    dropImage: '点击或拖拽上传图片',
    lblAudio: '完整语音音频（支持 2 分钟及以上）',
    dropAudio: '点击或拖拽上传音频',
    lblResolution: '分辨率',
    lblSeed: '随机种子',
    lblBaseClipSec: '底片时长（秒，4~20）',
    chkBypass: 'Bypass LoRA 显存常驻加速',
    chkSr: '额外开启 2× RealESRGAN 超分',
    chkDryRun: '仅查看执行计划（dry-run，不推理、不写 MP4）',
    accSchemaA: '方案 A（极速口播）专属设置 · 复用底片可 <1 分钟出 2 分钟视频',
    lblBaseVideo: '已有动作底片（上传后跳过 LongCat）',
    dropBase: '点击上传底片视频',
    hintBaseVideo: '若未提供底片，将用 LongCat 1.6 自动生成 4~20 秒短动作底片，再经 MuseTalk 1.5 驱动完整音频。',
    lblFaceCache: '人脸预处理缓存（模式 4 必需）',
    dropFaceCache: '点击上传 face_cache.bin（外部 68 点 + jaw mask + SD-VAE）',
    hintFaceCache: '模式 4 的人脸关键点、BiSeNet jaw 掩码与 SD-VAE 底片 latent 由外部预处理生成；原生引擎校验并消费该缓存，完成 Lanczos4 缩放与掩码粘贴。',
    accPrompt: '提示词（留空则沿用工作流内置描述）',
    lblPrompt: '正向提示词 Positive Prompt',
    phPrompt: '描述画面内容、人物动作与场景，例如：一位女主播端坐在演播室，正对镜头播音，中近景固定机位…（留空使用当前工作流内置提示词）',
    hintPrompt: '反向提示词不在此暴露：参考工作流以 cfg=1 采样，无条件分支不会被求值，负向提示词对结果无影响。',
    accMulti: '多人对话模式（仅模式 1/2/3 适用）',
    chkDual: '启用多人模式（2~3 个音频 + 可选 SAM3 掩码）',
    chkDualConcat: '轮流对话拼接音轨（对齐 ComfyUI 双人工作流 AudioConcat；不勾选则并行混音）',
    dropAudio2: '点击上传第二人语音',
    dropAudio3: '点击上传第三人语音（可选）',
    dropMask1: '点击上传说话人 1 掩码（SAM3 外部生成，可留空）',
    dropMask2: '点击上传说话人 2 掩码（SAM3 外部生成，可留空）',
    dropMask3: '点击上传说话人 3 掩码（SAM3 外部生成，可留空）',
    lblAudioStrength: '音频强度 audio_strength（1.0 = 训练默认，0 = 无声状态）',
    hintMulti: '掩码留空时按参考实现 nodes_wan.py 的默认区域路由：两人取左右半幅各内缩 10%，三人取垂直三等分各内缩 10%。',
    accAdvanced: '高级加速参数（LongCatCache / sol_attn）',
    lblCache: '条件帧 KV 缓存',
    optCacheAuto: 'auto（自动）',
    optCacheGpu: 'gpu（显存常驻）',
    optCacheCpu: 'cpu（内存常驻）',
    optCacheOff: 'off（关闭）',
    lblCacheDtype: 'KV 缓存精度',
    optDtypeDefault: 'default（F32）',
    optDtypeInt8: 'int8（半显存）',
    optDtypeInt4: 'int4（四分之一显存）',
    lblSolStart: 'sol_attn 起始比例',
    btnGenerate: '开始生成视频',
    btnCancel: '取消',
    btnSelftest: 'M2 编码器自检',
    tipSelftest: '用固定提示词跑一遍 UMT5 编码器，输出形状/有限性/RMS/数值对齐报告',
    stageTitle: '生成结果',
    noJob: '尚无任务',
    placeholder: '等待生成…',
    ready: '就绪',
    lblLog: '执行日志与耗时统计',
    modes: {
      premium:   '模式 1：LongCat 1.6 顶配画质（原版 8 步 Dense，无损提速）',
      sol:       '模式 2：LongCat 1.6 均衡加速（8 步 + sol_attn 稀疏注意力）',
      lowres_sr: '模式 3：LongCat 1.6 低分极速 + 2× 超分（384×672 → 768×1344）',
      schema_a:  '模式 4：极速口播 · 方案 A（LongCat 短底片 + MuseTalk 1.5 口型驱动）'
    },
    resolutions: {
      '480x832': '480×832 竖屏 (默认)',
      '832x480': '832×480 横屏',
      '768x512': '768×512 横屏',
      '512x768': '512×768 竖屏',
      '384x672': '384×672 竖屏 (快速)',
      '672x384': '672×384 横屏 (快速)'
    },
    cudaReady: (dev) => `CUDA: ${dev || '设备就绪'}`,
    cudaNoDev: 'CUDA 已编译但无可用设备',
    cudaFallback: 'CUDA: CPU fallback 构建',
    bannerFallback: '提示：当前构建未包含 CUDA kernel。请勾选「仅查看执行计划」查看流水线阶段，或部署带 CUDA 支持的 lcatrt 原生库以执行真实视频生成。',
    initFailed: (m) => `初始化失败: ${m}`,
    statusConnected: (name, d, t, a, ld, lo, v, u, mt) =>
      `后端已连接 | ${name} | 主模型:${d} UMT5:${t} Whisper:${a} LoRA:${ld}/${lo} VAE:${v} 2×超分:${u} MuseTalk1.5:${mt}`,
    statusError: (m) => `后端状态读取异常: ${m}`,
    uploadFailed: (m) => `上传失败: ${m}`,
    planTitle: '执行计划（dry-run）',
    planCols: ['#', '阶段', '权重', '引擎算子', '参数'],
    planPending: (ops) => `待实现内核：${ops}`,
    errNoAudio: '请先上传语音音频',
    errNoImage: '请上传人物参考图',
    errNoFaceCache: '模式 4 需要上传 face_cache.bin（外部人脸预处理产物）',
    jobPrefix: (id) => `任务 ${id}`,
    submitFailed: (m) => `提交失败: ${m}`,
    genFailed: (m) => `生成失败: ${m || '未知错误'}`,
    pollFailed: (m) => `轮询失败: ${m}`,
    cancelSent: '已请求取消',
    refreshed: '状态已刷新',
    stRunning: '<strong>M2 编码器自检中…</strong><p class="muted">UMT5-XXL 24 层前向需要数秒，请稍候。</p>',
    stTitle: 'M2 / UMT5-XXL 编码器自检报告',
    stShape: '张量形状',
    stFinite: '有限值',
    stFiniteOk: '<span style="color:var(--ok)">全部有限 ✓</span>',
    stFiniteBad: '<span style="color:#f2919a">存在 NaN/Inf</span>',
    stRms: 'RMS / min / max',
    stRows: '有效 token 行',
    stElapsed: '耗时',
    stFirst8: '首 8 个值',
    stAlign: '实时对齐',
    stAligned: '<span style="color:var(--ok)">对齐</span>',
    stDivergent: '<span style="color:#f2919a">存在偏差</span>',
    stNoRef: '未提供 ComfyUI 参考张量；仅显示本次运行的统计量。',
    stMilestonesTitle: '开发期对齐记录（非本次重测）：',
    stMilestoneCols: ['项目', '指标', '说明'],
    stDone: 'M2 自检完成',
    stFailed: (m) => `自检失败: ${m}`
  }
};

const MODE_IDS = ['premium', 'sol', 'lowres_sr', 'schema_a'];

function detectLanguage() {
  // URL parameter wins so automated recordings are reproducible regardless of
  // localStorage or the browser's system language: ?lang=zh / ?lang=en.
  const requested = new URLSearchParams(location.search).get('lang');
  if (requested === 'zh' || requested === 'en') return requested;
  try {
    const saved = localStorage.getItem('lcat_lang');
    if (saved === 'en' || saved === 'zh') return saved;
  } catch {}
  const sysLang = (navigator.languages && navigator.languages[0]) || navigator.language || '';
  return /^zh\b/i.test(sysLang) ? 'zh' : 'en';
}

let lang = detectLanguage();
const T = () => I18N[lang] || I18N.en;

const $ = (id) => document.getElementById(id);
let cfg = null;
let lastStatus = null;
let lastPlan = null;
let currentJobId = null;
let pollTimer = null;
let uploaded = { image: null, audio: null, audio2: null, audio3: null, mask1: null, mask2: null, mask3: null, base: null, faceCache: null };

function applyLanguage() {
  const d = T();
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  $('btnLang').textContent = d.langBtn;

  document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n');
    // Preserve uploaded filenames in drop zones
    if (el.dataset.uploaded === '1') return;
    if (el.id === 'jobId' && currentJobId) return;
    if (el.id === 'statusBox' && lastStatus) return;
    if (el.id === 'gpuName' && lastStatus) return;
    if (el.id === 'cudaBadge' && cfg) return;
    if (typeof d[key] === 'string') el.textContent = d[key];
  });
  document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
    const key = el.getAttribute('data-i18n-placeholder');
    if (typeof d[key] === 'string') el.placeholder = d[key];
  });
  document.querySelectorAll('[data-i18n-title]').forEach(el => {
    const key = el.getAttribute('data-i18n-title');
    if (typeof d[key] === 'string') el.title = d[key];
  });

  renderModes();
  if (cfg) {
    renderResolutions(cfg.resolutions);
    renderConfigBadges();
  }
  if (lastStatus) renderStatus(lastStatus);
  if (currentJobId) $('jobId').textContent = d.jobPrefix(currentJobId);
  if (lastPlan && !$('planView').classList.contains('hidden')) renderPlan(lastPlan);
}

function toggleLanguage() {
  lang = lang === 'zh' ? 'en' : 'zh';
  try { localStorage.setItem('lcat_lang', lang); } catch {}
  applyLanguage();
}

function toast(msg) {
  let t = $('toast');
  if (!t) { t = document.createElement('div'); t.id = 'toast'; document.body.appendChild(t); }
  t.textContent = msg;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.remove(), 3200);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let err = `${r.status}`;
    try { const j = await r.json(); err = j.error || err; } catch {}
    throw new Error(err);
  }
  return r.json();
}

function renderModes() {
  const prev = document.querySelector('input[name=mode]:checked');
  const selectedId = prev ? prev.value : 'sol';
  const g = $('modeGroup');
  g.innerHTML = '';
  const labels = T().modes;
  MODE_IDS.forEach((id) => {
    const l = document.createElement('label');
    l.innerHTML = `<input type="radio" name="mode" value="${id}" ${id === selectedId ? 'checked' : ''}/> <span>${labels[id]}</span>`;
    g.appendChild(l);
  });
}

function renderResolutions(list) {
  const sel = $('res');
  const prevVal = sel.value;
  sel.innerHTML = '';
  const resMap = T().resolutions;
  (list || []).forEach(r => {
    const key = `${r.width}x${r.height}`;
    const o = document.createElement('option');
    o.value = key;
    o.textContent = resMap[key] || r.label;
    sel.appendChild(o);
  });
  if (prevVal && [...sel.options].some(o => o.value === prevVal)) sel.value = prevVal;
}

function renderConfigBadges() {
  if (!cfg) return;
  const d = T();
  $('abiBadge').textContent = `ABI ${cfg.abi}`;
  const cuda = cfg.cuda_info || {};
  $('cudaBadge').textContent = cuda.compiled
    ? (cuda.runtime ? d.cudaReady(cuda.device) : d.cudaNoDev)
    : d.cudaFallback;
  $('cudaBadge').title = cuda.last_error || '';
  const b = $('banner');
  if (!cfg.engine_kernels_available) {
    b.textContent = d.bannerFallback;
    b.classList.remove('hidden');
  } else {
    b.classList.add('hidden');
  }
}

function renderStatus(s) {
  const d = s.device || {};
  $('gpuName').textContent = d.cuda_available ? `${d.name} (${(d.vram_total_mb / 1024).toFixed(1)} GB)` : 'CPU only';
  const m = s.models || {};
  const w = m.weights || {};
  const yes = (k) => w[k] && w[k].present ? '✓' : '✗';
  const gb = (k) => w[k] && w[k].bytes ? `${(w[k].bytes / 1024**3).toFixed(1)}GB` : '-';
  $('statusBox').textContent = T().statusConnected(
    d.name || 'native-c',
    `${yes('diffusion')}(${gb('diffusion')})`,
    `${yes('text_encoder')}(${gb('text_encoder')})`,
    `${yes('audio_encoder')}(${gb('audio_encoder')})`,
    yes('lora_dmd'),
    yes('lora_opsd'),
    yes('vae'),
    yes('upscale'),
    yes('musetalk_unet')
  );
}

async function init() {
  applyLanguage();
  try {
    cfg = await api('/api/config');
    renderResolutions(cfg.resolutions);
    renderConfigBadges();
    $('dryRun').checked = !!cfg.dry_run_default;
    await loadStatus();
    await loadHistory();
  } catch (e) { toast(T().initFailed(e.message)); }
}

async function loadStatus() {
  try {
    const s = await api('/api/status');
    lastStatus = s;
    renderStatus(s);
  } catch (e) { $('statusBox').textContent = T().statusError(e.message); }
}

async function loadHistory() {
  try {
    const list = await api('/api/history');
    if (!list.length) return;
    const last = list[0];
    if (last.videoUrl) showVideo(last.videoUrl);
  } catch {}
}

async function uploadFile(file, key, nameId) {
  const fd = new FormData(); fd.append('file', file);
  try {
    const r = await api('/api/upload', { method: 'POST', body: fd });
    uploaded[key] = r.path;
    const labelEl = $(nameId);
    labelEl.textContent = `${file.name} (${(r.size / 1024 / 1024).toFixed(2)} MB)`;
    labelEl.dataset.uploaded = '1';
    if (key === 'image') {
      const img = $('imagePreview');
      img.src = r.url; img.classList.remove('hidden');
    }
    if (key === 'audio') {
      const a = $('audioPreview'); a.src = r.url; a.classList.remove('hidden');
    }
  } catch (e) { toast(T().uploadFailed(e.message)); }
}

function buildRequest() {
  const [w, h] = $('res').value.split('x').map(Number);
  const rawAudioStrength = $('audioStrength') ? Number($('audioStrength').value) : 1;
  const rawSeed = Number($('seed').value);
  const rawSolStart = $('solStartPercent') ? Number($('solStartPercent').value) : 0.15;
  return {
    mode: document.querySelector('input[name=mode]:checked').value,
    imagePath: uploaded.image, audioPath: uploaded.audio, audio2Path: uploaded.audio2,
    audio3Path: uploaded.audio3,
    mask1Path: uploaded.mask1, mask2Path: uploaded.mask2, mask3Path: uploaded.mask3,
    prompt: ($('prompt') && $('prompt').value.trim()) || null,
    audioStrength: Number.isFinite(rawAudioStrength) ? rawAudioStrength : 1,
    baseVideoPath: uploaded.base, faceCachePath: uploaded.faceCache,
    baseClipSec: Number($('baseClipSec').value) || 8,
    width: w, height: h, seed: Number.isFinite(rawSeed) ? rawSeed : 42,
    dual: $('dual').checked,
    dualAudioConcat: $('dualAudioConcat') ? $('dualAudioConcat').checked : false,
    useBypassLora: $('bypass').checked,
    enableSrAfter: $('sr').checked,
    solStartPercent: Number.isFinite(rawSolStart) ? rawSolStart : 0.15,
    longCatCache: $('longCatCache') ? $('longCatCache').value : 'auto',
    longCatCacheDtype: $('longCatCacheDtype') ? $('longCatCacheDtype').value : 'default',
    dryRun: $('dryRun').checked
  };
}

function renderPlan(result) {
  lastPlan = result;
  const el = $('planView');
  el.innerHTML = '';
  if (!result || !result.stages || !result.stages.length) return;
  const d = T();
  const rows = result.stages.map((s, i) => {
    const params = s.params ? JSON.stringify(s.params) : '';
    return `<tr><td>${i + 1}</td><td>${s.label || s.phase}</td><td>${(s.weight * 100).toFixed(0)}%</td><td><code>${s.engine_call || ''}</code></td><td class="hint">${params}</td></tr>`;
  }).join('');
  const cols = d.planCols.map(c => `<th>${c}</th>`).join('');
  el.innerHTML = `<strong>${d.planTitle}</strong><table><thead><tr>${cols}</tr></thead><tbody>${rows}</tbody></table>`;
  if (result.todo && result.todo.length) {
    el.innerHTML += `<p class="muted">${d.planPending(result.todo.map(t => t.op).join(', '))}</p>`;
  }
  el.classList.remove('hidden');
  $('placeholder').classList.add('hidden');
}

function showVideo(url) {
  $('resultVideo').src = url;
  $('resultVideo').classList.remove('hidden');
  $('planView').classList.add('hidden');
  $('placeholder').classList.add('hidden');
}

async function startGenerate() {
  const d = T();
  const req = buildRequest();
  if (!req.audioPath) { toast(d.errNoAudio); return; }
  if (['premium', 'sol', 'lowres_sr'].includes(req.mode) && !req.imagePath && !req.baseVideoPath) {
    toast(d.errNoImage); return;
  }
  if (req.mode === 'schema_a' && !req.faceCachePath) {
    toast(d.errNoFaceCache); return;
  }
  $('btnGenerate').disabled = true;
  $('btnCancel').disabled = false;
  $('logBox').value = '';
  $('barFill').style.width = '0';
  $('barFill').classList.remove('indeterminate');
  $('planView').classList.add('hidden');
  $('resultVideo').classList.add('hidden');
  $('placeholder').classList.remove('hidden');
  try {
    const job = await api('/api/generate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(req)
    });
    currentJobId = job.id;
    $('jobId').textContent = d.jobPrefix(job.id);
    poll();
  } catch (e) {
    $('btnGenerate').disabled = false; $('btnCancel').disabled = true;
    toast(d.submitFailed(e.message));
  }
}

function poll() {
  clearTimeout(pollTimer);
  if (!currentJobId) return;
  api(`/api/jobs/${encodeURIComponent(currentJobId)}`).then(job => {
    $('logBox').value = (job.log || []).join('\n');
    $('logBox').scrollTop = $('logBox').scrollHeight;
    const p = job.progress || {};
    $('phaseText').textContent = p.phase || job.status;
    $('progressText').textContent = `${((p.overall || 0) * 100).toFixed(1)}%`;
    if (job.status === 'queued' || job.status === 'cancelling') {
      $('barFill').classList.add('indeterminate');
    } else {
      $('barFill').classList.remove('indeterminate');
      $('barFill').style.width = `${(p.overall || 0) * 100}%`;
    }
    if (job.status === 'running' && p.phase) highLightStage(p.phase);

    if (['completed', 'failed', 'cancelled'].includes(job.status)) {
      $('btnGenerate').disabled = false; $('btnCancel').disabled = true;
      if (job.status === 'failed') {
        toast(T().genFailed(job.error));
        return;
      }
      if (job.result && job.result.stages) renderPlan(job.result);
      if (job.videoUrl) showVideo(job.videoUrl);
      loadStatus();
      return;
    }
    pollTimer = setTimeout(poll, 550);
  }).catch(e => { toast(T().pollFailed(e.message)); pollTimer = setTimeout(poll, 1200); });
}

function highLightStage(phase) {
  const strip = $('stageStrip');
  [...strip.children].forEach(s => {
    if (s.dataset.phase === phase) { s.classList.add('active'); s.classList.remove('done'); }
    else if (s.classList.contains('active')) { s.classList.remove('active'); s.classList.add('done'); }
  });
}

function renderStagesFromPlan() {
  api('/api/status').then(s => {
    const stages = (s.pipeline && s.pipeline.stages) || [];
    $('stageStrip').innerHTML = stages.map(x => `<span data-phase="${x.phase}">${x.label || x.phase}</span>`).join('');
  }).catch(() => {});
}

async function cancelJob() {
  if (!currentJobId) return;
  try { await api(`/api/jobs/${currentJobId}/cancel`, { method: 'POST' }); toast(T().cancelSent); }
  catch (e) { toast(e.message); }
}

const TEST_PROMPT = 'a smiling woman in a red dress, cinematic lighting';
async function runTextSelftest() {
  const d = T();
  const btn = $('btnTextSelftest');
  const view = $('selftestView');
  btn.disabled = true;
  view.classList.remove('hidden');
  view.innerHTML = d.stRunning;
  try {
    const r = await api('/api/text/selftest', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: TEST_PROMPT, maxLen: 512, referencePath: '' })
    });
    const a = r.liveAlignment;
    const alignHtml = a && a.available
      ? `<tr><th>${d.stAlign}</th><td><code>cosine=${Number(a.cosine).toFixed(6)} maxAbs=${Number(a.maxAbsError).toExponential(3)} rmsErr=${Number(a.rmsError).toExponential(3)}</code> · ${a.verdict === 'aligned' ? d.stAligned : d.stDivergent} · n=${a.elements}</td></tr>`
      : `<tr><th>${d.stAlign}</th><td class="muted">${d.stNoRef}</td></tr>`;
    const rows = (r.recordedMilestones || []).map(m =>
      `<tr><td>${m.name}</td><td><code>${m.metric}</code></td><td class="hint">${m.note}</td></tr>`).join('');
    const mcols = d.stMilestoneCols.map(c => `<th>${c}</th>`).join('');
    view.innerHTML =
      `<strong>${d.stTitle}</strong>` +
      `<table><tbody>` +
      `<tr><th>${d.stShape}</th><td><code>[${r.shape.join(', ')}]</code></td></tr>` +
      `<tr><th>${d.stFinite}</th><td>${r.finite ? d.stFiniteOk : d.stFiniteBad}</td></tr>` +
      `<tr><th>${d.stRms}</th><td><code>${Number(r.rms).toFixed(6)} / ${Number(r.min).toFixed(4)} / ${Number(r.max).toFixed(4)}</code></td></tr>` +
      `<tr><th>${d.stRows}</th><td>${r.activeRows} / ${r.shape[1]}</td></tr>` +
      `<tr><th>${d.stElapsed}</th><td>${r.elapsedMs} ms</td></tr>` +
      `<tr><th>${d.stFirst8}</th><td class="hint"><code>${(r.first || []).map(x => Number(x).toFixed(5)).join(' ')}</code></td></tr>` +
      alignHtml +
      `</tbody></table>` +
      `<p class="muted">${d.stMilestonesTitle}</p>` +
      `<table><thead><tr>${mcols}</tr></thead><tbody>${rows}</tbody></table>`;
    toast(d.stDone);
  } catch (e) {
    view.innerHTML = `<span style="color:#f2919a">${d.stFailed(e.message)}</span>`;
    toast(d.stFailed(e.message));
  } finally { btn.disabled = false; }
}

$('btnGenerate').addEventListener('click', startGenerate);
$('btnCancel').addEventListener('click', cancelJob);
$('btnTextSelftest').addEventListener('click', runTextSelftest);
$('btnRefresh').addEventListener('click', () => { loadStatus(); renderStagesFromPlan(); toast(T().refreshed); });
$('btnLang').addEventListener('click', toggleLanguage);
$('dropImage').addEventListener('click', () => $('fileImage').click());
$('fileImage').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'image', 'imageName'));
$('dropAudio').addEventListener('click', () => $('fileAudio').click());
$('fileAudio').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio', 'audioName'));
$('dropBase').addEventListener('click', () => $('fileBase').click());
$('fileBase').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'base', 'baseName'));
$('dropFaceCache').addEventListener('click', () => $('fileFaceCache').click());
$('fileFaceCache').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'faceCache', 'faceCacheName'));
$('dropAudio2').addEventListener('click', () => $('fileAudio2').click());
$('fileAudio2').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio2', 'audio2Name'));
$('dropMask1').addEventListener('click', () => $('fileMask1').click());
$('fileMask1').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask1', 'mask1Name'));
$('dropMask2').addEventListener('click', () => $('fileMask2').click());
$('fileMask2').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask2', 'mask2Name'));
$('dropAudio3').addEventListener('click', () => $('fileAudio3').click());
$('fileAudio3').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio3', 'audio3Name'));
$('dropMask3').addEventListener('click', () => $('fileMask3').click());
$('fileMask3').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask3', 'mask3Name'));

document.addEventListener('DOMContentLoaded', () => { init().then(renderStagesFromPlan); });
