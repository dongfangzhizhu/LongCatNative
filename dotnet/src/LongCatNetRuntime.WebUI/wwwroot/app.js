'use strict';

const MODES = [
  { id: 'premium',   label: '模式 1：LongCat 1.6 顶配画质（原版 8 步 Dense，无损提速）' },
  { id: 'sol',       label: '模式 2：LongCat 1.6 均衡加速（8 步 + sol_attn 稀疏注意力）' },
  { id: 'lowres_sr', label: '模式 3：LongCat 1.6 低分极速 + 2× 超分（384×672 → 768×1344）' },
  { id: 'schema_a',  label: '模式 4：极速口播 · 方案 A（LongCat 短底片 + MuseTalk 1.5 口型驱动）' }
];

const $ = (id) => document.getElementById(id);
let cfg = null;
let currentJobId = null;
let pollTimer = null;
let uploaded = { image: null, audio: null, audio2: null, audio3: null, mask1: null, mask2: null, mask3: null, base: null, faceCache: null };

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
  const g = $('modeGroup');
  g.innerHTML = '';
  MODES.forEach((m, i) => {
    const l = document.createElement('label');
    l.innerHTML = `<input type="radio" name="mode" value="${m.id}" ${i === 1 ? 'checked' : ''}/> <span>${m.label}</span>`;
    g.appendChild(l);
  });
}

function renderResolutions(list) {
  const sel = $('res');
  sel.innerHTML = '';
  (list || []).forEach(r => {
    const o = document.createElement('option');
    o.value = `${r.width}x${r.height}`;
    o.textContent = r.label;
    sel.appendChild(o);
  });
}

async function init() {
  renderModes();
  try {
    cfg = await api('/api/config');
    renderResolutions(cfg.resolutions);
    $('abiBadge').textContent = `ABI ${cfg.abi}`;
    const cuda = cfg.cuda_info || {};
    $('cudaBadge').textContent = cuda.compiled
      ? (cuda.runtime ? `CUDA: ${cuda.device || 'device ready'}` : 'CUDA 已编译但无可用设备')
      : 'CUDA: CPU fallback 构建';
    $('cudaBadge').title = cuda.last_error || '';
    $('dryRun').checked = !!cfg.dry_run_default;
    if (!cfg.engine_kernels_available) {
      const b = $('banner');
      b.textContent = '⚠ 当前构建默认执行真实推理：模式 1/2/3 可产出 MP4；模式 4 的完整 MuseTalk 前后链路仍待实现，会明确返回 UNSUPPORTED，不会产出假视频。需要查看阶段计划时请勾选「仅查看执行计划」。';
      b.classList.remove('hidden');
    }
    await loadStatus();
    await loadHistory();
  } catch (e) { toast(`初始化失败: ${e.message}`); }
}

async function loadStatus() {
  try {
    const s = await api('/api/status');
    const d = s.device || {};
    $('gpuName').textContent = d.cuda_available ? `${d.name} (${(d.vram_total_mb / 1024).toFixed(1)} GB)` : 'CPU only';
    const m = s.models || {};
    const w = m.weights || {};
    const yes = (k) => w[k] && w[k].present ? '✓' : '✗';
    const gb = (k) => w[k] && w[k].bytes ? `${(w[k].bytes / 1024**3).toFixed(1)}GB` : '-';
    $('statusBox').textContent =
      `后端已连接 | ${d.name || 'native-c'} | 主模型:${yes('diffusion')}(${gb('diffusion')}) ` +
      `UMT5:${yes('text_encoder')}(${gb('text_encoder')}) Whisper:${yes('audio_encoder')}(${gb('audio_encoder')}) ` +
      `LoRA:${yes('lora_dmd')}/${yes('lora_opsd')} VAE:${yes('vae')} ` +
      `2×超分:${yes('upscale')} MuseTalk1.5:${yes('musetalk_unet')}`;
  } catch (e) { $('statusBox').textContent = `后端状态读取异常: ${e.message}`; }
}

async function loadHistory() {
  try {
    const list = await api('/api/history');
    if (!list.length) return;
    const last = list[0];
    if (last.videoUrl) showVideo(last.videoUrl);
  } catch {}
}

async function uploadFile(file, key, nameId, acceptImg) {
  const fd = new FormData(); fd.append('file', file);
  try {
    const r = await api('/api/upload', { method: 'POST', body: fd });
    uploaded[key] = r.path;
    $(nameId).textContent = `${file.name} (${(r.size / 1024 / 1024).toFixed(2)} MB)`;
    if (key === 'image') {
      const img = $('imagePreview');
      img.src = r.url; img.classList.remove('hidden');
    }
    if (key === 'audio') {
      const a = $('audioPreview'); a.src = r.url; a.classList.remove('hidden');
    }
  } catch (e) { toast(`上传失败: ${e.message}`); }
}

function buildRequest() {
  const [w, h] = $('res').value.split('x').map(Number);
  return {
    mode: document.querySelector('input[name=mode]:checked').value,
    imagePath: uploaded.image, audioPath: uploaded.audio, audio2Path: uploaded.audio2,
    audio3Path: uploaded.audio3,
    mask1Path: uploaded.mask1, mask2Path: uploaded.mask2, mask3Path: uploaded.mask3,
    prompt: ($('prompt') && $('prompt').value.trim()) || null,
    audioStrength: $('audioStrength') ? Number($('audioStrength').value) || 1 : 1,
    baseVideoPath: uploaded.base, faceCachePath: uploaded.faceCache,
    baseClipSec: Number($('baseClipSec').value) || 8,
    width: w, height: h, seed: Number($('seed').value) || 42,
    dual: $('dual').checked, useBypassLora: $('bypass').checked,
    enableSrAfter: $('sr').checked, dryRun: $('dryRun').checked
  };
}

function renderPlan(result) {
  const el = $('planView');
  el.innerHTML = '';
  if (!result || !result.stages || !result.stages.length) return;
  const rows = result.stages.map((s, i) => {
    const params = s.params ? JSON.stringify(s.params) : '';
    return `<tr><td>${i + 1}</td><td>${s.label || s.phase}</td><td>${(s.weight * 100).toFixed(0)}%</td><td><code>${s.engine_call || ''}</code></td><td class="hint">${params}</td></tr>`;
  }).join('');
  el.innerHTML = `<strong>执行计划（dry-run）</strong><table><thead><tr><th>#</th><th>阶段</th><th>权重</th><th>引擎算子</th><th>参数</th></tr></thead><tbody>${rows}</tbody></table>`;
  if (result.todo && result.todo.length) {
    el.innerHTML += `<p class="muted">待实现内核：${result.todo.map(t => t.op).join(', ')}</p>`;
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
  const req = buildRequest();
  if (!req.audioPath) { toast('请先上传语音音频'); return; }
  if (['premium', 'sol', 'lowres_sr'].includes(req.mode) && !req.imagePath && !req.baseVideoPath) {
    toast('请上传人物参考图'); return;
  }
  if (req.mode === 'schema_a' && !req.faceCachePath) {
    toast('模式 4 需要上传 face_cache.bin（外部人脸预处理产物）'); return;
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
    $('jobId').textContent = `任务 ${job.id}`;
    poll();
  } catch (e) {
    $('btnGenerate').disabled = false; $('btnCancel').disabled = true;
    toast(`提交失败: ${e.message}`);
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
        toast(`生成失败: ${job.error || '未知错误'}`);
        return;
      }
      if (job.result && job.result.stages) renderPlan(job.result);
      if (job.videoUrl) showVideo(job.videoUrl);
      loadStatus();
      return;
    }
    pollTimer = setTimeout(poll, 550);
  }).catch(e => { toast(`轮询失败: ${e.message}`); pollTimer = setTimeout(poll, 1200); });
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
  try { await api(`/api/jobs/${currentJobId}/cancel`, { method: 'POST' }); toast('已请求取消'); }
  catch (e) { toast(e.message); }
}

const TEST_PROMPT = 'a smiling woman in a red dress, cinematic lighting';
// D8: M2 (UMT5) encoder self-test. The backend encodes this prompt and returns
// shape/finiteness/RMS plus optional live alignment against a ComfyUI F32 dump.
async function runTextSelftest() {
  const btn = $('btnTextSelftest');
  const view = $('selftestView');
  btn.disabled = true;
  view.classList.remove('hidden');
  view.innerHTML = '<strong>M2 编码器自检中…</strong><p class="muted">UMT5-XXL 24 层前向需要数秒，请稍候。</p>';
  try {
    // A ComfyUI F32 conditioning dump may be placed in the work dir as
    // umt5_comfy_fp32.bin; the server computes the comparison numbers itself.
    const r = await api('/api/text/selftest', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: TEST_PROMPT, maxLen: 512, referencePath: '' })
    });
    const a = r.liveAlignment;
    const alignHtml = a && a.available
      ? `<tr><th>实时对齐</th><td><code>cosine=${Number(a.cosine).toFixed(6)} maxAbs=${Number(a.maxAbsError).toExponential(3)} rmsErr=${Number(a.rmsError).toExponential(3)}</code> · ${a.verdict === 'aligned' ? '<span style="color:var(--ok)">对齐</span>' : '<span style="color:#f2919a">已知偏差 (G6b)</span>'} · n=${a.elements}</td></tr>`
      : `<tr><th>实时对齐</th><td class="muted">未提供 ComfyUI 参考张量；仅显示本次运行的统计量。</td></tr>`;
    const rows = (r.recordedMilestones || []).map(m =>
      `<tr><td>${m.name}</td><td><code>${m.metric}</code></td><td class="hint">${m.note}</td></tr>`).join('');
    view.innerHTML =
      `<strong>M2 / UMT5-XXL 编码器自检报告</strong>` +
      `<table><tbody>` +
      `<tr><th>张量形状</th><td><code>[${r.shape.join(', ')}]</code></td></tr>` +
      `<tr><th>有限值</th><td>${r.finite ? '<span style="color:var(--ok)">全部有限 ✓</span>' : '<span style="color:#f2919a">存在 NaN/Inf</span>'}</td></tr>` +
      `<tr><th>RMS / min / max</th><td><code>${Number(r.rms).toFixed(6)} / ${Number(r.min).toFixed(4)} / ${Number(r.max).toFixed(4)}</code></td></tr>` +
      `<tr><th>有效 token 行</th><td>${r.activeRows} / ${r.shape[1]}</td></tr>` +
      `<tr><th>耗时</th><td>${r.elapsedMs} ms</td></tr>` +
      `<tr><th>首 8 个值</th><td class="hint"><code>${(r.first || []).map(x => Number(x).toFixed(5)).join(' ')}</code></td></tr>` +
      alignHtml +
      `</tbody></table>` +
      `<p class="muted">开发期对齐记录（非本次重测）：</p>` +
      `<table><thead><tr><th>项目</th><th>指标</th><th>说明</th></tr></thead><tbody>${rows}</tbody></table>`;
    toast('M2 自检完成');
  } catch (e) {
    view.innerHTML = `<span style="color:#f2919a">自检失败: ${e.message}</span>`;
    toast(`自检失败: ${e.message}`);
  } finally { btn.disabled = false; }
}

$('btnGenerate').addEventListener('click', startGenerate);
$('btnCancel').addEventListener('click', cancelJob);
$('btnTextSelftest').addEventListener('click', runTextSelftest);
$('btnRefresh').addEventListener('click', () => { loadStatus(); renderStagesFromPlan(); toast('状态已刷新'); });
$('dropImage').addEventListener('click', () => $('fileImage').click());
$('fileImage').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'image', 'imageName', true));
$('dropAudio').addEventListener('click', () => $('fileAudio').click());
$('fileAudio').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio', 'audioName', false));
$('dropBase').addEventListener('click', () => $('fileBase').click());
$('fileBase').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'base', 'baseName', false));
$('dropFaceCache').addEventListener('click', () => $('fileFaceCache').click());
$('fileFaceCache').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'faceCache', 'faceCacheName', false));
$('dropAudio2').addEventListener('click', () => $('fileAudio2').click());
$('fileAudio2').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio2', 'audio2Name', false));
$('dropMask1').addEventListener('click', () => $('fileMask1').click());
$('fileMask1').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask1', 'mask1Name', false));
$('dropMask2').addEventListener('click', () => $('fileMask2').click());
$('fileMask2').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask2', 'mask2Name', false));
$('dropAudio3').addEventListener('click', () => $('fileAudio3').click());
$('fileAudio3').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio3', 'audio3Name', false));
$('dropMask3').addEventListener('click', () => $('fileMask3').click());
$('fileMask3').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask3', 'mask3Name', false));

document.addEventListener('DOMContentLoaded', () => { init().then(renderStagesFromPlan); });
