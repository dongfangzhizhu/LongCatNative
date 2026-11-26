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
let uploaded = { image: null, audio: null, audio2: null, mask1: null, mask2: null, base: null };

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
    $('dryRun').checked = cfg.dry_run_default !== false;
    if (!cfg.engine_kernels_available) {
      const b = $('banner');
      b.textContent = '⚠ 当前构建：原生推理内核尚未实现（DiT / 编码器 / VAE / MuseTalk / 超分）。默认「计划模式」可完整查看四模式阶段编排；关闭后将收到明确的 UNSUPPORTED 提示，不会产出假视频。';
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
    mask1Path: uploaded.mask1, mask2Path: uploaded.mask2,
    baseVideoPath: uploaded.base,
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

$('btnGenerate').addEventListener('click', startGenerate);
$('btnCancel').addEventListener('click', cancelJob);
$('btnRefresh').addEventListener('click', () => { loadStatus(); renderStagesFromPlan(); toast('状态已刷新'); });
$('dropImage').addEventListener('click', () => $('fileImage').click());
$('fileImage').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'image', 'imageName', true));
$('dropAudio').addEventListener('click', () => $('fileAudio').click());
$('fileAudio').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio', 'audioName', false));
$('dropBase').addEventListener('click', () => $('fileBase').click());
$('fileBase').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'base', 'baseName', false));
$('dropAudio2').addEventListener('click', () => $('fileAudio2').click());
$('fileAudio2').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'audio2', 'audio2Name', false));
$('dropMask1').addEventListener('click', () => $('fileMask1').click());
$('fileMask1').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask1', 'mask1Name', false));
$('dropMask2').addEventListener('click', () => $('fileMask2').click());
$('fileMask2').addEventListener('change', e => e.target.files[0] && uploadFile(e.target.files[0], 'mask2', 'mask2Name', false));

document.addEventListener('DOMContentLoaded', () => { init().then(renderStagesFromPlan); });
