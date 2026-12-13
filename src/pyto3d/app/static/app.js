// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// pyTo3D app: step rail, one main button per step, 3D viewer with a size box.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { PLYLoader } from './vendor/PLYLoader.js';
import { STLLoader } from './vendor/STLLoader.js';

const $ = id => document.getElementById(id);
const S = { info: null, proj: null, step: 'open', unit: 'm', lock: true, layer: 'mesh', measuring: false, refs: [], pick: [], busy: false, tools: false, rev: 0, printOpts: {} };
const STEPS = [
  ['open', 'Open', 'drop or choose a file'],
  ['preview', 'Preview', 'depth or frames'],
  ['build', 'Build 3D', 'one click'],
  ['scale', 'View & scale', 'real size'],
];
const TOOL_STEPS = [
  ['scale', 'View', 'orbit, walk, real size'],
  ['repair', 'Repair', 'holes, floaters, simplify'],
  ['convert', 'Convert', 'splat or points to mesh'],
  ['export', 'Export', 'Blender, 3D apps, 3D print'],
];
const UNITS = { mm: 1000, cm: 100, m: 1, in: 39.37007874 };

// ---------- server ----------
async function api(path, body, method) {
  const opt = { method: method || (body === undefined ? 'GET' : 'POST') };
  if (body instanceof FormData) opt.body = body;
  else if (body !== undefined) { opt.body = JSON.stringify(body); opt.headers = { 'Content-Type': 'application/json' }; }
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}
function toast(msg, err) { const d = document.createElement('div'); d.textContent = msg; if (err) d.className = 'e'; $('toast').append(d); setTimeout(() => d.remove(), err ? 9000 : 3500); }
function progress(text, frac, err) {
  $('progtxt').textContent = text || ''; $('progtxt').className = err ? 'err' : '';
  $('prog').classList.toggle('on', frac !== null && frac !== undefined && !err);
  $('prog').firstElementChild.style.width = `${Math.round(100 * (frac || 0))}%`;
  const on = frac !== null && frac !== undefined && !err;     // the same bar, larger, under the main button
  $('sideprog').classList.toggle('on', on);
  if (on) { $('spt').textContent = text || ''; $('spp').textContent = `${Math.round(100 * frac)}%`; $('sideprog').querySelector('i').style.width = `${Math.round(100 * frac)}%`; }
}
async function runJob(path, body, label) {
  S.busy = true; render();
  progress(label, 0.02);
  try {
    let j = await api(path, body || {});
    while (j.state === 'running') {
      await new Promise(r => setTimeout(r, 250));
      j = await api(`/api/jobs/${j.id}`);
      progress(`${label}: ${j.text}`, Math.max(0.02, j.frac));
    }
    if (j.state === 'error') { progress(j.error, null, true); toast(j.error, true); return false; }
    if (j.result && (j.result.id || j.result.kind || j.result.done)) S.proj = j.result;
    S.lastJob = j.result; progress(`${label}: done`, null); return true;
  } catch (e) { progress(e.message, null, true); toast(e.message, true); return false; }
  finally { S.busy = false; render(); }
}

// ---------- open a file ----------
const MODEL_RE = /\.(ply|spz|glb|gltf|obj|stl)$/i;
function startOpened(proj, name, step, tools) {
  S.proj = proj; S.refs = []; S.tools = !!tools; S.showModels = false; resetViewer();
  go(step || (proj.done && proj.done.includes('build') ? 'scale' : 'open'));
  progress(`${name} is open`, null);
}
async function openFile(file) {
  if (!file) return;
  if (MODEL_RE.test(file.name) || file.name === 'project.json') return openModelFile(file);
  const fd = new FormData(); fd.append('file', file);
  progress(`Opening ${file.name}`, 0.3);
  try { startOpened(await api('/api/open', fd), file.name); }
  catch (e) { progress(e.message, null, true); toast(e.message, true); }
}
async function openModelFile(file) {
  if (!file) return;
  const fd = new FormData(); fd.append('file', file);
  progress(`Opening model ${file.name}`, 0.3);
  try { startOpened(await api('/api/open_model', fd), file.name, 'scale', true); }
  catch (e) { progress(e.message, null, true); toast(e.message, true); }
}
async function openPath(path) {
  if (!path) return;
  progress(`Opening ${path}`, 0.3);
  try { const j = await api('/api/open_path', { path, as_model: true }); startOpened(j, path, j.done && j.done.includes('build') ? 'scale' : 'open', true); }
  catch (e) { progress(e.message, null, true); toast(e.message, true); }
}
$('fileIn').onchange = e => openFile(e.target.files[0]);
$('modelIn').onchange = e => openModelFile(e.target.files[0]);
for (const id of ['cardPhoto', 'cardVideo']) $(id).onclick = () => { $('fileIn').accept = $(id).dataset.accept; $('fileIn').click(); };
$('cardModel').onclick = () => $('modelIn').click();
$('drop').addEventListener('click', () => { $('fileIn').accept = ''; });
$('pathOpen').onsubmit = e => { e.preventDefault(); openPath($('pathIn').value.trim()); };
window.addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('dragging'); });
window.addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('dragging'); });
window.addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('dragging'); openFile(e.dataTransfer.files[0]); });
$('newBtn').onclick = () => { S.proj = null; S.tools = false; S.showModels = false; resetViewer(); go('open'); };
$('modelsBtn').onclick = () => { S.showModels = true; render(); };
$('quitBtn').onclick = async () => { await api('/api/quit', {}); document.body.innerHTML = '<p style="padding:40px">pyTo3D has stopped. You can close this tab.</p>'; };
for (const b of $('modes').querySelectorAll('button')) b.onclick = async () => {
  for (const x of $('modes').querySelectorAll('button')) x.classList.toggle('on', x === b);
  if (S.proj) S.proj = await api(`/api/${S.proj.id}/mode`, { mode: b.dataset.mode });
  render();
};

// ---------- steps ----------
const done = k => !!S.proj && S.proj.done.includes(k);
function unlocked(k) {
  if (!S.proj) return k === 'open';
  return { open: true, preview: true, build: done('preview'), scale: done('build'), repair: done('build'), convert: done('build'), export: done('build') }[k];
}
function go(k) { if (unlocked(k) && !S.busy) { S.step = k; S.measuring = false; render(); } }
function renderRail() {
  $('steps').innerHTML = '';
  (S.tools && S.proj ? TOOL_STEPS : STEPS).forEach(([k, name, sub], i) => {
    const li = document.createElement('li');
    const isDone = k === 'open' ? !!S.proj : k === 'scale' ? (S.tools ? done('repair') || done('convert') || done('export') : done('build') && S.step !== 'scale') : done(k);
    li.className = [isDone ? 'done' : '', S.step === k ? 'cur' : '', unlocked(k) ? '' : 'locked', k === 'convert' ? 'optional' : ''].join(' ');
    li.innerHTML = `<span class="n">${isDone ? '✓' : i + 1}</span><span>${name}<small>${sub}</small></span>`;
    li.onclick = () => go(k);
    $('steps').append(li);
  });
}
function show(which) {
  $('home').hidden = which !== 'home'; $('stage').hidden = which !== 'stage'; $('viewer').hidden = which !== 'viewer';
  $('modelsPage').hidden = which !== 'models';
  if (which === 'viewer') startViewer();
}
function mainBtn(text, fn, disabled) {
  const b = $('mainBtn'); b.hidden = !text; b.textContent = text || ''; b.disabled = !!disabled || S.busy; b.onclick = fn;
}
function head(title, lead) { $('stepTitle').textContent = title; $('stepLead').textContent = lead; }
const kindName = k => (S.info?.kinds?.[k] || [k])[0];

function render() {
  renderRail();
  const p = S.proj;
  $('doc').textContent = p ? `${p.name} · ${kindName(p.kind)}` : 'no file open';
  for (const x of $('modes').querySelectorAll('button')) x.classList.toggle('on', x.dataset.mode === (p?.mode || 'standard'));
  const body = $('stepBody'); body.innerHTML = '';
  if (S.showModels) { show('models'); head('Models', 'Files pyTo3D can download, and the space they use on this computer.'); mainBtn(null); renderModels(body); return; }
  if (!p) { show('home'); head('Welcome', 'Open a photo or a video, or load a finished model in Model tools.'); mainBtn(null);
    body.innerHTML = `<p>Everything runs on this computer. Nothing is uploaded.</p><h3>Steps</h3><ol class="note"><li>Open a file</li><li>Preview depth or video frames</li><li>Build the 3D model (one click)</li><li>View it and set its real size</li><li>Continue in Model tools: repair, convert, export for Blender or a 3D printer</li></ol>${machineCard()}`;
    $('help').textContent = 'Drop a file, or pick Photo types, Video types or Model tools.'; return; }
  ({ open: stepOpen, preview: stepPreview, build: stepBuild, scale: stepScale, repair: stepRepair, convert: stepConvert, export: stepExport })[S.step](body, p);
}

function machineCard() {
  const m = S.info?.machine; if (!m) return '';
  const gpu = m.device === 'cpu' ? 'no GPU found (CPU only, slower)' : `${m.device.toUpperCase()}: ${m.gpu}`;
  const st = S.info.modes.standard, bo = S.info.modes.boost;
  return `<div class="card note"><b>This computer</b><br>${m.cpus} cores · ${m.ram_gb} GB memory · ${gpu}<br>
    Standard uses ${st.threads} cores and keeps ${st.mem_floor_gb} GB free. Boost uses ${bo.threads} cores and keeps ${bo.mem_floor_gb} GB free.</div>`;
}


function recommendHtml(p) {
  const rec = S.info?.recommend?.[p.kind]; if (!rec) return '';
  const has = !!p.options.model, use = has && rec.model !== p.options.model;
  return `<div class="card"><b>Suggested for this computer</b><p class="note">${rec.reason}</p>
    ${use ? `<button id="useRec">Use ${rec.model}</button>` : (has ? `<p class="okc">Using ${p.options.model}.</p>` : '')}</div>`;
}
function estHtml(e) {
  if (!e) return '';
  const min = Math.max(1, Math.round(e.seconds / 60));
  const time = e.seconds < 90 ? `about ${e.seconds} seconds` : (min === 1 ? 'about a minute' : `about ${min} minutes`);
  const warn = (e.warnings || []).map(w => `<p class="est-warn">${w}</p>`).join('');
  return `<div class="card ${e.ok ? '' : 'est-warn'}"><b>Before you run</b>
    <p>This step looks like ${time}, about ${e.ram_gb} GB of memory and ${e.disk_gb} GB of disk (${e.disk_free_gb} GB free).</p>
    ${e.note ? `<p class="note">${e.note}</p>` : ''}${warn}</div>`;
}
async function refreshEstimate(p) {
  try {
    S.est = await api('/api/estimate', { kind: p.kind, mode: p.mode, options: p.options });
    const box = $('estBox'); if (box) box.innerHTML = estHtml(S.est);
    const recBtn = $('useRec');
    if (recBtn) recBtn.onclick = async () => {
      const rec = S.info?.recommend?.[p.kind]; if (!rec?.model) return;
      S.proj = await api(`/api/${p.id}/options`, { model: rec.model }); S.est = null; render();
    };
  } catch (e) { /* estimate is optional */ }
}
function fmtMb(n) { return n >= 100 ? `${Math.round(n)} MB` : `${n} MB`; }
async function renderModels(side) {
  const info = S.info || {};
  const models = info.models || [];
  const cache = info.cache || {};
  const offline = !!info.offline;
  const dir = info.models_dir || '';
  const rows = models.map(m => `<div class="modrow"><div><b>${m.name}</b> · ${fmtMb(m.mb)}
      <div class="meta">${m.purpose} · ${m.license} · ${m.recommend}</div>
      <div class="meta">${m.present ? `On this computer (${fmtMb(m.on_disk_mb)}).` : 'Not downloaded yet.'}</div></div>
      <div>${m.present
        ? `<button data-mdel="${m.id}">Delete</button>`
        : `<button data-mdl="${m.id}" ${offline ? 'disabled' : ''}>Download</button>`}</div></div>`).join('');
  const folders = (cache.folders || []).map(f => `${f.name}: ${fmtMb(f.mb)}`).join(' · ');
  $('modelsPage').innerHTML = `<h2>Models</h2>
    <p class="note">Weights download the first time a step needs them. You can also fetch or remove them here. Total cached: ${fmtMb(cache.total_mb || 0)}. Free disk: ${cache.disk_free_gb ?? '—'} GB.</p>
    <p class="meta">${folders}</p>
    <label class="switch"><input type="checkbox" id="offlineOn" ${offline ? 'checked' : ''}> Offline mode (no network; only files already here)</label>
    <div class="row"><label>Model folder</label><input id="modelsDir" value="${dir}" style="flex:1"><button id="setDir">Use this folder</button></div>
    ${rows}`;
  side.innerHTML = `<p>Each model is listed with its size, license and a suggested computer.</p><p class="note">Offline mode is also controlled here. A custom folder is useful if you already copied the files.</p><button id="closeModels">Back</button>`;
  $('help').textContent = 'Models stay on this computer.';
  $('closeModels').onclick = () => { S.showModels = false; render(); };
  $('offlineOn').onchange = async e => {
    const j = await api('/api/offline', { offline: e.target.checked });
    S.info.offline = j.offline; S.info.cache = j.cache; render();
  };
  $('setDir').onclick = async () => {
    const j = await api('/api/models_dir', { path: $('modelsDir').value.trim() });
    S.info.models_dir = j.models_dir; S.info.models = j.models; S.info.cache = j.cache; render();
  };
  for (const b of $('modelsPage').querySelectorAll('[data-mdl]')) b.onclick = () => runJob(`/api/models/${b.dataset.mdl}/download`, {}, 'Download').then(async ok => {
    if (ok) { const j = await api('/api/models'); S.info.models = j.models; S.info.cache = j.cache; render(); }
  });
  for (const b of $('modelsPage').querySelectorAll('[data-mdel]')) b.onclick = async () => {
    const j = await api(`/api/models/${b.dataset.mdel}/delete`, {});
    S.info.models = j.models; S.info.cache = j.cache; render();
  };
}

// 1 open
function stepOpen(body, p) {
  const src = p.files.source;
  show('stage');
  const isVid = p.kind.startsWith('video');
  $('pic').hidden = isVid; $('vid').hidden = !isVid;
  if (isVid) { if ($('vid').dataset.src !== src) { $('vid').src = src; $('vid').dataset.src = src; } }
  else $('pic').src = src;
  head('1 · Open', 'Check the file type, then go on.');
  const chips = Object.entries(S.info.kinds).map(([k, [name]]) => {
    return `<button class="chip ${k === p.kind ? 'on' : ''}" data-k="${k}">${name}</button>`;
  }).join('');
  const hint = S.info.kinds[p.kind][1];
  body.innerHTML = `<p class="sentence">${p.sentence}</p><div class="chips">${chips}</div>
    <p class="hintline">${kindName(p.kind)} gives ${hint}.</p>
    ${p.kind === 'photo' ? '<p class="note warnc">One photo shows only the front. For printing, the back side is guessed (a relief works best).</p>' : ''}
    ${p.kind === 'video360' ? '<p class="note">Use a stitched 2:1 video. Walk slowly and hold the camera high. People are hidden automatically.</p>' : ''}
    <h3>Capture tips</h3><ul class="tips note"><li>Overlap each view with the last one; move a little at a time.</li><li>Move slowly, especially with a 360 camera.</li><li>Avoid strong reflections, glass, and a mostly empty sky.</li><li>Walk around the subject; turning in place gives no 3D.</li></ul>
    <p class="note">Tip: Standard or Boost (top right) sets how much of this computer pyTo3D may use.</p>`;
  for (const c of body.querySelectorAll('.chip')) c.onclick = async () => { S.proj = await api(`/api/${p.id}/kind`, { kind: c.dataset.k }); render(); };
  mainBtn('Next: Preview', () => go('preview'));
  $('help').textContent = 'Wrong type? Click another chip.';
}

// 2 preview
function stepPreview(body, p) {
  const isVideo = p.kind === 'video', is360 = p.kind === 'video360';
  head('2 · Preview', is360 ? 'pyTo3D picks sharp 360 frames and finds the cuts.' : isVideo ? 'pyTo3D picks the sharpest frames from the video.' : 'pyTo3D estimates how far each pixel is from the camera.');
  if (done('preview')) {
    show('stage'); $('vid').hidden = true; $('pic').hidden = false; $('pic').src = p.files.preview + `?t=${Date.now() % 1e6}`;
    body.innerHTML = is360
      ? `<p>${p.frames.count} sharp 360 frames picked${p.frames.cuts.length ? `, ${p.frames.cuts.length} cut${p.frames.cuts.length > 1 ? 's' : ''} found` : ''}.</p><p class="note">Each frame is cut into 12 views for the camera solver. Cuts are joined automatically.</p>`
      : isVideo
      ? `<p>${p.frames.kept} sharp frames picked from ${p.frames.video_frames} (${p.frames.size[0]}×${p.frames.size[1]} px).</p><p class="note">Good videos walk around the subject slowly. Turning in place gives no 3D.</p>`
      : `<p>Red is near, blue is far.</p>${p.scale.source !== 'none' ? `<p class="note">First size estimate is ready: ${p.scale_label}.</p>` : ''}`;
    body.innerHTML += stagesTable(p);
    mainBtn('Next: Build 3D', () => go('build'));
  } else {
    show('stage'); $('vid').hidden = true; $('pic').hidden = false; $('pic').src = p.files.source || '';
    if (p.kind.startsWith('video')) { $('pic').hidden = true; $('vid').hidden = false; }
    body.innerHTML = `${recommendHtml(p)}<div id="estBox">${S.est ? estHtml(S.est) : ''}</div><p class="note">${is360 ? 'Usually a minute or two.' : isVideo ? 'Usually under a minute.' : 'The depth model downloads the first time (a few hundred MB), then it takes seconds to a few minutes.'}</p>`;
    refreshEstimate(p);
    mainBtn('Make preview', async () => { await runJob(`/api/${p.id}/preview`, {}, 'Preview'); });
  }
  $('help').textContent = 'Preview first, then build the 3D model.';
}

// 3 build
function optionsHtml(p) {
  const o = p.options, k = p.kind;
  if (k === 'photo' || k === 'panorama' || (k === 'pano360' && o.method === 'cube'))
    return `<div class="row"><label>Depth model</label><select data-o="model">${['small', 'base', 'mono-large', 'metric-large'].map(m => `<option ${m === o.model ? 'selected' : ''}>${m}</option>`).join('')}</select></div>
      <div class="row"><label>Mesh detail</label><select data-o="mesh_step" data-num>${[[1, 'full'], [2, 'high'], [3, 'medium'], [4, 'low']].map(([v, t]) => `<option value="${v}" ${v === o.mesh_step ? 'selected' : ''}>${t}</option>`).join('')}</select></div>${k === 'pano360' ? methodSel(o) : ''}`;
  if (k === 'pano360') return methodSel(o) + `<div class="row"><label>Mesh detail</label><select data-o="mesh_step" data-num>${[[2, 'high'], [3, 'medium'], [4, 'low']].map(([v, t]) => `<option value="${v}" ${v === o.mesh_step ? 'selected' : ''}>${t}</option>`).join('')}</select></div>`;
  if (k === 'video' || k === 'video360') {
    const names = k === 'video360' ? (S.info?.matching360 || ['kp512_self_wide']) : (S.info?.matching || ['sift']);
    const sel = (key, list) => `<select data-o="${key}">${list.map(m => `<option ${m === o[key] ? 'selected' : ''}>${m}</option>`).join('')}</select>`;
    return `<label class="switch"><input type="checkbox" data-o="train_splat" ${o.train_splat ? 'checked' : ''}> Train a Gaussian splat (Brush)</label>
      <p class="note">Fast with a GPU (about a minute). Without a GPU it can take 30 minutes or more. A splat is needed for the animations.</p>
      <div class="row"><label>Frames</label><input type="number" data-o="frames" data-num value="${o.frames || ''}" placeholder="auto" min="8" step="2"></div>
      <div class="row"><label>Splat steps</label><input type="number" data-o="splat_steps" data-num value="${o.splat_steps}" step="1000" min="500"></div>
      <div class="row"><label>Splat detail</label><select data-o="splat_px" data-num>${[[540, '540 px'], [800, '800 px'], [1080, '1080 px'], [1600, '1600 px']].map(([v, t]) => `<option value="${v}" ${v === o.splat_px ? 'selected' : ''}>${t}</option>`).join('')}</select></div>
      <p class="note">Longest side of the training pictures. Defaults: ${k === 'video360' ? '40,000 steps at 800 px for a 360 video' : '40,000 steps at 1600 px for a phone video'}. Fewer steps or fewer pixels train faster but look softer.</p>
      <div class="row"><label>Camera solver</label>${sel('mapper', ['incremental', 'global'])}</div>
      <div class="row"><label>Matching</label>${sel('matching', names)}</div>
      ${k === 'video360' ? `<label class="switch"><input type="checkbox" data-o="people_masks" ${o.people_masks ? 'checked' : ''}> Hide people</label>
      <label class="switch"><input type="checkbox" data-o="fast_masks" ${o.fast_masks !== false ? 'checked' : ''}> Faster people hiding</label>
      <p class="note">Finds people once in each 360 frame and outlines them only where they show up. Turn off to check every view.</p>
      <label class="switch"><input type="checkbox" data-o="fast_matching" ${o.fast_matching !== false ? 'checked' : ''}> Faster matching</label>
      <p class="note">Skips frame pairs that cannot match (sky, blur, blank walls) and uses half precision on the GPU. Turn off to match every pair.</p>` : ''}`;
  }
  return '<p class="note">No options for this type.</p>';
}
const methodSel = o => `<div class="row"><label>360 method</label><select data-o="method">${[['da360', 'DA360 (one pass)'], ['cube', 'six views (DA3)']].map(([v, t]) => `<option value="${v}" ${v === o.method ? 'selected' : ''}>${t}</option>`).join('')}</select></div>`;
function stagesTable(p) {
  if (!p.stages.length) return '';
  return `<h3>Time on this computer</h3><table class="t"><tr><th>stage</th><th>seconds</th><th>memory</th></tr>${p.stages.map(r => `<tr><td>${r.stage}</td><td>${r.seconds}</td><td>${r.peak_ram_gb} GB</td></tr>`).join('')}</table>`;
}
function stepBuild(body, p) {
  head('3 · Build 3D', 'One click makes the point cloud and mesh' + (p.kind.startsWith('video') ? ', camera path and splat.' : '.'));
  show('stage'); $('vid').hidden = true; $('pic').hidden = false; $('pic').src = (p.files.camera_path || p.files.preview) + `?t=${Date.now() % 1e6}`;
  const st = p.stats ? `<div class="metrics">${Object.entries(p.stats).filter(([k]) => ['points', 'triangles', 'registered', 'mesh_faces', 'reprojection_error_px'].includes(k))
    .map(([k, v]) => `<div><b>${typeof v === 'number' ? v.toLocaleString() : v}</b><span>${k.replace(/_/g, ' ')}</span></div>`).join('')}</div>` : '';
  body.innerHTML = `${machineCard()}${recommendHtml(p)}<div id="estBox">${S.est ? estHtml(S.est) : '<p class="note">Working out a time and memory estimate…</p>'}</div>
    <p class="note">Run mode: <b>${p.mode === 'boost' ? 'Boost' : 'Standard'}</b> (switch at the top right).</p>
    ${done('build') ? `<p class="okc">3D model ready.</p>${st}${stagesTable(p)}` : ''}
    <details class="more" id="moreOpts" ${S.moreOpen ? 'open' : ''}><summary>More options</summary>${optionsHtml(p)}</details>`;
  if ($('moreOpts')) $('moreOpts').ontoggle = e => { S.moreOpen = e.target.open; };
  refreshEstimate(p);
  for (const el of body.querySelectorAll('[data-o]')) el.onchange = async () => {
    const v = el.type === 'checkbox' ? el.checked : (el.dataset.num !== undefined ? Number(el.value) : el.value);
    S.proj = await api(`/api/${p.id}/options`, { [el.dataset.o]: v }); S.est = null; render();
  };
  if (done('build')) mainBtn('Next: View & scale', () => go('scale'));
  else mainBtn('Build 3D', async () => { if (await runJob(`/api/${p.id}/build`, {}, 'Build 3D')) { go('scale'); } });
  $('help').textContent = 'Boost finishes sooner but uses more of this computer.';
}

// 4 view & scale
const CAL_COLORS = ['#e5484d', '#2f7de1', '#f5a524', '#30a46c', '#8e4ec6', '#12a594'];   // one colour per known object: line, dots and panel row
const calColor = i => CAL_COLORS[i % CAL_COLORS.length];
const fmt = v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3).replace(/0+$/, '').replace(/\.$/, ''));
function stepScale(body, p) {
  head(S.tools ? '1 · View' : '4 · View & scale', 'Turn the model with the mouse. Check its real size.');
  show('viewer');
  const sc = p.scale, est = sc.source === 'estimated', none = sc.source === 'none';
  const u = S.unit, d = p.dims_m.map(v => v * UNITS[u]);
  const badge = none ? '<span class="badge">no size yet</span>' : `<span class="badge ${est ? '' : 'cal'}">${est ? 'estimated' : 'calibrated'}</span>`;
  body.innerHTML = `<p>${badge} ${p.scale_label}.</p>
    <div class="row"><label>Units</label><select id="unitSel">${Object.keys(UNITS).map(k => `<option ${k === u ? 'selected' : ''}>${k}</option>`).join('')}</select>
      <button class="lock" id="lockBtn" title="${S.lock ? 'Locked: changing one size scales all three' : 'Unlocked: each axis changes on its own'}">${S.lock ? '🔒' : '🔓'}</button></div>
    <div class="dims">${['X', 'Y', 'Z'].map((a, i) => `<b>${a}</b><input type="number" step="any" data-ax="${i}" value="${fmt(d[i])}">`).join('')}</div>
    <p class="note">X is width, Y is height, Z is depth. Type any one size; ${S.lock ? 'the other two follow (lock on).' : 'only that axis changes (lock off).'}</p>
    <h3>Measure with a known object</h3>
    <button class="tool ${S.measuring ? 'active' : ''}" id="measBtn">${S.measuring ? 'Click two points on the model…' : 'Measure with a known object'}</button>
    <div id="refBox">${refsHtml()}</div>
    ${none ? '' : '<p class="note"><a href="#" id="resetLink">Reset to the model estimate</a></p>'}
    <p class="note">${sc.method || ''}</p>`;
  $('unitSel').onchange = e => { S.unit = e.target.value; render(); };
  $('lockBtn').onclick = () => { S.lock = !S.lock; render(); };
  for (const inp of body.querySelectorAll('[data-ax]')) inp.onchange = () => setSize(Number(inp.dataset.ax), Number(inp.value));
  $('measBtn').onclick = () => { S.measuring = !S.measuring; S.pick = []; render(); };
  if ($('resetLink')) $('resetLink').onclick = async e => { e.preventDefault(); S.proj = await api(`/api/${p.id}/scale`, { reset: true }); S.refs = []; render(); };
  bindRefs();
  $('measureTip').hidden = !S.measuring;
  mainBtn(S.tools ? 'Next: Repair' : 'Continue in Model tools', () => { S.tools = true; go('repair'); });
  $('help').textContent = 'Drag to turn, scroll to zoom, right-drag to move. Click a size on the box to type it.';
  updateViewer();
}
async function setSize(axis, value) {
  const p = S.proj; if (!(value > 0)) return;
  try {
    if (S.lock) S.proj = await api(`/api/${p.id}/scale`, { axis, value, unit: S.unit });
    else { const vals = p.dims_m.map(v => v * UNITS[S.unit]); vals[axis] = value; S.proj = await api(`/api/${p.id}/scale`, { values: vals, unit: S.unit }); }
  } catch (e) { toast(e.message, true); }
  render();
}
function refsHtml() {
  if (!S.refs.length) return '<p class="note">Pick the two ends of a ruler, a door, a known object… then type its real length.</p>';
  const rows = S.refs.map((r, i) => {
    const c = calColor(i), k = refK(r), mpu = S.proj?.scale?.meters_per_unit, cal = S.proj?.scale?.source === 'calibrated' && r.len > 0 && k && mpu;
    const shown = cal ? `${fmt(dist(r) * mpu * UNITS[S.unit])} ${S.unit} in the model now` : '';
    return `<div class="calrow" style="--c:${c}"><span class="nm">Object ${i + 1}</span><div class="rowin"><input type="number" step="any" data-ref="${i}" value="${r.len ?? ''}" placeholder="length"> <span>${S.unit}</span><button class="ghost" data-del="${i}">✕</button></div>${shown ? `<span class="res">${shown}</span>` : ''}</div>`;
  }).join('');
  return rows + `<button id="useRefs">Use ${S.refs.length > 1 ? 'these lengths' : 'this length'}</button>${calSummary()}`
    + (S.refs.length < 2 ? '<p class="note">Add a second object to see how well they agree.</p>' : '');
}
const dist = r => Math.hypot(r.a[0] - r.b[0], r.a[1] - r.b[1], r.a[2] - r.b[2]);
const refK = r => (r.len > 0 && dist(r) > 0) ? r.len / UNITS[S.unit] / dist(r) : null;       // meters per model unit this object implies
function calSummary() {
  const ks = S.refs.map(refK).filter(Boolean);
  if (S.proj?.scale?.source !== 'calibrated' || ks.length < 2) return '';
  const mean = ks.reduce((s, v) => s + v, 0) / ks.length, spread = Math.max(...ks.map(v => Math.abs(v / mean - 1)));
  return `<div class="calsum"><b>Combined size:</b> the average of ${ks.length} objects. ${spread < 0.03 ? 'They agree closely' : `They differ by up to ${Math.round(100 * spread)}% from the average`}.</div>`;
}
function bindRefs() {
  for (const inp of document.querySelectorAll('[data-ref]')) inp.oninput = () => { S.refs[Number(inp.dataset.ref)].len = Number(inp.value); };
  for (const b of document.querySelectorAll('[data-del]')) b.onclick = () => { S.refs.splice(Number(b.dataset.del), 1); render(); };
  if ($('useRefs')) $('useRefs').onclick = async () => {
    const pairs = S.refs.filter(r => r.len > 0).map(r => [r.a, r.b, r.len]);
    if (!pairs.length) { toast('Type the real length first.', true); return; }
    try { S.proj = await api(`/api/${S.proj.id}/scale`, { pairs, unit: S.unit }); toast('Size calibrated.'); } catch (e) { toast(e.message, true); }
    render();
  };
}

// animations (Export step)
function vidOpts() {
  const o = { res: ($('vidRes') && $('vidRes').value) || '720p' };
  const fps = Number($('vidFps') && $('vidFps').value), mb = Number($('vidMb') && $('vidMb').value);
  if (fps) o.fps = fps;
  if (mb) o.target_mb = mb;
  const fr = Number($('vidFrames') && $('vidFrames').value); if (fr) o.frames = fr;
  return o;
}
function animationsHtml(p) {
  const has = !!p.files.splat, ok = k => has || (k !== 'showcase' && !!p.files.points);
  const one = (kind, title, text) => `<div class="card"><b>${title}</b><p class="note">${text}</p>
    ${p.files[kind] ? `<video src="${p.files[kind]}?t=${Date.now() % 1e6}" controls loop muted style="width:100%"></video>` : ''}
    <button data-anim="${kind}" ${ok(kind) ? '' : 'disabled'}>${p.files[kind] ? 'Make again' : 'Make video'}</button></div>`;
  const resList = S.info?.video_res || ['360p', '480p', '720p', '1080p', '4k'];
  const resOpts = resList.map(r => `<option value="${r}" ${r === '720p' ? 'selected' : ''}>${r === '4k' ? '4K' : r}</option>`).join('');
  const gpuDraw = ['mps', 'cuda', 'xpu'].includes(S.info?.render);
  const numbaNote = (!gpuDraw && S.info?.numba === false)
    ? `<p class="note">On this computer, drawing the frames for the animation videos (the build-up, fly-through and orbit videos) is faster with an extra package: pip install numba (or conda install -c conda-forge numba). On the processor it's about 5× faster for a 200,000-splat scene (0.14 s versus 0.76 s per 400×225 frame, measured on an 8-core computer) and about 15× faster for a 2.4-million-splat model (0.64 s versus 9.8 s per frame). The frames look the same, and it doesn't affect depth, camera solving, splat training or meshes.</p>` : '';
  return `<h3>Animations</h3>${has ? '' : '<p class="note warnc">The fly-through needs a splat (video with splat training on). The build-up works for every input.</p>'}
    ${numbaNote}
    <div class="row"><label>Size</label><select id="vidRes">${resOpts}</select>
      <label>fps</label><input id="vidFps" type="number" min="8" max="30" placeholder="auto">
      <label>Frames</label><input id="vidFrames" type="number" min="30" step="10" placeholder="auto">
      <label>Target MB</label><input id="vidMb" type="number" min="1" step="1" placeholder="auto"></div>
    <div class="row"><label>Output</label><select id="animOut"><option value="combined">One combined video</option><option value="separate" ${S.animOut === 'separate' ? 'selected' : ''}>Separate build-up and fly-through</option></select></div>
    ${S.animOut === 'separate' ? '' : one('combined', 'Combined video', 'The model builds up, then the camera flies to the first camera, follows the whole capture path, flies out and circles the model once. One video, about 37 seconds.')}
    ${S.animOut !== 'separate' ? '' : one('showcase', 'Fly-through', 'An establishing oblique orbit, then a fly-in that joins the path, a 360 at the path start (looking up so a bit of sky stays in frame), a slower walk along the path, a 360 at the end, a straight pull-back and a slower slightly-up orbit that ends there.')}
    ${S.animOut !== 'separate' ? '' : one('buildup', 'Build-up', 'Cameras and points appear in capture order, then the splat sharpens (photo or panorama: the depth points appear near to far, then fill in). The camera stays high and turns slowly above the model.')}
    <div id="animEst"></div>
    <p class="note">Compressed H.264. 720p is the default. Copied on Export.</p>`;
}

// Model tools: 2 repair
const statsLine = (b, a, keys) => keys.map(([k, name]) => `${name}: ${b[k]} → <b>${a[k]}</b>`).join('<br>');
function stepRepair(body, p) {
  head('2 · Repair', 'Optional clean-up. Tick what you want; each one changes the model you see.');
  show('viewer');
  const mesh = p.has_mesh, r = p.repair;
  body.innerHTML = `<label class="switch"><input type="checkbox" id="rFill" ${mesh ? '' : 'disabled'}> Fill holes</label>
    <label class="switch"><input type="checkbox" id="rFloat"> Remove floaters and small pieces</label>
    <label class="switch"><input type="checkbox" id="rSimp" ${mesh ? '' : 'disabled'}> Simplify</label>
    <div class="row"><label>Keep</label><select id="rKeep" ${mesh ? '' : 'disabled'}><option value="0.5">50% of the faces</option><option value="0.25">25% of the faces</option><option value="0.1">10% of the faces</option></select></div>
    ${mesh ? '' : '<p class="note">This is a splat or point cloud: only floaters can be removed here. Convert it to a mesh in the next step to fill holes or simplify.</p>'}
    ${r ? `<div class="card" id="repairStats"><b>Before → after</b><p>${r.kind === 'mesh'
      ? statsLine(r.before, r.after, [['faces', 'Faces'], ['open_edges', 'Open edges (holes)'], ['pieces', 'Separate pieces']])
      : statsLine(r.before, r.after, [['points', 'Points']])}</p></div>` : ''}`;
  mainBtn('Repair', async () => {
    const simplify = $('rSimp').checked ? Number($('rKeep').value) : null;
    if (await runJob(`/api/${p.id}/repair`, { fill_holes: $('rFill').checked, floaters: $('rFloat').checked, simplify }, 'Repair')) { S.rev++; resetViewer(); render(); }
  });
  $('help').textContent = 'Every repair is optional. Skip with the next step in the list.';
  updateViewer();
}

// Model tools: 3 convert
function stepConvert(body, p) {
  head('3 · Convert (optional)', 'Turn a splat or point cloud into a mesh.');
  show('viewer');
  if (p.has_mesh) {
    body.innerHTML = '<p class="okc">This is already a mesh. Nothing to convert.</p>';
    mainBtn('Next: Export', () => go('export'));
    updateViewer(); return;
  }
  body.innerHTML = `<div id="estBox"></div><p class="note warnc">Quality varies. A thin or noisy cloud gives a lumpy surface; the splat or point cloud is kept.</p>`;
  api('/api/estimate', { kind: 'convert', mode: p.mode, options: { points: p.cloud_n } }).then(e => { if ($('estBox')) $('estBox').innerHTML = estHtml(e); }).catch(() => {});
  mainBtn('Convert to mesh', async () => {
    if (await runJob(`/api/${p.id}/convert`, {}, 'Convert')) { S.rev++; S.layer = 'mesh'; resetViewer(); render(); }
  });
  $('help').textContent = 'Skip this step if you only need the splat or point cloud.';
  updateViewer();
}

// Model tools: 4 export (for Blender / 3D apps, and for 3D printing)
function stepExport(body, p) {
  head('4 · Export', 'Save files in real size (meters), or make a file for a 3D printer.');
  show('viewer');
  const has = { glb: p.has_mesh, obj: p.has_mesh, ply: p.has_mesh, points: !!p.files.points, splat_ply: !!p.files.splat, spz: !!p.files.splat };
  const names = { glb: 'GLB (mesh, with colors)', obj: 'OBJ (mesh)', ply: 'PLY (mesh)', points: 'Point cloud (PLY)',
    splat_ply: 'Gaussian splat (PLY, for Blender with the free 3DGS Render add-on)', spz: 'Gaussian splat (SPZ, small, for web viewers)' };
  const cOn = S.compress !== false;
  const shapes = [...(['photo', 'panorama', 'pano360'].includes(p.kind) ? [['relief', 'Relief plaque']] : []),
    ...(p.kind === 'pano360' ? [['tiny_planet', 'Tiny planet plaque']] : []), ...(p.has_mesh ? [['model', 'The 3D model']] : [])];
  const realW = p.dims_m ? p.dims_m[0] * 1000 : 100;
  const w = Math.round(['photo', 'video', 'scan'].includes(p.kind) ? realW : Math.min(realW, 150));
  body.innerHTML = `<h3>For Blender / 3D apps</h3><p class="note">${p.scale_label}.</p>
    ${Object.entries(names).map(([k, n]) => `<label class="switch" style="font-weight:400"><input type="checkbox" data-f="${k}" ${has[k] ? 'checked' : 'disabled'}> ${n}${has[k] ? '' : ' <span class="note">(not available)</span>'}</label>`).join('')}
    <label class="switch"><input type="checkbox" id="expCompress" ${cOn ? 'checked' : ''}> Compress files</label>
    <p class="note">${cOn ? 'Meshes are Draco-compressed GLB.' : 'Plain GLB.'} Blender opens GLB, OBJ, PLY and the point cloud with no add-on. A splat PLY without the add-on opens as plain points.</p>
    ${done('export') ? `<p class="okc">Saved in the project's export folder.</p><button id="openDir">Open folder</button>` : ''}
    <h3>For 3D printing</h3>
    ${shapes.length ? `<div class="row"><label>Shape</label><select id="pShape">${shapes.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select></div>
      <label class="switch" style="font-weight:400"><input type="checkbox" id="pSolid" checked> Solidify (closed, printable)</label>
      <label class="switch" style="font-weight:400"><input type="checkbox" id="pBase" checked> Add a flat base</label>
      <div class="row"><label>Print width</label><input type="number" id="pWidth" value="${S.printOpts.width || w}" min="5"> mm</div>
      <div class="row"><label>Printer bed</label><select id="pBed"><option value="">no check</option><option value="180,180,180">180 × 180 mm</option><option value="220,220,250">220 × 220 mm</option><option value="256,256,256">256 × 256 mm</option><option value="350,350,350">350 × 350 mm</option></select></div>
      <div class="row"><label>Files</label><label><input type="checkbox" id="p3mf" ${(S.printOpts.mf !== false) ? "checked" : ""}> 3MF</label><label><input type="checkbox" id="pStl" ${S.printOpts.stl ? "checked" : ""}> STL</label></div>
      <p id="pSize" class="sentence"></p><button id="printBtn" class="tool">Make print file</button>` : '<p class="note">A print needs a mesh. Convert the splat or point cloud in step 3 first.</p>'}
    ${p.print ? `<div class="card"><b>Print file ready</b><br>${p.print.check.watertight ? '<span class="okc">Closed solid (watertight)</span>' : '<span class="warnc">Open surface: most slicers need a closed solid</span>'}<br>${(p.print.check.warnings || []).map(w => `<p class="note warnc">${w}</p>`).join('')}<br>Size ${p.print.check.size_mm.join(' × ')} mm<div class="files">${p.print.stl ? `<a href="${p.print.stl}" download>print.stl</a>` : ''}${p.print['3mf'] ? `<a href="${p.print['3mf']}" download>print.3mf</a>` : ''}</div></div>` : ''}
    <h3>Hole-filled printable mesh</h3>
    <p class="note">Works for any model. Holes are filled, loose bits removed, and the model becomes one closed solid. You get STL and 3MF (millimeters) for a slicer, plus OBJ and GLB (meters) for Blender. Uses the print width and base above. Colors are not kept.</p>
    <button id="printableBtn" class="tool">Make printable mesh</button>
    ${p.printable ? `<div class="card"><b>Printable mesh ready</b><br>${p.printable.check.watertight ? '<span class="okc">Closed solid (watertight)</span>' : '<span class="warnc">Still open: try a larger print width</span>'}<br>Size ${p.printable.check.size_mm.join(' × ')} mm<div class="files">${['stl', '3mf', 'obj', 'glb'].filter(f => p.printable[f]).map(f => `<a href="${p.printable[f]}" download>printable.${f}</a>`).join('')}</div></div>` : ''}
    ${p.kind.startsWith('video') ? animationsHtml(p) : ''}`;
  if ($('printableBtn')) $('printableBtn').onclick = async () => {
    const wd = $('pWidth') ? Number($('pWidth').value) : null, base = $('pBase') ? $('pBase').checked : true;
    if (await runJob(`/api/${p.id}/printable`, { width_mm: wd || null, base }, 'Printable mesh')) { S.printSrc = 'printable'; S.layer = 'print'; render(); }
  };
  if ($('expCompress')) $('expCompress').onchange = e => { S.compress = e.target.checked; render(); };
  const animEst = async which => {
    if (!$('animEst')) return;
    const o = vidOpts();
    try { $('animEst').innerHTML = estHtml(await api('/api/estimate', { kind: 'animate', mode: p.mode, options: { ...o, which } })); } catch (e) { /* optional */ }
  };
  for (const b of body.querySelectorAll('[data-anim]')) {
    b.onclick = async () => { if (await runJob(`/api/${p.id}/animate`, { kind: b.dataset.anim, ...vidOpts() }, 'Animation')) render(); };
    b.onmouseenter = () => animEst(b.dataset.anim);
  }
  const which = S.animOut === 'separate' ? 'showcase' : 'combined';
  for (const id of ['vidRes', 'vidFps', 'vidFrames']) if ($(id)) $(id).onchange = () => animEst(which);
  if ($('animOut')) $('animOut').onchange = e => { S.animOut = e.target.value; render(); };
  animEst(which);
  if ($('openDir')) $('openDir').onclick = () => api(`/api/${p.id}/open_folder`, {});
  if ($('printBtn')) {
    const savePrint = () => {
      S.printOpts = { width: Number($('pWidth').value), bed: $('pBed').value, shape: $('pShape') && $('pShape').value,
        solid: $('pSolid').checked, base: $('pBase').checked, stl: $('pStl').checked, mf: $('p3mf').checked };
    };
    const upd = () => {
      savePrint();
      const wd = Number($('pWidth').value), bed = $('pBed').value;
      const ratio = p.dims_m ? p.dims_m[1] / p.dims_m[0] : 1;
      let txt = `Prints about ${Math.round(wd)} mm wide` + ($('pShape').value === 'model' ? ` × ${Math.round(wd * ratio)} mm tall.` : '.');
      if (bed) { const [bx, by] = bed.split(',').map(Number); if (wd > Math.max(bx, by)) txt += ' ⚠ Larger than the printer bed.'; }
      $('pSize').textContent = txt;
    };
    if (S.printOpts.bed) $('pBed').value = S.printOpts.bed;
    if (S.printOpts.shape && $('pShape')) $('pShape').value = S.printOpts.shape;
    if (S.printOpts.solid === false) $('pSolid').checked = false;
    if (S.printOpts.base === false) $('pBase').checked = false;
    for (const id of ['pWidth', 'pBed', 'pShape', 'pSolid', 'pBase', 'pStl', 'p3mf']) if ($(id)) $(id).oninput = $(id).onchange = upd; upd();
    $('printBtn').onclick = async () => {
      const formats = [$('pStl').checked && 'stl', $('p3mf').checked && '3mf'].filter(Boolean);
      if (await runJob(`/api/${p.id}/print`, { shape: $('pShape').value, width_mm: Number($('pWidth').value), solid: $('pSolid').checked, base: $('pBase').checked, formats }, '3D print')) { if (formats.includes('stl')) { S.printSrc = 'print'; S.layer = 'print'; } render(); }
    };
  }
  mainBtn(done('export') ? 'Export again' : 'Export for Blender / 3D apps', async () => {
    const formats = [...body.querySelectorAll('[data-f]:checked')].map(x => x.dataset.f);
    await runJob(`/api/${p.id}/export`, { formats, compress: S.compress !== false }, 'Export');
  });
  $('help').textContent = 'Two groups: files for Blender and other 3D apps, and a print file.';
  updateViewer();
}

// ---------- 3D viewer ----------
const V = { on: false };
function resetViewer() { if (V.objs) { for (const o of Object.values(V.objs)) if (o) V.scene.remove(o); } V.objs = {}; V.loaded = {}; if (V.box) { V.scene.remove(V.box); V.box = null; } if (V.cal) { V.scene.remove(V.cal); V.cal = null; } }
function startViewer() {
  if (V.on) { resize(); bindNav(); return; }
  V.on = true; V.mode = 'orbit'; V.keys = {}; V.yaw = 0; V.pitch = 0; V.clock = new THREE.Clock();
  const cv = $('cv');
  V.renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, preserveDrawingBuffer: true });
  V.renderer.setPixelRatio(window.devicePixelRatio);
  if (V.renderer.xr) V.renderer.xr.enabled = true;
  V.scene = new THREE.Scene(); V.scene.background = new THREE.Color(0x20242a);
  V.camera = new THREE.PerspectiveCamera(50, 1, 0.001, 1e5);
  V.controls = new OrbitControls(V.camera, cv); V.controls.enableDamping = true;
  V.scene.add(new THREE.AmbientLight(0xffffff, 1.6)); const dl = new THREE.DirectionalLight(0xffffff, 1.2); dl.position.set(1, 2, 3); V.scene.add(dl);
  V.objs = {}; V.loaded = {};
  V.ray = new THREE.Raycaster();
  cv.addEventListener('pointerdown', e => { V.down = [e.clientX, e.clientY]; });
  cv.addEventListener('pointerup', e => { if (V.down && Math.hypot(e.clientX - V.down[0], e.clientY - V.down[1]) < 4) pickPoint(e); });
  window.addEventListener('resize', resize); resize();
  bindNav();
  detectVR();
  V.renderer.setAnimationLoop(tick);
}
function tick() {
  const dt = Math.min(0.05, V.clock ? V.clock.getDelta() : 0.016);
  if (V.mode === 'walk') stepWalk(dt);
  else {
    if ($('autoOrbit') && $('autoOrbit').checked && V.controls && !V.renderer.xr?.isPresenting) {
      const t = V.controls.target, p = V.camera.position, o = p.clone().sub(t);
      o.applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.25 * dt); p.copy(t).add(o);
    }
    if (V.controls && !V.renderer.xr?.isPresenting) V.controls.update();
  }
  V.renderer.render(V.scene, V.camera);
  placeLabels();
}
function bindNav() {
  for (const b of document.querySelectorAll('[data-nav]')) b.onclick = () => setNav(b.dataset.nav);
  if ($('camStart')) $('camStart').onclick = toStartCamera;
  if ($('resetView')) $('resetView').onclick = () => { if (S.proj?.bbox) { V.framed = false; frame(S.proj.bbox); V.framed = true; } };
  const cv = $('cv');
  cv.addEventListener('click', e => {
    const dragged = V.down && Math.hypot(e.clientX - V.down[0], e.clientY - V.down[1]) >= 4;
    if (V.mode === 'walk' && !S.measuring && !dragged && document.pointerLockElement !== cv) cv.requestPointerLock();
  });
  cv.addEventListener('pointermove', e => {
    if (V.mode !== 'walk' || document.pointerLockElement === cv || !(e.buttons & 1)) return;   // drag to look when the mouse is not captured
    V.yaw -= e.movementX * 0.004; V.pitch = Math.max(-1.3, Math.min(1.3, V.pitch - e.movementY * 0.004));
  });
  if (!V._keysBound) {
    V._keysBound = true;
    window.addEventListener('keydown', e => { if (V.mode === 'walk') V.keys[e.code] = true; });
    window.addEventListener('keyup', e => { V.keys[e.code] = false; });
    document.addEventListener('mousemove', e => {
      if (V.mode !== 'walk' || document.pointerLockElement !== $('cv')) return;
      V.yaw -= e.movementX * 0.002;
      V.pitch = Math.max(-1.3, Math.min(1.3, V.pitch - e.movementY * 0.002));
    });
  }
}
function setNav(mode) {
  V.mode = mode;
  for (const b of document.querySelectorAll('[data-nav]')) b.classList.toggle('on', b.dataset.nav === mode);
  if ($('walkOpts')) $('walkOpts').hidden = mode !== 'walk';
  if (V.controls) V.controls.enabled = mode === 'orbit' && !V.renderer.xr?.isPresenting;
  if (mode === 'walk') {
    const p = V.camera.position, t = V.controls.target;
    const dir = t.clone().sub(p); V.yaw = Math.atan2(dir.x, dir.z);
    V.pitch = Math.atan2(dir.y, Math.hypot(dir.x, dir.z));
    const spot = startSpot();
    if (spot) p.copy(spot); else if (meshForNav()) p.y = groundY(p) + eyeHeight();
  } else if (document.pointerLockElement) document.exitPointerLock();
}
function toStartCamera() {
  const c = S.proj?.start_cam; if (!c || !V.camera) return;
  setNav('walk');
  V.camera.position.set(...c.pos);
  V.yaw = Math.atan2(c.dir[0], c.dir[2]); V.pitch = Math.atan2(c.dir[1], Math.hypot(c.dir[0], c.dir[2]));
}
function eyeHeight() {
  const mpu = Number(S.proj?.scale?.meters_per_unit);
  return (mpu && isFinite(mpu) && mpu > 0) ? (1.6 / mpu) : 1.6;
}
function meshForNav() { return S.layer === 'mesh' ? (V.objs.mesh || null) : null; }   // splat and points: fly freely, no collision
function startSpot() {
  // where to stand when Walk starts: on the mesh near the middle of the model
  const b = S.proj?.bbox, mesh = meshForNav(); if (!b || !mesh) return null;
  const [lo, hi] = b, cx = (lo[0] + hi[0]) / 2, cz = (lo[2] + hi[2]) / 2, top = hi[1] + (hi[1] - lo[1]);
  const R = Math.max(hi[0] - lo[0], hi[2] - lo[2]) * 0.35;
  for (let k = 0; k <= 8; k++) for (let a = 0; a < (k ? 8 : 1); a++) {
    const r = R * k / 8, x = cx + r * Math.cos(a * Math.PI / 4), z = cz + r * Math.sin(a * Math.PI / 4);
    V.ray.set(new THREE.Vector3(x, top, z), new THREE.Vector3(0, -1, 0));
    const h = V.ray.intersectObject(mesh, true);
    if (h.length) return new THREE.Vector3(x, h[0].point.y + eyeHeight(), z);
  }
  return null;
}
function groundY(pos) {
  const mesh = meshForNav();
  if (!mesh) return pos.y - eyeHeight();
  V.ray.set(new THREE.Vector3(pos.x, pos.y + eyeHeight() * 4, pos.z), new THREE.Vector3(0, -1, 0));
  const hits = V.ray.intersectObject(mesh, true);
  return hits.length ? hits[0].point.y : pos.y - eyeHeight();
}
function stepWalk(dt) {
  const k = V.keys, mpu = Number(S.proj?.scale?.meters_per_unit) || 1, speed = (Number($('walkSpeed')?.value) || 1.4) / mpu * (k.ShiftLeft || k.ShiftRight ? 2.2 : 1);
  const front = new THREE.Vector3(Math.sin(V.yaw), 0, Math.cos(V.yaw));
  const right = new THREE.Vector3(Math.cos(V.yaw), 0, -Math.sin(V.yaw));
  const move = new THREE.Vector3();
  if (k.KeyW) move.add(front); if (k.KeyS) move.sub(front); if (k.KeyD) move.add(right); if (k.KeyA) move.sub(right);
  const mesh = meshForNav();
  if (!mesh) { if (k.KeyE || k.Space) move.y += 1; if (k.KeyQ || k.ControlLeft) move.y -= 1; }
  if (move.lengthSq()) move.normalize().multiplyScalar(speed * dt);
  const p = V.camera.position.clone().add(move);
  if (mesh && move.lengthSq()) {
    V.ray.set(V.camera.position, move.clone().normalize());
    const hits = V.ray.intersectObject(mesh, true);
    if (hits.length && hits[0].distance < move.length() + 0.15) {
      const n = hits[0].face ? hits[0].face.normal.clone() : new THREE.Vector3();
      n.transformDirection(hits[0].object.matrixWorld);
      p.copy(V.camera.position).add(move.sub(n.multiplyScalar(move.dot(n) + 0.02)));
    }
  }
  if (mesh) p.y = groundY(p) + eyeHeight();
  V.camera.position.copy(p);
  const look = new THREE.Vector3(Math.sin(V.yaw) * Math.cos(V.pitch), Math.sin(V.pitch), Math.cos(V.yaw) * Math.cos(V.pitch));
  V.camera.lookAt(p.clone().add(look));
  if (V.controls) V.controls.target.copy(p.clone().add(look));
}
async function detectVR() {
  const btn = $('enterVR'); if (!btn) return;
  const ok = !!(navigator.xr && V.renderer.xr && await navigator.xr.isSessionSupported('immersive-vr').catch(() => false));
  btn.hidden = !ok;
  if (!ok) return;
  btn.onclick = async () => {
    try {
      if (V.renderer.xr.isPresenting) { await V.renderer.xr.getSession()?.end(); return; }
      const session = await navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor'] });
      await V.renderer.xr.setSession(session);
      btn.textContent = 'Exit VR';
      session.addEventListener('end', () => { btn.textContent = 'Enter VR'; });
    } catch (e) { toast(e.message || 'VR session failed', true); }
  };
}
function resize() { const r = $('viewer').getBoundingClientRect(); if (!r.width) return; V.renderer.setSize(r.width, r.height, false); V.camera.aspect = r.width / r.height; V.camera.updateProjectionMatrix(); }
let _dot = null;
function dotTexture() {   // soft round sprite, so a point cloud reads as filled-in splats and not square dots
  if (_dot) return _dot;
  const c = document.createElement('canvas'); c.width = c.height = 32; const x = c.getContext('2d');
  const g = x.createRadialGradient(16, 16, 0, 16, 16, 16); g.addColorStop(0, '#fff'); g.addColorStop(0.7, '#fff'); g.addColorStop(1, 'rgba(255,255,255,0)');
  x.fillStyle = g; x.fillRect(0, 0, 32, 32); return (_dot = new THREE.CanvasTexture(c));
}
function pointWorldSize(g) {   // a little larger than the typical gap, with a floor from the model size, so a splat reads as a surface
  const P = g.attributes.position.array, n = P.length / 3, step = Math.max(1, Math.floor(n / 40000));
  const idx = []; for (let i = 0; i < n; i += step) idx.push(i);
  const d = [];
  for (let q = 0; q < 240; q++) {
    const a = idx[Math.floor(Math.random() * idx.length)]; let best = Infinity;
    for (const b of idx) { if (b === a) continue; const dx = P[3*a]-P[3*b], dy = P[3*a+1]-P[3*b+1], dz = P[3*a+2]-P[3*b+2]; const s = dx*dx+dy*dy+dz*dz; if (s < best) best = s; }
    if (best < Infinity) d.push(Math.sqrt(best));
  }
  d.sort((u, v) => u - v);
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 20000))) {
    for (let k = 0; k < 3; k++) { const v = P[3 * i + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
  }
  const radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * 0.5 || 1;
  const gap = (d[Math.floor(d.length * 0.7)] || radius / 80);
  return Math.max(gap * 3.2, radius / 120);
}
function load(kind, url) {
  if (V.loaded[kind] === url) return Promise.resolve(V.objs[kind]);
  V.loaded[kind] = url;
  if (V.objs[kind]) { V.scene.remove(V.objs[kind]); V.objs[kind] = null; }
  return new Promise(res => {
    const done = o => { V.objs[kind] = o; V.scene.add(o); res(o); updateViewer(); };
    const ext = url.split('?')[0];
    if (ext.endsWith('.glb')) new GLTFLoader().load(url, g => { g.scene.traverse(m => { if (m.isMesh) { m.material.side = THREE.DoubleSide; m.material.vertexColors = true; } }); done(g.scene); });
    else if (ext.endsWith('.stl')) new STLLoader().load(url, g => { g.computeVertexNormals(); const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0xd9b382, roughness: .7 })); m.rotation.x = -Math.PI / 2; done(m); });
    else new PLYLoader().load(url, g => { const n = g.attributes.position.count; const m = new THREE.PointsMaterial({ size: pointWorldSize(g), sizeAttenuation: true, map: dotTexture(), alphaTest: 0.4, transparent: false, vertexColors: !!g.attributes.color }); done(new THREE.Points(g, m)); V.nPts = n; });
  });
}
async function updateViewer() {
  const p = S.proj; if (!p || !V.on) return;
  $('laySplat').hidden = !p.files.splat_points; $('camStart').hidden = !p.start_cam; $('layPrint').hidden = !(p.print?.stl || p.printable?.stl);
  if (!p.files.glb && S.layer === 'mesh') S.layer = p.files.points ? 'points' : 'splat';
  for (const r of document.querySelectorAll('[name=lay]')) { r.checked = r.value === S.layer; r.onchange = () => { S.layer = r.value; updateViewer(); }; }
  const url = { mesh: p.files.glb, points: p.files.points, splat: p.files.splat_points, print: (S.printSrc === 'printable' || !p.print?.stl) ? p.printable?.stl : p.print.stl }[S.layer];
  if (url) await load(S.layer, S.layer === 'print' ? url : `${url}?v=${S.rev}`);
  for (const [k, o] of Object.entries(V.objs)) if (o) o.visible = k === S.layer;
  V.scene.background = new THREE.Color(S.layer === 'splat' ? 0x000000 : 0x20242a);
  const printing = S.layer === 'print';
  if (p.bbox && !printing) drawBox(p.bbox); if (V.box) V.box.visible = $('showBox').checked && !printing;
  $('showBox').onchange = () => updateViewer();
  if (!V.framed && p.bbox) { frame(p.bbox); V.framed = true; }
  drawRefs();
  if (printing && V.objs.print) { const b = new THREE.Box3().setFromObject(V.objs.print); frame([b.min.toArray(), b.max.toArray()]); }
}
function frame([lo, hi]) {
  const c = new THREE.Vector3(...lo).add(new THREE.Vector3(...hi)).multiplyScalar(0.5);
  const size = new THREE.Vector3(...hi).sub(new THREE.Vector3(...lo)).length();
  V.controls.target.copy(c);
  V.camera.position.copy(c).add(new THREE.Vector3(0.35, 0.25, 1).normalize().multiplyScalar(size * 1.15));
  V.camera.near = size / 1000; V.camera.far = size * 100; V.camera.updateProjectionMatrix();
}
function drawBox([lo, hi]) {
  const key = JSON.stringify([lo, hi]);
  if (V.boxKey === key) return;
  if (V.box) V.scene.remove(V.box);
  V.box = new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi)), 0xf0b35a);
  V.scene.add(V.box); V.boxKey = key; V.lo = lo; V.hi = hi;
}
function placeLabels() {
  const L = $('labels'), p = S.proj;
  if (!p || S.step !== 'scale' || !V.lo || !$('showBox').checked || S.layer === 'print') { L.innerHTML = ''; return; }
  const [lo, hi] = [V.lo, V.hi];
  const mids = [[(lo[0] + hi[0]) / 2, lo[1], hi[2]], [lo[0], (lo[1] + hi[1]) / 2, hi[2]], [hi[0], lo[1], (lo[2] + hi[2]) / 2]];
  if (L.children.length !== 3) {
    L.innerHTML = ['X', 'Y', 'Z'].map((a, i) => `<span class="dim"><b>${a}</b><input type="number" step="any" data-lab="${i}"><span class="u"></span></span>`).join('');
    for (const inp of L.querySelectorAll('input')) {
      inp.onfocus = () => { inp.dataset.editing = '1'; };
      inp.onblur = () => { delete inp.dataset.editing; };
      inp.onchange = () => setSize(Number(inp.dataset.lab), Number(inp.value));
    }
  }
  const r = $('cv').getBoundingClientRect();
  mids.forEach((m, i) => {
    const v = new THREE.Vector3(...m).project(V.camera), el = L.children[i];
    el.style.left = `${(v.x + 1) / 2 * r.width}px`; el.style.top = `${(1 - v.y) / 2 * r.height}px`; el.hidden = v.z > 1;
    const inp = el.querySelector('input');
    if (!inp.dataset.editing) inp.value = fmt(p.dims_m[i] * UNITS[S.unit]);
    el.querySelector('.u').textContent = S.unit;
  });
}
function pickPoint(e) {
  if (!S.measuring) return;
  const r = $('cv').getBoundingClientRect();
  const m = new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
  V.ray.setFromCamera(m, V.camera);
  const size = V.hi ? Math.hypot(V.hi[0] - V.lo[0], V.hi[1] - V.lo[1], V.hi[2] - V.lo[2]) : 1;
  V.ray.params.Points.threshold = size / 300;
  const obj = V.objs[S.layer]; if (!obj) return;
  const hit = V.ray.intersectObject(obj, true)[0]; if (!hit) { toast('Click on the model itself.'); return; }
  S.pick.push(hit.point.toArray());
  if (S.pick.length === 2) {
    const [a, b] = S.pick; S.refs.push({ a, b, len: null }); S.pick = []; S.measuring = false; render();
    setTimeout(() => { const ins = document.querySelectorAll('[data-ref]'); ins[ins.length - 1]?.focus(); }, 50);
  } else drawRefs();
}
// every known object: two dots and a line between them, in the colour of its row in the panel
function drawRefs() {
  if (!V.scene) return;
  if (V.cal) { V.scene.remove(V.cal); V.cal.traverse(o => { o.geometry?.dispose(); o.material?.dispose(); }); }
  V.cal = new THREE.Group(); V.scene.add(V.cal);
  const s = V.hi ? Math.hypot(V.hi[0] - V.lo[0], V.hi[1] - V.lo[1], V.hi[2] - V.lo[2]) / 200 : 0.01;
  const mat = c => new THREE.MeshBasicMaterial({ color: c, depthTest: false });
  const dot = (p, c) => { const m = new THREE.Mesh(new THREE.SphereGeometry(s * 1.6, 16, 12), mat(c)); m.position.set(...p); m.renderOrder = 10; V.cal.add(m); };
  const bar = (a, b, c) => {
    const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), d = B.clone().sub(A);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(s * 0.55, s * 0.55, d.length(), 8), mat(c));
    m.position.copy(A).add(B).multiplyScalar(0.5); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()); m.renderOrder = 9; V.cal.add(m);
  };
  S.refs.forEach((r, i) => { const c = new THREE.Color(calColor(i)); bar(r.a, r.b, c); dot(r.a, c); dot(r.b, c); });
  if (S.pick.length) dot(S.pick[0], new THREE.Color(calColor(S.refs.length)));
}

// ---------- start ----------
(async () => {
  S.info = await api('/api/info');
  if (S.info.colmap === false) {       // pycolmap has no pip build for this computer: video types stay greyed out
    $('cardVideo').disabled = true;
    $('cardVideo').title = 'Video types need pycolmap on this computer';
    document.querySelector('.cards').insertAdjacentHTML('afterend',
      '<p class="note" id="colmapNote">Video types are greyed out because they need <b>pycolmap</b>, which pip cannot install on this computer. Install it with <code>conda install -c conda-forge pycolmap</code>, then restart pyTo3D.</p>');
  }
  render();
})();
window.pyto3d = S;      // handy for checks in the browser console
window.pyto3dView = V;
window.pyto3dGo = (tools, step) => { S.tools = !!tools; go(step); };
