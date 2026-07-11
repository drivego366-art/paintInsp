/* ═══════════════════════════════════════════════════════════
   PaintInsp AI — Dashboard Application Logic
   ═══════════════════════════════════════════════════════════ */

'use strict';

const API_BASE = window.location.origin;

// ── Defect catalogue (mirrors configs/default.yaml) ────────
const DEFECT_CATALOGUE = [
  { id:0,  name:'scratch',             display:'Scratch',                color:[220,50,50],   sw:3.0, desc:'Linear surface scratch from handling or transport' },
  { id:1,  name:'orange_peel',         display:'Orange Peel',            color:[255,140,0],   sw:2.0, desc:'Textured surface resembling orange skin' },
  { id:2,  name:'blister',             display:'Blister',                color:[0,200,200],   sw:4.0, desc:'Bubble-like swelling from moisture entrapment' },
  { id:3,  name:'pinhole',             display:'Pinhole',                color:[200,50,200],  sw:2.5, desc:'Tiny holes through the paint film' },
  { id:4,  name:'fish_eye',            display:'Fish Eye',               color:[255,80,150],  sw:3.0, desc:'Circular craters from silicone contamination' },
  { id:5,  name:'dust_nib',            display:'Dust Nib',               color:[160,160,50],  sw:1.5, desc:'Embedded dust or particulate in paint film' },
  { id:6,  name:'run',                 display:'Run',                    color:[50,120,255],  sw:3.5, desc:'Vertical flow marks from excess paint' },
  { id:7,  name:'sag',                 display:'Sag',                    color:[100,50,255],  sw:3.0, desc:'Drooping of wet paint film' },
  { id:8,  name:'crack',               display:'Crack',                  color:[50,50,180],   sw:5.0, desc:'Fracture lines through paint layers' },
  { id:9,  name:'chip',                display:'Paint Chip',             color:[180,50,50],   sw:4.0, desc:'Loss of paint film from impact' },
  { id:10, name:'peeling',             display:'Peeling',                color:[255,160,0],   sw:5.0, desc:'Separation and lifting of paint layers' },
  { id:11, name:'delamination',        display:'Delamination',           color:[220,0,120],   sw:5.0, desc:'Separation between paint layers' },
  { id:12, name:'dry_spray',           display:'Dry Spray',              color:[180,130,70],  sw:2.0, desc:'Rough powdery surface from overly dry spray' },
  { id:13, name:'overspray',           display:'Overspray',              color:[70,180,130],  sw:1.5, desc:'Paint deposited beyond intended boundaries' },
  { id:14, name:'uneven_spray',        display:'Uneven Spray',           color:[160,110,220], sw:2.0, desc:'Non-uniform paint film thickness' },
  { id:15, name:'uneven_gloss',        display:'Uneven Gloss',           color:[220,190,60],  sw:2.0, desc:'Inconsistent gloss level across surface' },
  { id:16, name:'mottling',            display:'Mottling',               color:[110,210,160], sw:2.5, desc:'Non-uniform color in metallic finishes' },
  { id:17, name:'cloudiness',          display:'Cloudiness',             color:[190,190,190], sw:2.0, desc:'Hazy or milky appearance in paint film' },
  { id:18, name:'solvent_pop',         display:'Solvent Pop',            color:[255,110,110], sw:3.5, desc:'Craters from trapped solvent escaping' },
  { id:19, name:'dirt',                display:'Dirt',                   color:[120,100,70],  sw:2.0, desc:'Contamination embedded in paint film' },
  { id:20, name:'contamination',       display:'Contamination',          color:[70,120,100],  sw:3.0, desc:'Foreign material on paint surface' },
  { id:21, name:'burn_through',        display:'Burn Through',           color:[50,50,100],   sw:5.0, desc:'Paint damage from excessive polishing heat' },
  { id:22, name:'sink_mark',           display:'Sink Mark',              color:[100,60,20],   sw:3.0, desc:'Surface depression from substrate shrinkage' },
  { id:23, name:'paint_bubble',        display:'Paint Bubble',           color:[0,210,255],   sw:3.5, desc:'Air bubble trapped beneath paint film' },
  { id:24, name:'wrinkle',             display:'Wrinkle',                color:[200,0,200],   sw:3.0, desc:'Crinkled surface from premature drying' },
  { id:25, name:'water_spot',          display:'Water Spot',             color:[110,210,255], sw:2.0, desc:'Mineral deposits from water evaporation' },
  { id:26, name:'corrosion_under_paint',display:'Corrosion Under Paint', color:[30,120,30],   sw:5.0, desc:'Rust beneath paint film' },
];

const SEV_LABELS = { 1:'Minimal', 2:'Low', 3:'Medium', 4:'High', 5:'Critical' };

// ── State ────────────────────────────────────────────────────
let currentTab = 'inspect';
let passFailChart = null;
let freqChart = null;
let historyOffset = 0;
const PAGE_SIZE = 20;

// ── DOM ready ────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initClock();
  initNav();
  initDropzone();
  initInspect();
  initDefectAtlas();
  initSettings();
  checkAPIHealth();
  loadHistory();
  loadAnalytics(7);
});

// ── Clock ────────────────────────────────────────────────────
function initClock() {
  const el = document.getElementById('clock');
  const update = () => {
    const now = new Date();
    el.textContent = now.toLocaleTimeString('en-US', { hour12: false });
  };
  update();
  setInterval(update, 1000);
}

// ── Navigation ───────────────────────────────────────────────
function initNav() {
  document.querySelectorAll('.nav-item').forEach(btn => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.tab;
      switchTab(tab);
    });
  });
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.nav-item').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.tab-content').forEach(s => s.classList.toggle('active', s.id === `tab-${tab}`));
  document.getElementById('breadcrumb').textContent = {
    inspect: 'Inspect Panel',
    analytics: 'Production Analytics',
    history: 'Inspection History',
    defects: 'Defect Atlas',
  }[tab] || tab;

  if (tab === 'analytics') loadAnalytics(7);
  if (tab === 'history')   loadHistory();
}

// ── API Health ───────────────────────────────────────────────
async function checkAPIHealth() {
  const dot = document.getElementById('status-dot');
  const txt = document.getElementById('status-text');
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      const data = await res.json();
      dot.classList.add('online');
      txt.textContent = `API v${data.version}`;
    } else {
      throw new Error('not ok');
    }
  } catch {
    dot.classList.remove('online');
    dot.classList.add('offline');
    txt.textContent = 'API offline';
  }
}

// ── Dropzone ─────────────────────────────────────────────────
let selectedFile = null;

function initDropzone() {
  const zone = document.getElementById('dropzone');
  const input = document.getElementById('file-input');
  const btn = document.getElementById('inspect-btn');
  const preview = document.getElementById('upload-preview');
  const previewImg = document.getElementById('preview-img');
  const previewName = document.getElementById('preview-name');
  const previewSize = document.getElementById('preview-size');

  zone.addEventListener('click', () => input.click());

  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
  });

  input.addEventListener('change', () => { if (input.files[0]) setFile(input.files[0]); });

  function setFile(file) {
    if (!file.type.startsWith('image/')) { toast('Please select an image file.', 'error'); return; }
    selectedFile = file;
    btn.disabled = false;

    // Show preview
    const reader = new FileReader();
    reader.onload = e => { previewImg.src = e.target.result; };
    reader.readAsDataURL(file);
    previewName.textContent = file.name;
    previewSize.textContent = formatBytes(file.size);
    preview.style.display = 'block';

    zone.style.display = 'none';
  }
}

// ── Inspect ──────────────────────────────────────────────────
function initInspect() {
  document.getElementById('inspect-btn').addEventListener('click', runInspection);
}

async function runInspection() {
  if (!selectedFile) return;

  showSpinner(true);
  hideResults();

  const panelId = document.getElementById('panel-id-input').value.trim() || null;
  const operator = document.getElementById('operator-input').value.trim() || null;
  const engine = 'gemini';
  const apiKey = localStorage.getItem('gemini_api_key') || '';

  if (!apiKey) {
    showSpinner(false);
    toast('Gemini API Key is required. Please set it in the Settings.', 'error');
    document.getElementById('settings-modal').style.display = 'flex';
    return;
  }

  const fd = new FormData();
  fd.append('file', selectedFile);
  if (panelId) fd.append('panel_id', panelId);
  if (operator) fd.append('operator', operator);
  fd.append('engine_type', engine);
  fd.append('include_annotated', 'true');

  try {
    const res = await fetch(`${API_BASE}/inspect/`, {
      method: 'POST',
      body: fd,
      headers: {
        'X-Gemini-API-Key': apiKey
      }
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    showResults(data);
    toast(`Inspection complete — ${data.decision}`, data.decision === 'PASS' ? 'success' : 'error');
  } catch (err) {
    toast(`Inspection failed: ${err.message}`, 'error');
  } finally {
    showSpinner(false);
  }
}

function showSpinner(show) {
  document.getElementById('spinner-wrap').style.display = show ? 'flex' : 'none';
}

function hideResults() {
  document.getElementById('results-empty').style.display = 'flex';
  document.getElementById('results-image-content').style.display = 'none';
  document.getElementById('ai-summary-banner').style.display = 'none';
  document.getElementById('results-sidebar').style.display = 'none';
}

function showResults(data) {
  document.getElementById('results-empty').style.display = 'none';
  document.getElementById('results-image-content').style.display = 'block';

  // AI Summary
  const summaryBanner = document.getElementById('ai-summary-banner');
  const summaryText = document.getElementById('ai-summary-text');
  summaryText.textContent = data.ai_summary || 'Coating meets all standards.';
  summaryBanner.style.display = 'flex';

  // Sidebar
  document.getElementById('results-sidebar').style.display = 'flex';

  // Verdict
  const verdictCard = document.getElementById('verdict-card');
  const verdictValue = document.getElementById('verdict-value');
  verdictValue.textContent = data.decision;
  if (data.decision === 'PASS') {
    verdictCard.className = 'card verdict-card pass';
  } else {
    verdictCard.className = 'card verdict-card fail';
  }

  // Quality Score
  const scoreValue = document.getElementById('score-value');
  const scoreSubtitle = document.getElementById('score-subtitle');
  scoreValue.innerHTML = `${data.quality_score}<span class="score-total">/100</span>`;
  if (data.quality_score >= 70) {
    scoreSubtitle.textContent = `Quality score ${data.quality_score} meets standard threshold 70`;
    scoreSubtitle.style.color = 'var(--green)';
  } else {
    scoreSubtitle.textContent = `Quality score ${data.quality_score} below threshold 70`;
    scoreSubtitle.style.color = 'var(--red)';
  }
  document.getElementById('score-cost').textContent = `₹${data.estimated_repair_cost.toFixed(2)}`;

  // Defects Count Tag
  const countTag = document.getElementById('defects-count-tag');
  countTag.textContent = `${data.defect_count} ${data.defect_count === 1 ? 'anomaly' : 'anomalies'}`;

  // Defects List
  const listEl = document.getElementById('defects-list');
  listEl.innerHTML = '';
  if (data.defects && data.defects.length > 0) {
    data.defects.forEach((d, i) => {
      const color = defectColor(d.defect_class);
      const isMajor = d.severity_score >= 4.0;
      const badgeText = isMajor ? 'MAJOR' : 'MINOR';
      const badgeClass = isMajor ? 'major' : 'minor';
      
      const item = document.createElement('div');
      item.className = 'defect-item';
      item.innerHTML = `
        <div class="defect-item-header">
          <span class="defect-item-icon">⚠</span>
          <span class="defect-item-title">${d.display_name.toUpperCase()}</span>
          <span class="defect-item-badge ${badgeClass}">${badgeText}</span>
          <span class="defect-item-index">#${String(i + 1).padStart(2, '0')}</span>
        </div>
        <div class="defect-item-desc">${getDefectDescription(d.defect_class)}</div>
        <div class="defect-item-details">
          <span>AREA <span>${d.area_mm2 != null ? d.area_mm2.toFixed(1) : '—'} mm²</span></span>
          <span>LEN <span>${d.length_mm != null ? d.length_mm.toFixed(1) : '—'} mm</span></span>
          <span>CONF <span>${(d.confidence * 100).toFixed(0)}%</span></span>
        </div>
      `;
      listEl.appendChild(item);
    });
  } else {
    listEl.innerHTML = '<div style="color:var(--text-muted);font-size:12px;padding:12px;text-align:center;">No paint defects detected.</div>';
  }

  // Violations
  const vCard = document.getElementById('violations-card');
  const vList = document.getElementById('violations-list');
  if (data.rule_violations && data.rule_violations.length > 0) {
    vList.innerHTML = data.rule_violations.map(v => `<li>⚠ ${escHtml(v)}</li>`).join('');
    vCard.style.display = 'block';
  } else {
    vCard.style.display = 'none';
  }

  // Annotated Image
  if (data.annotated_image_base64) {
    document.getElementById('annotated-img').src = data.annotated_image_base64;
    document.querySelector('.annotated-wrap').style.display = 'block';
  } else {
    document.querySelector('.annotated-wrap').style.display = 'none';
  }

  // Timing
  document.getElementById('timing-bar').innerHTML =
    `Pre-process: ${data.preprocessing_time_ms.toFixed(1)}ms &nbsp;|&nbsp; ` +
    `Inference: ${data.inference_time_ms.toFixed(1)}ms &nbsp;|&nbsp; ` +
    `Total: ${data.total_time_ms.toFixed(1)}ms`;
}

function getDefectDescription(name) {
  const d = DEFECT_CATALOGUE.find(d => d.name === name);
  return d ? d.desc : 'Surface deviation from standard paint coating uniform specification.';
}

// ── Analytics ────────────────────────────────────────────────
function initPeriodBtns() {
  document.querySelectorAll('.period-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.period-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      loadAnalytics(parseInt(btn.dataset.days));
    });
  });
}

document.addEventListener('DOMContentLoaded', initPeriodBtns);

async function loadAnalytics(days) {
  try {
    const res = await fetch(`${API_BASE}/statistics/?days=${days}`);
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById('kpi-total').textContent = data.total_inspections ?? '—';
    document.getElementById('kpi-pass-rate').textContent =
      data.pass_rate != null ? `${data.pass_rate.toFixed(1)}%` : '—';
    document.getElementById('kpi-fail').textContent = data.failed ?? '—';
    document.getElementById('kpi-cost').textContent =
      data.avg_repair_cost != null ? `₹${data.avg_repair_cost.toFixed(2)}` : '—';

    renderPassFailChart(data.passed ?? 0, data.failed ?? 0);
    renderFreqChart(data.defect_frequency ?? {});
  } catch {
    // API offline — show placeholders
  }
}

function renderPassFailChart(passed, failed) {
  const ctx = document.getElementById('pass-fail-chart').getContext('2d');
  if (passFailChart) passFailChart.destroy();
  passFailChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Pass', 'Fail'],
      datasets: [{
        data: [passed, failed],
        backgroundColor: ['rgba(0,230,118,.7)', 'rgba(255,23,68,.7)'],
        borderColor: ['#00e676', '#ff1744'],
        borderWidth: 1.5,
        hoverOffset: 6,
      }]
    },
    options: {
      responsive: true,
      cutout: '70%',
      plugins: {
        legend: {
          labels: { color: '#7986cb', font: { size: 12, family: 'Inter' }, padding: 16 }
        }
      }
    }
  });
}

function renderFreqChart(freq) {
  const ctx = document.getElementById('defect-freq-chart').getContext('2d');
  if (freqChart) freqChart.destroy();

  const entries = Object.entries(freq).slice(0, 10);
  const labels = entries.map(([k]) => k.replace(/_/g, ' '));
  const values = entries.map(([, v]) => v);
  const colors = entries.map(([k]) => defectColor(k));

  freqChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Count',
        data: values,
        backgroundColor: colors.map(c => c + '99'),
        borderColor: colors,
        borderWidth: 1.5,
        borderRadius: 4,
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: '#7986cb' }, grid: { color: 'rgba(255,255,255,.04)' } },
        y: { ticks: { color: '#7986cb', font: { size: 10 } }, grid: { display: false } },
      }
    }
  });
}

// ── History ──────────────────────────────────────────────────
async function loadHistory(offset = 0) {
  const decision = document.getElementById('filter-decision').value || '';
  historyOffset = offset;

  try {
    const params = new URLSearchParams({ limit: PAGE_SIZE, offset, ...(decision && { decision }) });
    const res = await fetch(`${API_BASE}/statistics/inspections?${params}`);
    if (!res.ok) return;
    const data = await res.json();
    renderHistory(data.records, data.total);
  } catch {
    document.getElementById('history-tbody').innerHTML = '';
    document.getElementById('history-empty').style.display = 'block';
  }
}

function renderHistory(records, total) {
  const tbody = document.getElementById('history-tbody');
  const empty = document.getElementById('history-empty');

  tbody.innerHTML = '';
  empty.style.display = records.length === 0 ? 'block' : 'none';

  records.forEach(r => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td>${escHtml(r.panel_id || '—')}</td>
      <td><span class="badge badge-${r.decision.toLowerCase()}">${r.decision}</span></td>
      <td><span class="badge badge-${r.grade.toLowerCase()}">${r.grade}</span></td>
      <td>${r.defect_count}</td>
      <td>${r.severity.toFixed(2)}</td>
      <td>₹${r.repair_cost.toFixed(2)}</td>
      <td>${timeAgo(r.created_at)}</td>
    `;
    tbody.appendChild(tr);
  });

  renderPagination(total);
}

function renderPagination(total) {
  const el = document.getElementById('pagination');
  const pages = Math.ceil(total / PAGE_SIZE);
  const current = Math.floor(historyOffset / PAGE_SIZE);
  if (pages <= 1) { el.innerHTML = ''; return; }

  let html = '';
  for (let i = 0; i < pages; i++) {
    html += `<button class="page-btn ${i === current ? 'active' : ''}" onclick="loadHistory(${i * PAGE_SIZE})">${i + 1}</button>`;
  }
  el.innerHTML = html;
}

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('filter-decision').addEventListener('change', () => loadHistory(0));
  document.getElementById('refresh-history-btn').addEventListener('click', () => loadHistory(0));
});

// ── Defect Atlas ─────────────────────────────────────────────
function initDefectAtlas() {
  const container = document.getElementById('defect-atlas');
  DEFECT_CATALOGUE.forEach(d => {
    const color = `rgb(${d.color.join(',')})`;
    const sevPct = (d.sw / 5) * 100;
    const sevLabel = SEV_LABELS[Math.ceil(d.sw)] || 'Medium';
    const sevColor = d.sw >= 5 ? '#ff1744' : d.sw >= 4 ? '#ff6d00' : d.sw >= 3 ? '#ffc107' : '#00e676';

    const card = document.createElement('div');
    card.className = 'defect-atlas-card';
    card.innerHTML = `
      <div class="atlas-id">ID ${String(d.id).padStart(2,'0')} · ${d.name}</div>
      <div class="atlas-name">
        <span class="atlas-color-dot" style="background:${color};box-shadow:0 0 6px ${color}66"></span>
        ${escHtml(d.display)}
      </div>
      <div class="atlas-desc">${escHtml(d.desc)}</div>
      <div class="atlas-severity">
        <span>${sevLabel}</span>
        <div class="severity-bar-wrap">
          <div class="severity-bar-fill" style="width:${sevPct}%;background:${sevColor}"></div>
        </div>
        <span>${d.sw}/5</span>
      </div>
    `;
    container.appendChild(card);
  });
}

// ── Settings ──────────────────────────────────────────────────
function initSettings() {
  const modal = document.getElementById('settings-modal');
  const btn = document.getElementById('settings-btn');
  const closeBtn = document.getElementById('settings-close-btn');
  const cancelBtn = document.getElementById('settings-cancel-btn');
  const saveBtn = document.getElementById('settings-save-btn');
  const input = document.getElementById('api-key-input');

  btn.addEventListener('click', () => {
    input.value = localStorage.getItem('gemini_api_key') || '';
    modal.style.display = 'flex';
  });

  const close = () => { modal.style.display = 'none'; };
  closeBtn.addEventListener('click', close);
  cancelBtn.addEventListener('click', close);

  saveBtn.addEventListener('click', () => {
    localStorage.setItem('gemini_api_key', input.value.trim());
    toast('Settings saved successfully.', 'success');
    close();
  });
}

// ── Toast ─────────────────────────────────────────────────────
function toast(msg, type = 'info', duration = 4000) {
  const container = document.getElementById('toast-container');
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  const icon = type === 'success' ? '✓' : type === 'error' ? '✗' : 'ℹ';
  el.innerHTML = `<span>${icon}</span><span>${escHtml(msg)}</span>`;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateX(24px)';
    el.style.transition = 'all .3s';
    setTimeout(() => el.remove(), 350);
  }, duration);
}

// ── Helpers ───────────────────────────────────────────────────
function defectColor(name) {
  const d = DEFECT_CATALOGUE.find(d => d.name === name);
  if (d) return `rgb(${d.color.join(',')})`;
  const h = [...name].reduce((a, c) => a + c.charCodeAt(0), 0) % 360;
  return `hsl(${h},70%,60%)`;
}

function formatBytes(b) {
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / 1024 / 1024).toFixed(1)} MB`;
}

function timeAgo(isoStr) {
  const diff = (Date.now() - new Date(isoStr).getTime()) / 1000;
  if (diff < 60) return `${Math.floor(diff)}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return new Date(isoStr).toLocaleDateString();
}

function escHtml(str) {
  const d = document.createElement('div');
  d.textContent = str;
  return d.innerHTML;
}
