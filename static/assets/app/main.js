/**
 * MotoRec Workbench Entrypoint: navigation, sidebar drawer, engine health check & view bootstrapping.
 */
import { appState, setMode } from './state.js';
import { escapeHtml, VIEW_META } from './utils.js';
import { appendBotMessage, handleSubmit, sendMessage, sendRating } from './views/chat.js';
import { loadCatalog, resetCatalogFilters } from './views/catalog.js';
import { loadEvaluation } from './views/evaluation.js';

function toggleSidebar() {
  const sb = document.getElementById('sidebar');
  const open = sb.classList.toggle('open');
  document.getElementById('sidebarBackdrop').classList.toggle('open', open);
  const btn = document.getElementById('mobileMenuBtn');
  if (btn) btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}

function closeSidebar() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('sidebarBackdrop').classList.remove('open');
  const btn = document.getElementById('mobileMenuBtn');
  if (btn) btn.setAttribute('aria-expanded', 'false');
}

function switchView(viewId) {
  document.querySelectorAll('.view-panel').forEach((p) => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach((b) => b.classList.remove('active'));
  document.getElementById('view-' + viewId).classList.add('active');
  document.getElementById('nav-' + viewId).classList.add('active');
  document.getElementById('topbarTitle').textContent = VIEW_META[viewId].title;
  document.getElementById('topbarContext').textContent = VIEW_META[viewId].context;
  closeSidebar();

  if (viewId === 'catalog' && !appState.catalogLoaded) {
    loadCatalog();
    appState.catalogLoaded = true;
  }
  if (viewId === 'eval' && !appState.evalLoaded) {
    loadEvaluation(false);
    appState.evalLoaded = true;
  }
}

function sendQuick(text) {
  if (!document.getElementById('view-chat').classList.contains('active')) {
    switchView('chat');
  }
  sendMessage(text);
}

async function checkHealth() {
  try {
    const res = await fetch('/api/health');
    const d = await res.json();
    const ok = d.backend_mode === 'indobert';
    document.getElementById('navMotorCount').textContent = d.total_motors;
    document.getElementById('engineStatusTitle').innerHTML = ok
      ? '<span class="live-dot"></span><span>IndoBERT aktif</span>'
      : '<span class="live-dot warn"></span><span>Mode fallback</span>';
    document.getElementById('engineModelMeta').innerHTML = ok
      ? `${escapeHtml(d.model_name)}<br/>Device: ${escapeHtml(d.device.toUpperCase())}`
      : 'TF-IDF fallback encoder';
  } catch {
    document.getElementById('engineStatusTitle').innerHTML =
      '<span class="live-dot warn"></span><span>Server terputus</span>';
    document.getElementById('engineModelMeta').textContent = 'Jalankan uvicorn di port 8000';
  }
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeSidebar();
});

// Expose handlers referenced by HTML template controls
Object.assign(window, {
  toggleSidebar,
  closeSidebar,
  switchView,
  setMode,
  handleSubmit,
  sendMessage,
  sendQuick,
  sendRating,
  loadCatalog,
  resetCatalogFilters,
  loadEvaluation,
});

checkHealth();
appendBotMessage(
  '<div class="bot-prose">Asisten pencarian sepeda motor aktif menggunakan <strong>IndoBERT</strong> dan <strong>Content-Based Filtering</strong>. Sebutkan kriteria seperti tipe kendaraan, batas budget OTR, kapasitas mesin, atau kebutuhan harian, atau pilih salah satu contoh di bawah.</div>'
);
