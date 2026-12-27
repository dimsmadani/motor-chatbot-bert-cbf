/**
 * View: Interactive Chatbot stream, composer, quick prompts & UAT rating submission.
 */
import { appState } from '../state.js';
import { buildStarIconSvg, escapeHtml, renderMarkdownLite } from '../utils.js';
import { buildComparisonHtml, buildMotorCardsHtml, updateInspector } from '../components/cards.js';

export function appendUserMessage(text) {
  const stream = document.getElementById('chatMessages');
  const wrap = document.createElement('div');
  wrap.className = 'msg-block user';
  wrap.innerHTML = `<div class="msg-bubble-user">${escapeHtml(text)}</div>`;
  stream.appendChild(wrap);
  stream.scrollTop = stream.scrollHeight;
}

export function appendBotMessage(innerHtml, metaHtml = '') {
  const stream = document.getElementById('chatMessages');
  const wrap = document.createElement('div');
  wrap.className = 'msg-block bot';
  wrap.innerHTML =
    `<div class="msg-card-bot">${innerHtml}</div>` +
    (metaHtml ? `<div class="msg-meta">${metaHtml}</div>` : '');
  stream.appendChild(wrap);
  stream.scrollTop = stream.scrollHeight;
}

export async function sendRating(logId, rating, btnEl) {
  const parent = btnEl.parentElement;
  parent.querySelectorAll('.rate-btn').forEach((b) => b.classList.remove('selected'));
  btnEl.classList.add('selected');
  try {
    const res = await fetch('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ chat_log_id: logId, rating }),
    });
    const d = await res.json();
    document.getElementById('uatSidebarSummary').innerHTML =
      `Log UAT sesi: <span class="mono">${d.avg_rating} / 5.0</span> (${d.total_feedback} respon)`;
  } catch {
    // Non-blocking feedback logging
  }
}

export async function sendMessage(text) {
  const clean = text.trim();
  const errEl = document.getElementById('chatInputErr');
  if (!clean) {
    errEl.textContent = 'Tulis preferensi sepeda motor terlebih dahulu sebelum mengirim.';
    errEl.hidden = false;
    document.getElementById('chatInput').focus();
    return;
  }
  errEl.hidden = true;
  appendUserMessage(clean);
  const input = document.getElementById('chatInput');
  const btn = document.getElementById('sendBtn');
  input.value = '';
  btn.disabled = true;

  const stream = document.getElementById('chatMessages');
  const loadingWrap = document.createElement('div');
  loadingWrap.className = 'msg-block bot';
  loadingWrap.innerHTML =
    '<div class="msg-card-bot"><div class="quiet-note" role="status">Memproses kalimat dengan IndoBERT dan menghitung skor CBF...</div></div>';
  stream.appendChild(loadingWrap);
  stream.scrollTop = stream.scrollHeight;

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: clean, mode: appState.currentMode, top_k: 5 }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    loadingWrap.remove();
    updateInspector(data);

    let bodyHtml = `<div class="bot-prose">${renderMarkdownLite(data.reply)}</div>`;
    if (data.comparison) bodyHtml += buildComparisonHtml(data.comparison);
    if (data.recommendations && data.recommendations.length) {
      bodyHtml += buildMotorCardsHtml(data.recommendations, data.mode);
    }

    bodyHtml += `
      <div class="feedback-bar">
        <span>Penilaian kesesuaian (log UAT)</span>
        <div class="rating-group">
          ${[1, 2, 3, 4, 5]
            .map(
              (n) =>
                `<button class="rate-btn" onclick="sendRating(${data.chat_log_id}, ${n}, this)">${n}${buildStarIconSvg()}</button>`
            )
            .join('')}
        </div>
      </div>`;

    const modeName = data.mode === 'bert_cbf' ? 'Hybrid BERT + CBF' : 'Baseline TF-IDF';
    const meta =
      `<span class="mono">${escapeHtml(data.nlu.final_intent)} (${(data.nlu.confidence * 100).toFixed(0)}%)</span>` +
      `<span>${modeName}</span>` +
      `<span class="mono">${data.latency_ms} ms</span>`;
    appendBotMessage(bodyHtml, meta);
  } catch {
    loadingWrap.remove();
    appendBotMessage(
      `<div class="bot-prose" role="alert">Gagal menghubungi server API di port 8000. Pastikan server FastAPI sedang berjalan.</div><div><button class="btn btn-secondary btn-sm" onclick="sendMessage(${JSON.stringify(clean)})">Coba lagi</button></div>`
    );
  } finally {
    btn.disabled = false;
    input.focus();
  }
}

export function handleSubmit(e) {
  e.preventDefault();
  sendMessage(document.getElementById('chatInput').value);
}
