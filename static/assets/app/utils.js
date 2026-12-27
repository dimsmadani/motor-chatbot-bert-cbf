/**
 * Shared formatting, HTML escaping, markdown-lite, and view metadata utilities.
 */
export const VIEW_META = {
  chat: {
    title: 'Percakapan rekomendasi',
    context: 'Preferensi motor berbasis IndoBERT & CBF',
  },
  catalog: {
    title: 'Katalog sepeda motor',
    context: '200 varian spesifikasi pasar Indonesia',
  },
  eval: {
    title: 'Evaluasi model',
    context: 'Benchmark NLU IndoBERT dan Top-5 CBF',
  },
};

export function fmtRp(num) {
  return 'Rp ' + Number(num).toLocaleString('id-ID');
}

export function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (m) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;',
  }[m]));
}

export function renderMarkdownLite(text) {
  return escapeHtml(text)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '$1');
}

export function buildStarIconSvg() {
  return `<svg class="ico" viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>`;
}
