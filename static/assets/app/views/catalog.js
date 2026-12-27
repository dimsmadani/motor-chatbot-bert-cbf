/**
 * View: Searchable and filterable 200-motorcycle catalog explorer.
 */
import { escapeHtml, fmtRp } from '../utils.js';

export function resetCatalogFilters() {
  document.getElementById('catSearch').value = '';
  document.getElementById('catTipe').value = 'Semua';
  document.getElementById('catMerek').value = 'Semua';
  loadCatalog();
}

export async function loadCatalog() {
  const grid = document.getElementById('catalogGrid');
  const q = document.getElementById('catSearch').value;
  const tipe = document.getElementById('catTipe').value;
  const merek = document.getElementById('catMerek').value;
  const params = new URLSearchParams();
  if (q) params.set('q', q);
  if (tipe !== 'Semua') params.set('tipe', tipe);
  if (merek !== 'Semua') params.set('merek', merek);

  grid.innerHTML = '<div class="state-card" role="status">Memuat katalog sepeda motor...</div>';
  try {
    const res = await fetch('/api/motors?' + params.toString());
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    document.getElementById('catCountInfo').textContent = `${data.total} unit`;
    if (!data.motors.length) {
      grid.innerHTML = `
        <div class="state-card" role="status">
          <div>Tidak ada sepeda motor yang cocok dengan kriteria pencarian tersebut.</div>
          <button class="btn btn-secondary btn-sm" onclick="resetCatalogFilters()">Reset filter</button>
        </div>`;
      return;
    }
    grid.innerHTML = data.motors
      .map((m) => {
        const tags = [];
        if (m.rem_abs) tags.push('ABS');
        if (m.keyless) tags.push('Keyless');
        tags.push(m.transmisi);
        return `
          <article class="spec-card" style="background: var(--bg-card);">
            <div class="spec-head">
              <div>
                <div class="spec-rank">${escapeHtml(m.merek)} · ${escapeHtml(m.tipe)}</div>
                <div class="spec-name">${escapeHtml(m.nama)}</div>
              </div>
              <div class="spec-price" style="font-size:14px;">${fmtRp(m.harga_otr)}</div>
            </div>
            <div class="spec-metrics">
              <div class="spec-metric">
                <span class="spec-metric-label">Mesin</span>
                <span class="spec-metric-val">${m.cc > 0 ? m.cc + ' cc' : 'Listrik'}</span>
              </div>
              <div class="spec-metric">
                <span class="spec-metric-label">Efisiensi</span>
                <span class="spec-metric-val">${m.cc > 0 ? m.konsumsi_bbm_kml + ' km/L' : 'EV'}</span>
              </div>
              <div class="spec-metric">
                <span class="spec-metric-label">Bagasi</span>
                <span class="spec-metric-val">${m.bagasi_liter} L</span>
              </div>
            </div>
            <div class="spec-features-line">
              ${tags.map((t) => `<span class="quiet-tag">${escapeHtml(t)}</span>`).join('')}
            </div>
            <p class="catalog-desc">${escapeHtml(m.deskripsi)}</p>
            <div class="card-actions">
              <button class="btn btn-secondary btn-sm" onclick="sendQuick('Spesifikasi lengkap ${escapeHtml(m.nama)}')">Detail spek</button>
              <button class="btn btn-secondary btn-sm" onclick="sendQuick('Cari motor yang mirip dengan ${escapeHtml(m.nama)}')">Cari mirip</button>
            </div>
          </article>`;
      })
      .join('');
  } catch {
    grid.innerHTML = `
      <div class="state-card" role="alert">
        <div>Gagal memuat data katalog sepeda motor dari server.</div>
        <button class="btn btn-secondary btn-sm" onclick="loadCatalog()">Coba lagi</button>
      </div>`;
  }
}
