/**
 * UI Components: motorcycle recommendation cards, head-to-head comparison table, and NLU/slot inspector.
 */
import { escapeHtml, fmtRp } from '../utils.js';

export function buildMotorCardsHtml(recs, mode) {
  if (!recs || !recs.length) return '';
  const cards = recs
    .map((r, i) => {
      const m = r.motor;
      const rankNum = String(i + 1).padStart(2, '0');
      const ccVal = m.cc > 0 ? `${m.cc} cc` : 'Listrik';
      const bbmVal = m.cc > 0 ? `${m.konsumsi_bbm_kml} km/L` : 'EV';
      const pct = Math.round(r.total_score * 100);
      const reasons = (r.reasons || []).map((rs) => `<li>${escapeHtml(rs)}</li>`).join('');

      const tags = [];
      if (m.rem_abs) tags.push('ABS');
      if (m.keyless) tags.push('Keyless');
      tags.push(m.transmisi);

      const axesHtml =
        mode === 'bert_cbf'
          ? `<div class="score-axes">
               <div class="axis-row">
                 <span>BERT sem</span>
                 <div class="axis-track"><div class="axis-fill" style="width:${Math.round(r.bert_semantic_score * 100)}%"></div></div>
                 <span class="axis-val">${Math.round(r.bert_semantic_score * 100)}%</span>
               </div>
               <div class="axis-row">
                 <span>CBF fitur</span>
                 <div class="axis-track"><div class="axis-fill" style="width:${Math.round(r.cbf_feature_score * 100)}%"></div></div>
                 <span class="axis-val">${Math.round(r.cbf_feature_score * 100)}%</span>
               </div>
               <div class="axis-row">
                 <span>Constraint</span>
                 <div class="axis-track"><div class="axis-fill primary" style="width:${Math.round(r.constraint_score * 100)}%"></div></div>
                 <span class="axis-val">${Math.round(r.constraint_score * 100)}%</span>
               </div>
             </div>`
          : `<div class="score-axes">
               <div class="axis-row">
                 <span>TF-IDF cos</span>
                 <div class="axis-track"><div class="axis-fill primary" style="width:${Math.min(100, Math.round(r.total_score * 100))}%"></div></div>
                 <span class="axis-val">${(r.total_score * 100).toFixed(1)}%</span>
               </div>
             </div>`;

      return `
        <article class="spec-card ${i === 0 ? 'rank-1' : ''}">
          <div class="spec-head">
            <div>
              <div class="spec-rank">#${rankNum} · ${escapeHtml(m.merek)}</div>
              <div class="spec-name">${escapeHtml(m.nama)}</div>
            </div>
            <div class="spec-score">${pct}%</div>
          </div>
          <div class="spec-price-row">
            <div class="spec-price">${fmtRp(m.harga_otr)}</div>
            <div class="spec-type">${escapeHtml(m.tipe)}</div>
          </div>
          <div class="spec-metrics">
            <div class="spec-metric">
              <span class="spec-metric-label">Mesin</span>
              <span class="spec-metric-val">${ccVal}</span>
            </div>
            <div class="spec-metric">
              <span class="spec-metric-label">Efisiensi</span>
              <span class="spec-metric-val">${bbmVal}</span>
            </div>
            <div class="spec-metric">
              <span class="spec-metric-label">Bagasi</span>
              <span class="spec-metric-val">${m.bagasi_liter} L</span>
            </div>
          </div>
          <div class="spec-features-line">
            ${tags.map((t) => `<span class="quiet-tag">${escapeHtml(t)}</span>`).join('')}
          </div>
          ${axesHtml}
          <ul class="reason-list">${reasons}</ul>
          <div class="card-actions">
            <button class="btn btn-secondary btn-sm" onclick="sendQuick('Spesifikasi lengkap ${escapeHtml(m.nama)}')">Detail spek</button>
            <button class="btn btn-secondary btn-sm" onclick="sendQuick('Cari motor yang mirip dengan ${escapeHtml(m.nama)}')">Cari mirip</button>
          </div>
        </article>`;
    })
    .join('');

  return `<div class="rec-grid">${cards}</div>`;
}

export function buildComparisonHtml(cmp) {
  if (!cmp) return '';
  const a = cmp.motor_a;
  const b = cmp.motor_b;
  const rows = [
    ['Merek dan tipe', `${a.merek} (${a.tipe})`, `${b.merek} (${b.tipe})`],
    ['Harga OTR', fmtRp(a.harga_otr), fmtRp(b.harga_otr)],
    ['Kapasitas mesin', a.cc > 0 ? a.cc + ' cc' : 'Listrik', b.cc > 0 ? b.cc + ' cc' : 'Listrik'],
    ['Transmisi', a.transmisi, b.transmisi],
    ['Konsumsi BBM', a.cc > 0 ? a.konsumsi_bbm_kml + ' km/L' : 'EV', b.cc > 0 ? b.konsumsi_bbm_kml + ' km/L' : 'EV'],
    ['Tangki / Bagasi', `${a.kapasitas_tangki_l} L / ${a.bagasi_liter} L`, `${b.kapasitas_tangki_l} L / ${b.bagasi_liter} L`],
    ['Berat isi', `${a.berat_kg} kg`, `${b.berat_kg} kg`],
    ['ABS / Keyless', `${a.rem_abs ? 'Ya' : 'Tidak'} / ${a.keyless ? 'Ya' : 'Tidak'}`, `${b.rem_abs ? 'Ya' : 'Tidak'} / ${b.keyless ? 'Ya' : 'Tidak'}`],
    ['Fitur utama', a.fitur.join(', '), b.fitur.join(', ')],
  ];
  return `
    <div class="table-box">
      <table class="clean-table">
        <thead>
          <tr>
            <th>Parameter</th>
            <th>${escapeHtml(a.nama)}</th>
            <th>${escapeHtml(b.nama)}</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (r) =>
                `<tr><td style="color:var(--text-secondary);">${r[0]}</td><td class="num">${escapeHtml(r[1])}</td><td class="num">${escapeHtml(r[2])}</td></tr>`
            )
            .join('')}
        </tbody>
      </table>
    </div>`;
}

export function updateInspector(data) {
  const latStr = `${data.latency_ms} ms`;
  document.getElementById('inspLatency').textContent = latStr;
  document.getElementById('topbarLatency').textContent = latStr;

  const nlu = data.nlu;
  const probRows = (nlu.top_intents || [])
    .map(
      (item) => `
    <div class="prob-row">
      <div class="prob-head">
        <span class="mono">${escapeHtml(item.intent)}</span>
        <span class="mono">${(item.confidence * 100).toFixed(1)}%</span>
      </div>
      <div class="prob-track"><div class="prob-fill" style="width:${Math.round(item.confidence * 100)}%"></div></div>
    </div>`
    )
    .join('');

  const guardNote =
    nlu.raw_intent !== nlu.final_intent
      ? `<div class="quiet-note" style="margin-top:6px;">Penyelarasan slot: ${escapeHtml(nlu.raw_intent)} → ${escapeHtml(nlu.final_intent)}</div>`
      : '';

  document.getElementById('inspIntent').innerHTML = `
    <div class="intent-readout">
      <span class="intent-name">${escapeHtml(nlu.final_intent)}</span>
      <span class="intent-conf">${(nlu.confidence * 100).toFixed(1)}%</span>
    </div>
    ${guardNote}
    <div class="prob-list">${probRows}</div>`;

  const s = data.slots || {};
  const rows = [];
  if (s.tipe && s.tipe.length) rows.push(['Tipe', s.tipe.join(', ')]);
  if (s.merek && s.merek.length) rows.push(['Merek', s.merek.join(', ')]);
  if (s.budget_min) rows.push(['Budget min', fmtRp(s.budget_min)]);
  if (s.budget_max) rows.push(['Budget maks', fmtRp(s.budget_max)]);
  if (s.cc_min || s.cc_max) rows.push(['Kapasitas', `${s.cc_min || 0}–${s.cc_max || '∞'} cc`]);
  if (s.want_abs) rows.push(['Rem ABS', 'Diinginkan']);
  if (s.want_keyless) rows.push(['Keyless', 'Diinginkan']);
  if (s.want_kopling) rows.push(['Transmisi', 'Manual kopling']);
  if (s.kebutuhan && s.kebutuhan.length) rows.push(['Kebutuhan', s.kebutuhan.join(', ')]);
  if (s.mentioned_motors && s.mentioned_motors.length) {
    rows.push(['Model', s.mentioned_motors.map((x) => x.nama).join(', ')]);
  }

  document.getElementById('inspSlots').innerHTML = rows.length
    ? `<div class="slot-table">${rows
        .map(
          (r) =>
            `<div class="slot-row"><span class="slot-key">${escapeHtml(r[0])}</span><span class="slot-val num">${escapeHtml(r[1])}</span></div>`
        )
        .join('')}</div>`
    : '<div class="quiet-note">Tidak ada slot eksplisit; pencarian menggunakan kesamaan semantik penuh.</div>';
}
