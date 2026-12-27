/**
 * View: Quantitative evaluation dashboard (Stratified 5-Fold NLU CV + 30-query Top-K benchmark).
 */
import { escapeHtml } from '../utils.js';
import { buildBenchmarkSvgChart } from '../components/charts.js';

export async function loadEvaluation(refresh) {
  const btn = document.getElementById('runEvalBtn');
  const box = document.getElementById('evalContent');
  btn.disabled = true;
  box.innerHTML =
    '<div class="section-card"><p class="quiet-note">Menjalankan Stratified 5-Fold Cross Validation dan pengujian 30 skenario query...</p></div>';

  try {
    const res = await fetch('/api/evaluate?refresh=' + (refresh ? 'true' : 'false'));
    const d = await res.json();
    const tf = d.recommender_summary.tfidf_cbf;
    const bc = d.recommender_summary.bert_cbf;
    const k = d.k;
    const mapDiff = ((bc[`map_at_${k}`] - tf[`map_at_${k}`]) * 100).toFixed(1);
    const ndcgDiff = ((bc[`ndcg_at_${k}`] - tf[`ndcg_at_${k}`]) * 100).toFixed(1);

    const perClassRows = d.nlu.per_class
      .map(
        (r) => `
      <tr>
        <td class="mono" style="font-size:12px;">${escapeHtml(r.intent)}</td>
        <td class="num-col">${(r.precision * 100).toFixed(1)}%</td>
        <td class="num-col">${(r.recall * 100).toFixed(1)}%</td>
        <td class="num-col" style="font-weight:500;">${(r.f1_score * 100).toFixed(1)}%</td>
        <td class="num-col">${r.support}</td>
      </tr>`
      )
      .join('');

    const queryRows = d.per_query
      .map((q) => {
        const better = q.bert_cbf.ap >= q.tfidf_cbf.ap;
        return `
        <tr>
          <td class="mono" style="color:var(--text-muted);">${q.id}</td>
          <td>${escapeHtml(q.query)}</td>
          <td>
            <div class="mono" style="color:var(--text-secondary);">${(q.tfidf_cbf.ap * 100).toFixed(1)}%</div>
            <div class="quiet-note">${escapeHtml(q.tfidf_cbf.top_names.join(', '))}</div>
          </td>
          <td>
            <div class="mono ${better ? 'val-win' : ''}">${(q.bert_cbf.ap * 100).toFixed(1)}%</div>
            <div class="quiet-note">${escapeHtml(q.bert_cbf.top_names.join(', '))}</div>
          </td>
        </tr>`;
      })
      .join('');

    box.innerHTML = `
      <div class="kpi-row">
        <div class="kpi-card">
          <div class="kpi-label">Akurasi NLU (5-Fold CV)</div>
          <div class="kpi-val">${(d.nlu.accuracy * 100).toFixed(2)}%</div>
          <div class="kpi-delta">${d.nlu.total_samples} sampel intent</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Macro F1-Score NLU</div>
          <div class="kpi-val">${(d.nlu.macro_f1 * 100).toFixed(2)}%</div>
          <div class="kpi-delta">P ${(d.nlu.macro_precision * 100).toFixed(1)}% · R ${(d.nlu.macro_recall * 100).toFixed(1)}%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">MAP@${k} (Hybrid BERT + CBF)</div>
          <div class="kpi-val accent">${(bc[`map_at_${k}`] * 100).toFixed(2)}%</div>
          <div class="kpi-delta pos">+${mapDiff} poin vs TF-IDF</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">NDCG@${k} (Hybrid BERT + CBF)</div>
          <div class="kpi-val">${(bc[`ndcg_at_${k}`] * 100).toFixed(2)}%</div>
          <div class="kpi-delta pos">+${ndcgDiff} poin vs TF-IDF · ${bc.avg_latency_ms} ms</div>
        </div>
      </div>

      <div class="eval-main-grid">
        <div class="section-card">
          <div class="section-head">
            <div>
              <div class="section-title">Perbandingan performa Top-${k} ranking</div>
              <div class="section-sub">Rata-rata dari ${d.total_eval_queries} skenario query uji</div>
            </div>
            <div class="chart-legend">
              <span class="legend-item"><span class="legend-swatch" style="background:#d4d4d8;"></span>Baseline TF-IDF</span>
              <span class="legend-item"><span class="legend-swatch" style="background:#c8231c;"></span>Hybrid BERT + CBF</span>
            </div>
          </div>
          <div class="chart-wrap">${buildBenchmarkSvgChart(tf, bc, k)}</div>
          <div class="table-box">
            <table class="clean-table">
              <thead>
                <tr>
                  <th>Metrik</th>
                  <th class="num-col">Baseline TF-IDF</th>
                  <th class="num-col">Hybrid BERT + CBF</th>
                  <th class="num-col">Selisih</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Precision@${k}</td>
                  <td class="num-col">${(tf[`precision_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col val-win">${(bc[`precision_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col">+${((bc[`precision_at_${k}`] - tf[`precision_at_${k}`]) * 100).toFixed(2)}</td>
                </tr>
                <tr>
                  <td>Recall@${k}</td>
                  <td class="num-col">${(tf[`recall_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col val-win">${(bc[`recall_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col">+${((bc[`recall_at_${k}`] - tf[`recall_at_${k}`]) * 100).toFixed(2)}</td>
                </tr>
                <tr>
                  <td>MAP@${k}</td>
                  <td class="num-col">${(tf[`map_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col val-win">${(bc[`map_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col">+${((bc[`map_at_${k}`] - tf[`map_at_${k}`]) * 100).toFixed(2)}</td>
                </tr>
                <tr>
                  <td>NDCG@${k}</td>
                  <td class="num-col">${(tf[`ndcg_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col val-win">${(bc[`ndcg_at_${k}`] * 100).toFixed(2)}%</td>
                  <td class="num-col">+${((bc[`ndcg_at_${k}`] - tf[`ndcg_at_${k}`]) * 100).toFixed(2)}</td>
                </tr>
                <tr>
                  <td>Rata-rata latensi</td>
                  <td class="num-col">${tf.avg_latency_ms} ms</td>
                  <td class="num-col">${bc.avg_latency_ms} ms</td>
                  <td class="num-col">+${(bc.avg_latency_ms - tf.avg_latency_ms).toFixed(2)} ms</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div class="section-card">
          <div class="section-head">
            <div>
              <div class="section-title">Kinerja per kelas intent</div>
              <div class="section-sub">${escapeHtml(d.nlu.model)}</div>
            </div>
          </div>
          <div class="table-box">
            <table class="clean-table compact">
              <thead>
                <tr>
                  <th>Intent</th>
                  <th class="num-col">P</th>
                  <th class="num-col">R</th>
                  <th class="num-col">F1</th>
                  <th class="num-col">N</th>
                </tr>
              </thead>
              <tbody>${perClassRows}</tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="section-card">
        <div class="section-head">
          <div>
            <div class="section-title">Rincian AP@${k} per skenario query</div>
            <div class="section-sub">Membandingkan tiga rekomendasi teratas dari kedua metode</div>
          </div>
        </div>
        <div class="table-box">
          <table class="clean-table">
            <thead>
              <tr>
                <th style="width:56px;">ID</th>
                <th>Query uji</th>
                <th>Baseline TF-IDF (AP@${k})</th>
                <th>Hybrid BERT + CBF (AP@${k})</th>
              </tr>
            </thead>
            <tbody>${queryRows}</tbody>
          </table>
        </div>
      </div>`;
  } catch {
    box.innerHTML =
      '<div class="state-card" role="alert"><div>Gagal memuat data evaluasi dari server.</div><button class="btn btn-secondary btn-sm" onclick="loadEvaluation(true)">Coba lagi</button></div>';
  } finally {
    btn.disabled = false;
  }
}
