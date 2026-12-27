/**
 * SVG grouped bar chart comparing Baseline TF-IDF vs. Hybrid IndoBERT + CBF metrics.
 */
export function buildBenchmarkSvgChart(tf, bc, k) {
  const series = [
    { label: `Precision@${k}`, base: tf[`precision_at_${k}`] * 100, hybrid: bc[`precision_at_${k}`] * 100 },
    { label: `Recall@${k}`, base: tf[`recall_at_${k}`] * 100, hybrid: bc[`recall_at_${k}`] * 100 },
    { label: `MAP@${k}`, base: tf[`map_at_${k}`] * 100, hybrid: bc[`map_at_${k}`] * 100 },
    { label: `NDCG@${k}`, base: tf[`ndcg_at_${k}`] * 100, hybrid: bc[`ndcg_at_${k}`] * 100 },
  ];

  const W = 640;
  const H = 280;
  const padL = 44;
  const padR = 20;
  const padT = 24;
  const padB = 40;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const ticks = [0, 25, 50, 75, 100];

  const gridLines = ticks
    .map((t) => {
      const y = padT + plotH - (t / 100) * plotH;
      return `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(23,23,23,0.08)" stroke-width="1" />
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#737373" font-family="IBM Plex Mono, monospace" font-size="11">${t}%</text>`;
    })
    .join('');

  const groupW = plotW / series.length;
  const barW = 34;
  const barGap = 8;

  const bars = series
    .map((s, idx) => {
      const cx = padL + groupW * idx + groupW / 2;
      const hBase = (s.base / 100) * plotH;
      const hHyb = (s.hybrid / 100) * plotH;
      const yBase = padT + plotH - hBase;
      const yHyb = padT + plotH - hHyb;
      const xBase = cx - barW - barGap / 2;
      const xHyb = cx + barGap / 2;

      return `
        <rect x="${xBase}" y="${yBase}" width="${barW}" height="${hBase}" rx="4" fill="#d4d4d8" />
        <text x="${xBase + barW / 2}" y="${yBase - 6}" text-anchor="middle" fill="#525252" font-family="IBM Plex Mono, monospace" font-size="11">${s.base.toFixed(1)}</text>
        <rect x="${xHyb}" y="${yHyb}" width="${barW}" height="${hHyb}" rx="4" fill="#c8231c" />
        <text x="${xHyb + barW / 2}" y="${yHyb - 6}" text-anchor="middle" fill="#c8231c" font-family="IBM Plex Mono, monospace" font-size="11" font-weight="500">${s.hybrid.toFixed(1)}</text>
        <text x="${cx}" y="${H - 14}" text-anchor="middle" fill="#171717" font-family="IBM Plex Sans, sans-serif" font-size="12" font-weight="500">${s.label}</text>`;
    })
    .join('');

  return `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="280" role="img" aria-label="Perbandingan metrik Baseline TF-IDF dan Hybrid BERT + CBF">
      ${gridLines}
      ${bars}
    </svg>`;
}
