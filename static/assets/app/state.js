/**
 * Centralized UI state for MotoRec workbench.
 */
export const appState = {
  currentMode: 'bert_cbf',
  evalLoaded: false,
  catalogLoaded: false,
};

export function setMode(mode) {
  appState.currentMode = mode;
  document.getElementById('modeBert').classList.toggle('active', mode === 'bert_cbf');
  document.getElementById('modeTfidf').classList.toggle('active', mode === 'tfidf_cbf');
  document.getElementById('topbarModeLabel').textContent =
    mode === 'bert_cbf' ? 'Hybrid BERT + CBF' : 'Baseline TF-IDF';
  document.getElementById('inspFormula').textContent =
    mode === 'bert_cbf'
      ? 'Skor total menggabungkan kemiripan semantik IndoBERT (25%), kecocokan fitur CBF (30%), dan kepatuhan constraint harga/CC/tipe (45%).'
      : 'Baseline menghitung Cosine Similarity TF-IDF teks murni tanpa representasi IndoBERT dan tanpa filter constraint angka.';
}
