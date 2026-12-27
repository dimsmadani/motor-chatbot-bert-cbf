r"""
Skrip Rekap Otomatis Bahan BAB V Skripsi MotoRec:
  1. Ekspor log chat SQLite (`data/chatbot_logs.db`) -> `bahan_skripsi/ekspor_log_chat_untuk_testset.csv`
     dan hitung otomatis Akurasi + Macro F1 Hold-Out Test Set setelah kolom `label_aktual_manual` diisi.
  2. Hitung otomatis skor UAT (Skala Likert 1-5) & skor SUS (0-100, Grade A-F)
     dari `bahan_skripsi/template_uat_sus_30_responden.csv`.
  3. Hitung otomatis tingkat kesepakatan antar-penilai (Observed Agreement & Cohen's Kappa)
     dari `bahan_skripsi/template_anotasi_2_orang.csv`.

Cara pakai:
  .\.venv\Scripts\python.exe scripts\rekap_skripsi_otomatis.py
  .\.venv\Scripts\python.exe scripts\rekap_skripsi_otomatis.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
BAHAN_DIR = BASE_DIR / "bahan_skripsi" / "2_HARUS_DIISI_SENDIRI"
DB_PATH = DATA_DIR / "chatbot_logs.db"

UAT_CSV = BAHAN_DIR / "template_uat_sus_30_responden.csv"
ANOT_CSV = BAHAN_DIR / "template_anotasi_2_orang.csv"
TESTSET_CSV = BAHAN_DIR / "ekspor_log_chat_untuk_testset.csv"
REKAP_MD = BAHAN_DIR / "HASIL_REKAP_LAPANGAN_OTOMATIS.md"


def compute_sus_score(sus_vals: list[float]) -> float:
    """Standard Brooke (1996) SUS calculation for 10 items (1..5)."""
    total = 0.0
    for idx, val in enumerate(sus_vals, start=1):
        total += (val - 1.0) if idx % 2 == 1 else (5.0 - val)
    return total * 2.5


def sus_grade(score: float) -> str:
    if score >= 80.3:
        return "Grade A (Excellent)"
    if score >= 68.0:
        return "Grade B (Good / Above Average)"
    if score >= 51.0:
        return "Grade C (OK / Marginal)"
    return "Grade D/F (Needs Improvement)"


def likert_category(pct: float) -> str:
    if pct >= 81.0:
        return "Sangat Baik / Sangat Layak"
    if pct >= 61.0:
        return "Baik / Layak"
    if pct >= 41.0:
        return "Cukup"
    if pct >= 21.0:
        return "Kurang"
    return "Sangat Kurang"


def compute_cohens_kappa(a1: list[int], a2: list[int]) -> tuple[float, float]:
    """Return (observed_agreement, cohens_kappa) for binary labels {0, 1}."""
    n = len(a1)
    if n == 0:
        return 0.0, 0.0
    agree = sum(1 for x, y in zip(a1, a2) if x == y)
    po = agree / n
    p1_yes = sum(1 for x in a1 if x == 1) / n
    p2_yes = sum(1 for y in a2 if y == 1) / n
    pe = (p1_yes * p2_yes) + ((1.0 - p1_yes) * (1.0 - p2_yes))
    if abs(1.0 - pe) < 1e-9:
        return po, 1.0
    kappa = (po - pe) / (1.0 - pe)
    return po, kappa


def export_chat_logs_to_csv() -> tuple[int, list[dict]]:
    """Export unique real chat_logs from SQLite while preserving existing manual labels."""
    existing_labels: dict[str, str] = {}
    if TESTSET_CSV.exists():
        with open(TESTSET_CSV, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = row.get("chat_log_id", "").strip()
                lbl = row.get("label_aktual_manual", "").strip()
                if key and lbl:
                    existing_labels[key] = lbl

    rows_out: list[dict] = []
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(
            "SELECT id, timestamp, user_message, detected_intent, confidence, latency_ms "
            "FROM chat_logs ORDER BY id ASC"
        )
        for cid, ts, msg, pred, conf, lat in cur.fetchall():
            rows_out.append({
                "chat_log_id": str(cid),
                "timestamp": ts,
                "user_message": msg,
                "prediksi_sistem": pred,
                "confidence": f"{float(conf):.4f}",
                "latency_ms": f"{float(lat):.2f}",
                "label_aktual_manual": existing_labels.get(str(cid), ""),
            })
        conn.close()

    BAHAN_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "chat_log_id", "timestamp", "user_message",
        "prediksi_sistem", "confidence", "latency_ms", "label_aktual_manual",
    ]
    with open(TESTSET_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)
    return len(rows_out), rows_out


def analyze_uat_sus(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    uat_cols = [f"UAT_{i:02d}" for i in range(1, 11)]
    sus_cols = [f"SUS_{i:02d}" for i in range(1, 11)]

    uat_rows: list[list[float]] = []
    sus_scores: list[float] = []

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            uat_vals = [row.get(c, "").strip() for c in uat_cols]
            if all(v != "" for v in uat_vals):
                uat_rows.append([float(v) for v in uat_vals])
            sus_vals = [row.get(c, "").strip() for c in sus_cols]
            if all(v != "" for v in sus_vals):
                sus_scores.append(compute_sus_score([float(v) for v in sus_vals]))

    if not uat_rows and not sus_scores:
        return None

    res: dict = {"n_uat": len(uat_rows), "n_sus": len(sus_scores)}
    if uat_rows:
        per_item = []
        total_sum = 0.0
        for j, col in enumerate(uat_cols):
            vals = [r[j] for r in uat_rows]
            avg = sum(vals) / len(vals)
            pct = (avg / 5.0) * 100.0
            total_sum += sum(vals)
            per_item.append({"kode": col, "rata_rata": round(avg, 2), "persen": round(pct, 2)})
        overall_pct = (total_sum / (len(uat_rows) * 10 * 5.0)) * 100.0
        res["uat_per_item"] = per_item
        res["uat_overall_pct"] = round(overall_pct, 2)
        res["uat_kategori"] = likert_category(overall_pct)
    if sus_scores:
        avg_sus = sum(sus_scores) / len(sus_scores)
        res["sus_mean"] = round(avg_sus, 2)
        res["sus_min"] = round(min(sus_scores), 2)
        res["sus_max"] = round(max(sus_scores), 2)
        res["sus_grade"] = sus_grade(avg_sus)
    return res


def analyze_annotations(csv_path: Path) -> dict | None:
    if not csv_path.exists():
        return None
    a1, a2 = [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            v1 = row.get("annotator_1", "").strip()
            v2 = row.get("annotator_2", "").strip()
            if v1 in ("0", "1") and v2 in ("0", "1"):
                a1.append(int(v1))
                a2.append(int(v2))
    if not a1:
        return None
    po, kappa = compute_cohens_kappa(a1, a2)
    return {"n_pairs": len(a1), "observed_agreement": round(po, 4), "cohens_kappa": round(kappa, 4)}


def analyze_testset(rows: list[dict]) -> dict | None:
    labeled = [r for r in rows if r.get("label_aktual_manual", "").strip() != ""]
    if not labeled:
        return None
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    y_true = [r["label_aktual_manual"].strip() for r in labeled]
    y_pred = [r["prediksi_sistem"].strip() for r in labeled]
    return {
        "n_labeled": len(labeled),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def run_self_test() -> None:
    assert abs(compute_sus_score([5, 1, 5, 1, 5, 1, 5, 1, 5, 1]) - 100.0) < 1e-6
    assert abs(compute_sus_score([4, 2, 4, 2, 4, 2, 4, 2, 4, 2]) - 75.0) < 1e-6
    po, k = compute_cohens_kappa([1, 1, 0, 0, 1, 0], [1, 1, 0, 0, 1, 1])
    assert abs(po - (5 / 6)) < 1e-6 and 0.60 < k < 0.75
    print(f"SELF_TEST_OK sus_75=75.0 po={po:.4f} kappa={k:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rekap otomatis data UAT, SUS, Anotasi, dan Test Set MotoRec.")
    parser.add_argument("--self-test", action="store_true", help="Jalankan uji rumus internal tanpa mengubah laporan")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return

    n_logs, log_rows = export_chat_logs_to_csv()
    uat_res = analyze_uat_sus(UAT_CSV)
    anot_res = analyze_annotations(ANOT_CSV)
    ts_res = analyze_testset(log_rows)

    lines = ["# Hasil Rekap Otomatis Data Lapangan BAB V MotoRec\n"]
    lines.append(f"- Total baris log chat diekspor ke `{TESTSET_CSV.name}`: **{n_logs}** baris.\n")

    if uat_res:
        lines.append("## 1. Rekap UAT & SUS\n")
        if "uat_overall_pct" in uat_res:
            lines.append(f"- Responden UAT terisi: **{uat_res['n_uat']}** orang")
            lines.append(f"- Skor UAT Total: **{uat_res['uat_overall_pct']}%** ({uat_res['uat_kategori']})\n")
            lines.append("| Kode | Rata-rata (1-5) | Persentase (%) |")
            lines.append("|---|---:|---:|")
            for item in uat_res["uat_per_item"]:
                lines.append(f"| {item['kode']} | {item['rata_rata']:.2f} | {item['persen']:.2f}% |")
            lines.append("")
        if "sus_mean" in uat_res:
            lines.append(f"- Responden SUS terisi: **{uat_res['n_sus']}** orang")
            lines.append(f"- Skor SUS Rata-rata: **{uat_res['sus_mean']}** (Min `{uat_res['sus_min']}`, Max `{uat_res['sus_max']}`) -> **{uat_res['sus_grade']}**\n")
    else:
        lines.append("## 1. Rekap UAT & SUS\nBelum ada baris responden terisi di `template_uat_sus_30_responden.csv`.\n")

    if anot_res:
        lines.append("## 2. Kesepakatan Annotator (Cohen's Kappa)\n")
        lines.append(f"- Jumlah pasangan berlabel: **{anot_res['n_pairs']}**")
        lines.append(f"- Observed Agreement ($P_o$): **{anot_res['observed_agreement']*100:.2f}%**")
        lines.append(f"- Cohen's Kappa ($\\kappa$): **{anot_res['cohens_kappa']:.4f}**\n")
    else:
        lines.append("## 2. Kesepakatan Annotator (Cohen's Kappa)\nBelum ada pasangan terisi di `template_anotasi_2_orang.csv`.\n")

    if ts_res:
        lines.append("## 3. Evaluasi Hold-Out Test Set Kalimat Pengguna Asli\n")
        lines.append(f"- Jumlah kalimat berlabel manual: **{ts_res['n_labeled']}**")
        lines.append(f"- Accuracy: **{ts_res['accuracy']*100:.2f}%**")
        lines.append(f"- Macro Precision: **{ts_res['macro_precision']*100:.2f}%**")
        lines.append(f"- Macro Recall: **{ts_res['macro_recall']*100:.2f}%**")
        lines.append(f"- Macro F1-Score: **{ts_res['macro_f1']*100:.2f}%**\n")
    else:
        lines.append("## 3. Evaluasi Hold-Out Test Set Kalimat Pengguna Asli\nBelum ada kolom `label_aktual_manual` yang diisi di `ekspor_log_chat_untuk_testset.csv`.\n")

    REKAP_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"REKAP_DONE logs={n_logs} uat={'YES' if uat_res else 'EMPTY'} anot={'YES' if anot_res else 'EMPTY'} testset={'YES' if ts_res else 'EMPTY'}")


if __name__ == "__main__":
    main()
