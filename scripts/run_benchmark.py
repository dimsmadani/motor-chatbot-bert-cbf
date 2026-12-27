"""
Script CLI untuk menguji engine IndoBERT + Content-Based Filtering secara langsung
dan mencetak ringkasan metrik evaluasi (NLU & Recommender) ke terminal.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.bert_engine import BertNLUEngine
from app.evaluator import run_full_evaluation
from app.recommender import MotorRecommender
from app.slot_extractor import extract_slots


def main() -> None:
    t0 = time.perf_counter()
    print("=== 1. Memuat Katalog Motor & Engine IndoBERT ===")
    with open(BASE_DIR / "data" / "motors.json", "r", encoding="utf-8") as f:
        motors = json.load(f)

    bert = BertNLUEngine(BASE_DIR / "data" / "intents.json", BASE_DIR / "cache")
    rec = MotorRecommender(motors, bert)
    print(f"Status Engine : {bert.backend_mode} ({bert.model_name})")
    print(f"Total Motor   : {len(motors)}")
    print(f"Total Intents : {len(bert.intent_samples)}")
    print(f"Waktu Load    : {time.perf_counter() - t0:.2f} detik\n")

    print("=== 2. Menjalankan Evaluasi NLU (5-Fold CV) & Recommender (Top-5) ===")
    ev = run_full_evaluation(bert, rec, BASE_DIR / "data" / "eval_queries.json", k=5)

    nlu = ev["nlu"]
    print(f"NLU Accuracy        : {nlu['accuracy']*100:.2f}%")
    print(f"NLU Macro Precision : {nlu['macro_precision']*100:.2f}%")
    print(f"NLU Macro Recall    : {nlu['macro_recall']*100:.2f}%")
    print(f"NLU Macro F1-Score  : {nlu['macro_f1']*100:.2f}%\n")

    tf = ev["recommender_summary"]["tfidf_cbf"]
    bc = ev["recommender_summary"]["bert_cbf"]
    print(f"Perbandingan Recommender System ({ev['total_eval_queries']} Query Uji, K=5):")
    print(f"  Metric       | Baseline TF-IDF | Hybrid BERT + CBF")
    print(f"  -------------|-----------------|------------------")
    print(f"  Precision@5  | {tf['precision_at_5']*100:14.2f}% | {bc['precision_at_5']*100:16.2f}%")
    print(f"  Recall@5     | {tf['recall_at_5']*100:14.2f}% | {bc['recall_at_5']*100:16.2f}%")
    print(f"  MAP@5        | {tf['map_at_5']*100:14.2f}% | {bc['map_at_5']*100:16.2f}%")
    print(f"  NDCG@5       | {tf['ndcg_at_5']*100:14.2f}% | {bc['ndcg_at_5']*100:16.2f}%")
    print(f"  Latency (ms) | {tf['avg_latency_ms']:15.2f} | {bc['avg_latency_ms']:17.2f}\n")

    print("=== 3. Sample Uji Percakapan ===")
    sample_queries = [
        "cari motor matic irit budget dibawah 20 juta buat harian",
        "bandingkan Honda PCX 160 vs Yamaha NMAX Turbo",
        "cari motor yang mirip dengan Honda Scoopy",
        "resep nasi goreng enak",
    ]
    for q in sample_queries:
        pred = bert.predict_intent(q)
        slots = extract_slots(q, motors)
        print(f"Query  : {q}")
        print(f"Intent : {pred['intent']} (conf={pred['confidence']:.3f})")
        print(f"Slots  : tipe={slots['tipe']}, merek={slots['merek']}, max_budget={slots['budget_max']}, keb={slots['kebutuhan']}")
        if pred["intent"] == "cari_preferensi":
            top3 = rec.recommend(q, slots=slots, mode="bert_cbf", top_k=3, query_embedding=pred["embedding"])
            print("Top-3  :", [f"{r['motor']['nama']} ({r['total_score']*100:.1f}%)" for r in top3])
        print("-" * 60)


if __name__ == "__main__":
    main()
