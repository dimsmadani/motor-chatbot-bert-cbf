"""
Evaluator Otomatis untuk Pengujian Sistem Rekomendasi & Model NLU BERT.
Menghitung metrik evaluasi standar riset:
  - NLU (Intent Classification): Accuracy, Macro Precision, Macro Recall, Macro F1-Score, Confusion Matrix.
  - Recommender System (Top-K): Precision@K, Recall@K, MAP@K, NDCG@K, Latency (ms).
Membandingkan Baseline TF-IDF CBF vs Hybrid IndoBERT + CBF pada dataset query uji.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from app.bert_engine import BertNLUEngine
from app.recommender import MotorRecommender
from app.slot_extractor import extract_slots


def _precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    top = recommended[:k]
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in relevant)
    return hits / len(top)


def _recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = recommended[:k]
    hits = sum(1 for item in top if item in relevant)
    return hits / min(len(relevant), k) if len(relevant) > k else hits / len(relevant)


def _average_precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for i, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / i
    return score / min(len(relevant), k)


def _ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def run_full_evaluation(
    bert_engine: BertNLUEngine,
    recommender: MotorRecommender,
    eval_queries_path: Path,
    k: int = 5,
) -> dict[str, Any]:
    with open(eval_queries_path, "r", encoding="utf-8") as f:
        eval_queries: list[dict[str, Any]] = json.load(f)

    # 1. Evaluasi NLU (Intent Classification)
    nlu_metrics = bert_engine.evaluate_nlu_cv(n_splits=5)

    # 2. Evaluasi Recommender: TF-IDF CBF (Baseline) vs Hybrid BERT + CBF
    modes = ["tfidf_cbf", "bert_cbf"]
    summary: dict[str, dict[str, float]] = {}
    per_query_comparison: list[dict[str, Any]] = []

    mode_results_map: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in modes}

    for mode in modes:
        precisions, recalls, aps, ndcgs, latencies = [], [], [], [], []
        for q_item in eval_queries:
            q_text = q_item["query"]
            relevant = set(q_item["relevant_ids"])

            t0 = time.perf_counter()
            slots = extract_slots(q_text, recommender.motors) if mode == "bert_cbf" else {}
            recs = recommender.recommend(q_text, slots=slots, mode=mode, top_k=k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            rec_ids = [r["motor"]["id"] for r in recs]
            rec_names = [r["motor"]["nama"] for r in recs]

            p = _precision_at_k(rec_ids, relevant, k)
            r = _recall_at_k(rec_ids, relevant, k)
            ap = _average_precision_at_k(rec_ids, relevant, k)
            ndcg = _ndcg_at_k(rec_ids, relevant, k)

            precisions.append(p)
            recalls.append(r)
            aps.append(ap)
            ndcgs.append(ndcg)
            latencies.append(elapsed_ms)

            mode_results_map[mode][q_item["id"]] = {
                "precision": round(p, 4),
                "recall": round(r, 4),
                "ap": round(ap, 4),
                "ndcg": round(ndcg, 4),
                "latency_ms": round(elapsed_ms, 2),
                "top_names": rec_names[:3],
                "hits": sum(1 for rid in rec_ids if rid in relevant),
            }

        n = max(len(eval_queries), 1)
        summary[mode] = {
            f"precision_at_{k}": round(sum(precisions) / n, 4),
            f"recall_at_{k}": round(sum(recalls) / n, 4),
            f"map_at_{k}": round(sum(aps) / n, 4),
            f"ndcg_at_{k}": round(sum(ndcgs) / n, 4),
            "avg_latency_ms": round(sum(latencies) / n, 2),
        }

    for q_item in eval_queries:
        qid = q_item["id"]
        per_query_comparison.append(
            {
                "id": qid,
                "query": q_item["query"],
                "relevant_count": len(q_item["relevant_ids"]),
                "tfidf_cbf": mode_results_map["tfidf_cbf"][qid],
                "bert_cbf": mode_results_map["bert_cbf"][qid],
            }
        )

    return {
        "k": k,
        "total_eval_queries": len(eval_queries),
        "nlu": nlu_metrics,
        "recommender_summary": summary,
        "per_query": per_query_comparison,
    }
