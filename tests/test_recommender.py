"""Unit tests for Hybrid CBF vs. TF-IDF recommender ranking and item-to-item similarity."""

from __future__ import annotations

from app.slot_extractor import extract_slots


def test_hybrid_recommender_respects_budget_and_type(motorec_app, motors_data):
    query = "Cari motor matic irit budget dibawah 22 juta buat harian"
    slots = extract_slots(query, motors_data)
    recs = motorec_app.RECOMMENDER.recommend(query, slots=slots, mode="bert_cbf", top_k=5)

    assert len(recs) == 5
    top = recs[0]
    assert top["motor"]["tipe"] == "Matic"
    assert top["motor"]["harga_otr"] <= 24_000_000
    assert 0.0 <= top["total_score"] <= 1.0
    assert 0.0 <= top["constraint_score"] <= 1.0
    assert len(top["reasons"]) >= 1


def test_tfidf_baseline_returns_top_k_ranked_items(motorec_app, motors_data):
    query = "motor listrik ramah lingkungan"
    slots = extract_slots(query, motors_data)
    recs = motorec_app.RECOMMENDER.recommend(query, slots=slots, mode="tfidf_cbf", top_k=3)

    assert len(recs) == 3
    scores = [r["total_score"] for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_item_to_item_similar_motors_excludes_source(motorec_app, motors_data):
    source_id = motors_data[0]["id"]
    similar = motorec_app.RECOMMENDER.recommend_similar_motors(source_id, top_k=5)

    assert len(similar) == 5
    assert all(item["motor"]["id"] != source_id for item in similar)
