"""Integration tests for MotoRec FastAPI endpoints, NLU guardrails, feedback DB, and static UI assets."""

from __future__ import annotations


def test_health_and_static_assets(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["total_motors"] == 200
    assert body["backend_mode"] in {"indobert", "fallback_tfidf"}

    for route in ("/", "/app", "/assets/app/app.css", "/assets/app/main.js", "/assets/app/utils.js"):
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"


def test_motors_catalog_filtering(client):
    all_resp = client.get("/api/motors")
    assert all_resp.status_code == 200
    assert all_resp.json()["total"] == 200

    filtered = client.get("/api/motors", params={"tipe": "Matic", "merek": "Honda", "max_harga": 25_000_000})
    assert filtered.status_code == 200
    data = filtered.json()
    assert data["total"] >= 1
    assert all(
        m["tipe"] == "Matic" and m["merek"] == "Honda" and m["harga_otr"] <= 25_000_000
        for m in data["motors"]
    )


def test_similar_motors_endpoint_and_404(client, motors_data):
    valid_id = motors_data[0]["id"]
    ok = client.get(f"/api/similar/{valid_id}", params={"top_k": 4})
    assert ok.status_code == 200
    assert len(ok.json()["recommendations"]) == 4

    missing = client.get("/api/similar/NON_EXISTENT_ID")
    assert missing.status_code == 404


def test_chat_preference_comparison_specification_and_feedback(client):
    # 1. Preference search
    pref = client.post(
        "/api/chat",
        json={"message": "Cari motor matic irit dibawah 22 juta buat harian", "mode": "bert_cbf", "top_k": 5},
    )
    assert pref.status_code == 200
    pref_data = pref.json()
    assert pref_data["nlu"]["final_intent"] == "cari_preferensi"
    assert len(pref_data["recommendations"]) == 5
    log_id = pref_data["chat_log_id"]
    assert log_id >= 1

    # 2. Head-to-head comparison
    cmp_resp = client.post(
        "/api/chat",
        json={"message": "Bandingkan Honda PCX 160 vs Yamaha NMAX Turbo", "mode": "bert_cbf"},
    )
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["nlu"]["final_intent"] == "bandingkan_motor"
    assert cmp_resp.json()["comparison"] is not None

    # 3. Specification query
    spec_resp = client.post(
        "/api/chat",
        json={"message": "Spesifikasi dan harga Honda CRF150L", "mode": "bert_cbf"},
    )
    assert spec_resp.status_code == 200
    assert spec_resp.json()["nlu"]["final_intent"] == "tanya_spesifikasi"
    assert spec_resp.json()["motor_detail"] is not None

    # 4. Out-of-scope query
    oos_resp = client.post(
        "/api/chat",
        json={"message": "Resep nasi goreng enak gimana?", "mode": "bert_cbf"},
    )
    assert oos_resp.status_code == 200
    assert oos_resp.json()["nlu"]["final_intent"] == "out_of_scope"

    # 5. Feedback persistence
    fb = client.post("/api/feedback", json={"chat_log_id": log_id, "rating": 5, "comment": "Sangat relevan"})
    assert fb.status_code == 200
    fb_data = fb.json()
    assert fb_data["status"] == "saved"
    assert fb_data["total_feedback"] >= 1


def test_evaluate_endpoint_returns_nlu_and_topk_metrics(client):
    resp = client.get("/api/evaluate")
    assert resp.status_code == 200
    body = resp.json()
    assert body["k"] == 5
    assert body["total_eval_queries"] == 30
    assert "accuracy" in body["nlu"]
    assert "bert_cbf" in body["recommender_summary"]
    assert "tfidf_cbf" in body["recommender_summary"]
