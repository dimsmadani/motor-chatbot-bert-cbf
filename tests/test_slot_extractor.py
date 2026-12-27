"""Unit tests for Indonesian motorcycle preference slot & constraint extraction."""

from __future__ import annotations

from app.slot_extractor import extract_budget, extract_slots


def test_extract_budget_range_max_and_min():
    r_range = extract_budget("cari motor matic antara 20 sampai 30 juta")
    assert r_range["budget_min"] == 20_000_000
    assert r_range["budget_max"] == 30_000_000
    assert r_range["budget_target"] == 25_000_000

    r_max = extract_budget("motor harian dibawah 25 juta yang irit")
    assert r_max["budget_max"] == 25_000_000
    assert r_max["budget_min"] is None

    r_min = extract_budget("motor sport diatas 40 juta")
    assert r_min["budget_min"] == 40_000_000


def test_extract_slots_parses_type_brand_features_and_needs(motors_data):
    slots = extract_slots(
        "Cari motor matic Honda 160cc budget dibawah 35 juta ada ABS keyless bagasi luas buat touring",
        motors_data,
    )
    assert "Matic" in slots["tipe"]
    assert "Honda" in slots["merek"]
    assert slots["budget_max"] == 35_000_000
    assert slots["want_abs"] is True
    assert slots["want_keyless"] is True
    assert "touring" in slots["kebutuhan"]
    assert "bagasi luas" in slots["kebutuhan"]


def test_extract_slots_detects_mentioned_models_for_comparison(motors_data):
    slots = extract_slots("Bandingkan Honda PCX 160 vs Yamaha NMAX Turbo", motors_data)
    names = [m["nama"] for m in slots["mentioned_motors"]]
    assert len(names) >= 2
    assert any("PCX" in n for n in names)
    assert any("NMAX" in n for n in names)
