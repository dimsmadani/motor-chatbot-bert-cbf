"""
Content-Based Filtering (CBF) Recommender Engine untuk Sepeda Motor.
Menyediakan dua mode perbandingan untuk kebutuhan eksperimen skripsi:
  1. `bert_cbf`  : Hybrid IndoBERT Semantic Embedding + Structured Feature CBF + Constraint Scoring (Harga/CC/Tipe/Merek).
  2. `tfidf_cbf` : Baseline TF-IDF + Cosine Similarity (tanpa BERT & tanpa ekstraksi constraint numerik).
Juga menyediakan `recommend_similar_motors` (Item-to-Item CBF).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.bert_engine import BertNLUEngine


def build_motor_profile_text(m: dict[str, Any]) -> str:
    """Merangkai representasi teks kaya konteks untuk setiap sepeda motor."""
    harga_jt = m["harga_otr"] / 1_000_000
    abs_txt = "dilengkapi rem ABS" if m["rem_abs"] else "tanpa ABS"
    keyless_txt = "fitur smart key keyless" if m["keyless"] else "kunci standar"
    cc_txt = f"{m['cc']}cc" if m["cc"] > 0 else "motor listrik nol emisi"
    kebutuhan_txt = ", ".join(m["kebutuhan"])
    fitur_txt = ", ".join(m["fitur"])
    return (
        f"{m['nama']} merek {m['merek']} tipe motor {m['tipe']} mesin {cc_txt} "
        f"transmisi {m['transmisi']} harga sekitar {harga_jt:.1f} juta rupiah "
        f"konsumsi bbm {m['konsumsi_bbm_kml']} km per liter bagasi {m['bagasi_liter']} liter "
        f"{abs_txt} {keyless_txt}. Cocok untuk {kebutuhan_txt}. "
        f"Fitur unggulan: {fitur_txt}. {m['deskripsi']}"
    )


class MotorRecommender:
    def __init__(self, motors: list[dict[str, Any]], bert_engine: BertNLUEngine) -> None:
        self.motors = motors
        self.motor_by_id = {m["id"]: m for m in motors}
        self.bert = bert_engine

        self.profile_texts = [build_motor_profile_text(m) for m in motors]

        # 1. IndoBERT Semantic Embeddings untuk seluruh katalog motor
        self.bert_item_matrix = self.bert.encode_texts(self.profile_texts, cache_key="motors")

        # 2. Baseline TF-IDF Matrix (unigram + bigram)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.tfidf_item_matrix = self.tfidf.fit_transform(self.profile_texts)

        # 3. Structured Feature Matrix untuk Item-to-Item CBF & Structured Matching
        self.all_tipes = sorted({m["tipe"] for m in motors})
        self.all_mereks = sorted({m["merek"] for m in motors})
        self.all_kebutuhan = sorted({tag for m in motors for tag in m["kebutuhan"]})

        self.max_harga = max(m["harga_otr"] for m in motors)
        self.min_harga = min(m["harga_otr"] for m in motors)
        self.max_cc = max(m["cc"] for m in motors)
        self.max_bbm = max(m["konsumsi_bbm_kml"] for m in motors)
        self.min_bbm = min(m["konsumsi_bbm_kml"] for m in motors)
        self.max_bagasi = max(m["bagasi_liter"] for m in motors)

        self.structured_matrix = self._build_structured_item_matrix()

    def _norm(self, val: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))

    def _build_structured_item_matrix(self) -> np.ndarray:
        rows = []
        for m in self.motors:
            vec: list[float] = []
            # One-hot tipe (bobot 2.0 agar tipe sangat dominan saat item-to-item)
            for t in self.all_tipes:
                vec.append(2.0 if m["tipe"] == t else 0.0)
            # One-hot merek (bobot 0.6)
            for br in self.all_mereks:
                vec.append(0.6 if m["merek"] == br else 0.0)
            # Multi-hot kebutuhan (bobot 1.2)
            keb_set = set(m["kebutuhan"])
            for k in self.all_kebutuhan:
                vec.append(1.2 if k in keb_set else 0.0)
            # Fitur numerik ternormalisasi
            vec.append(1.5 * self._norm(m["harga_otr"], self.min_harga, self.max_harga))
            vec.append(1.2 * self._norm(m["cc"], 0, self.max_cc))
            vec.append(1.2 * self._norm(m["konsumsi_bbm_kml"], self.min_bbm, self.max_bbm))
            vec.append(1.0 * self._norm(m["bagasi_liter"], 0, self.max_bagasi))
            vec.append(1.0 if m["rem_abs"] else 0.0)
            vec.append(0.9 if m["keyless"] else 0.0)
            rows.append(vec)
        mat = np.array(rows, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def _compute_cbf_feature_and_constraint(
        self, motor: dict[str, Any], slots: dict[str, Any]
    ) -> tuple[float, float, list[str]]:
        """
        Menghitung:
          - cbf_feature_score (0..1): kecocokan fitur kualitatif & spesifikasi CBF.
          - constraint_score  (0..1): kepatuhan terhadap hard/soft constraint (harga, CC, tipe, merek).
          - reasons           : penjelasan transparan mengapa motor ini cocok/kurang cocok.
        """
        reasons: list[str] = []
        feature_hits = 0.0
        feature_total = 0.0

        # --- A. Kecocokan Fitur CBF ---
        # Kebutuhan tags
        req_keb: list[str] = slots.get("kebutuhan", [])
        motor_keb = set(motor["kebutuhan"])
        if req_keb:
            for k in req_keb:
                feature_total += 1.0
                if k in motor_keb:
                    feature_hits += 1.0
                    reasons.append(f"Cocok untuk kebutuhan {k}")
                elif k == "irit" and motor["konsumsi_bbm_kml"] >= 50:
                    feature_hits += 0.9
                    reasons.append(f"Konsumsi BBM hemat ({motor['konsumsi_bbm_kml']} km/L)")
                elif k == "bagasi luas" and motor["bagasi_liter"] >= 18:
                    feature_hits += 0.95
                    reasons.append(f"Bagasi lega ({motor['bagasi_liter']}L)")
                elif k == "murah" and motor["harga_otr"] <= 21_500_000:
                    feature_hits += 0.9

        # Fitur ABS
        if slots.get("want_abs"):
            feature_total += 1.3
            if motor["rem_abs"]:
                feature_hits += 1.3
                reasons.append("Sudah dilengkapi rem ABS")

        # Fitur Keyless
        if slots.get("want_keyless"):
            feature_total += 1.2
            if motor["keyless"]:
                feature_hits += 1.2
                reasons.append("Sudah menggunakan Smart Key / Keyless")

        # Transmisi kopling / manual
        if slots.get("want_kopling"):
            feature_total += 1.2
            if "manual" in motor["transmisi"].lower() or "kopling" in motor["transmisi"].lower():
                feature_hits += 1.2
                reasons.append(f"Transmisi {motor['transmisi']}")

        # Bonus objektif jika meminta irit / bagasi luas
        if "irit" in req_keb:
            feature_total += 0.8
            feature_hits += 0.8 * self._norm(motor["konsumsi_bbm_kml"], self.min_bbm, self.max_bbm)
        if "bagasi luas" in req_keb:
            feature_total += 0.8
            feature_hits += 0.8 * self._norm(motor["bagasi_liter"], 0, self.max_bagasi)

        cbf_feature_score = (feature_hits / feature_total) if feature_total > 0 else 0.5

        # --- B. Constraint Score (Tipe, Merek, Budget, CC) ---
        constraint_parts: list[tuple[float, float]] = []  # (score, weight)

        # 1. Tipe motor
        req_tipes: list[str] = slots.get("tipe", [])
        if req_tipes:
            if motor["tipe"] in req_tipes:
                constraint_parts.append((1.0, 3.0))
                reasons.insert(0, f"Tipe {motor['tipe']} sesuai permintaan")
            else:
                constraint_parts.append((0.0, 3.0))

        # 2. Merek motor
        req_mereks: list[str] = slots.get("merek", [])
        if req_mereks:
            if motor["merek"] in req_mereks:
                constraint_parts.append((1.0, 2.5))
                reasons.insert(0, f"Merek {motor['merek']} sesuai")
            else:
                constraint_parts.append((0.05, 2.5))

        # 3. Budget / Harga OTR
        b_min = slots.get("budget_min")
        b_max = slots.get("budget_max")
        b_target = slots.get("budget_target")
        harga = motor["harga_otr"]

        if b_max is not None or b_min is not None:
            in_min = (b_min is None) or (harga >= b_min * 0.92)
            in_max = (b_max is None) or (harga <= b_max * 1.05)  # toleransi tipis 5%
            if in_min and in_max:
                # Semakin dekat ke target (atau di bawah max), semakin baik
                if b_max is not None and harga <= b_max:
                    constraint_parts.append((1.0, 3.0))
                    reasons.append(f"Harga Rp {harga/1e6:.1f} jt masuk budget")
                else:
                    constraint_parts.append((0.88, 3.0))
                    reasons.append(f"Harga Rp {harga/1e6:.1f} jt mendekati batas budget")
            else:
                # Hitung seberapa jauh meleset
                if b_max is not None and harga > b_max:
                    over_ratio = (harga - b_max) / max(b_max, 1)
                    score = max(0.0, 1.0 - over_ratio * 2.5)
                elif b_min is not None and harga < b_min:
                    under_ratio = (b_min - harga) / max(b_min, 1)
                    score = max(0.0, 1.0 - under_ratio * 2.0)
                else:
                    score = 0.2
                constraint_parts.append((score, 3.0))
        elif b_target is not None:
            diff_ratio = abs(harga - b_target) / max(b_target, 1)
            score = max(0.0, 1.0 - diff_ratio * 1.8)
            constraint_parts.append((score, 2.0))

        # 4. Kapasitas Mesin (CC)
        cc_min = slots.get("cc_min")
        cc_max = slots.get("cc_max")
        cc_val = motor["cc"]
        if cc_min is not None or cc_max is not None:
            if cc_val == 0 and "Listrik" not in req_tipes:
                constraint_parts.append((0.0, 2.2))
            else:
                in_cc_min = (cc_min is None) or (cc_val >= cc_min)
                in_cc_max = (cc_max is None) or (cc_val <= cc_max)
                if in_cc_min and in_cc_max:
                    constraint_parts.append((1.0, 2.2))
                    reasons.append(f"Kapasitas mesin {cc_val}cc sesuai")
                else:
                    dist = 0
                    if cc_min is not None and cc_val < cc_min:
                        dist = cc_min - cc_val
                    elif cc_max is not None and cc_val > cc_max:
                        dist = cc_val - cc_max
                    score = max(0.0, 1.0 - dist / 60.0)
                    constraint_parts.append((score, 2.2))

        if constraint_parts:
            w_sum = sum(w for _, w in constraint_parts)
            constraint_score = sum(s * w for s, w in constraint_parts) / w_sum
        else:
            constraint_score = 0.75  # netral jika tidak ada constraint angka/tipe eksplisit

        # Hapus duplikat alasan sambil menjaga urutan
        dedup_reasons = list(dict.fromkeys(reasons))
        return float(cbf_feature_score), float(constraint_score), dedup_reasons[:4]

    def recommend(
        self,
        query: str,
        slots: dict[str, Any],
        mode: str = "bert_cbf",
        top_k: int = 5,
        query_embedding: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """
        Memberikan Top-K rekomendasi motor berdasarkan query dan slot preferensi.
        mode:
          - "bert_cbf"  : Hybrid IndoBERT Semantic + Structured Feature CBF + Constraint Score
          - "tfidf_cbf" : Baseline TF-IDF + Cosine Similarity
        """
        if mode == "tfidf_cbf":
            q_tfidf = self.tfidf.transform([query])
            sims = cosine_similarity(q_tfidf, self.tfidf_item_matrix)[0]
            ranked_indices = np.argsort(sims)[::-1][:top_k]
            results = []
            for idx in ranked_indices:
                m = self.motors[int(idx)]
                sim_val = float(sims[int(idx)])
                results.append(
                    {
                        "motor": m,
                        "total_score": round(sim_val, 4),
                        "bert_semantic_score": 0.0,
                        "tfidf_score": round(sim_val, 4),
                        "cbf_feature_score": 0.0,
                        "constraint_score": 0.0,
                        "reasons": ["Kemiripan kata kunci profil motor (TF-IDF Cosine Similarity)"],
                    }
                )
            return results

        # Mode utama: Hybrid IndoBERT + Structured CBF
        q_vec = query_embedding if query_embedding is not None else self.bert.encode_query(query)
        raw_bert_sims = np.dot(self.bert_item_matrix, q_vec)
        # Normalisasi relatif kemiripan semantik ke skala intuitif [0, 1] berbasis min-max batch + baseline
        bert_min = float(np.min(raw_bert_sims))
        bert_max = float(np.max(raw_bert_sims))

        has_constraints = bool(
            slots.get("tipe")
            or slots.get("merek")
            or slots.get("budget_max")
            or slots.get("budget_min")
            or slots.get("cc_min")
            or slots.get("cc_max")
        )
        has_features = bool(
            slots.get("kebutuhan")
            or slots.get("want_abs")
            or slots.get("want_keyless")
            or slots.get("want_kopling")
        )

        scored: list[dict[str, Any]] = []
        for idx, m in enumerate(self.motors):
            raw_sem = float(raw_bert_sims[idx])
            norm_sem = (
                (raw_sem - bert_min) / (bert_max - bert_min)
                if (bert_max - bert_min) > 1e-6
                else 0.5
            )
            cbf_feat, constraint_sc, reasons = self._compute_cbf_feature_and_constraint(m, slots)

            # Pembobotan dinamis tergantung kelengkapan constraint
            if has_constraints and has_features:
                total = 0.25 * norm_sem + 0.30 * cbf_feat + 0.45 * constraint_sc
            elif has_constraints:
                total = 0.35 * norm_sem + 0.15 * cbf_feat + 0.50 * constraint_sc
            elif has_features:
                total = 0.45 * norm_sem + 0.45 * cbf_feat + 0.10 * constraint_sc
            else:
                total = 0.75 * norm_sem + 0.25 * cbf_feat

            # Hard penalty tambahan jika tipe eksplisit (misal minta Trail/Listrik/Bebek) tidak cocok
            if slots.get("tipe") and m["tipe"] not in slots["tipe"]:
                total *= 0.45
            if slots.get("merek") and m["merek"] not in slots["merek"]:
                total *= 0.55

            if not reasons:
                reasons = ["Kemiripan konteks semantik IndoBERT tinggi dengan preferensi Anda"]

            scored.append(
                {
                    "motor": m,
                    "total_score": round(float(total), 4),
                    "bert_semantic_score": round(float(raw_sem), 4),
                    "cbf_feature_score": round(float(cbf_feat), 4),
                    "constraint_score": round(float(constraint_sc), 4),
                    "reasons": reasons,
                }
            )

        scored.sort(key=lambda x: x["total_score"], reverse=True)
        return scored[:top_k]

    def recommend_similar_motors(self, motor_id: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Item-to-Item Content-Based Filtering (45% IndoBERT Semantic + 55% Structured Specs)."""
        idx_map = {m["id"]: i for i, m in enumerate(self.motors)}
        if motor_id not in idx_map:
            return []

        src_idx = idx_map[motor_id]
        src_motor = self.motors[src_idx]

        sem_sims = np.dot(self.bert_item_matrix, self.bert_item_matrix[src_idx])
        struct_sims = np.dot(self.structured_matrix, self.structured_matrix[src_idx])

        results: list[dict[str, Any]] = []
        for idx, m in enumerate(self.motors):
            if idx == src_idx:
                continue
            sem_s = float(sem_sims[idx])
            str_s = float(struct_sims[idx])
            total = 0.45 * sem_s + 0.55 * str_s

            reasons = []
            if m["tipe"] == src_motor["tipe"]:
                reasons.append(f"Sama-sama tipe {m['tipe']}")
            diff_harga = abs(m["harga_otr"] - src_motor["harga_otr"])
            if diff_harga <= 5_000_000:
                reasons.append("Rentang harga sangat berdekatan")
            if abs(m["cc"] - src_motor["cc"]) <= 20:
                reasons.append("Kelas kapasitas mesin setara")
            shared_keb = sorted(set(m["kebutuhan"]).intersection(src_motor["kebutuhan"]))
            if shared_keb:
                reasons.append(f"Karakter serupa: {', '.join(shared_keb[:3])}")

            results.append(
                {
                    "motor": m,
                    "total_score": round(total, 4),
                    "bert_semantic_score": round(sem_s, 4),
                    "cbf_feature_score": round(str_s, 4),
                    "constraint_score": 1.0 if m["tipe"] == src_motor["tipe"] else 0.3,
                    "reasons": reasons[:4] or ["Kemiripan vektor fitur & deskripsi tinggi"],
                }
            )

        results.sort(key=lambda x: x["total_score"], reverse=True)
        return results[:top_k]
