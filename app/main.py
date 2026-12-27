"""
Backend FastAPI untuk Simulasi Chatbot Recommender System Pencarian Motor
berbasis Model BERT (IndoBERT) dan Metode Content-Based Filtering (CBF).
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import settings

# Batasi thread BLAS/OpenMP sebelum numpy/torch diimpor agar bebas error alokasi memori OpenBLAS
os.environ.setdefault("OPENBLAS_NUM_THREADS", settings.openblas_num_threads)
os.environ.setdefault("OMP_NUM_THREADS", settings.omp_num_threads)
os.environ.setdefault("MKL_NUM_THREADS", settings.mkl_num_threads)
os.environ.setdefault("NUMEXPR_NUM_THREADS", settings.numexpr_num_threads)
os.environ.setdefault("TOKENIZERS_PARALLELISM", settings.tokenizers_parallelism)

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.bert_engine import BertNLUEngine
from app.evaluator import run_full_evaluation
from app.recommender import MotorRecommender
from app.slot_extractor import extract_slots

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = settings.data_dir
STATIC_DIR = settings.static_dir
CACHE_DIR = settings.cache_dir
DB_PATH = settings.db_path
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Simulasi Chatbot Rekomendasi Motor (BERT + CBF)",
    version="1.0.0",
)


@app.middleware("http")
async def add_static_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if response.status_code == 200 and (
        request.url.path.startswith("/assets/")
        or request.url.path in ("/favicon.svg", "/favicon.ico")
    ):
        response.headers.setdefault("Cache-Control", "public, max-age=3600")
    return response


app.add_middleware(GZipMiddleware, minimum_size=500)
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if (STATIC_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")

_startup_t0 = time.perf_counter()
with open(DATA_DIR / "motors.json", "r", encoding="utf-8") as _f:
    MOTORS: list[dict[str, Any]] = json.load(_f)

BERT_ENGINE = BertNLUEngine(DATA_DIR / "intents.json", CACHE_DIR)
RECOMMENDER = MotorRecommender(MOTORS, BERT_ENGINE)
STARTUP_SECONDS = round(time.perf_counter() - _startup_t0, 2)
_EVAL_CACHE: dict[str, Any] | None = None


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chat_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            user_message TEXT NOT NULL,
            detected_intent TEXT NOT NULL,
            confidence REAL NOT NULL,
            mode TEXT NOT NULL,
            top_motor_id TEXT,
            latency_ms REAL NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS user_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            chat_log_id INTEGER,
            rating INTEGER NOT NULL,
            comment TEXT
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


def log_chat(
    user_message: str,
    intent: str,
    confidence: float,
    mode: str,
    top_motor_id: str | None,
    latency_ms: float,
) -> int:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO chat_logs (timestamp, user_message, detected_intent, confidence, mode, top_motor_id, latency_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(timespec="seconds"),
            user_message,
            intent,
            confidence,
            mode,
            top_motor_id,
            latency_ms,
        ),
    )
    log_id = cur.lastrowid
    conn.commit()
    conn.close()
    return int(log_id or 0)


def format_rp(val: int) -> str:
    return f"Rp {val:,.0f}".replace(",", ".")


def refine_intent(message: str, predicted_intent: str, confidence: float, slots: dict[str, Any]) -> str:
    """Guardrail ringan untuk menyelaraskan prediksi NLU BERT dengan entitas yang terekstrak."""
    lower = message.lower()
    mentioned = slots.get("mentioned_motors", [])

    # Jika menyebut >= 2 motor dan ada kata perbandingan
    if len(mentioned) >= 2 and any(
        k in lower for k in ["banding", "vs", "atau", "mending", "beda", "compare", "bagus mana", "unggul"]
    ):
        return "bandingkan_motor"

    # Jika menyebut 1 motor dan ada kata cari mirip
    if len(mentioned) >= 1 and any(
        k in lower for k in ["mirip", "alternatif", "sekelas", "pesaing", "kompetitor", "serupa", "sejenis", "selain"]
    ):
        return "cari_mirip"

    # Jika menyebut 1 motor dan menanyakan detail/harga/spek
    if len(mentioned) == 1 and any(
        k in lower for k in ["spek", "spesifikasi", "detail", "harga", "berapa", "fitur", "bbm", "bagasi", "info"]
    ):
        return "tanya_spesifikasi"

    # Jika diprediksi out_of_scope padahal jelas mengandung domain motor + slot preferensi
    has_motor_signal = bool(
        slots.get("tipe")
        or slots.get("merek")
        or slots.get("budget_max")
        or slots.get("budget_min")
        or slots.get("cc_min")
        or slots.get("cc_max")
        or mentioned
        or any(w in lower for w in ["motor", "mtr", "skutik", "matic", "bebek", "trail", "vespa"])
    )
    if predicted_intent == "out_of_scope" and has_motor_signal and confidence < 0.72:
        return "cari_preferensi"

    # Jika diprediksi cari_mirip tetapi tidak ada model acuan yang disebut, arahkan ke cari_preferensi
    if predicted_intent == "cari_mirip" and not mentioned and has_motor_signal:
        return "cari_preferensi"

    return predicted_intent


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    mode: str = Field(default="bert_cbf", pattern="^(bert_cbf|tfidf_cbf)$")
    top_k: int = Field(default=5, ge=1, le=10)


class FeedbackRequest(BaseModel):
    chat_log_id: int | None = None
    rating: int = Field(..., ge=1, le=5)
    comment: str = Field(default="", max_length=300)


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/app")
def serve_workspace() -> FileResponse:
    return FileResponse(STATIC_DIR / "app.html")


@app.get("/favicon.svg")
def serve_favicon() -> FileResponse:
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/favicon.ico")
def serve_favicon_ico() -> FileResponse:
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/demo")
def serve_demo_player() -> FileResponse:
    return FileResponse(STATIC_DIR / "demo.html")


@app.get("/videos/{filename}")
def serve_demo_video(filename: str) -> FileResponse:
    allowed = {
        "demo_cara_menjalankan_motorec.mp4",
        "demo_chatbot_motorec.mp4",
        "demo_motorec.mp4",
    }
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Video tidak ditemukan.")
    path = BASE_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="File video belum tersedia.")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_name": BERT_ENGINE.model_name,
        "backend_mode": BERT_ENGINE.backend_mode,
        "device": BERT_ENGINE.device,
        "total_motors": len(MOTORS),
        "total_intent_samples": len(BERT_ENGINE.intent_samples),
        "startup_seconds": STARTUP_SECONDS,
    }


@app.get("/api/motors")
def list_motors(
    tipe: str | None = Query(default=None),
    merek: str | None = Query(default=None),
    max_harga: int | None = Query(default=None),
    q: str | None = Query(default=None),
) -> dict[str, Any]:
    items = MOTORS
    if tipe and tipe.lower() != "semua":
        items = [m for m in items if m["tipe"].lower() == tipe.lower()]
    if merek and merek.lower() != "semua":
        items = [m for m in items if m["merek"].lower() == merek.lower()]
    if max_harga is not None:
        items = [m for m in items if m["harga_otr"] <= max_harga]
    if q:
        ql = q.lower()
        items = [
            m
            for m in items
            if ql in m["nama"].lower()
            or ql in m["deskripsi"].lower()
            or any(ql in k for k in m["kebutuhan"])
        ]
    return {
        "total": len(items),
        "tipes": sorted({m["tipe"] for m in MOTORS}),
        "mereks": sorted({m["merek"] for m in MOTORS}),
        "motors": items,
    }


@app.get("/api/similar/{motor_id}")
def get_similar_motors(motor_id: str, top_k: int = Query(default=5, ge=1, le=10)) -> dict[str, Any]:
    if motor_id not in RECOMMENDER.motor_by_id:
        raise HTTPException(status_code=404, detail="Motor tidak ditemukan.")
    src = RECOMMENDER.motor_by_id[motor_id]
    recs = RECOMMENDER.recommend_similar_motors(motor_id, top_k=top_k)
    return {"source_motor": src, "recommendations": recs}


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    msg = req.message.strip()

    nlu_out = BERT_ENGINE.predict_intent(msg)
    raw_intent = nlu_out["intent"]
    confidence = nlu_out["confidence"]
    query_embedding = nlu_out["embedding"]

    slots = extract_slots(msg, MOTORS)
    intent = refine_intent(msg, raw_intent, confidence, slots)

    recommendations: list[dict[str, Any]] = []
    comparison: dict[str, Any] | None = None
    motor_detail: dict[str, Any] | None = None
    reply = ""

    if intent == "sapaan":
        lower = msg.lower()
        if any(w in lower for w in ["terima kasih", "makasih", "thanks", "mantap"]):
            reply = (
                "Sama-sama! Senang bisa membantu pencarian sepeda motor Anda. "
                "Kalau ingin membandingkan unit lain atau mencoba kriteria budget berbeda, langsung ketik saja ya."
            )
        else:
            reply = (
                "Halo! Saya asisten rekomendasi sepeda motor berbasis **Model BERT (IndoBERT)** "
                "dan **Content-Based Filtering**. Ceritakan kebutuhan Anda, misalnya tipe motor, "
                "budget, kapasitas mesin, atau gaya berkendara (harian, ojol, touring, retro, offroad), "
                "lalu saya akan mencarikan opsi paling sesuai."
            )

    elif intent == "bantuan":
        merek_list = sorted({m["merek"] for m in MOTORS})
        reply = (
            "Saya dapat membantu 4 hal utama terkait pencarian sepeda motor:\n"
            "1. **Rekomendasi Berbasis Preferensi:** contoh *\"Cari motor matic irit budget 20 jutaan buat harian\"*\n"
            "2. **Cari Motor Serupa (Item-to-Item CBF):** contoh *\"Cari motor yang mirip Honda PCX 160\"*\n"
            "3. **Cek Spesifikasi Lengkap:** contoh *\"Spesifikasi dan harga Yamaha Aerox 155\"*\n"
            "4. **Bandingkan 2 Motor:** contoh *\"Bandingkan Honda Scoopy vs Yamaha Fazzio\"*\n\n"
            f"Database katalog saat ini memuat **{len(MOTORS)} varian motor** resmi Indonesia dari "
            f"**{len(merek_list)} merek** ({', '.join(merek_list)})."
        )

    elif intent == "out_of_scope":
        reply = (
            "Maaf, pertanyaan tersebut berada di luar cakupan sistem ini. "
            "Sesuai batasan penelitian, chatbot ini khusus dirancang untuk membantu **pencarian, "
            "spesifikasi, perbandingan, dan rekomendasi sepeda motor**. "
            "Silakan coba tanyakan preferensi motor Anda, misalnya: *\"Rekomendasi motor matic dibawah 25 juta yang bagasinya luas\"*."
        )

    elif intent == "tanya_spesifikasi":
        mentioned = slots.get("mentioned_motors", [])
        if mentioned:
            m = RECOMMENDER.motor_by_id[mentioned[0]["id"]]
            motor_detail = m
            recommendations = RECOMMENDER.recommend_similar_motors(m["id"], top_k=3)
            cc_label = f"{m['cc']} cc" if m["cc"] > 0 else "Listrik (Nol Emisi)"
            bbm_label = f"{m['konsumsi_bbm_kml']} km/L" if m["cc"] > 0 else "Tenaga Listrik"
            reply = (
                f"Berikut detail spesifikasi **{m['nama']}** ({m['merek']} - {m['tipe']}):\n"
                f"• Harga OTR: **{format_rp(m['harga_otr'])}**\n"
                f"• Mesin & Transmisi: **{cc_label}**, {m['transmisi']}\n"
                f"• Efisiensi & Tangki: **{bbm_label}**, tangki {m['kapasitas_tangki_l']} L, bagasi {m['bagasi_liter']} L, berat {m['berat_kg']} kg\n"
                f"• Fitur Keselamatan/Kenyamanan: ABS ({'Ya' if m['rem_abs'] else 'Tidak'}), Keyless ({'Ya' if m['keyless'] else 'Tidak'})\n\n"
                f"{m['deskripsi']}\n\nDi bawah ini juga saya tampilkan 3 motor paling mirip menggunakan *Item-to-Item CBF*."
            )
        else:
            reply = (
                "Saya menangkap Anda ingin menanyakan spesifikasi motor, namun nama modelnya belum terdeteksi di katalog kami. "
                "Coba sebutkan nama motor secara spesifik, misalnya *Honda PCX 160*, *Yamaha NMAX*, atau *Kawasaki KLX 150*."
            )

    elif intent == "bandingkan_motor":
        mentioned = slots.get("mentioned_motors", [])
        if len(mentioned) >= 2:
            m1 = RECOMMENDER.motor_by_id[mentioned[0]["id"]]
            m2 = RECOMMENDER.motor_by_id[mentioned[1]["id"]]
            comparison = {"motor_a": m1, "motor_b": m2}
            cheaper = m1["nama"] if m1["harga_otr"] < m2["harga_otr"] else m2["nama"]
            diff_rp = abs(m1["harga_otr"] - m2["harga_otr"])
            more_efficient = (
                m1["nama"] if m1["konsumsi_bbm_kml"] > m2["konsumsi_bbm_kml"] else m2["nama"]
            )
            bigger_bag = m1["nama"] if m1["bagasi_liter"] >= m2["bagasi_liter"] else m2["nama"]
            reply = (
                f"Berikut perbandingan head-to-head antara **{m1['nama']}** dan **{m2['nama']}**:\n"
                f"• **Harga**: {cheaper} lebih terjangkau dengan selisih **{format_rp(diff_rp)}**.\n"
                f"• **Efisiensi**: {more_efficient} unggul secara efisiensi energi/BBM.\n"
                f"• **Kepraktisan**: {bigger_bag} memiliki kapasitas bagasi lebih besar.\n"
                "Lihat tabel spesifikasi lengkap di bawah untuk menentukan yang paling pas dengan kebutuhan Anda."
            )
        elif len(mentioned) == 1:
            m1 = RECOMMENDER.motor_by_id[mentioned[0]["id"]]
            recs = RECOMMENDER.recommend_similar_motors(m1["id"], top_k=3)
            recommendations = recs
            reply = (
                f"Anda baru menyebutkan satu motor (**{m1['nama']}**). "
                "Sebutkan satu motor lagi untuk dibandingkan, atau lihat 3 rival terdekatnya berikut:"
            )
        else:
            reply = (
                "Untuk membandingkan motor, sebutkan dua nama model yang tersedia, "
                "misalnya: *\"Bandingkan Honda PCX 160 vs Yamaha NMAX Turbo\"*."
            )

    elif intent == "cari_mirip":
        mentioned = slots.get("mentioned_motors", [])
        if mentioned:
            src = RECOMMENDER.motor_by_id[mentioned[0]["id"]]
            recommendations = RECOMMENDER.recommend_similar_motors(src["id"], top_k=req.top_k)
            reply = (
                f"Berdasarkan kemiripan fitur spesifikasi dan konteks semantik terhadap **{src['nama']}** "
                f"({src['tipe']}, {format_rp(src['harga_otr'])}), berikut {len(recommendations)} alternatif motor paling serupa:"
            )
        else:
            recommendations = RECOMMENDER.recommend(
                msg, slots=slots, mode=req.mode, top_k=req.top_k, query_embedding=query_embedding
            )
            reply = (
                "Nama motor referensi belum terdeteksi secara spesifik, jadi saya tampilkan rekomendasi "
                "terdekat berdasarkan preferensi kalimat Anda:"
            )

    else:  # cari_preferensi
        recommendations = RECOMMENDER.recommend(
            msg, slots=slots, mode=req.mode, top_k=req.top_k, query_embedding=query_embedding
        )
        mode_label = (
            "Hybrid IndoBERT + Content-Based Filtering"
            if req.mode == "bert_cbf"
            else "Baseline TF-IDF + Cosine Similarity"
        )
        summary_parts = []
        if slots["tipe"]:
            summary_parts.append(f"tipe **{'/'.join(slots['tipe'])}**")
        if slots["merek"]:
            summary_parts.append(f"merek **{'/'.join(slots['merek'])}**")
        if slots["budget_min"] and slots["budget_max"]:
            summary_parts.append(
                f"budget **{format_rp(slots['budget_min'])} – {format_rp(slots['budget_max'])}**"
            )
        elif slots["budget_max"]:
            summary_parts.append(f"budget maksimal **{format_rp(slots['budget_max'])}**")
        elif slots["budget_min"]:
            summary_parts.append(f"budget minimal **{format_rp(slots['budget_min'])}**")
        if slots["cc_target"]:
            summary_parts.append(f"kapasitas sekitar **{slots['cc_target']}cc**")
        if slots["kebutuhan"]:
            summary_parts.append(f"kebutuhan **{', '.join(slots['kebutuhan'][:3])}**")

        pref_str = (
            " untuk " + ", ".join(summary_parts)
            if summary_parts
            else " berdasarkan pemahaman konteks kalimat Anda"
        )
        top_name = recommendations[0]["motor"]["nama"] if recommendations else "-"
        reply = (
            f"Menggunakan metode **{mode_label}**, berikut {len(recommendations)} rekomendasi sepeda motor terbaik"
            f"{pref_str}. Pilihan teratas yang paling cocok adalah **{top_name}**."
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    top_motor_id = recommendations[0]["motor"]["id"] if recommendations else None
    log_id = log_chat(msg, intent, confidence, req.mode, top_motor_id, latency_ms)

    return {
        "chat_log_id": log_id,
        "reply": reply,
        "mode": req.mode,
        "backend_mode": BERT_ENGINE.backend_mode,
        "model_name": BERT_ENGINE.model_name,
        "nlu": {
            "raw_intent": raw_intent,
            "final_intent": intent,
            "confidence": confidence,
            "top_intents": nlu_out["top_intents"],
        },
        "slots": slots,
        "recommendations": recommendations,
        "comparison": comparison,
        "motor_detail": motor_detail,
        "latency_ms": latency_ms,
    }


@app.get("/api/evaluate")
def evaluate_system(refresh: bool = Query(default=False)) -> dict[str, Any]:
    global _EVAL_CACHE
    if _EVAL_CACHE is None or refresh:
        _EVAL_CACHE = run_full_evaluation(
            BERT_ENGINE, RECOMMENDER, DATA_DIR / "eval_queries.json", k=5
        )
    return _EVAL_CACHE


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest) -> dict[str, Any]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO user_feedback (timestamp, chat_log_id, rating, comment) VALUES (?, ?, ?, ?)",
        (datetime.now().isoformat(timespec="seconds"), req.chat_log_id, req.rating, req.comment),
    )
    conn.commit()
    cur.execute("SELECT COUNT(*), AVG(rating) FROM user_feedback")
    cnt, avg_rating = cur.fetchone()
    conn.close()
    return {
        "status": "saved",
        "total_feedback": cnt,
        "avg_rating": round(float(avg_rating or 0.0), 2),
    }
