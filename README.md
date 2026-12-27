# MotoRec — Indonesian Motorcycle Recommendation Chatbot (IndoBERT + Hybrid CBF)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![IndoBERT](https://img.shields.io/badge/NLU-IndoBERT%20%2B%20Hybrid%20CBF-c8231c)
![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

**MotoRec** is a full-stack conversational recommender system for the Indonesian motorcycle market. It combines **IndoBERT (`indobenchmark/indobert-base-p1`)** for Natural Language Understanding (NLU) and semantic encoding, a **Rule + Regex Slot & Constraint Extractor** for structured preference parsing, and a **Hybrid Content-Based Filtering (CBF)** engine for explainable motorcycle ranking and comparison.

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Dataset & NLU Coverage](#dataset--nlu-coverage)
- [Project Structure](#project-structure)
- [Environment Configuration (.env)](#environment-configuration-env)
- [Installation & Quick Start (Local & Docker)](#installation--quick-start-local--docker)
- [Web Interface & API Endpoints](#web-interface--api-endpoints)
- [Evaluation, Benchmarking & pytest](#evaluation-benchmarking--pytest)
- [Troubleshooting](#troubleshooting)

---

## Key Features

- **IndoBERT NLU Intent Classifier:** Mean-pooled + L2-normalized `indobenchmark/indobert-base-p1` embeddings paired with a balanced `LogisticRegression` classifier (`7` distinct intents), with automatic TF-IDF fallback if PyTorch/Transformers is unavailable or disabled via `MOTOREC_FORCE_FALLBACK=1`.
- **Indonesian Slot & Constraint Extraction:** Parses budget ranges (`min`/`max`/`target` in IDR), engine displacement (`CC`), body types (`Matic`, `Sport`, `Bebek`, `Trail`, `Listrik`), brands (`19` manufacturers), usage tags (`irit`, `harian`, `ojol`, `touring`, `nyaman`, `kencang`, `retro`, `bagasi luas`, etc.), mandatory features (`ABS`, `keyless`, `manual/clutch`), and explicit motorcycle model mentions.
- **Hybrid Content-Based Filtering (`bert_cbf`):** Combines IndoBERT semantic similarity (25%), qualitative CBF feature matching (30%), and hard/soft constraint compliance scoring (45%), producing transparent per-item match reasons.
- **Item-to-Item Similarity & Side-by-Side Comparison:** Supports querying specifications for specific models, comparing two motorcycles head-to-head, and finding similar alternatives via structured feature vectors.
- **Modular Dual-Surface Web UI:**
  - **`/`** — Product showcase and architecture overview.
  - **`/app`** — Interactive 3-column workbench (`static/assets/app/`) with modular CSS, ES-module views (`chat.js`, `catalog.js`, `evaluation.js`), reusable card/SVG chart components, and live NLU/slot pipeline inspector.
- **Built-in Research Benchmark & Automated `pytest` Suite:** Compares **Hybrid IndoBERT + CBF** against **TF-IDF + Cosine Similarity** via Stratified 5-Fold CV (`95.07%` NLU accuracy, `94.48%` Macro F1, `91.35%` MAP@5, `94.33%` NDCG@5).

---

## System Architecture

```text
User Query (Indonesian)
   │
   ├──► BertNLUEngine (app/bert_engine.py — IndoBERT Mean Pooling + L2 Norm)
   │       └──► Intent Classification (7 intents) + Query Embedding
   │
   ├──► Slot Extractor (app/slot_extractor.py)
   │       └──► Budget, CC, Type, Brand, Usage Tags, ABS/Keyless, Mentioned Models
   │
   └──► MotorRecommender (app/recommender.py)
           ├──► bert_cbf  : IndoBERT Semantic + Structured CBF + Constraint Score
           └──► tfidf_cbf : Baseline TF-IDF Cosine Similarity
```

- **Centralized `.env` Configuration:** All runtime knobs (model name, thread limits, CORS origins, cache/DB paths, fallback flag) are loaded via `app/config.py`.
- **Fast Startup Caching:** Precomputes catalog and intent embeddings into `cache/*.npy` hashed by model, backend mode, and dataset contents.
- **Low-RAM CPU Safety:** Caps BLAS/OpenMP threads and loads IndoBERT in `bfloat16` (`low_cpu_mem_usage=True`) for smooth execution on 8 GB RAM machines.
- **SQLite Telemetry:** Logs chat interactions (`chat_logs`) and UAT ratings (`user_feedback`) into `DB_PATH`.

---

## Dataset & NLU Coverage

- **`data/motors.json`** — **200** Indonesian motorcycle variants across `Matic`, `Sport`, `Bebek`, `Trail`, and `Listrik`.
- **`data/intents.json`** — **142** labeled training utterances across **7** intents (`cari_preferensi`, `tanya_spesifikasi`, `bandingkan_motor`, `cari_mirip`, `sapaan`, `bantuan`, `out_of_scope`).
- **`data/eval_queries.json`** — **30** ground-truth benchmark queries for Top-5 recommender evaluation.

---

## Project Structure

```text
motor-chatbot-bert-cbf/
├── app/
│   ├── __init__.py
│   ├── config.py             # Centralized .env configuration loader
│   ├── bert_engine.py        # IndoBERT Mean Pooling, Intent Classifier & 5-Fold NLU CV
│   ├── evaluator.py          # NLU & Top-K ranking evaluator (TF-IDF vs. Hybrid BERT+CBF)
│   ├── main.py               # FastAPI server, CORS/GZip middleware, SQLite logs & REST API
│   ├── recommender.py        # Hybrid CBF + Constraint scoring & Item-to-Item similarity
│   └── slot_extractor.py     # Indonesian budget, CC, brand, type & feature parser
├── static/
│   ├── index.html            # Product landing page
│   ├── app.html              # Semantic workbench shell (zero inline CSS/JS)
│   ├── demo.html             # Local demo video player
│   └── assets/
│       ├── app/
│       │   ├── app.css       # Workbench stylesheet
│       │   ├── main.js       # Workbench entrypoint & router
│       │   ├── state.js      # Centralized UI state & mode toggle
│       │   ├── utils.js      # Formatting, escaping & markdown helpers
│       │   ├── components/   # cards.js (motor/comparison/inspector), charts.js (SVG chart)
│       │   └── views/        # chat.js, catalog.js, evaluation.js
│       └── ...               # Landing page design system assets
├── data/
│   ├── eval_queries.json     # 30 ground-truth recommender evaluation queries
│   ├── intents.json          # 142 labeled NLU utterances (7 intents)
│   └── motors.json           # 200 motorcycle catalog dataset
├── tests/
│   ├── conftest.py           # Isolated temp DB/cache + fast fallback TestClient fixtures
│   ├── test_slot_extractor.py
│   ├── test_recommender.py
│   └── test_api.py
├── scripts/                  # Benchmark & utility scripts
├── .env.example              # Environment variable template (copy to .env)
├── Dockerfile                # Production Python 3.11-slim + PyTorch CPU container
├── docker-compose.yml        # Container orchestration with persistent HF/cache/log volumes
├── .dockerignore
├── pytest.ini
├── requirements.txt          # Core production dependencies
├── requirements-dev.txt      # Test (pytest, httpx) & optional demo recording dependencies
└── run.py                    # Python launcher with automatic port detection & browser open
```

---

## Environment Configuration (`.env`)

Copy `.env.example` to `.env` before customizing runtime settings:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | Runtime environment label |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server bind address and default port |
| `CORS_ORIGINS` | `http://127.0.0.1:8000,...` | Comma-separated allowed CORS origins |
| `BERT_MODEL_NAME` | `indobenchmark/indobert-base-p1` | HuggingFace transformer backbone |
| `MOTOREC_FORCE_FALLBACK` | `0` | Set `1` for fast lightweight TF-IDF mode (ideal for CI/pytest) |
| `LOCAL_BF16_DIR` | `~/.cache/motorec_indobert_bf16` | Optional local safetensors bfloat16 cache folder |
| `CACHE_DIR` | `cache` | Precomputed `.npy` embedding cache directory |
| `DB_PATH` | `data/chatbot_logs.db` | SQLite path for chat telemetry and UAT feedback |
| `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` | `2` / `1` | CPU thread caps for low-RAM stability |

---

## Installation & Quick Start (Local & Docker)

### Option 1: Docker Compose (Recommended)

```bash
cp .env.example .env
docker compose up --build -d
```

Open `http://127.0.0.1:8000` (interactive workbench at `/app`, Swagger docs at `/docs`). HuggingFace weights and SQLite logs persist across restarts via Docker volumes.

### Option 2: 1-Click Windows Launcher
Double-click **`Buka_MotoRec.bat`** (or run `.\Buka_MotoRec.ps1`). For LAN mobile testing, run **`Buka_MotoRec_LAN.bat`** (or `python run.py --lan`).

### Option 3: Manual Terminal Setup

```bash
git clone https://github.com/dimsmadani/motor-chatbot-bert-cbf.git
cd motor-chatbot-bert-cbf
cp .env.example .env

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python run.py
```

---

## Web Interface & API Endpoints

- **Web Routes:** `GET /` (landing page), `GET /app` (interactive workbench), `GET /demo` (demo viewer)
- **REST API:**
  - `GET /api/health` — Engine mode (`indobert` / `fallback_tfidf`), startup time, and catalog count
  - `GET /api/motors` — Search & filter the 200-motorcycle catalog (`tipe`, `merek`, `max_harga`, `q`)
  - `GET /api/similar/{motor_id}` — Item-to-item CBF recommendations
  - `POST /api/chat` — Main conversational endpoint returning intent, confidence, slots, recommendations & score breakdown
  - `GET /api/evaluate` — Full NLU 5-Fold CV + Top-5 benchmark metrics
  - `POST /api/feedback` — Persist UAT star ratings and comments in SQLite

---

## Evaluation, Benchmarking & `pytest`

### Automated Test Suite (`pytest`)
Install dev dependencies and run all unit & API integration tests (runs automatically in fast isolated fallback mode):

```bash
pip install -r requirements-dev.txt
pytest
```

### Full IndoBERT CLI Benchmark
```bash
python scripts/run_benchmark.py
```

---

## Troubleshooting

- **First startup downloads IndoBERT:** On the first run with internet access, HuggingFace downloads `indobenchmark/indobert-base-p1` (~420 MB) into your HuggingFace cache. Subsequent runs load locally.
- **Offline / Lightweight Mode:** Set `MOTOREC_FORCE_FALLBACK=1` in `.env` (or run offline) to use `fallback_tfidf` instantaneously.
- **Port `8000` already in use:** `run.py` automatically scans ports `8000`–`8010` and binds to the first available port.

---

## Author

**Achmad Dimas Madani** — S1 Sistem Informasi, UIN Syarif Hidayatullah Jakarta  
Portfolio: [portofolio-madani.vercel.app](https://portofolio-madani.vercel.app) · GitHub: [@dimsmadani](https://github.com/dimsmadani)
