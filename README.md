# MotoRec — Indonesian Motorcycle Recommendation Chatbot (IndoBERT + Hybrid CBF)

**MotoRec** is a full-stack conversational recommender system for the Indonesian motorcycle market. It combines **IndoBERT (`indobenchmark/indobert-base-p1`)** for Natural Language Understanding (NLU) and semantic encoding, a **Rule + Regex Slot & Constraint Extractor** for structured preference parsing, and a **Hybrid Content-Based Filtering (CBF)** engine for explainable motorcycle ranking and comparison.

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Dataset & NLU Coverage](#dataset--nlu-coverage)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Quick Start](#installation--quick-start)
- [Web Interface & API Endpoints](#web-interface--api-endpoints)
- [Evaluation & Benchmarking](#evaluation--benchmarking)
- [Troubleshooting](#troubleshooting)

---

## Key Features

- **IndoBERT NLU Intent Classifier:** Mean-pooled + L2-normalized `indobenchmark/indobert-base-p1` embeddings paired with a balanced `LogisticRegression` classifier (`7` distinct intents), with automatic TF-IDF fallback if PyTorch/Transformers is unavailable.
- **Indonesian Slot & Constraint Extraction:** Parses budget ranges (`min`/`max`/`target` in IDR), engine displacement (`CC`), body types (`Matic`, `Sport`, `Bebek`, `Trail`, `Listrik`), brands (`19` manufacturers), usage tags (`irit`, `harian`, `ojol`, `touring`, `nyaman`, `kencang`, `retro`, `bagasi luas`, etc.), mandatory features (`ABS`, `keyless`, `manual/clutch`), and explicit motorcycle model mentions.
- **Hybrid Content-Based Filtering (`bert_cbf`):** Combines IndoBERT semantic similarity, qualitative CBF feature matching, and hard/soft constraint compliance scoring, producing transparent per-item match reasons.
- **Item-to-Item Similarity & Side-by-Side Comparison:** Supports querying specifications for specific models, comparing two or more motorcycles, and finding similar alternatives via structured feature vectors.
- **Dual-Surface Web UI:**
  - **`/`** — Product showcase and architecture overview.
  - **`/app`** — Interactive 3-column workbench with live chatbot, NLU/slot pipeline inspector, searchable motorcycle catalog, and evaluation dashboard.
- **Built-in Research Benchmark Suite:** Compares **Hybrid IndoBERT + CBF** against a **TF-IDF + Cosine Similarity** baseline using Stratified 5-Fold Cross-Validation for NLU and Top-K ranking metrics (`Precision@K`, `Recall@K`, `MAP@K`, `NDCG@K`, and latency).

---

## System Architecture

```text
User Query (Indonesian)
   │
   ├──► BertNLUEngine (indobenchmark/indobert-base-p1, Mean Pooling + L2 Norm)
   │       └──► Intent Classification (7 intents) + Query Embedding
   │
   ├──► Slot Extractor (app/slot_extractor.py)
   │       └──► Budget, CC, Type, Brand, Usage Tags, ABS/Keyless, Mentioned Models
   │
   └──► MotorRecommender (app/recommender.py)
           ├──► bert_cbf  : IndoBERT Semantic + Structured CBF + Constraint Score
           └──► tfidf_cbf : Baseline TF-IDF Cosine Similarity
```

- **Fast Startup Caching:** Precomputes catalog and intent embeddings into `cache/*.npy` (hashed by model name, backend mode, and dataset contents) so subsequent startups load almost instantaneously.
- **Low-RAM CPU Safety:** Explicitly caps `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, and loads IndoBERT in `bfloat16` (`low_cpu_mem_usage=True`) for smooth execution on 8 GB RAM machines.
- **SQLite Telemetry:** Logs chat interactions (`chat_logs`) and user ratings (`user_feedback`) into `data/chatbot_logs.db`.

---

## Dataset & NLU Coverage

- **`data/motors.json`** — **200** Indonesian motorcycle entries across `Matic`, `Sport`, `Bebek`, `Trail`, and `Listrik` segments with OTR price, displacement (`cc`), fuel efficiency (`konsumsi_bbm_kml`), storage capacity (`bagasi_liter`), `rem_abs`, `keyless`, transmission, usage tags, and descriptions.
- **`data/intents.json`** — **142** labeled training utterances across **7** intents:
  - `cari_preferensi` (preference-based search)
  - `tanya_spesifikasi` (model specification lookup)
  - `bandingkan_motor` (head-to-head comparison)
  - `cari_mirip` (similar motorcycle recommendation)
  - `sapaan` (greetings)
  - `bantuan` (usage help)
  - `out_of_scope` (non-motorcycle queries)
- **`data/eval_queries.json`** — **30** ground-truth benchmark queries for Top-K recommender evaluation.

---

## Tech Stack

- **Backend:** Python 3.10+, FastAPI (`>=0.115.0`), Uvicorn (`>=0.32.0`), Pydantic (`>=2.9.0`), SQLite
- **NLP & ML:** HuggingFace Transformers (`>=4.46.0`), PyTorch (CPU), `indobenchmark/indobert-base-p1`, scikit-learn (`>=1.5.0`), NumPy (`>=2.0.0`), SentencePiece
- **Frontend:** Vanilla HTML/CSS/JS served via FastAPI (`GZipMiddleware` + static cache headers)

---

## Project Structure

```text
motor-chatbot-bert-cbf/
├── app/
│   ├── __init__.py
│   ├── bert_engine.py        # IndoBERT Mean Pooling, Intent Classifier & 5-Fold NLU CV
│   ├── evaluator.py          # NLU & Top-K ranking evaluator (TF-IDF vs. Hybrid BERT+CBF)
│   ├── main.py               # FastAPI server, middleware, SQLite logging & REST endpoints
│   ├── recommender.py        # Hybrid CBF + Constraint scoring & Item-to-Item similarity
│   └── slot_extractor.py     # Indonesian budget, CC, brand, type & feature parser
├── data/
│   ├── eval_queries.json     # 30 ground-truth recommender evaluation queries
│   ├── intents.json          # 142 labeled NLU utterances (7 intents)
│   └── motors.json           # 200 motorcycle catalog dataset
├── scripts/
│   ├── apply_revisi_4_10.py
│   ├── record_chatbot_demo.py
│   ├── record_demo.py
│   ├── rekap_skripsi_otomatis.py
│   ├── run_benchmark.py      # CLI benchmark runner (5-Fold NLU + MAP@5/NDCG@5)
│   └── train_indobert_finetune.py
├── static/                   # Web UI pages (index.html, app.html, demo.html) & assets
├── Buka_MotoRec.bat          # 1-click Windows launcher
├── Buka_MotoRec.ps1          # PowerShell 1-click launcher
├── Buka_MotoRec_LAN.bat      # LAN mode launcher for mobile testing (0.0.0.0)
├── DESIGN.md                 # Visual design specification
├── requirements.txt          # Core production dependencies
├── requirements-dev.txt      # Optional tooling (Playwright, imageio-ffmpeg)
└── run.py                    # Python launcher with automatic port detection & browser open
```

---

## Installation & Quick Start

### Option 1: 1-Click Windows Launcher
Double-click **`Buka_MotoRec.bat`** (or run `.\Buka_MotoRec.ps1` in PowerShell). The script automatically:
1. Creates a local `.venv` and installs PyTorch CPU + `requirements.txt` if missing.
2. Finds the first available port starting at `8000` (falling back through `8010`).
3. Waits for `/api/health` and opens the web UI in your browser.

To expose the server on your local Wi-Fi/hotspot for mobile testing, run **`Buka_MotoRec_LAN.bat`** (or `python run.py --lan`).

### Option 2: Manual Terminal Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/dimsmadani/motor-chatbot-bert-cbf.git
   cd motor-chatbot-bert-cbf
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

3. **Start the application:**
   ```bash
   python run.py
   ```
   Use `--no-browser` or `--port 8000` to customize startup:
   ```bash
   python run.py --no-browser --port 8000
   ```

---

## Web Interface & API Endpoints

### Web Routes
- `GET /` — MotoRec product showcase & architecture summary
- `GET /app` — Interactive chatbot workbench, catalog explorer, and evaluation view
- `GET /demo` — Local demo video viewer page

### REST API
- `GET /api/health` — Engine mode (`indobert` or `fallback_tfidf`), startup time, and catalog readiness
- `GET /api/motors` — Search and filter the 200-motorcycle catalog
- `GET /api/similar/{motor_id}` — Item-to-item CBF recommendations for a given motorcycle
- `POST /api/chat` — Main conversational endpoint returning intent, confidence, extracted slots, ranked recommendations, and score breakdowns
- `GET /api/evaluate` — Runs and caches full NLU + Top-K comparison metrics
- `POST /api/feedback` — Stores user star ratings and comments in SQLite

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

---

## Evaluation & Benchmarking

Run the CLI benchmark script to execute Stratified 5-Fold Cross-Validation on NLU intents and compare `tfidf_cbf` vs. `bert_cbf` across all 30 test queries (`Precision@5`, `Recall@5`, `MAP@5`, `NDCG@5`, and mean latency):

```bash
python scripts/run_benchmark.py
```

---

## Troubleshooting

- **First startup downloads IndoBERT:** On the first run with internet access, HuggingFace downloads `indobenchmark/indobert-base-p1` (~420 MB) into your local HuggingFace cache. Subsequent runs load locally.
- **Offline / Fallback Mode:** If HuggingFace or PyTorch is unavailable, `BertNLUEngine` automatically switches to `fallback_tfidf` so the API and web UI remain functional.
- **Port `8000` already in use:** `run.py` automatically scans ports `8000`–`8010` and binds to the first available port.
