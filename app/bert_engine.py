"""
BERT / IndoBERT NLU & Semantic Embedding Engine.
Menggunakan pre-trained model `indobenchmark/indobert-base-p1` melalui HuggingFace Transformers
untuk:
  1. Menghasilkan representasi vektor semantik (Mean Pooling + L2 Normalization).
  2. Klasifikasi Intent (Intent Classification) dengan LogisticRegression di atas embedding IndoBERT.
  3. Evaluasi NLU (Accuracy, Precision, Recall, F1-Score, Confusion Matrix) menggunakan Stratified K-Fold.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold

from app.config import settings

MODEL_NAME = settings.bert_model_name


class BertNLUEngine:
    def __init__(self, intents_path: Path, cache_dir: Path) -> None:
        self.intents_path = intents_path
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.model_name = MODEL_NAME
        self.backend_mode = "initializing"
        self.device = "cpu"
        self.tokenizer = None
        self.model = None
        self.torch = None

        # Fallback encoder jika PyTorch/Transformers tidak tersedia
        self._fallback_vectorizer: TfidfVectorizer | None = None

        with open(intents_path, "r", encoding="utf-8") as f:
            self.intent_samples: list[dict[str, str]] = json.load(f)

        self.intent_texts = [item["text"] for item in self.intent_samples]
        self.intent_labels = [item["intent"] for item in self.intent_samples]
        self.unique_intents = sorted(set(self.intent_labels))

        self.intent_embeddings: np.ndarray | None = None
        self.classifier = LogisticRegression(C=4.0, max_iter=1000, class_weight="balanced")

        self._load_backbone()
        self._train_intent_classifier()

    def _load_backbone(self) -> None:
        if settings.force_fallback:
            self.backend_mode = "fallback_tfidf"
            self._fallback_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=1
            )
            self._fallback_vectorizer.fit(self.intent_texts)
            return
        try:
            # Inisialisasi buffer BLAS (numpy + scipy/sklearn) sebelum PyTorch memuat bobot
            np.dot(np.ones((4, 4), dtype=np.float32), np.ones((4, 4), dtype=np.float32))
            LogisticRegression(max_iter=10).fit(
                np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32), [0, 1]
            )

            import torch
            from transformers import AutoModel, AutoTokenizer

            self.torch = torch
            torch.set_num_threads(min(2, os.cpu_count() or 2))
            # Gunakan cache safetensors bfloat16 lokal (mmap hemat RAM) jika tersedia
            self.device = "cpu"
            local_bf16 = settings.local_bf16_dir
            load_source = (
                str(local_bf16)
                if (local_bf16 / "model.safetensors").exists()
                else self.model_name
            )
            self.tokenizer = AutoTokenizer.from_pretrained(load_source, use_fast=False)
            self.model = AutoModel.from_pretrained(
                load_source,
                low_cpu_mem_usage=True,
                dtype=torch.bfloat16,
            )
            self.model.to(self.device)
            self.model.eval()
            self.backend_mode = "indobert"
        except Exception as exc:
            print(f"[WARN] Gagal memuat IndoBERT ({exc}). Beralih ke mode fallback TF-IDF.")
            self.backend_mode = "fallback_tfidf"
            self._fallback_vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=1
            )
            self._fallback_vectorizer.fit(self.intent_texts)

    def _hash_texts(self, texts: list[str]) -> str:
        payload = json.dumps({"model": self.model_name, "mode": self.backend_mode, "texts": texts}, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def encode_texts(self, texts: list[str], cache_key: str | None = None) -> np.ndarray:
        """Menghasilkan L2-normalized embeddings (N, D) untuk daftar teks."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        cache_file = None
        if cache_key:
            h = self._hash_texts(texts)
            cache_file = self.cache_dir / f"{cache_key}_{self.backend_mode}_{h}.npy"
            if cache_file.exists():
                return np.load(cache_file)

        if self.backend_mode == "indobert" and self.model is not None and self.tokenizer is not None:
            torch = self.torch
            all_vecs = []
            batch_size = 8
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    encoded = self.tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=128,
                        return_tensors="pt",
                    ).to(self.device)
                    outputs = self.model(**encoded)
                    token_embeddings = outputs.last_hidden_state.float()  # (B, L, H)
                    attention_mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                    sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
                    sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                    mean_pooled = sum_embeddings / sum_mask
                    # L2 normalization
                    normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
                    all_vecs.append(normalized.cpu().numpy().astype(np.float32))
            embeddings = np.vstack(all_vecs)
        else:
            assert self._fallback_vectorizer is not None
            mat = self._fallback_vectorizer.transform(texts).toarray().astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            embeddings = mat / norms

        if cache_file is not None:
            np.save(cache_file, embeddings)
        return embeddings

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_texts([text])[0]

    def _train_intent_classifier(self) -> None:
        self.intent_embeddings = self.encode_texts(self.intent_texts, cache_key="intents")
        self.classifier.fit(self.intent_embeddings, self.intent_labels)

    def predict_intent(self, text: str) -> dict[str, Any]:
        vec = self.encode_query(text).reshape(1, -1)
        probs = self.classifier.predict_proba(vec)[0]
        classes = list(self.classifier.classes_)
        best_idx = int(np.argmax(probs))
        ranked = sorted(
            [{"intent": classes[i], "confidence": round(float(probs[i]), 4)} for i in range(len(classes))],
            key=lambda x: x["confidence"],
            reverse=True,
        )
        return {
            "intent": classes[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "top_intents": ranked[:3],
            "embedding": vec[0],
        }

    def evaluate_nlu_cv(self, n_splits: int = 5) -> dict[str, Any]:
        """Evaluasi objektif Intent Classification menggunakan Stratified 5-Fold Cross Validation."""
        assert self.intent_embeddings is not None
        X = self.intent_embeddings
        y = np.array(self.intent_labels)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        y_true_all: list[str] = []
        y_pred_all: list[str] = []

        for train_idx, test_idx in skf.split(X, y):
            clf = LogisticRegression(C=4.0, max_iter=1000, class_weight="balanced")
            clf.fit(X[train_idx], y[train_idx])
            preds = clf.predict(X[test_idx])
            y_true_all.extend(y[test_idx].tolist())
            y_pred_all.extend(preds.tolist())

        report = classification_report(
            y_true_all, y_pred_all, labels=self.unique_intents, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_true_all, y_pred_all, labels=self.unique_intents).tolist()

        per_class = []
        for label in self.unique_intents:
            row = report[label]
            per_class.append(
                {
                    "intent": label,
                    "precision": round(float(row["precision"]), 4),
                    "recall": round(float(row["recall"]), 4),
                    "f1_score": round(float(row["f1-score"]), 4),
                    "support": int(row["support"]),
                }
            )

        return {
            "model": self.model_name if self.backend_mode == "indobert" else "Fallback TF-IDF",
            "backend_mode": self.backend_mode,
            "validation_method": f"Stratified {n_splits}-Fold Cross Validation",
            "total_samples": len(y_true_all),
            "accuracy": round(float(accuracy_score(y_true_all, y_pred_all)), 4),
            "macro_precision": round(
                float(precision_score(y_true_all, y_pred_all, average="macro", zero_division=0)), 4
            ),
            "macro_recall": round(
                float(recall_score(y_true_all, y_pred_all, average="macro", zero_division=0)), 4
            ),
            "macro_f1": round(
                float(f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)), 4
            ),
            "per_class": per_class,
            "labels": self.unique_intents,
            "confusion_matrix": cm,
        }
