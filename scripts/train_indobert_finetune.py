"""
Contoh Script Full Fine-Tuning IndoBERT (AutoModelForSequenceClassification)
untuk klasifikasi intent chatbot rekomendasi sepeda motor.
Dapat digunakan di Google Colab (GPU) atau Laptop GPU untuk eksperimen Bab IV Skripsi.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_NAME = "indobenchmark/indobert-base-p1"


class IntentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main() -> None:
    with open(BASE_DIR / "data" / "intents.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = [d["text"] for d in data]
    labels_str = [d["intent"] for d in data]
    unique_labels = sorted(set(labels_str))
    label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    labels = [label2id[l] for l in labels_str]

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(X_train, truncation=True, padding=True, max_length=96)
    val_enc = tokenizer(X_val, truncation=True, padding=True, max_length=96)

    train_ds = IntentDataset(train_enc, y_train)
    val_ds = IntentDataset(val_enc, y_val)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(unique_labels),
        id2label=id2label,
        label2id=label2id,
    )

    output_dir = BASE_DIR / "artifacts" / "indobert_intent_finetuned"
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=8,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=3e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("Hasil Evaluasi Fine-Tuned IndoBERT:", metrics)
    model.save_pretrained(output_dir / "best_model")
    tokenizer.save_pretrained(output_dir / "best_model")
    print(f"Model tersimpan di: {output_dir / 'best_model'}")


if __name__ == "__main__":
    main()
