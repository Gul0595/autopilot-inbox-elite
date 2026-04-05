"""
app/training/train_classifier.py

Fine-tune DistilBERT for multi-head email classification.
Trains four separate classification heads:
  - actionability (2 classes)
  - priority (4 classes)
  - intent (6 classes)
  - sentiment (4 classes)

Optimized for RTX 4050 (6GB VRAM):
  - Batch size 16 with gradient accumulation × 2
  - Mixed precision (fp16)
  - ~30 min per head on RTX 4050

Usage:
  python -m app.training.train_classifier --head all
  python -m app.training.train_classifier --head intent
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from datasets import Dataset
from loguru import logger
from sklearn.model_selection import train_test_split
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report


# ─── Config ───────────────────────────────────────────────────────────────────

DATA_PATH = Path("data/processed/emails.jsonl")
MODEL_BASE = "distilbert-base-uncased"
OUTPUT_BASE = Path("models/email_classifier")

HEAD_CONFIG = {
    "actionability": {
        "labels": ["non-actionable", "actionable"],
        "label_key": "actionability",
    },
    "priority": {
        "labels": ["low", "medium", "high", "urgent"],
        "label_key": "priority",
    },
    "intent": {
        "labels": ["invoice", "meeting_request", "approval", "follow_up", "info", "spam"],
        "label_key": "intent",
    },
    "sentiment": {
        "labels": ["positive", "neutral", "negative", "frustrated"],
        "label_key": "sentiment",
    },
}


# ─── Trainer ──────────────────────────────────────────────────────────────────

class ClassifierTrainer:
    def __init__(self):
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_BASE)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Training on: {self.device}")
        if self.device == "cuda":
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    def load_data(self) -> list[dict]:
        samples = []
        with open(DATA_PATH) as f:
            for line in f:
                samples.append(json.loads(line.strip()))
        logger.info(f"Loaded {len(samples)} training samples")
        return samples

    def train_head(self, head_name: str, samples: list[dict]):
        config = HEAD_CONFIG[head_name]
        labels = config["labels"]
        label_key = config["label_key"]
        label2id = {l: i for i, l in enumerate(labels)}
        id2label = {i: l for l, i in label2id.items()}
        num_labels = len(labels)

        output_dir = OUTPUT_BASE / head_name
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"\n{'='*50}")
        logger.info(f"Training head: {head_name} ({num_labels} classes)")
        logger.info(f"{'='*50}")

        # Prepare data
        texts = [f"Subject: {s['subject']}\n\n{s['body']}" for s in samples]
        label_ids = [label2id.get(s["labels"][label_key], 0) for s in samples]

        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, label_ids, test_size=0.15, stratify=label_ids, random_state=42
        )

        def tokenize(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=512,
                padding=False,
            )

        train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
        val_ds = Dataset.from_dict({"text": val_texts, "label": val_labels})
        train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
        val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])

        # Model
        model = DistilBertForSequenceClassification.from_pretrained(
            MODEL_BASE,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )

        # RTX 4050-optimized training args
        args = TrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            num_train_epochs=5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=32,
            gradient_accumulation_steps=2,
            warmup_ratio=0.1,
            weight_decay=0.01,
            learning_rate=2e-5,
            fp16=self.device == "cuda",
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            logging_steps=10,
            dataloader_num_workers=2,
            report_to="none",
        )

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return {
                "accuracy": accuracy_score(labels, preds),
                "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
                "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
            }

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPadding(self.tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        trainer.train()

        # Save best model
        trainer.save_model(str(output_dir))
        self.tokenizer.save_pretrained(str(output_dir))

        # Final evaluation
        results = trainer.evaluate()
        logger.info(f"\n{head_name} results:")
        logger.info(f"  Accuracy:    {results['eval_accuracy']:.4f}")
        logger.info(f"  F1 (macro):  {results['eval_f1_macro']:.4f}")
        logger.info(f"  F1 (wtd):    {results['eval_f1_weighted']:.4f}")

        # Full classification report
        preds_output = trainer.predict(val_ds)
        preds = np.argmax(preds_output.predictions, axis=-1)
        report = classification_report(val_labels, preds, target_names=labels)
        logger.info(f"\nClassification Report:\n{report}")

        # Save results
        (output_dir / "eval_results.json").write_text(json.dumps(results, indent=2))
        return results

    def train_all(self):
        samples = self.load_data()
        all_results = {}
        for head in HEAD_CONFIG:
            results = self.train_head(head, samples)
            all_results[head] = results

        logger.info("\n" + "="*50)
        logger.info("ALL HEADS TRAINED")
        logger.info("="*50)
        for head, res in all_results.items():
            logger.info(
                f"{head:15s}: acc={res['eval_accuracy']:.3f} "
                f"f1={res['eval_f1_macro']:.3f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", default="all", choices=["all"] + list(HEAD_CONFIG.keys()))
    args = parser.parse_args()

    trainer = ClassifierTrainer()
    if args.head == "all":
        trainer.train_all()
    else:
        samples = trainer.load_data()
        trainer.train_head(args.head, samples)
