"""DistilBERT modelinin fine-tuning (ince ayar) eğitim betiği.

Bu betik:
1. Kaydedilmiş eğitim (`train.csv`) ve doğrulama (`val.csv`) kümelerini yükler.
2. `distilbert-base-uncased` modelini 2 sınıflı (UNANSWERABLE=0, ANSWERABLE=1)
   sınıflandırma için hazırlar.
3. Donanım kontrolü yaparak Apple Silicon MPS / CUDA GPU / CPU üzerinde eğitimi yürütür.
4. Her epoch sonunda eğitim ve doğrulama kayıplarını (loss) ile doğrulama
   metriklerini kaydeder ve en iyi modeli diske yazar.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.data_loader import load_saved_splits
from src.transformer_model import (
    DEFAULT_MODEL_NAME,
    TRANSFORMER_SAVE_DIR,
    SquadPairDataset,
    get_device,
    load_classification_model,
    load_tokenizer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def set_seed(seed: int = 42) -> None:
    """Tekrarlanabilir sonuçlar için rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float]:
    """Doğrulama kümesi üzerinde ortalama kayıp, Accuracy ve F1 skorunu hesaplar."""
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.item())
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())

    avg_loss = total_loss / max(len(dataloader), 1)
    acc = float(accuracy_score(all_labels, all_preds))
    f1 = float(f1_score(all_labels, all_preds, zero_division=0))
    return avg_loss, acc, f1


def train_distilbert(
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 16,
    epochs: int = 3,
    max_length: int = 256,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    seed: int = 42,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    """DistilBERT modelini eğitir, en iyi ağırlıkları kaydeder ve eğitim geçmişini döndürür."""
    set_seed(seed)
    device = get_device()
    target_dir = Path(save_dir) if save_dir else TRANSFORMER_SAVE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Kullanılan cihaz: {device}")
    print(f"Parametreler: batch_size={batch_size}, epochs={epochs}, max_length={max_length}, lr={learning_rate}")

    train_df, val_df, _ = load_saved_splits()

    tokenizer = load_tokenizer(model_name)
    model = load_classification_model(model_name, num_labels=2)
    model.to(device)

    train_dataset = SquadPairDataset(
        questions=train_df["question"].tolist(),
        contexts=train_df["context"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )
    val_dataset = SquadPairDataset(
        questions=val_df["question"].tolist(),
        contexts=val_df["context"].tolist(),
        labels=val_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    total_start = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_train_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=True)
        for batch in progress:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_train_loss += float(loss.item())
            progress.set_postfix({"train_loss": f"{loss.item():.4f}"})

        avg_train_loss = running_train_loss / max(len(train_loader), 1)
        val_loss, val_acc, val_f1 = evaluate_epoch(model, val_loader, device)
        epoch_seconds = round(time.time() - epoch_start, 2)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
            "duration_seconds": epoch_seconds,
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch}/{epochs} tamamlandı ({epoch_seconds}s) | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}"
        )

        # En iyi modeli kaydet (öncelik en yüksek val_f1, eşitlikte en düşük val_loss)
        is_better = (val_f1 > best_val_f1) or (np.isclose(val_f1, best_val_f1) and val_loss < best_val_loss)
        if is_better:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            model.save_pretrained(target_dir)
            tokenizer.save_pretrained(target_dir)
            print(f"  -> Yeni en iyi model kaydedildi: {target_dir} (Epoch {epoch})")

        if device.type == "mps":
            torch.mps.empty_cache()

    total_seconds = round(time.time() - total_start, 2)
    training_summary = {
        "base_model": model_name,
        "device": str(device),
        "config": {
            "batch_size": batch_size,
            "epochs": epochs,
            "max_length": max_length,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
        },
        "best_epoch": best_epoch,
        "best_val_f1": round(best_val_f1, 4),
        "best_val_loss": round(best_val_loss, 4),
        "total_duration_seconds": total_seconds,
        "save_dir": str(target_dir),
        "history": history,
    }

    with open(RESULTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(training_summary, f, ensure_ascii=False, indent=2)

    return training_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SQuAD 2.0 için DistilBERT eğitimi")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch boyutu (varsayılan: 16)")
    parser.add_argument("--epochs", type=int, default=3, help="Epoch sayısı (varsayılan: 3)")
    parser.add_argument("--max-length", type=int, default=256, help="Maksimum token uzunluğu (varsayılan: 256)")
    parser.add_argument("--lr", type=float, default=2e-5, help="Öğrenme oranı (varsayılan: 2e-5)")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu (varsayılan: 42)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = train_distilbert(
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_length=args.max_length,
        learning_rate=args.lr,
        seed=args.seed,
    )
    print("\nEğitim özeti:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
