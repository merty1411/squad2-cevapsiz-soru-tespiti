"""Hugging Face DistilBERT tabanlı ikili sınıflandırma modeli modülü.

Bu modül `distilbert-base-uncased` modelini ve tokenizer'ını kullanarak
(soru, paragraf) çiftlerini modelin beklediği `[CLS] soru [SEP] paragraf [SEP]`
biçiminde işler, 2 sınıflı (0 = UNANSWERABLE, 1 = ANSWERABLE) sınıflandırma
katmanını hazırlar ve MPS / CUDA / CPU cihaz seçimini otomatik yapar.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_NAME = "distilbert-base-uncased"
TRANSFORMER_SAVE_DIR = MODELS_DIR / "distilbert_squad2"

ID2LABEL = {0: "UNANSWERABLE", 1: "ANSWERABLE"}
LABEL2ID = {"UNANSWERABLE": 0, "ANSWERABLE": 1}


def get_device() -> torch.device:
    """Kullanılabilir en uygun donanım hızlandırıcısını seçer (MPS -> CUDA -> CPU)."""
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tokenizer(model_name_or_path: str | Path = DEFAULT_MODEL_NAME):
    """Belirtilen model adı veya yerel klasörden DistilBERT tokenizer'ını yükler."""
    return AutoTokenizer.from_pretrained(str(model_name_or_path))


def load_classification_model(
    model_name_or_path: str | Path = DEFAULT_MODEL_NAME,
    num_labels: int = 2,
):
    """2 sınıflı sıralama/sınıflandırma katmanına sahip DistilBERT modelini yükler."""
    return AutoModelForSequenceClassification.from_pretrained(
        str(model_name_or_path),
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )


class SquadPairDataset(Dataset):
    """(Soru, Paragraf) çiftlerini DistilBERT girdisine dönüştüren PyTorch Dataset sınıfı."""

    def __init__(
        self,
        questions: Sequence[str],
        contexts: Sequence[str],
        labels: Sequence[int] | None,
        tokenizer,
        max_length: int = 256,
    ) -> None:
        self.questions = list(questions)
        self.contexts = list(contexts)
        self.labels = list(labels) if labels is not None else None
        self.max_length = max_length

        # Soru (ilk metin) korunur; yalnızca uzun paragraflar (ikinci metin) kırpılır.
        # Sabit padding="max_length" Apple Silicon MPS üzerinde graf yeniden derleme
        # gecikmelerini ve bellek dalgalanmalarını önler.
        self.encodings = tokenizer(
            self.questions,
            self.contexts,
            truncation="only_second",
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item
