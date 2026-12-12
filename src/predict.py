"""Eğitilmiş Baseline ve DistilBERT modelleriyle tahmin (inference) modülü.

Bu modül hem değerlendirme (`evaluate.py`) hem de Streamlit web arayüzü (`app.py`)
tarafından kullanılır; soru ve paragraf ikilileri için sınıf tahmini ve olasılık
tabanlı güven skoru üretir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baseline_model import MODELS_DIR, BaselineSimilarityModel
from src.transformer_model import (
    TRANSFORMER_SAVE_DIR,
    SquadPairDataset,
    get_device,
    load_classification_model,
    load_tokenizer,
)

TURKISH_MESSAGES = {
    0: "Cevap bulunamadı.",
    1: "Cevap bulunabilir.",
}

LABEL_NAMES = {
    0: "UNANSWERABLE",
    1: "ANSWERABLE",
}


class TransformerPredictor:
    """Kaydedilmiş DistilBERT modelini yükleyip olasılık ve sınıf tahmini üreten sarmalayıcı."""

    def __init__(self, model_dir: Path | None = None, max_length: int = 256) -> None:
        self.model_dir = Path(model_dir) if model_dir else TRANSFORMER_SAVE_DIR
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Eğitilmiş DistilBERT klasörü bulunamadı: {self.model_dir}. "
                "Önce `python -m src.train` çalıştırın."
            )
        self.device = get_device()
        self.max_length = max_length
        self.tokenizer = load_tokenizer(self.model_dir)
        self.model = load_classification_model(self.model_dir, num_labels=2)
        self.model.to(self.device)
        self.model.eval()

    def predict_batch(
        self,
        questions: Sequence[str],
        contexts: Sequence[str],
        batch_size: int = 32,
    ) -> dict[str, np.ndarray]:
        """Birden fazla (soru, paragraf) çifti için olasılık ve sınıf tahmini döndürür."""
        dataset = SquadPairDataset(
            questions=questions,
            contexts=contexts,
            labels=None,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_probs: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
                all_probs.append(probs)

        probs_arr = np.vstack(all_probs)
        preds = np.argmax(probs_arr, axis=1)
        confidences = np.max(probs_arr, axis=1)
        return {
            "predictions": preds,
            "probabilities": probs_arr,
            "confidences": confidences,
        }

    def predict_one(self, question: str, context: str) -> dict[str, Any]:
        """Tek bir soru ve paragraf için okunabilir tahmin sonucu sözlüğü döndürür."""
        if not question.strip() or not context.strip():
            raise ValueError("Soru ve paragraf alanları boş bırakılamaz.")

        out = self.predict_batch([question], [context], batch_size=1)
        pred = int(out["predictions"][0])
        probs = out["probabilities"][0]
        return {
            "model": "DistilBERT (Transformer)",
            "label_id": pred,
            "label": LABEL_NAMES[pred],
            "label_tr": TURKISH_MESSAGES[pred],
            "confidence": round(float(out["confidences"][0]), 4),
            "prob_unanswerable": round(float(probs[0]), 4),
            "prob_answerable": round(float(probs[1]), 4),
        }


def predict_with_baseline(
    question: str,
    context: str,
    model: BaselineSimilarityModel | None = None,
) -> dict[str, Any]:
    """Baseline modeli ile tek bir soru ve paragraf için tahmin üretir."""
    if not question.strip() or not context.strip():
        raise ValueError("Soru ve paragraf alanları boş bırakılamaz.")

    loaded_model = model if model is not None else BaselineSimilarityModel.load(MODELS_DIR / "baseline_model.joblib")
    out = loaded_model.predict_details([question], [context])
    pred = int(out["predictions"][0])
    probs = out["probabilities"][0]
    return {
        "model": "Baseline (TF-IDF + Cosine + Örtüşme)",
        "label_id": pred,
        "label": LABEL_NAMES[pred],
        "label_tr": TURKISH_MESSAGES[pred],
        "confidence": round(float(out["confidences"][0]), 4),
        "prob_unanswerable": round(float(probs[0]), 4),
        "prob_answerable": round(float(probs[1]), 4),
        "cosine_similarity": round(float(out["cosine_similarities"][0]), 4),
        "word_overlap": round(float(out["word_overlaps"][0]), 4),
        "similarity_score": round(float(out["scores"][0]), 4),
        "threshold": round(float(loaded_model.threshold), 4),
    }


if __name__ == "__main__":
    sample_context = (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
        "It is named after the engineer Gustave Eiffel, whose company designed and built the tower "
        "from 1887 to 1889."
    )
    sample_q_answerable = "When was the Eiffel Tower built?"
    sample_q_unanswerable = "What color was the Eiffel Tower painted in 1920?"

    baseline = BaselineSimilarityModel.load()
    print("--- Baseline Örnek Test ---")
    print("Cevaplanabilir soru:", predict_with_baseline(sample_q_answerable, sample_context, baseline))
    print("Cevapsız soru:", predict_with_baseline(sample_q_unanswerable, sample_context, baseline))

    if TRANSFORMER_SAVE_DIR.exists():
        transformer = TransformerPredictor()
        print("\n--- DistilBERT Örnek Test ---")
        print("Cevaplanabilir soru:", transformer.predict_one(sample_q_answerable, sample_context))
        print("Cevapsız soru:", transformer.predict_one(sample_q_unanswerable, sample_context))
