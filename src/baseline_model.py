"""Klasik NLP yöntemlerine dayalı Baseline sınıflandırma modeli.

Bu modül şu adımları uygular:
1. Eğitim verisindeki temizlenmiş soru ve paragraf metinleri üzerinde TF-IDF vektörleştirici eğitir.
2. Her soru-paragraf çifti için:
   - TF-IDF Cosine Similarity
   - Kelime örtüşme oranı (Word Overlap Ratio)
   hesaplar ve bunları ağırlıklı birleşik bir benzerlik skorunda birleştirir.
3. Doğrulama (validation) verisi üzerinde F1 skorunu maksimize eden en iyi eşik değeri
   (threshold) ve ağırlık katsayısını (alpha) seçer. Test verisine kesinlikle bakmaz.
4. Modeli `models/baseline_model.joblib` olarak kaydeder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.preprocessing import compute_word_overlap_ratio, tokenize_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


class BaselineSimilarityModel:
    """TF-IDF Cosine Similarity ve kelime örtüşme oranına dayalı eşik sınıflandırıcısı."""

    def __init__(self, max_features: int = 25000, ngram_range: tuple[int, int] = (1, 2)) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        self.alpha: float = 0.5  # Cosine similarity ağırlığı; (1 - alpha) kelime örtüşmesi ağırlığı
        self.threshold: float = 0.5
        self.score_scale: float = 10.0  # Eşik etrafında olasılık kalibrasyon ölçeği
        self.is_fitted: bool = False
        self.val_tuning_summary: dict[str, Any] = {}

    @staticmethod
    def _clean_pair(question: str, context: str) -> tuple[str, str]:
        q_clean = " ".join(tokenize_text(question, remove_stopwords=True))
        c_clean = " ".join(tokenize_text(context, remove_stopwords=True))
        return q_clean, c_clean

    def fit_vectorizer(self, train_df: pd.DataFrame) -> None:
        """TF-IDF sözlüğünü yalnızca eğitim verisi üzerinde öğrenir (veri sızıntısını önler)."""
        cleaned_pairs = [self._clean_pair(q, c) for q, c in zip(train_df["question"], train_df["context"])]
        corpus = [text for pair in cleaned_pairs for text in pair if text]
        if not corpus:
            raise ValueError("Eğitim metinleri boş olduğu için TF-IDF eğitilemedi.")
        self.vectorizer.fit(corpus)
        self.is_fitted = True

    def compute_features(self, questions: list[str], contexts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Her (soru, paragraf) çifti için cosine_sim ve word_overlap dizilerini hesaplar."""
        if not self.is_fitted:
            raise RuntimeError("Model henüz eğitilmemiş. Önce `fit` çağırın.")

        q_clean_list = []
        c_clean_list = []
        overlaps = []
        for q, c in zip(questions, contexts):
            q_clean, c_clean = self._clean_pair(q, c)
            q_clean_list.append(q_clean)
            c_clean_list.append(c_clean)
            overlaps.append(compute_word_overlap_ratio(q, c, remove_stopwords=True))

        q_vecs = self.vectorizer.transform(q_clean_list)
        c_vecs = self.vectorizer.transform(c_clean_list)
        # TF-IDF vektörleri L2-normalize edilmiş olduğu için nokta çarpım = cosine similarity
        cosine_sims = np.asarray(q_vecs.multiply(c_vecs).sum(axis=1)).ravel()
        return cosine_sims, np.asarray(overlaps, dtype=float)

    def combine_scores(self, cosine_sims: np.ndarray, overlaps: np.ndarray, alpha: float | None = None) -> np.ndarray:
        """Cosine similarity ve kelime örtüşme oranını tek bir benzerlik skorunda birleştirir."""
        w = self.alpha if alpha is None else alpha
        return w * cosine_sims + (1.0 - w) * overlaps

    def tune_threshold(self, val_df: pd.DataFrame) -> dict[str, Any]:
        """En iyi ağırlık (alpha) ve eşik değeri (threshold) doğrulama verisinde belirler."""
        y_val = val_df["label"].to_numpy()
        cosine_sims, overlaps = self.compute_features(
            val_df["question"].tolist(),
            val_df["context"].tolist(),
        )

        best_macro_f1 = -1.0
        best_acc = -1.0
        best_alpha = 0.5
        best_threshold = 0.5

        alpha_candidates = [0.0, 0.25, 0.5, 0.75, 1.0]
        threshold_candidates = np.linspace(0.05, 0.90, 171)

        for alpha in alpha_candidates:
            scores = self.combine_scores(cosine_sims, overlaps, alpha=alpha)
            for thr in threshold_candidates:
                preds = (scores >= thr).astype(int)
                # Her iki sınıfı da dengeli ayırt edebilmek için Macro-F1 optimize edilir
                macro_f1 = f1_score(y_val, preds, average="macro", zero_division=0)
                acc = accuracy_score(y_val, preds)
                if (macro_f1 > best_macro_f1) or (np.isclose(macro_f1, best_macro_f1) and acc > best_acc):
                    best_macro_f1 = float(macro_f1)
                    best_acc = float(acc)
                    best_alpha = float(alpha)
                    best_threshold = float(round(thr, 4))

        self.alpha = best_alpha
        self.threshold = best_threshold

        best_scores = self.combine_scores(cosine_sims, overlaps, alpha=best_alpha)
        score_std = float(np.std(best_scores))
        self.score_scale = 1.0 / max(score_std, 1e-4)

        val_preds = (best_scores >= self.threshold).astype(int)
        self.val_tuning_summary = {
            "best_alpha_cosine_weight": self.alpha,
            "best_overlap_weight": round(1.0 - self.alpha, 4),
            "best_threshold": self.threshold,
            "score_scale": round(self.score_scale, 4),
            "val_accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
            "val_precision": round(float(precision_score(y_val, val_preds, zero_division=0)), 4),
            "val_recall": round(float(recall_score(y_val, val_preds, zero_division=0)), 4),
            "val_f1": round(float(f1_score(y_val, val_preds, zero_division=0)), 4),
        }
        return self.val_tuning_summary

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, Any]:
        """Modeli eğitim verisiyle kurar ve eşik değerini doğrulama verisiyle ayarlar."""
        self.fit_vectorizer(train_df)
        return self.tune_threshold(val_df)

    def predict_details(self, questions: list[str], contexts: list[str]) -> dict[str, np.ndarray]:
        """Sınıf tahmini, olasılıklar, cosine similarity ve kelime örtüşmesini döndürür."""
        cosine_sims, overlaps = self.compute_features(questions, contexts)
        scores = self.combine_scores(cosine_sims, overlaps)
        preds = (scores >= self.threshold).astype(int)

        # Sigmoid dönüşümü: score == threshold noktasında P(ANSWERABLE) = 0.50 olur
        logits = np.clip(self.score_scale * (scores - self.threshold), -30.0, 30.0)
        prob_answerable = 1.0 / (1.0 + np.exp(-logits))
        probs = np.column_stack([1.0 - prob_answerable, prob_answerable])
        confidences = np.maximum(probs[:, 0], probs[:, 1])

        return {
            "predictions": preds,
            "probabilities": probs,
            "confidences": confidences,
            "scores": scores,
            "cosine_similarities": cosine_sims,
            "word_overlaps": overlaps,
        }

    def predict_proba(self, questions: list[str], contexts: list[str]) -> np.ndarray:
        """[P(UNANSWERABLE), P(ANSWERABLE)] olasılık matrisini döndürür."""
        return self.predict_details(questions, contexts)["probabilities"]

    def predict(self, questions: list[str], contexts: list[str]) -> np.ndarray:
        """İkili sınıf tahminlerini (0 veya 1) döndürür."""
        return self.predict_details(questions, contexts)["predictions"]

    def save(self, path: Path | None = None) -> Path:
        """Eğitilmiş baseline modelini diske kaydeder."""
        save_path = Path(path) if path else MODELS_DIR / "baseline_model.joblib"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, save_path)
        return save_path

    @classmethod
    def load(cls, path: Path | None = None) -> "BaselineSimilarityModel":
        """Kaydedilmiş baseline modelini diskten yükler."""
        load_path = Path(path) if path else MODELS_DIR / "baseline_model.joblib"
        if not load_path.exists():
            raise FileNotFoundError(f"Baseline model dosyası bulunamadı: {load_path}")
        return joblib.load(load_path)


def train_and_evaluate_baseline() -> dict[str, Any]:
    """Baseline modelini eğitir, doğrulama eşiği seçer ve test tahminlerini kaydeder."""
    from src.data_loader import load_saved_splits

    train_df, val_df, test_df = load_saved_splits()

    model = BaselineSimilarityModel()
    val_summary = model.fit(train_df, val_df)
    model_path = model.save()

    # Test verisi üzerinde tahmin (eşik değerine dokunmadan!)
    test_out = model.predict_details(test_df["question"].tolist(), test_df["context"].tolist())
    y_test = test_df["label"].to_numpy()
    y_pred = test_out["predictions"]

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(
        {
            "id": test_df["id"],
            "y_true": y_test,
            "y_pred": y_pred,
            "prob_unanswerable": test_out["probabilities"][:, 0],
            "prob_answerable": test_out["probabilities"][:, 1],
            "confidence": test_out["confidences"],
            "similarity_score": test_out["scores"],
            "cosine_similarity": test_out["cosine_similarities"],
            "word_overlap": test_out["word_overlaps"],
        }
    )
    pred_df.to_csv(RESULTS_DIR / "baseline_test_predictions.csv", index=False)

    summary = {
        "model_path": str(model_path),
        "validation_tuning": val_summary,
        "test_metrics": test_metrics,
    }
    with open(RESULTS_DIR / "baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    print("Baseline model eğitiliyor ve test ediliyor...")
    result = train_and_evaluate_baseline()
    print(json.dumps(result, ensure_ascii=False, indent=2))
