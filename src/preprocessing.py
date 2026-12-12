"""Klasik NLP yöntemleri için metin temizleme, normalizasyon ve tokenization modülü.

Bu modül hem Baseline model eğitiminde hem de canlı tahmin (inference) aşamasında
soru ve paragraf metinlerinin aynı kurallarla temizlenmesini sağlar.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# İngilizce soru kelimelerini stopword listesinden tamamen atmamak veya
# içerik kelimelerine odaklanmak için scikit-learn'ün yerleşik stopword seti kullanılır.
STOP_WORDS = set(ENGLISH_STOP_WORDS)


def normalize_unicode(text: str) -> str:
    """Unicode karakterleri standart biçime (NFKC) dönüştürür ve fazla boşlukları temizler."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str, remove_punctuation: bool = True) -> str:
    """Metni küçük harfe çevirir, noktalama işaretlerini ve fazla boşlukları temizler."""
    normalized = normalize_unicode(text).lower()
    if remove_punctuation:
        # Harf ve rakam dışındaki karakterleri boşlukla değiştir
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize_text(text: str, remove_stopwords: bool = True) -> list[str]:
    """Temizlenmiş metni kelime token'larına ayırır."""
    cleaned = clean_text(text, remove_punctuation=True)
    if not cleaned:
        return []
    tokens = cleaned.split()
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in STOP_WORDS and len(tok) > 1]
    return tokens


def compute_word_overlap_ratio(question: str, context: str, remove_stopwords: bool = True) -> float:
    """Soru kelimelerinin ne kadarının paragraf içinde geçtiğini (örtüşme oranı) hesaplar.

    Örtüşme Oranı = |Soru Token Kümesi ∩ Paragraf Token Kümesi| / |Soru Token Kümesi|
    Soru boşsa 0.0 döndürür.
    """
    q_tokens = set(tokenize_text(question, remove_stopwords=remove_stopwords))
    if not q_tokens and remove_stopwords:
        # Tüm soru kelimeleri stopword ise stopword çıkarmadan tekrar dene
        q_tokens = set(tokenize_text(question, remove_stopwords=False))
        c_tokens = set(tokenize_text(context, remove_stopwords=False))
    else:
        c_tokens = set(tokenize_text(context, remove_stopwords=remove_stopwords))

    if not q_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """DataFrame içindeki question ve context sütunlarını temizleyip yeni sütunlar ekler."""
    required_cols = {"question", "context"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame içinde eksik sütun(lar) var: {missing}")

    result = df.copy()
    result["question"] = result["question"].fillna("").astype(str).map(normalize_unicode)
    result["context"] = result["context"].fillna("").astype(str).map(normalize_unicode)
    result["question_clean"] = result["question"].map(lambda t: " ".join(tokenize_text(t, remove_stopwords=True)))
    result["context_clean"] = result["context"].map(lambda t: " ".join(tokenize_text(t, remove_stopwords=True)))
    result["word_overlap"] = [
        compute_word_overlap_ratio(q, c) for q, c in zip(result["question"], result["context"])
    ]
    return result


def summarize_text_lengths(df: pd.DataFrame) -> dict[str, float]:
    """Soru ve paragrafların kelime uzunluğu istatistiklerini hesaplar."""
    q_lens = df["question"].fillna("").astype(str).map(lambda x: len(x.split()))
    c_lens = df["context"].fillna("").astype(str).map(lambda x: len(x.split()))
    return {
        "question_mean_words": round(float(q_lens.mean()), 2),
        "question_max_words": int(q_lens.max()),
        "context_mean_words": round(float(c_lens.mean()), 2),
        "context_p95_words": round(float(c_lens.quantile(0.95)), 2),
        "context_max_words": int(c_lens.max()),
    }


def batch_clean_texts(texts: Iterable[str]) -> list[str]:
    """Birden fazla metni stopword temizliği ile standart temizlenmiş string listesine çevirir."""
    return [" ".join(tokenize_text(t, remove_stopwords=True)) for t in texts]


if __name__ == "__main__":
    from src.data_loader import DATA_DIR, load_saved_splits

    train_df, val_df, test_df = load_saved_splits()
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        processed = preprocess_dataframe(split_df)
        processed.to_csv(DATA_DIR / f"{split_name}_preprocessed.csv", index=False)
        stats = summarize_text_lengths(processed)
        overlap_pos = processed.loc[processed["label"] == 1, "word_overlap"].mean()
        overlap_neg = processed.loc[processed["label"] == 0, "word_overlap"].mean()
        print(
            f"[{split_name}] satır={len(processed)} | "
            f"soru_ort_kelime={stats['question_mean_words']} | "
            f"paragraf_ort_kelime={stats['context_mean_words']} (p95={stats['context_p95_words']}, max={stats['context_max_words']}) | "
            f"ort_örtüşme (ANSWERABLE={overlap_pos:.3f}, UNANSWERABLE={overlap_neg:.3f})"
        )
