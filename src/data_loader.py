"""SQuAD 2.0 veri setini indirme, etiketleme ve kontrollü alt küme oluşturma modülü.

Bu modül Hugging Face `datasets` kütüphanesi aracılığıyla SQuAD 2.0 veri setini
otomatik olarak indirir, `answers` alanına göre ikili sınıflandırma etiketleri
(1 = ANSWERABLE, 0 = UNANSWERABLE) üretir ve veri sızıntısı (data leakage)
olmayacak şekilde eğitim, doğrulama ve test kümelerini ayırır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit

# Proje kök dizinini işletim sisteminden bağımsız olarak belirle
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

LABEL_NAMES = {0: "UNANSWERABLE", 1: "ANSWERABLE"}


def is_answerable(answers: dict[str, Any]) -> int:
    """`answers` alanına bakarak sorunun cevaplanabilir olup olmadığını belirler.

    SQuAD 2.0 formatında `answers` sözlüğü `{'text': [...], 'answer_start': [...]}`
    yapısındadır. `text` listesi doluysa ve boş olmayan bir cevap içeriyorsa 1
    (ANSWERABLE), boşsa 0 (UNANSWERABLE) döndürülür.
    """
    if not isinstance(answers, dict):
        return 0
    texts = answers.get("text", [])
    has_valid_answer = any(isinstance(t, str) and len(t.strip()) > 0 for t in texts)
    return 1 if has_valid_answer else 0


def dataset_split_to_dataframe(split_data: Any, split_name: str) -> pd.DataFrame:
    """Hugging Face veri kümesi bölümünü düzenli bir DataFrame'e dönüştürür."""
    records = []
    for row in split_data:
        answers = row.get("answers", {})
        answer_texts = answers.get("text", []) if isinstance(answers, dict) else []
        label = is_answerable(answers)
        records.append(
            {
                "id": row.get("id", ""),
                "title": row.get("title", ""),
                "context": row.get("context", ""),
                "question": row.get("question", ""),
                "answer_text": answer_texts[0] if answer_texts else "",
                "label": label,
                "label_name": LABEL_NAMES[label],
                "source_split": split_name,
            }
        )
    return pd.DataFrame(records)


def load_raw_squad_v2(dataset_name: str = "rajpurkar/squad_v2") -> tuple[pd.DataFrame, pd.DataFrame]:
    """SQuAD 2.0 veri setini Hugging Face'ten indirir ve ham train/validation tablolarını döndürür."""
    try:
        dataset = load_dataset(dataset_name)
    except Exception as exc:
        raise RuntimeError(
            f"'{dataset_name}' veri seti indirilemedi. İnternet bağlantısını kontrol edin. Hata: {exc}"
        ) from exc

    raw_train_df = dataset_split_to_dataframe(dataset["train"], "original_train")
    raw_val_df = dataset_split_to_dataframe(dataset["validation"], "original_validation")
    return raw_train_df, raw_val_df


def inspect_dataframe(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Bir veri tablosunun boyutunu, sınıf dağılımını ve eksik değerlerini özetler."""
    total = len(df)
    answerable_count = int((df["label"] == 1).sum())
    unanswerable_count = int((df["label"] == 0).sum())
    unique_contexts = int(df["context"].nunique())
    unique_titles = int(df["title"].nunique())

    return {
        "name": name,
        "total_samples": total,
        "answerable": answerable_count,
        "unanswerable": unanswerable_count,
        "answerable_ratio": round(answerable_count / total, 4) if total else 0.0,
        "unanswerable_ratio": round(unanswerable_count / total, 4) if total else 0.0,
        "unique_contexts": unique_contexts,
        "unique_titles": unique_titles,
        "missing_questions": int(df["question"].isna().sum()),
        "missing_contexts": int(df["context"].isna().sum()),
    }


def _sample_contrastive_pairs(
    df: pd.DataFrame,
    target_size: int,
    random_state: int = 42,
) -> pd.DataFrame:
    """Aynı paragraf için hem ANSWERABLE hem UNANSWERABLE örnekler seçer.

    SQuAD 2.0 eğitim kümesindeki bazı paragraflarda yalnızca cevaplanabilir sorular
    (SQuAD 1.1 kaynaklı) bulunur. Rastgele örnekleme yapıldığında model paragraf
    konusunu/üslubunu ezberleyebilir (kısayol öğrenimi). Bunu önlemek için yalnızca
    her iki sınıfı da içeren paragraflardan eşit sayıda pozitif ve negatif soru
    alınır; böylece model gerçekten soru-paragraf ilişkisini öğrenmeye zorlanır.
    """
    rng = np.random.default_rng(random_state)

    # Her iki etiketi de barındıran paragrafları bul
    label_counts = df.groupby("context")["label"].nunique()
    contrastive_contexts = label_counts[label_counts == 2].index.tolist()
    if not contrastive_contexts:
        raise ValueError("Hem 0 hem 1 etiketi içeren karşılaştırmalı paragraf bulunamadı.")

    rng.shuffle(contrastive_contexts)
    pair_df = df[df["context"].isin(contrastive_contexts)].copy()

    # Her paragraftan eşit sayıda pozitif ve negatif soru al (ör. 1-1 veya 2-2)
    selected_rows: list[pd.DataFrame] = []
    collected = 0

    grouped = pair_df.groupby("context", sort=False)
    for ctx in contrastive_contexts:
        if collected >= target_size:
            break
        ctx_group = grouped.get_group(ctx)
        pos_rows = ctx_group[ctx_group["label"] == 1]
        neg_rows = ctx_group[ctx_group["label"] == 0]
        k = min(len(pos_rows), len(neg_rows), max(1, (target_size - collected) // 2))
        if k <= 0:
            continue
        # Her paragraftan en fazla 2 çift alarak çeşitliliği yüksek tut
        k = min(k, 2)
        pos_sample = pos_rows.sample(n=k, random_state=random_state)
        neg_sample = neg_rows.sample(n=k, random_state=random_state)
        selected_rows.append(pos_sample)
        selected_rows.append(neg_sample)
        collected += 2 * k

    combined = pd.concat(selected_rows, ignore_index=True).iloc[:target_size].copy()
    return combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def prepare_and_save_splits(
    train_size: int = 6000,
    val_size: int = 1500,
    test_size: int = 3000,
    random_state: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """SQuAD 2.0 verisini indirir, veri sızıntısız train/val/test kümelerine böler ve kaydeder.

    - Orijinal `train` kümesi `title` (Wikipedia makalesi) bazlı GroupShuffleSplit ile
      eğitim (`train`) ve doğrulama (`val`) olarak ayrılır. Böylece aynı makale veya
      paragraf hiçbir şekilde hem eğitimde hem doğrulamada yer almaz.
    - Orijinal `validation` kümesi tamamen ayrı tutularak `test` kümesi olarak kullanılır.
      SQuAD 2.0'da orijinal `train` ve `validation` zaten farklı makalelerden oluşur.
    - Her üç kümede de aynı paragraflardan eşit sayıda pozitif/negatif karşılaştırmalı
      çiftler seçilerek paragraf-konu kısayol öğrenmesi engellenir.
    """
    save_dir = Path(output_dir) if output_dir else DATA_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    raw_train_df, raw_val_df = load_raw_squad_v2()

    # Boş soru veya boş bağlam varsa temizle
    raw_train_df = raw_train_df[
        (raw_train_df["question"].str.strip() != "") & (raw_train_df["context"].str.strip() != "")
    ].reset_index(drop=True)
    raw_val_df = raw_val_df[
        (raw_val_df["question"].str.strip() != "") & (raw_val_df["context"].str.strip() != "")
    ].reset_index(drop=True)

    # 1) Orijinal train içinden makale (title) bazlı grup bölünmesi ile havuz oluştur
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_pool_idx, val_pool_idx = next(splitter.split(raw_train_df, raw_train_df["label"], groups=raw_train_df["title"]))

    train_pool = raw_train_df.iloc[train_pool_idx].reset_index(drop=True)
    val_pool = raw_train_df.iloc[val_pool_idx].reset_index(drop=True)

    # 2) Karşılaştırmalı (contrastive) ve dengeli alt kümeler seç
    train_df = _sample_contrastive_pairs(train_pool, target_size=train_size, random_state=random_state)
    val_df = _sample_contrastive_pairs(val_pool, target_size=val_size, random_state=random_state)
    test_df = _sample_contrastive_pairs(raw_val_df, target_size=test_size, random_state=random_state)

    # Veri sızıntısı doğrulaması: kümeler arası ortak context olmamalı
    train_contexts = set(train_df["context"])
    val_contexts = set(val_df["context"])
    test_contexts = set(test_df["context"])
    overlap_tv = len(train_contexts & val_contexts)
    overlap_tt = len(train_contexts & test_contexts)
    overlap_vt = len(val_contexts & test_contexts)

    if overlap_tv > 0 or overlap_tt > 0 or overlap_vt > 0:
        raise RuntimeError(
            f"Veri sızıntısı tespit edildi! Ortak paragraflar: train-val={overlap_tv}, "
            f"train-test={overlap_tt}, val-test={overlap_vt}"
        )

    # CSV olarak kaydet
    train_df.to_csv(save_dir / "train.csv", index=False)
    val_df.to_csv(save_dir / "val.csv", index=False)
    test_df.to_csv(save_dir / "test.csv", index=False)

    summary = {
        "dataset_name": "rajpurkar/squad_v2 (SQuAD 2.0)",
        "raw_original_train": inspect_dataframe(raw_train_df, "Orijinal Train"),
        "raw_original_validation": inspect_dataframe(raw_val_df, "Orijinal Validation"),
        "selected_train": inspect_dataframe(train_df, "Seçilen Eğitim (Train)"),
        "selected_val": inspect_dataframe(val_df, "Seçilen Doğrulama (Val)"),
        "selected_test": inspect_dataframe(test_df, "Seçilen Test (Orijinal Validation'dan)"),
        "leakage_check": {
            "train_val_context_overlap": overlap_tv,
            "train_test_context_overlap": overlap_tt,
            "val_test_context_overlap": overlap_vt,
        },
        "config": {
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "random_state": random_state,
            "balanced_sampling": True,
        },
    }

    with open(save_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def load_saved_splits(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Kaydedilmiş train, val ve test CSV dosyalarını yükler."""
    base_dir = Path(data_dir) if data_dir else DATA_DIR
    required_files = ["train.csv", "val.csv", "test.csv"]
    for fname in required_files:
        if not (base_dir / fname).exists():
            raise FileNotFoundError(
                f"{base_dir / fname} bulunamadı. Önce `python -m src.data_loader` çalıştırın."
            )

    train_df = pd.read_csv(base_dir / "train.csv")
    val_df = pd.read_csv(base_dir / "val.csv")
    test_df = pd.read_csv(base_dir / "test.csv")
    return train_df, val_df, test_df


if __name__ == "__main__":
    print("SQuAD 2.0 veri seti indiriliyor ve inceleniyor...")
    info = prepare_and_save_splits()
    print(json.dumps(info, ensure_ascii=False, indent=2))
