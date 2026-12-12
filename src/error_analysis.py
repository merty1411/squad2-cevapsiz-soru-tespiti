"""Gerçek test tahminleri üzerinden hata analizi ve `results/figures/` görsellerini üretme betiği.

Bu betik yalnızca gerçek veri dosyalarından (`data/`), gerçek model çıktılarından (`results/`),
ve gerçek eğitim kayıtlarından (`results/training_history.json`) yararlanarak hata analizi
özetini ve akademik raporda kullanılacak 1–8 numaralı görsel kanıtları oluşturur.
"""

from __future__ import annotations

import json
import shutil
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def build_error_analysis() -> dict[str, Any]:
    """Baseline ve DistilBERT test tahminleri üzerinde gerçek hata analizi yapar."""
    test_df = pd.read_csv(DATA_DIR / "test_preprocessed.csv")
    preds_df = pd.read_csv(RESULTS_DIR / "test_comparison_predictions.csv")
    base_df = pd.read_csv(RESULTS_DIR / "baseline_test_predictions.csv")

    merged = test_df.merge(
        preds_df[
            [
                "id",
                "baseline_pred",
                "baseline_confidence",
                "transformer_pred",
                "transformer_confidence",
            ]
        ],
        on="id",
        how="inner",
    ).merge(
        base_df[["id", "cosine_similarity", "similarity_score"]],
        on="id",
        how="inner",
    )

    merged["q_words"] = merged["question"].astype(str).map(lambda s: len(s.split()))
    merged["c_words"] = merged["context"].astype(str).map(lambda s: len(s.split()))

    # Yanlış pozitif (FP: gerçek=0, tahmin=1) ve yanlış negatif (FN: gerçek=1, tahmin=0)
    b_fp = merged[(merged["label"] == 0) & (merged["baseline_pred"] == 1)]
    b_fn = merged[(merged["label"] == 1) & (merged["baseline_pred"] == 0)]
    t_fp = merged[(merged["label"] == 0) & (merged["transformer_pred"] == 1)]
    t_fn = merged[(merged["label"] == 1) & (merged["transformer_pred"] == 0)]

    # DistilBERT doğru, Baseline yanlış örnekler ve her ikisinin de yanıldığı örnekler
    t_right_b_wrong = merged[
        (merged["transformer_pred"] == merged["label"]) & (merged["baseline_pred"] != merged["label"])
    ]
    both_wrong = merged[
        (merged["transformer_pred"] != merged["label"]) & (merged["baseline_pred"] != merged["label"])
    ]
    both_right = merged[
        (merged["transformer_pred"] == merged["label"]) & (merged["baseline_pred"] == merged["label"])
    ]

    def _pick_examples(df: pd.DataFrame, sort_col: str, n: int = 3) -> list[dict[str, Any]]:
        if df.empty:
            return []
        sample = df.sort_values(sort_col, ascending=False).head(n)
        rows = []
        for _, r in sample.iterrows():
            rows.append(
                {
                    "id": str(r["id"]),
                    "title": str(r["title"]),
                    "question": str(r["question"]),
                    "context_snippet": str(r["context"])[:260] + ("..." if len(str(r["context"])) > 260 else ""),
                    "true_label": int(r["label"]),
                    "baseline_pred": int(r["baseline_pred"]),
                    "baseline_conf": round(float(r["baseline_confidence"]), 4),
                    "word_overlap": round(float(r["word_overlap"]), 4),
                    "cosine_similarity": round(float(r["cosine_similarity"]), 4),
                    "transformer_pred": int(r["transformer_pred"]),
                    "transformer_conf": round(float(r["transformer_confidence"]), 4),
                }
            )
        return rows

    analysis = {
        "total_test_samples": int(len(merged)),
        "agreement_breakdown": {
            "both_correct": int(len(both_right)),
            "only_transformer_correct": int(len(t_right_b_wrong)),
            "only_baseline_correct": int(
                len(merged[(merged["baseline_pred"] == merged["label"]) & (merged["transformer_pred"] != merged["label"])])
            ),
            "both_wrong": int(len(both_wrong)),
        },
        "baseline_errors": {
            "false_positives_count": int(len(b_fp)),
            "false_negatives_count": int(len(b_fn)),
            "fp_mean_word_overlap": round(float(b_fp["word_overlap"].mean()), 4),
            "fn_mean_word_overlap": round(float(b_fn["word_overlap"].mean()), 4),
        },
        "transformer_errors": {
            "false_positives_count": int(len(t_fp)),
            "false_negatives_count": int(len(t_fn)),
            "fp_mean_confidence": round(float(t_fp["transformer_confidence"].mean()), 4),
            "fn_mean_confidence": round(float(t_fn["transformer_confidence"].mean()), 4),
            "fp_mean_word_overlap": round(float(t_fp["word_overlap"].mean()), 4),
            "fn_mean_context_words": round(float(t_fn["c_words"].mean()), 2),
        },
        "example_cases": {
            "transformer_fp_high_conf": _pick_examples(t_fp, "transformer_confidence", n=3),
            "transformer_fn_high_conf": _pick_examples(t_fn, "transformer_confidence", n=3),
            "transformer_correct_baseline_wrong": _pick_examples(t_right_b_wrong, "transformer_confidence", n=3),
            "baseline_fp_high_overlap": _pick_examples(b_fp, "word_overlap", n=2),
        },
    }

    with open(RESULTS_DIR / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    return analysis


def generate_figures() -> None:
    """Rapor için `results/figures/` klasöründeki gerçek veri/model görsellerini üretir."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA_DIR / "train_preprocessed.csv")
    with open(DATA_DIR / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    with open(RESULTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    base_preds = pd.read_csv(RESULTS_DIR / "baseline_test_predictions.csv")

    # 1. Veri setinin örnek görünümü (gerçek train.csv satırlarından tablo görseli)
    fig, ax = plt.subplots(figsize=(14, 5.8))
    ax.axis("off")
    sample_rows = pd.concat(
        [train_df[train_df["label"] == 1].head(2), train_df[train_df["label"] == 0].head(2)],
        ignore_index=True,
    )
    table_data = []
    for _, r in sample_rows.iterrows():
        q_short = textwrap.fill(str(r["question"]), width=34)
        c_short = textwrap.fill(str(r["context"])[:110] + "...", width=42)
        ans_short = str(r["answer_text"]) if pd.notna(r["answer_text"]) and str(r["answer_text"]).strip() else "(Boş / Yok)"
        table_data.append([str(r["title"])[:18], q_short, c_short, textwrap.fill(ans_short[:26], width=16), f"{int(r['label'])} ({r['label_name']})"])

    col_labels = ["Konu (Title)", "Soru (question)", "Paragraf Özeti (context)", "Cevap (answers)", "Etiket"]
    tbl = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        colWidths=[0.13, 0.24, 0.34, 0.14, 0.15],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    tbl.scale(1.0, 3.1)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1e3a8a")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 1:
            cell.set_facecolor("#f8fafc")
        cell.set_edgecolor("#cbd5e1")
    ax.set_title("SQuAD 2.0 Veri Seti Örnek Kayıt Görünümü (train.csv)", fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_veri_seti_ornek_gorunum.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Veri ön işleme aşaması (gerçek ham vs temizlenmiş metin & kelime örtüşme dağılımı)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    sample_ex = train_df.iloc[0]
    raw_q = str(sample_ex["question"])
    clean_q = str(sample_ex["question_clean"])
    raw_c = str(sample_ex["context"])[:180] + "..."
    clean_c = str(sample_ex["context_clean"])[:160] + "..."
    axes[0].axis("off")
    demo_txt = (
        "Örnek Ön İşleme Dönüşümü (train_preprocessed.csv)\n"
        + "-" * 58
        + f"\n[Ham Soru]\n{textwrap.fill(raw_q, 58)}\n\n"
        + f"[Temizlenmiş Soru (Stop-word & Noktalama Hariç)]\n{textwrap.fill(clean_q, 58)}\n\n"
        + f"[Ham Paragraf]\n{textwrap.fill(raw_c, 58)}\n\n"
        + f"[Temizlenmiş Paragraf]\n{textwrap.fill(clean_c, 58)}\n\n"
        + f"Hesaplanan Kelime Örtüşme Oranı: {sample_ex['word_overlap']:.4f}"
    )
    axes[0].text(
        0.02,
        0.96,
        demo_txt,
        va="top",
        ha="left",
        fontsize=8.7,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#94a3b8"),
    )
    axes[0].set_title("Metin Temizleme ve Tokenizasyon Çıktısı", fontsize=11.5, fontweight="bold")

    sns.kdeplot(data=train_df, x="word_overlap", hue="label_name", fill=True, common_norm=False, alpha=0.4, ax=axes[1])
    axes[1].set_title("Eğitim Kümesinde Kelime Örtüşme Oranı Dağılımı", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Kelime Örtüşme Oranı (0 - 1)")
    axes[1].set_ylabel("Yoğunluk")
    fig.suptitle("Veri Ön İşleme Aşaması ve Öznitelik Dağılımı", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_veri_on_isleme_asamasi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Sınıf dağılımı grafiği (ham ve seçilen kümeler)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    raw_names = ["Orijinal Train", "Orijinal Val"]
    raw_ans = [ds_summary["raw_original_train"]["answerable"], ds_summary["raw_original_validation"]["answerable"]]
    raw_unans = [ds_summary["raw_original_train"]["unanswerable"], ds_summary["raw_original_validation"]["unanswerable"]]
    x1 = np.arange(len(raw_names))
    w = 0.34
    axes[0].bar(x1 - w / 2, raw_ans, w, label="ANSWERABLE (1)", color="#10b981")
    axes[0].bar(x1 + w / 2, raw_unans, w, label="UNANSWERABLE (0)", color="#f43f5e")
    axes[0].set_title("Ham SQuAD 2.0 Sınıf Dağılımı", fontsize=11.5, fontweight="bold")
    axes[0].set_xticks(x1)
    axes[0].set_xticklabels(raw_names)
    axes[0].set_ylabel("Örnek Sayısı")
    axes[0].legend()
    for i, (a, u) in enumerate(zip(raw_ans, raw_unans)):
        axes[0].text(i - w / 2, a + 1200, f"{a:,}", ha="center", fontsize=8.5)
        axes[0].text(i + w / 2, u + 1200, f"{u:,}", ha="center", fontsize=8.5)

    sel_names = ["Seçilen Train", "Seçilen Val", "Seçilen Test"]
    sel_ans = [
        ds_summary["selected_train"]["answerable"],
        ds_summary["selected_val"]["answerable"],
        ds_summary["selected_test"]["answerable"],
    ]
    sel_unans = [
        ds_summary["selected_train"]["unanswerable"],
        ds_summary["selected_val"]["unanswerable"],
        ds_summary["selected_test"]["unanswerable"],
    ]
    x2 = np.arange(len(sel_names))
    axes[1].bar(x2 - w / 2, sel_ans, w, label="ANSWERABLE (1)", color="#10b981")
    axes[1].bar(x2 + w / 2, sel_unans, w, label="UNANSWERABLE (0)", color="#f43f5e")
    axes[1].set_title("Dengeli ve Veri Sızıntısız Alt Kümeler", fontsize=11.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(sel_names)
    axes[1].set_ylabel("Örnek Sayısı")
    axes[1].set_ylim(0, 3600)
    axes[1].legend()
    for i, (a, u) in enumerate(zip(sel_ans, sel_unans)):
        axes[1].text(i - w / 2, a + 70, f"{a:,}", ha="center", fontsize=8.5)
        axes[1].text(i + w / 2, u + 70, f"{u:,}", ha="center", fontsize=8.5)

    fig.suptitle("SQuAD 2.0 Sınıf Dağılımı Grafiği", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_sinif_dagilimi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Baseline model sonuçları (benzerlik skoru dağılımı + eşik değeri & test metrikleri)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    sns.histplot(
        data=base_preds[base_preds["y_true"] == 0],
        x="similarity_score",
        bins=28,
        kde=True,
        alpha=0.42,
        color="#f43f5e",
        label="UNANSWERABLE (0)",
        ax=axes[0],
    )
    sns.histplot(
        data=base_preds[base_preds["y_true"] == 1],
        x="similarity_score",
        bins=28,
        kde=True,
        alpha=0.42,
        color="#10b981",
        label="ANSWERABLE (1)",
        ax=axes[0],
    )
    thr = metrics["baseline"]["threshold"]
    axes[0].axvline(thr, color="black", linestyle="--", linewidth=2, label=f"Doğrulama Eşiği = {thr}")
    axes[0].set_title("Baseline Birleşik Benzerlik Skoru ve Eşik Değeri", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Birleşik Benzerlik Skoru (0.5*Cosine + 0.5*Örtüşme)")
    axes[0].set_ylabel("Örnek Sayısı")
    axes[0].legend(loc="upper left")

    m_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    m_vals = [
        metrics["baseline"]["accuracy"],
        metrics["baseline"]["precision"],
        metrics["baseline"]["recall"],
        metrics["baseline"]["f1"],
    ]
    bars = axes[1].bar(m_names, m_vals, color="#4c78a8", width=0.52)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Baseline Test Performans Metrikleri (n=3.000)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Skor")
    for bar, val in zip(bars, m_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}", ha="center", fontweight="bold")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_baseline_sonuclari.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 5. DistilBERT eğitim ekranı / log özeti görseli (gerçek training_history.json'dan)
    with open(RESULTS_DIR / "training_history.json", "r", encoding="utf-8") as f:
        th = json.load(f)
    fig, ax = plt.subplots(figsize=(12, 3.3))
    ax.axis("off")
    lines = [
        "$ source .venv/bin/activate && python -m src.train --batch-size 16 --epochs 4 --max-length 256 --lr 3e-5",
        f"Kullanılan cihaz: {th['device']} | Temel Model: {th['base_model']}",
        (
            f"Parametreler: batch_size={th['config']['batch_size']}, epochs={th['config']['epochs']}, "
            f"max_length={th['config']['max_length']}, lr={th['config']['learning_rate']}, "
            f"train={th['config']['train_samples']}, val={th['config']['val_samples']}"
        ),
        "-" * 92,
    ]
    for h in th["history"]:
        mark = "  <-- EN İYİ MODEL KAYDEDİLDİ" if h["epoch"] == th["best_epoch"] else ""
        lines.append(
            f"Epoch {h['epoch']}/4 tamamlandı ({h['duration_seconds']:.2f}s) | "
            f"Train Loss: {h['train_loss']:.4f} | Val Loss: {h['val_loss']:.4f} | "
            f"Val Acc: {h['val_accuracy']:.4f} | Val F1: {h['val_f1']:.4f}{mark}"
        )
    lines.append("-" * 92)
    lines.append(
        f"Toplam Eğitim Süresi: {th['total_duration_seconds']:.2f} sn (~{th['total_duration_seconds']/60:.1f} dk) | "
        f"Kayıt Yolu: models/distilbert_squad2"
    )
    ax.text(
        0.02,
        0.94,
        "\n".join(lines),
        va="top",
        ha="left",
        fontsize=9.5,
        color="#e2e8f0",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.8", facecolor="#0f172a", edgecolor="#334155"),
    )
    ax.set_title("DistilBERT Fine-Tuning Eğitim Çıktısı (Apple M2 MPS)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_distilbert_egitim_ekrani.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 6, 7, 8: Zaten üretilmiş gerçek değerlendirme grafiklerini figures klasörüne kopyala
    shutil.copy2(RESULTS_DIR / "training_loss.png", FIGURES_DIR / "06_egitim_dogrulama_kaybi.png")
    shutil.copy2(RESULTS_DIR / "comparison.png", FIGURES_DIR / "07_model_karsilastirma.png")
    shutil.copy2(RESULTS_DIR / "confusion_matrix.png", FIGURES_DIR / "08_confusion_matrix.png")


if __name__ == "__main__":
    err = build_error_analysis()
    generate_figures()
    print("Hata analizi ve 01-08 numaralı görseller üretildi.")
    print(json.dumps(err["agreement_breakdown"], ensure_ascii=False, indent=2))
    print("Baseline hataları:", err["baseline_errors"])
    print("Transformer hataları:", err["transformer_errors"])
