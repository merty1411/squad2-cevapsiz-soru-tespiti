"""Baseline ve DistilBERT modellerini aynı test kümesi üzerinde karşılaştıran değerlendirme modülü.

Bu modül:
1. Ortak test kümesini (`data/test.csv`) yükler.
2. Baseline ve DistilBERT modellerinin gerçek test tahminlerini alır.
3. Accuracy, Precision, Recall, F1-Score ve Confusion Matrix değerlerini hesaplar.
4. Sonuçları `results/metrics.json` dosyasına kaydeder.
5. Akademik sunuma uygun grafikleri üretir:
   - `results/comparison.png` (Accuracy ve F1-Score karşılaştırmaları)
   - `results/confusion_matrix.png` (Her iki model için Confusion Matrix)
   - `results/training_loss.png` (Transformer eğitim ve doğrulama kaybı grafiği)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.baseline_model import BaselineSimilarityModel
from src.data_loader import load_saved_splits
from src.predict import TransformerPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """İkili sınıflandırma metriklerini ve karmaşıklık matrisini hesaplar."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def plot_model_comparison(
    baseline_metrics: dict[str, Any],
    transformer_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """Accuracy, F1-Score ve tüm temel metrikler için karşılaştırma grafiği çizer."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    models = ["Baseline\n(TF-IDF + Cosine)", "DistilBERT\n(Transformer)"]
    colors = ["#6C8EBF", "#2E7D32"]

    # 1. Panel: Accuracy Karşılaştırması
    acc_vals = [baseline_metrics["accuracy"], transformer_metrics["accuracy"]]
    bars_acc = axes[0].bar(models, acc_vals, color=colors, width=0.52)
    axes[0].set_title("Accuracy Karşılaştırması", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Skor (0 - 1)")
    axes[0].set_ylim(0, 1.08)
    for bar, val in zip(bars_acc, acc_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}\n(%{val * 100:.1f})",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # 2. Panel: F1-Score Karşılaştırması
    f1_vals = [baseline_metrics["f1"], transformer_metrics["f1"]]
    bars_f1 = axes[1].bar(models, f1_vals, color=colors, width=0.52)
    axes[1].set_title("F1-Score Karşılaştırması", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Skor (0 - 1)")
    axes[1].set_ylim(0, 1.08)
    for bar, val in zip(bars_f1, f1_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}\n(%{val * 100:.1f})",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # 3. Panel: Tüm Metrikler Yan Yana
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(metric_names))
    width = 0.34

    b_vals = [baseline_metrics[k] for k in metric_keys]
    t_vals = [transformer_metrics[k] for k in metric_keys]

    b_bars = axes[2].bar(x - width / 2, b_vals, width, label="Baseline", color=colors[0])
    t_bars = axes[2].bar(x + width / 2, t_vals, width, label="DistilBERT", color=colors[1])
    axes[2].set_title("Tüm Performans Metrikleri", fontsize=12, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metric_names)
    axes[2].set_ylim(0, 1.10)
    axes[2].legend(loc="upper right")
    for bar in b_bars:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    for bar in t_bars:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("SQuAD 2.0 Test Kümesi Model Performans Karşılaştırması", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    baseline_cm: list[list[int]],
    transformer_cm: list[list[int]],
    output_path: Path,
) -> None:
    """Her iki modelin Confusion Matrix görsellerini yan yana oluşturur."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    class_labels = ["UNANSWERABLE (0)", "ANSWERABLE (1)"]

    configs = [
        (axes[0], np.array(baseline_cm), "Baseline Model Confusion Matrix", "Blues"),
        (axes[1], np.array(transformer_cm), "DistilBERT Model Confusion Matrix", "Greens"),
    ]

    for ax, cm, title, cmap in configs:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=class_labels,
            yticklabels=class_labels,
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Tahmin Edilen Sınıf")
        ax.set_ylabel("Gerçek Sınıf")

    fig.suptitle("Test Kümesi Karmaşıklık Matrisleri (Confusion Matrix)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_loss(training_history: dict[str, Any], output_path: Path) -> None:
    """DistilBERT eğitim ve doğrulama kaybı (loss) grafiğini oluşturur."""
    history = training_history.get("history", [])
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]
    val_accs = [row["val_accuracy"] for row in history]
    val_f1s = [row["val_f1"] for row in history]

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Sol grafik: Loss eğrisi
    axes[0].plot(epochs, train_losses, marker="o", linewidth=2.2, label="Eğitim Kaybı (Train Loss)", color="#1f77b4")
    axes[0].plot(epochs, val_losses, marker="s", linewidth=2.2, label="Doğrulama Kaybı (Val Loss)", color="#d62728")
    axes[0].set_title("Transformer Eğitim ve Doğrulama Kaybı", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (Cross-Entropy)")
    axes[0].set_xticks(epochs)
    axes[0].legend()

    # Sağ grafik: Doğrulama Accuracy & F1
    axes[1].plot(epochs, val_accs, marker="o", linewidth=2.2, label="Val Accuracy", color="#2ca02c")
    axes[1].plot(epochs, val_f1s, marker="^", linewidth=2.2, label="Val F1-Score", color="#ff7f0e")
    axes[1].set_title("Doğrulama Kümesi Başarı Eğrisi", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Skor")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(0.4, 1.0)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_all_models() -> dict[str, Any]:
    """Baseline ve DistilBERT modellerini test kümesinde değerlendirir ve çıktıları kaydeder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, _, test_df = load_saved_splits()
    y_test = test_df["label"].to_numpy()
    questions = test_df["question"].tolist()
    contexts = test_df["context"].tolist()

    # 1) Baseline tahminleri
    baseline = BaselineSimilarityModel.load()
    baseline_out = baseline.predict_details(questions, contexts)
    baseline_metrics = compute_classification_metrics(y_test, baseline_out["predictions"])

    # 2) DistilBERT tahminleri
    transformer = TransformerPredictor()
    transformer_out = transformer.predict_batch(questions, contexts, batch_size=32)
    transformer_metrics = compute_classification_metrics(y_test, transformer_out["predictions"])

    # Test tahminlerini detaylı CSV olarak kaydet
    pd.DataFrame(
        {
            "id": test_df["id"],
            "question": questions,
            "y_true": y_test,
            "baseline_pred": baseline_out["predictions"],
            "baseline_confidence": baseline_out["confidences"],
            "transformer_pred": transformer_out["predictions"],
            "transformer_confidence": transformer_out["confidences"],
        }
    ).to_csv(RESULTS_DIR / "test_comparison_predictions.csv", index=False)

    # Eğitim geçmişi ve baseline özetini oku
    training_history_path = RESULTS_DIR / "training_history.json"
    training_history = {}
    if training_history_path.exists():
        with open(training_history_path, "r", encoding="utf-8") as f:
            training_history = json.load(f)

    # Grafikler
    plot_model_comparison(baseline_metrics, transformer_metrics, RESULTS_DIR / "comparison.png")
    plot_confusion_matrices(
        baseline_metrics["confusion_matrix"],
        transformer_metrics["confusion_matrix"],
        RESULTS_DIR / "confusion_matrix.png",
    )
    if training_history:
        plot_training_loss(training_history, RESULTS_DIR / "training_loss.png")

    metrics_payload = {
        "test_samples": int(len(test_df)),
        "test_class_distribution": {
            "UNANSWERABLE (0)": int((y_test == 0).sum()),
            "ANSWERABLE (1)": int((y_test == 1).sum()),
        },
        "baseline": {
            **baseline_metrics,
            "alpha_cosine_weight": baseline.alpha,
            "threshold": baseline.threshold,
            "validation_tuning": baseline.val_tuning_summary,
        },
        "transformer": {
            **transformer_metrics,
            "model_name": training_history.get("base_model", "distilbert-base-uncased"),
            "device": training_history.get("device", str(transformer.device)),
            "best_epoch": training_history.get("best_epoch"),
            "config": training_history.get("config", {}),
        },
        "training_history": training_history.get("history", []),
    }

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    return metrics_payload


if __name__ == "__main__":
    print("Her iki model aynı test kümesi üzerinde değerlendiriliyor...")
    results = evaluate_all_models()
    print(json.dumps(results, ensure_ascii=False, indent=2))
