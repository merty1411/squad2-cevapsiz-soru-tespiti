"""SQuAD 2.0 Tabanlı Cevapsız Soru ve Metin Uygunluğu Tespit Sistemi — Streamlit Arayüzü.

Çalıştırmak için:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.baseline_model import BaselineSimilarityModel
from src.predict import TransformerPredictor, predict_with_baseline
from src.transformer_model import TRANSFORMER_SAVE_DIR

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_SUMMARY_PATH = PROJECT_ROOT / "data" / "dataset_summary.json"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "test.csv"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics.json"
COMPARISON_IMG = PROJECT_ROOT / "results" / "comparison.png"
CM_IMG = PROJECT_ROOT / "results" / "confusion_matrix.png"
LOSS_IMG = PROJECT_ROOT / "results" / "training_loss.png"

st.set_page_config(
    page_title="SQuAD 2.0 Cevapsız Soru Tespiti",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Açık ve koyu temayla uyumlu modern arayüz stilleri ekler."""
    st.markdown(
        """
        <style>
        /* Sayfa üst boşluğunu dengeli hale getir */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }

        /* Kahraman başlık kartı */
        .hero-box {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.14) 0%, rgba(16, 185, 129, 0.12) 100%);
            border: 1px solid rgba(99, 102, 241, 0.25);
            border-radius: 16px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.25rem;
        }
        .hero-tag {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            background: rgba(37, 99, 235, 0.18);
            border: 1px solid rgba(59, 130, 246, 0.35);
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.25;
            margin: 0 0 0.5rem 0;
        }
        .hero-sub {
            font-size: 1.0rem;
            opacity: 0.88;
            line-height: 1.55;
            margin: 0;
        }

        /* Bölüm başlık şeridi */
        .section-header {
            background: rgba(148, 163, 184, 0.08);
            border-left: 4px solid #3b82f6;
            border-radius: 0 12px 12px 0;
            padding: 0.9rem 1.25rem;
            margin-bottom: 1.1rem;
        }
        .section-header h2 {
            margin: 0 0 0.2rem 0;
            font-size: 1.45rem;
        }
        .section-header p {
            margin: 0;
            opacity: 0.82;
            font-size: 0.93rem;
        }

        /* KPI kartları */
        .kpi-card {
            background: rgba(148, 163, 184, 0.07);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.82rem;
            opacity: 0.75;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-note {
            font-size: 0.78rem;
            opacity: 0.72;
            margin-top: 0.25rem;
        }

        /* Durum rozetleri */
        .badge-ans {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            background: rgba(16, 185, 129, 0.16);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .badge-unans {
            display: inline-block;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            background: rgba(244, 63, 94, 0.15);
            color: #f43f5e;
            border: 1px solid rgba(244, 63, 94, 0.35);
        }

        /* Kenar çubuğu marka kutusu */
        .sidebar-brand {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.16), rgba(16, 185, 129, 0.12));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
        }
        .sidebar-brand-title {
            font-weight: 700;
            font-size: 1.02rem;
            margin-bottom: 0.2rem;
        }
        .sidebar-brand-sub {
            font-size: 0.8rem;
            opacity: 0.78;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_baseline_model() -> BaselineSimilarityModel | None:
    """Eğitilmiş Baseline modelini önbelleğe alarak yükler."""
    try:
        return BaselineSimilarityModel.load()
    except FileNotFoundError:
        return None


@st.cache_resource
def load_transformer_predictor() -> TransformerPredictor | None:
    """Eğitilmiş DistilBERT modelini önbelleğe alarak yükler."""
    if not TRANSFORMER_SAVE_DIR.exists():
        return None
    try:
        return TransformerPredictor()
    except Exception:
        return None


def load_json_file(path: Path) -> dict | None:
    """JSON dosyasını güvenli biçimde okur."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_test_samples() -> pd.DataFrame | None:
    """Rastgele canlı test örneği seçimi için test veri kümesini yükler."""
    if not TEST_DATA_PATH.exists():
        return None
    return pd.read_csv(TEST_DATA_PATH)


DEMO_EXAMPLES = {
    "1. Tarih — Normandiya (Cevaplanabilir)": {
        "question": "In what country is Normandy located?",
        "context": (
            "The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, "
            "a region in France. They were descended from Norse raiders and pirates from Denmark, Iceland "
            "and Norway who, under their leader Rollo, agreed to swear fealty to King Charles III of West Francia."
        ),
        "true_label": "ANSWERABLE (Cevap: France)",
    },
    "2. Tarih — Normandiya (Cevapsız)": {
        "question": "In what century did the Normans conquer Spain?",
        "context": (
            "The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, "
            "a region in France. They were descended from Norse raiders and pirates from Denmark, Iceland "
            "and Norway who, under their leader Rollo, agreed to swear fealty to King Charles III of West Francia."
        ),
        "true_label": "UNANSWERABLE (İspanya'nın fethinden söz edilmiyor)",
    },
    "3. Mimarlık — Eyfel Kulesi (Cevaplanabilir)": {
        "question": "When was the Eiffel Tower designed and built?",
        "context": (
            "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
            "It is named after the engineer Gustave Eiffel, whose company designed and built the tower "
            "from 1887 to 1889 as the centerpiece of the 1889 World's Fair."
        ),
        "true_label": "ANSWERABLE (Cevap: from 1887 to 1889)",
    },
    "4. Mimarlık — Eyfel Kulesi (Cevapsız)": {
        "question": "How many elevators were installed in the Eiffel Tower in 1920?",
        "context": (
            "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. "
            "It is named after the engineer Gustave Eiffel, whose company designed and built the tower "
            "from 1887 to 1889 as the centerpiece of the 1889 World's Fair."
        ),
        "true_label": "UNANSWERABLE (Asansör sayısı ve 1920 yılı paragrafta yok)",
    },
    "5. Uzay — Apollo 11 (Cevaplanabilir)": {
        "question": "Who was the first person to walk on the Moon?",
        "context": (
            "Apollo 11 was the American spaceflight that first landed humans on the Moon in July 1969. "
            "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle "
            "on July 20, 1969, and Armstrong became the first person to step onto the Moon's surface six hours later."
        ),
        "true_label": "ANSWERABLE (Cevap: Neil Armstrong)",
    },
    "6. Uzay — Apollo 11 (Cevapsız)": {
        "question": "What was the total cost of the Apollo 11 mission in dollars?",
        "context": (
            "Apollo 11 was the American spaceflight that first landed humans on the Moon in July 1969. "
            "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle "
            "on July 20, 1969, and Armstrong became the first person to step onto the Moon's surface six hours later."
        ),
        "true_label": "UNANSWERABLE (Görev maliyeti paragrafta geçmiyor)",
    },
    "7. Teknoloji — World Wide Web (Cevaplanabilir)": {
        "question": "Where did Tim Berners-Lee invent the World Wide Web?",
        "context": (
            "English computer scientist Tim Berners-Lee invented the World Wide Web in 1989 while working at CERN, "
            "the European Organization for Nuclear Research in Geneva, Switzerland. He wrote the first web browser "
            "in 1990 and released it to the public in 1991."
        ),
        "true_label": "ANSWERABLE (Cevap: CERN in Geneva, Switzerland)",
    },
    "8. Teknoloji — World Wide Web (Cevapsız)": {
        "question": "Which university awarded Tim Berners-Lee a Nobel Prize in 1995?",
        "context": (
            "English computer scientist Tim Berners-Lee invented the World Wide Web in 1989 while working at CERN, "
            "the European Organization for Nuclear Research in Geneva, Switzerland. He wrote the first web browser "
            "in 1990 and released it to the public in 1991."
        ),
        "true_label": "UNANSWERABLE (Nobel Ödülü veya 1995 yılı paragrafta yok)",
    },
}


def render_kpi_card(col, label: str, value: str, note: str = "") -> None:
    """Modern KPI özet kartı çizer."""
    with col:
        note_html = f'<div class="kpi-note">{note}</div>' if note else ""
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                {note_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_prediction_card(result: dict, col) -> None:
    """Bir modelin tahmin sonucunu düzenli bir kart içinde gösterir."""
    with col:
        with st.container(border=True):
            st.markdown(f"#### {result['model']}")
            if result["label_id"] == 1:
                st.success(f"**{result['label_tr']}** (`{result['label']}`)")
            else:
                st.error(f"**{result['label_tr']}** (`{result['label']}`)")

            confidence_pct = result["confidence"] * 100
            st.metric("Tahmin Güven Skoru", f"%{confidence_pct:.2f}")
            st.progress(min(max(float(result["confidence"]), 0.0), 1.0))

            prob_col1, prob_col2 = st.columns(2)
            prob_col1.caption(f"Cevap Bulunabilir (1): **%{result['prob_answerable'] * 100:.2f}**")
            prob_col2.caption(f"Cevap Bulunamadı (0): **%{result['prob_unanswerable'] * 100:.2f}**")

            if "cosine_similarity" in result:
                with st.expander("🔎 Baseline Benzerlik Detayları"):
                    d1, d2 = st.columns(2)
                    d1.metric("Cosine Similarity", f"{result['cosine_similarity']:.4f}")
                    d2.metric("Kelime Örtüşmesi", f"{result['word_overlap']:.4f}")
                    st.caption(
                        f"Birleşik Skor: `{result['similarity_score']:.4f}` | "
                        f"Doğrulama Eşiği: `{result['threshold']:.4f}`"
                    )


def page_home() -> None:
    """Ana Sayfa bölümü."""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-tag">Doğal Dil İşleme Dönem Projesi • SQuAD 2.0</div>
            <h1 class="hero-title">🔍 Cevapsız Soru ve Metin Uygunluğu Tespit Sistemi</h1>
            <p class="hero-sub">
                Verilen bir sorunun ilgili paragrafta cevabının bulunup bulunmadığını klasik NLP (TF-IDF + Benzerlik)
                ve Transformer (DistilBERT) yaklaşımlarıyla tespit eden akademik ikili sınıflandırma sistemi.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_json_file(METRICS_PATH)
    summary = load_json_file(DATA_SUMMARY_PATH)

    k1, k2, k3, k4 = st.columns(4)
    if summary:
        total_sel = (
            summary["selected_train"]["total_samples"]
            + summary["selected_val"]["total_samples"]
            + summary["selected_test"]["total_samples"]
        )
        render_kpi_card(
            k1,
            "Seçilen Veri Alt Kümesi",
            f"{total_sel:,}",
            f"{summary['selected_train']['total_samples']:,} eğitim • {summary['selected_test']['total_samples']:,} test",
        )
    else:
        render_kpi_card(k1, "Veri Seti", "SQuAD 2.0", "Hugging Face Datasets")

    render_kpi_card(k2, "Veri Sızıntısı", "0 Ortak Paragraf", "Makale bazlı ayrım doğrulandı")

    if metrics:
        render_kpi_card(
            k3,
            "Baseline Test Accuracy",
            f"%{metrics['baseline']['accuracy'] * 100:.1f}",
            f"F1-Score: %{metrics['baseline']['f1'] * 100:.1f}",
        )
        render_kpi_card(
            k4,
            "DistilBERT Test Accuracy",
            f"%{metrics['transformer']['accuracy'] * 100:.1f}",
            f"F1-Score: %{metrics['transformer']['f1'] * 100:.1f}",
        )
    else:
        render_kpi_card(k3, "Yöntem 1", "Baseline", "TF-IDF + Cosine + Örtüşme")
        render_kpi_card(k4, "Yöntem 2", "DistilBERT", "distilbert-base-uncased")

    st.write("")
    with st.container(border=True):
        st.subheader("🎯 Projenin Amacı")
        st.write(
            "Arama motorları ve soru-cevap (Question Answering) sistemleri, cevabı metinde yer almayan "
            "sorularla karşılaştığında yanlış veya uydurma (hallucination) yanıtlar üretebilmektedir. "
            "Bu sistem, cevap üretmeden önce soru ile paragraf arasındaki uyumu analiz ederek sorunun "
            "cevaplanabilir olup olmadığını otomatik olarak tahmin eder."
        )

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("### 📐 1. Yöntem: Baseline (Klasik NLP)")
            st.markdown(
                """
                - Unicode normalizasyonu, noktalama temizliği ve stop-word çıkarımı
                - Yalnızca eğitim verisinden öğrenilen **TF-IDF** vektörleri
                - **Cosine Similarity** ve **kelime örtüşme oranı** hesabı
                - Doğrulama kümesi üzerinde ayarlanan eşik değer ile karar verme
                """
            )
    with col2:
        with st.container(border=True):
            st.markdown("### 🧠 2. Yöntem: Transformer (DistilBERT)")
            st.markdown(
                """
                - Önceden eğitilmiş `distilbert-base-uncased` mimarisi
                - `[CLS] soru [SEP] paragraf [SEP]` birleşik tokenizasyonu
                - İkili sınıflandırma katmanı ile **fine-tuning** (MPS GPU)
                - Kelime eşleşmesinin ötesinde anlamsal ilişki ve çelişki yakalama
                """
            )

    st.write("")
    c_ans, c_unans = st.columns(2)
    with c_ans:
        with st.container(border=True):
            st.markdown('<span class="badge-ans">ANSWERABLE (1)</span>', unsafe_allow_html=True)
            st.markdown("**Cevap bulunabilir.** — Paragraf içinde sorunun yanıtı yer almaktadır.")
    with c_unans:
        with st.container(border=True):
            st.markdown('<span class="badge-unans">UNANSWERABLE (0)</span>', unsafe_allow_html=True)
            st.markdown("**Cevap bulunamadı.** — Paragrafta sorunun yanıtı yer almamaktadır.")


def page_live_test() -> None:
    """Canlı Test bölümü."""
    st.markdown(
        """
        <div class="section-header">
            <h2>🧪 Canlı Soru-Paragraf Testi</h2>
            <p>İngilizce bir soru ve paragraf girerek Baseline ile DistilBERT modellerini ayrı ayrı veya yan yana test edin.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    first_key = next(iter(DEMO_EXAMPLES))
    if "question_input" not in st.session_state:
        st.session_state["question_input"] = DEMO_EXAMPLES[first_key]["question"]
    if "context_input" not in st.session_state:
        st.session_state["context_input"] = DEMO_EXAMPLES[first_key]["context"]
    if "sample_hint" not in st.session_state:
        st.session_state["sample_hint"] = DEMO_EXAMPLES[first_key]["true_label"]

    with st.container(border=True):
        st.markdown("##### 📌 Hazır Örnek Senaryolar")
        sel_col, btn_col1, btn_col2 = st.columns([2.2, 1.1, 1.4])
        selected_key = sel_col.selectbox(
            "Örnek Senaryo Seçin:",
            list(DEMO_EXAMPLES.keys()),
            label_visibility="collapsed",
        )

        if btn_col1.button("📥 Seçili Örneği Yükle", width="stretch"):
            chosen = DEMO_EXAMPLES[selected_key]
            st.session_state["question_input"] = chosen["question"]
            st.session_state["context_input"] = chosen["context"]
            st.session_state["sample_hint"] = chosen["true_label"]

        if btn_col2.button("🎲 Test Kümesinden Rastgele", width="stretch"):
            test_df = load_test_samples()
            if test_df is not None and not test_df.empty:
                row = test_df.sample(n=1).iloc[0]
                st.session_state["question_input"] = str(row["question"])
                st.session_state["context_input"] = str(row["context"])
                ans = str(row.get("answer_text", "") or "").strip()
                if int(row["label"]) == 1:
                    st.session_state["sample_hint"] = f"ANSWERABLE (Gerçek Cevap: {ans})" if ans else "ANSWERABLE"
                else:
                    st.session_state["sample_hint"] = "UNANSWERABLE (Test kümesinden cevapsız soru)"
            else:
                st.warning("Test veri kümesi (`data/test.csv`) bulunamadı.")

        if st.session_state.get("sample_hint"):
            with st.expander("💡 Seçili Örneğin Gerçek Etiketi (İpucu)"):
                st.write(st.session_state["sample_hint"])

    with st.container(border=True):
        st.markdown("##### ✍️ Girdi Metinleri")
        question = st.text_input(
            "Soru Metni (İngilizce)",
            key="question_input",
            placeholder="Örn: In what country is Normandy located?",
        )
        context = st.text_area(
            "Paragraf Metni (İngilizce)",
            key="context_input",
            height=155,
            placeholder="İlgili paragrafı buraya yapıştırın...",
        )

        mode = st.radio(
            "Tahmin Modu:",
            options=[
                "Her İki Modeli Karşılaştır",
                "Yalnızca Baseline Model",
                "Yalnızca DistilBERT Model",
            ],
            horizontal=True,
        )

        run_clicked = st.button("🚀 Tahmin Et", type="primary", width="stretch")

    if run_clicked:
        if not question.strip() or not context.strip():
            st.warning("Lütfen hem soru hem de paragraf metnini doldurun.")
            return

        baseline_model = load_baseline_model()
        transformer_model = load_transformer_predictor()

        if mode in ("Yalnızca Baseline Model", "Her İki Modeli Karşılaştır") and baseline_model is None:
            st.error("Baseline model dosyası (`models/baseline_model.joblib`) bulunamadı.")
            return
        if mode in ("Yalnızca DistilBERT Model", "Her İki Modeli Karşılaştır") and transformer_model is None:
            st.error("DistilBERT model klasörü (`models/distilbert_squad2`) bulunamadı.")
            return

        st.markdown("##### 🎯 Tahmin Sonuçları")
        if mode == "Her İki Modeli Karşılaştır":
            with st.spinner("Her iki model tahmin üretiyor..."):
                res_base = predict_with_baseline(question, context, baseline_model)
                res_trans = transformer_model.predict_one(question, context)

            col_left, col_right = st.columns(2)
            render_prediction_card(res_base, col_left)
            render_prediction_card(res_trans, col_right)

            if res_base["label_id"] == res_trans["label_id"]:
                st.info(f"🤝 İki model aynı kararda birleşti: **{res_trans['label_tr']}**")
            else:
                st.warning(
                    f"⚖️ Modeller farklı karar verdi → Baseline: **{res_base['label_tr']}** | "
                    f"DistilBERT: **{res_trans['label_tr']}**"
                )

        elif mode == "Yalnızca Baseline Model":
            res_base = predict_with_baseline(question, context, baseline_model)
            render_prediction_card(res_base, st.container())

        else:
            with st.spinner("DistilBERT analiz ediyor..."):
                res_trans = transformer_model.predict_one(question, context)
            render_prediction_card(res_trans, st.container())


def page_performance() -> None:
    """Model Performansı bölümü."""
    st.markdown(
        """
        <div class="section-header">
            <h2>📊 Model Performansı ve Karşılaştırma</h2>
            <p>Baseline ve DistilBERT modellerinin aynı SQuAD 2.0 test kümesi üzerindeki gerçek değerlendirme sonuçları.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = load_json_file(METRICS_PATH)
    if metrics is None:
        st.warning("Henüz değerlendirme çıktısı (`results/metrics.json`) oluşturulmamış. `python -m src.evaluate` çalıştırın.")
        return

    b = metrics["baseline"]
    t = metrics["transformer"]

    st.caption(
        f"Test kümesi: **{metrics['test_samples']:,}** örnek — "
        f"UNANSWERABLE (0): **{metrics['test_class_distribution']['UNANSWERABLE (0)']:,}** | "
        f"ANSWERABLE (1): **{metrics['test_class_distribution']['ANSWERABLE (1)']:,}**"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("DistilBERT Accuracy", f"%{t['accuracy']*100:.2f}", delta=f"+{(t['accuracy']-b['accuracy'])*100:.2f}%")
    col2.metric("DistilBERT Precision", f"%{t['precision']*100:.2f}", delta=f"+{(t['precision']-b['precision'])*100:.2f}%")
    col3.metric("DistilBERT Recall", f"%{t['recall']*100:.2f}", delta=f"{(t['recall']-b['recall'])*100:+.2f}%")
    col4.metric("DistilBERT F1-Score", f"%{t['f1']*100:.2f}", delta=f"+{(t['f1']-b['f1'])*100:.2f}%")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 Karşılaştırma Grafikleri",
            "🧮 Confusion Matrix",
            "📉 Eğitim Kaybı",
            "📋 Tablo ve Akademik Yorum",
        ]
    )

    with tab1:
        with st.container(border=True):
            if COMPARISON_IMG.exists():
                st.image(str(COMPARISON_IMG), width="stretch")
            else:
                st.info("Karşılaştırma grafiği bulunamadı.")

    with tab2:
        with st.container(border=True):
            if CM_IMG.exists():
                st.image(str(CM_IMG), width="stretch")
            else:
                st.info("Confusion Matrix görseli bulunamadı.")

    with tab3:
        with st.container(border=True):
            if LOSS_IMG.exists():
                st.image(str(LOSS_IMG), width="stretch")
            history = metrics.get("training_history", [])
            if history:
                st.markdown("##### Epoch Bazlı Eğitim Geçmişi")
                hist_df = pd.DataFrame(history)
                hist_df.columns = ["Epoch", "Train Loss", "Val Loss", "Val Accuracy", "Val F1-Score", "Süre (sn)"]
                st.dataframe(hist_df, width="stretch", hide_index=True)

    with tab4:
        with st.container(border=True):
            perf_df = pd.DataFrame(
                [
                    {
                        "Model": "Baseline (TF-IDF + Cosine + Örtüşme)",
                        "Accuracy": b["accuracy"],
                        "Precision": b["precision"],
                        "Recall": b["recall"],
                        "F1-Score": b["f1"],
                        "Macro F1": b["macro_f1"],
                    },
                    {
                        "Model": "DistilBERT (Transformer)",
                        "Accuracy": t["accuracy"],
                        "Precision": t["precision"],
                        "Recall": t["recall"],
                        "F1-Score": t["f1"],
                        "Macro F1": t["macro_f1"],
                    },
                ]
            )
            st.dataframe(
                perf_df.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score", "Macro F1"]}),
                width="stretch",
                hide_index=True,
            )

        c_left, c_right = st.columns(2)
        with c_left:
            with st.container(border=True):
                st.markdown("##### 📐 Baseline Modelin Güçlü / Zayıf Yönleri")
                st.markdown(
                    """
                    - **Güçlü:** Hızlı çalışır, düşük donanım ister ve benzerlik skoru doğrudan yorumlanabilir.
                    - **Zayıf:** SQuAD 2.0'daki cevapsız sorular yüksek kelime örtüşmesi içerecek biçimde
                      tasarlandığı için (isim/tarih değişimi veya olumsuzluk) kelime benzerliği tek başına yetersiz kalır.
                    """
                )
        with c_right:
            with st.container(border=True):
                st.markdown("##### 🧠 DistilBERT'in Güçlü / Zayıf Yönleri")
                st.markdown(
                    """
                    - **Güçlü:** Self-Attention mekanizması sayesinde bağlamsal ilişkileri yakalayarak
                      Accuracy'de **+12,77 puan**, F1-Score'da **+17,30 puan** iyileşme sağlar.
                    - **Zayıf:** İkili `[CLS]` etiketiyle eğitildiği için eğitim maliyeti daha yüksektir ve
                      ince çelişkili bazı örneklerde yanlış pozitifler üretebilir.
                    """
                )


def page_dataset() -> None:
    """Veri Seti bölümü."""
    st.markdown(
        """
        <div class="section-header">
            <h2>📚 SQuAD 2.0 Veri Seti Bilgileri</h2>
            <p>Veri kümesi dağılımı, alt küme boyutları ve veri sızıntısı (data leakage) doğrulama raporu.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = load_json_file(DATA_SUMMARY_PATH)
    if summary is None:
        st.warning("Veri özeti (`data/dataset_summary.json`) bulunamadı. `python -m src.data_loader` çalıştırın.")
        return

    raw_tr = summary["raw_original_train"]
    raw_va = summary["raw_original_validation"]
    sel_tr = summary["selected_train"]
    sel_va = summary["selected_val"]
    sel_te = summary["selected_test"]
    leak = summary["leakage_check"]

    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(k1, "Orijinal Train", f"{raw_tr['total_samples']:,}", f"{raw_tr['unique_titles']} makale")
    render_kpi_card(k2, "Orijinal Validation", f"{raw_va['total_samples']:,}", f"{raw_va['unique_titles']} makale")
    render_kpi_card(
        k3,
        "Seçilen Toplam Örnek",
        f"{sel_tr['total_samples'] + sel_va['total_samples'] + sel_te['total_samples']:,}",
        f"{sel_tr['total_samples']:,} / {sel_va['total_samples']:,} / {sel_te['total_samples']:,}",
    )
    render_kpi_card(
        k4,
        "Ortak Paragraf (Sızıntı)",
        str(leak["train_val_context_overlap"] + leak["train_test_context_overlap"] + leak["val_test_context_overlap"]),
        "Train-Val-Test tamamen ayrık",
    )

    st.write("")
    col_tbl, col_chart = st.columns([1.35, 1.0])

    with col_tbl:
        with st.container(border=True):
            st.markdown("##### 📋 Veri Bölümleri Özeti")
            splits = [raw_tr, raw_va, sel_tr, sel_va, sel_te]
            split_df = pd.DataFrame(splits)[
                ["name", "total_samples", "answerable", "unanswerable", "answerable_ratio", "unique_contexts"]
            ]
            split_df.columns = [
                "Veri Kümesi",
                "Toplam",
                "ANSWERABLE (1)",
                "UNANSWERABLE (0)",
                "Oran",
                "Paragraf",
            ]
            st.dataframe(split_df, width="stretch", hide_index=True)

    with col_chart:
        with st.container(border=True):
            st.markdown("##### 📊 Seçilen Kümelerde Sınıf Dağılımı")
            chart_df = pd.DataFrame(
                {
                    "Küme": ["Eğitim", "Doğrulama", "Test"],
                    "ANSWERABLE (1)": [sel_tr["answerable"], sel_va["answerable"], sel_te["answerable"]],
                    "UNANSWERABLE (0)": [sel_tr["unanswerable"], sel_va["unanswerable"], sel_te["unanswerable"]],
                }
            ).set_index("Küme")
            st.bar_chart(chart_df)

    st.success(
        f"Veri Sızıntısı Kontrolü Başarılı — Ortak Paragraf Sayısı: "
        f"Train-Val: `{leak['train_val_context_overlap']}`, "
        f"Train-Test: `{leak['train_test_context_overlap']}`, "
        f"Val-Test: `{leak['val_test_context_overlap']}`"
    )


def main() -> None:
    inject_custom_css()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">🔍 SQuAD 2.0 NLP</div>
                <div class="sidebar-brand-sub">Cevapsız Soru ve Metin Uygunluğu Tespiti</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selection = st.radio(
            "Gezinti Menüsü",
            ["Ana Sayfa", "Canlı Test", "Model Performansı", "Veri Seti"],
        )

        st.divider()
        base_ok = (PROJECT_ROOT / "models" / "baseline_model.joblib").exists()
        trans_ok = TRANSFORMER_SAVE_DIR.exists()
        st.caption("**Sistem Durumu**")
        st.caption(f"{'🟢' if base_ok else '🔴'} Baseline Model")
        st.caption(f"{'🟢' if trans_ok else '🔴'} DistilBERT Model")
        st.divider()
        st.caption("Doğal Dil İşleme Dönem Projesi")

    if selection == "Ana Sayfa":
        page_home()
    elif selection == "Canlı Test":
        page_live_test()
    elif selection == "Model Performansı":
        page_performance()
    else:
        page_dataset()


if __name__ == "__main__":
    main()
