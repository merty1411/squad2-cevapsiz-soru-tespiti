# SQuAD 2.0 Tabanlı Cevapsız Soru ve Metin Uygunluğu Tespit Sistemi

Bu proje, **Doğal Dil İşleme (NLP)** dersi dönem projesi kapsamında geliştirilmiş olup, verilen bir **sorunun** ilgili **paragrafta** cevabının bulunup bulunmadığını (**ANSWERABLE** / **UNANSWERABLE**) otomatik olarak sınıflandıran uçtan uca bir sistemdir.

---

## 1. Projenin Amacı ve Kısa Açıklaması

Soru-cevap (Question Answering) sistemleri ve arama motorları, cevabı verilen bağlamda yer almayan sorularla karşılaştığında yanlış veya uydurma (hallucination) cevaplar üretebilmektedir. Bu çalışmada iki sınıf tanımlanmıştır:

- **`ANSWERABLE (1)` — Cevap bulunabilir.**: Paragraf içinde sorunun yanıtı bulunmaktadır.
- **`UNANSWERABLE (0)` — Cevap bulunamadı.**: Paragrafta sorunun yanıtı yer almamaktadır.

Bu problemi çözmek için iki farklı yaklaşım geliştirilip **aynı test kümesi** üzerinde karşılaştırılmıştır:
1. **Baseline Model (Klasik NLP):** Metin temizleme, tokenizasyon, TF-IDF vektörleştirme, Cosine Similarity, kelime örtüşme oranı ve doğrulama kümesinde ayarlanan eşik değere dayalı sınıflandırma.
2. **Transformer Modeli (`distilbert-base-uncased`):** Soru ve paragrafı `[CLS] soru [SEP] paragraf [SEP]` biçiminde kodlayan, Apple Silicon MPS GPU üzerinde fine-tune edilmiş ikili sınıflandırma modeli.

---

## 2. Kullanılan Teknolojiler

- **Programlama Dili:** Python 3.11 (`macOS` Apple M2, MPS desteği)
- **Veri İşleme:** `pandas`, `numpy`, `datasets` (Hugging Face)
- **Klasik NLP & Metrikler:** `scikit-learn` (`TfidfVectorizer`, `GroupShuffleSplit`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`), `joblib`
- **Derin Öğrenme & Transformer:** `torch` (PyTorch + Apple Silicon `mps`), `transformers` (`distilbert-base-uncased`), `tqdm`
- **Görselleştirme & Arayüz:** `matplotlib`, `seaborn`, `streamlit`

---

## 3. Veri Setinin Kaynağı ve Bölümleme

Projede Hugging Face Datasets üzerinden otomatik indirilen **SQuAD 2.0 (`rajpurkar/squad_v2`)** veri seti kullanılmıştır:
- **Orijinal `train`:** 130.319 örnek (86.821 cevaplanabilir, 43.498 cevapsız; 19.029 paragraf, 442 makale)
- **Orijinal `validation`:** 11.873 örnek (5.928 cevaplanabilir, 5.945 cevapsız; 1.204 paragraf, 35 makale)

### Veri Sızıntısı Önlemi ve Karşılaştırmalı Alt Küme
- Orijinal `train` kümesi `title` (Wikipedia makalesi) bazlı `GroupShuffleSplit` ile eğitim ve doğrulama havuzlarına bölünmüştür; test kümesi tamamen orijinal `validation` kümesinden seçilmiştir.
- Paragraf-konu kısayol öğrenimini engellemek için yalnızca hem `ANSWERABLE` hem `UNANSWERABLE` sorusu bulunan paragraflardan eşit sayıda çift alınmıştır:
  - **Eğitim (`data/train.csv`):** 6.000 örnek (`3.000` / `3.000`, 1.509 paragraf)
  - **Doğrulama (`data/val.csv`):** 1.500 örnek (`750` / `750`, 380 paragraf)
  - **Test (`data/test.csv`):** 3.000 örnek (`1.500` / `1.500`, 755 paragraf)
- Kümeler arası ortak paragraf sayısı **0**'dır.

> **GitHub Notu (Veri ve Büyük Model Dosyaları):** Depo boyutunu küçük tutmak amacıyla büyük CSV dosyaları (`data/*.csv`), sanal ortam (`.venv/`) ve eğitilmiş model ağırlıkları (`models/baseline_model.joblib`, `models/distilbert_squad2/`) `.gitignore` ile hariç tutulmuştur. Aşağıdaki komutları çalıştırarak veri setini ve modelleri kendi bilgisayarınızda otomatik olarak yeniden oluşturabilirsiniz.

---

## 4. Kurulum Adımları

```bash
# 1. Depoyu klonlayın ve proje klasörüne girin
git clone https://github.com/merty1411/squad2-cevapsiz-soru-tespiti.git
cd squad2-cevapsiz-soru-tespiti

# 2. Sanal ortam oluşturun ve etkinleştirin
python3 -m venv .venv
source .venv/bin/activate

# 3. Gerekli kütüphaneleri kurun
pip install -r requirements.txt
```

---

## 5. Çalıştırma ve Model Eğitim Komutları

Aşağıdaki komutları sırayla çalıştırarak veri indirme, ön işleme, her iki modelin eğitimi ve test değerlendirmesini gerçekleştirebilirsiniz:

```bash
source .venv/bin/activate

# 1. SQuAD 2.0 veri setini indir ve veri sızıntısız train/val/test kümelerini oluştur
python -m src.data_loader

# 2. Metin ön işleme ve öznitelik istatistiklerini üret
python -m src.preprocessing

# 3. Baseline (TF-IDF + Cosine + Kelime Örtüşmesi) modelini eğit ve test et
python -m src.baseline_model

# 4. DistilBERT modelini fine-tune et (parametreler isteğe göre değiştirilebilir)
python -m src.train --batch-size 16 --epochs 4 --max-length 256 --lr 3e-5

# 5. İki modeli aynı 3.000 test örneği üzerinde karşılaştır ve grafikleri üret
python -m src.evaluate

# 6. Hata analizi ve rapor görsellerini üret (isteğe bağlı)
python -m src.error_analysis
```

### Örnek Komut Satırı Tahmini
```bash
python -m src.predict
```

### Streamlit Web Arayüzünü Başlatma
```bash
source .venv/bin/activate
streamlit run app.py
```

---

## 6. Deney Sonuçları (3.000 Ortak Test Örneği)

| Model | Accuracy | Precision | Recall | F1-Score | Macro F1 | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
|---|---:|---:|---:|---:|---:|---|
| **Baseline (TF-IDF + Cosine + Örtüşme)** | 0.5333 | 0.5342 | 0.5207 | 0.5273 | 0.5333 | `[[819, 681], [719, 781]]` |
| **DistilBERT (`distilbert-base-uncased`)** | **0.6610** | **0.6276** | **0.7920** | **0.7003** | **0.6551** | `[[795, 705], [312, 1188]]` |

- **Ana Bulgu:** DistilBERT, klasik TF-IDF + kelime örtüşmesi baseline modeline kıyasla **Accuracy'de +12,77 puan**, **F1-Score'da +17,30 puan** iyileşme sağlamıştır.
- **Hata Analizi Özeti ([results/error_analysis.json](results/error_analysis.json)):** Baseline modelin yanlış pozitiflerinin (`681` adet) ortalama kelime örtüşmesi `0.8583`'tür; yani kelime eşleşmesi yüksek olan cevapsız sorularda yanılmaktadır. DistilBERT `878` test örneğinde Baseline'ın hatasını düzeltmiştir.

---

## 7. Proje Dosya Yapısı

```text
.
├── .gitignore                        # Sanal ortam, gizli dosyalar ve büyük ağırlıkları hariç tutar
├── PROJECT_LOG.md                    # Kronolojik geliştirme günlüğü, hatalar ve çözümler
├── TODO.md                           # Teslim öncesi kalan adımlar ve gelecek çalışmalar
├── README.md                         # Proje dokümantasyonu ve kullanım kılavuzu
├── requirements.txt                  # Python bağımlılıkları
├── app.py                            # 4 bölümlü Türkçe Streamlit web arayüzü
├── data/
│   └── dataset_summary.json          # Küme boyutları ve veri sızıntısı kontrol özeti
├── models/                           # Eğitilmiş modeller (.gitignore ile yerelde tutulur)
├── results/
│   ├── metrics.json                  # İki modelin gerçek test metrikleri
│   ├── error_analysis.json           # Hata analizi ve örnek hatalı tahminler
│   ├── training_history.json         # DistilBERT epoch bazlı eğitim geçmişi
│   ├── comparison.png                # Accuracy ve F1-Score karşılaştırma grafiği
│   ├── confusion_matrix.png          # Yan yana Confusion Matrix görselleri
│   ├── training_loss.png             # Eğitim ve doğrulama kayıp grafiği
│   └── figures/                      # Akademik rapor için düzenlenmiş tüm görsel kanıtlar
├── notebooks/                        # İsteğe bağlı çalışma defterleri
└── src/
    ├── __init__.py
    ├── data_loader.py                # SQuAD 2.0 indirme ve kontrastif/sızıntısız bölme
    ├── preprocessing.py              # Metin temizleme, tokenizasyon ve kelime örtüşmesi
    ├── baseline_model.py             # TF-IDF + Cosine + Eşik değer tabanlı Baseline
    ├── transformer_model.py          # DistilBERT veri seti, model ve MPS/CUDA/CPU seçimi
    ├── train.py                      # DistilBERT fine-tuning eğitim betiği
    ├── evaluate.py                   # Ortak test değerlendirmesi ve grafik üretimi
    ├── predict.py                    # Tekil ve toplu tahmin (inference) modülü
    └── error_analysis.py             # Hata analizi ve görsel kanıt üretim betiği
```
