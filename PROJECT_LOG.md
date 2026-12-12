# Proje Geliştirme Günlüğü (`PROJECT_LOG.md`)

Bu dosya, **SQuAD 2.0 Tabanlı Cevapsız Soru ve Metin Uygunluğu Tespit Sistemi** projesinin geliştirme sürecinde gerçekten yürütülen tüm adımları, alınan çıktıları, karşılaşılan hataları ve uygulanan çözümleri kronolojik olarak belgelemektedir.

---

### Kayıt 1 — Çalışma Ortamının İncelenmesi ve Proje İskeleti
- **Tarih:** 2026-12-12 03:47
- **Yapılan İşlem:** Donanım ve Python ortamı incelendi (`macOS 26.5.2 arm64`, `Apple M2`, `8 GB RAM`, `Python 3.11.5`). Modüler klasör yapısı (`data/`, `models/`, `src/`, `results/`, `notebooks/`) ve izole Python sanal ortamı (`.venv`) oluşturuldu.
- **Değiştirilen / Oluşturulan Dosyalar:** `src/__init__.py`, `.venv/`, proje klasörleri
- **Alınan Sonuç:** İzole Python 3.11.5 ortamı çalışır duruma getirildi.
- **Karşılaşılan Hata:** Yok.
- **Çözüm:** —
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 2 — Kütüphane Kurulumu ve Apple Silicon MPS Testi
- **Tarih:** 2026-12-12 03:50–03:52
- **Yapılan İşlem:** Proje bağımlılıkları belirlendi, `.venv` içine kuruldu ve PyTorch MPS (Metal Performance Shaders) GPU hızlandırma desteği küçük tensör testiyle doğrulandı.
- **Değiştirilen / Oluşturulan Dosyalar:** `requirements.txt`
- **Alınan Sonuç:** `numpy 2.4.6`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `torch 2.15.0`, `transformers 5.27.1`, `datasets 5.2.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `streamlit 1.68.0` kuruldu. `mps_built: True`, `mps_available: True` doğrulandı.
- **Karşılaşılan Hata:** Yok.
- **Çözüm:** —
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 3 — SQuAD 2.0 Veri Setinin İndirilmesi ve Ön İşleme
- **Tarih:** 2026-12-12 03:53
- **Yapılan İşlem:** Hugging Face `rajpurkar/squad_v2` veri seti indirildi (`130.319` train, `11.873` validation). Metin temizleme, noktalama/stop-word temizliği ve kelime örtüşme oranı hesaplama modülü yazıldı.
- **Değiştirilen / Oluşturulan Dosyalar:** `src/data_loader.py`, `src/preprocessing.py`
- **Alınan Sonuç:** Ham veri yapısı incelendi ve temizlenmiş veri istatistikleri çıkarıldı (soru ortalama ~10 kelime, paragraf p95 ~211–223 kelime).
- **Karşılaşılan Hata:** İlk örnekleme stratejisinde (`10.000` rastgele train) SQuAD 1.1 kaynaklı yalnızca pozitif paragrafların ağırlıkta olması nedeniyle sonraki DistilBERT eğitiminde kısayol öğrenimi oluştu (bkz. Kayıt 6).
- **Çözüm:** Kayıt 6'da karşılaştırmalı (contrastive) örnekleme ile giderildi.
- **Tamamlanma Durumu:** Tamamlandı (Kayıt 6'da güncellendi).

---

### Kayıt 4 — Baseline Model Kurulumu ve Eşik Değeri Çökme Hatası
- **Tarih:** 2026-12-12 03:54
- **Yapılan İşlem:** TF-IDF + Cosine Similarity + kelime örtüşmesine dayalı `BaselineSimilarityModel` oluşturuldu ve doğrulama kümesinde eşik değeri tarandı.
- **Değiştirilen / Oluşturulan Dosyalar:** `src/baseline_model.py`
- **Alınan Sonuç (İlk Deneme):** İkili (`pos_label=1`) F1 optimize edildiğinde model eşiği `0.175` seçti ve test kümesinin %97,6'sını `ANSWERABLE` tahmin ederek `Accuracy: 0.5017` seviyesinde kaldı.
- **Karşılaşılan Hata:** Çakışan benzerlik dağılımlarında pozitif sınıf F1'i maksimize etmek, neredeyse tüm örnekleri sınıf 1 tahmin eden dejenere bir eşiğe yol açtı.
- **Çözüm:** Doğrulama eşik araması `f1_score(..., average="macro")` (her iki sınıfı dengeli ayırt eden Macro-F1) olacak şekilde güncellendi. İlk alt kümede test doğruluğu `0.5540` seviyesine yükseldi.
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 5 — DistilBERT MPS Dinamik Dolgu (Dynamic Padding) Duraksama Hatası
- **Tarih:** 2026-12-12 03:55–03:58
- **Yapılan İşlem:** `distilbert-base-uncased` modeli `src/transformer_model.py` ve `src/train.py` ile eğitime alındı.
- **Değiştirilen / Oluşturulan Dosyalar:** `src/transformer_model.py`, `src/train.py`, `src/predict.py`
- **Alınan Sonuç:** `DataCollatorWithPadding` ile `batch_size=16, max_length=320` kullanıldığında eğitim 3. batch sonrasında duraksadı (CPU %1.8'e düştü).
- **Karşılaşılan Hata:** Apple Silicon MPS üzerinde her batch'te değişen dizi uzunluğu, Metal shader grafiklerinin sürekli yeniden derlenmesine ve 8 GB birleşik bellekte takılmaya neden oldu.
- **Çözüm:** Ön benchmark testi (`batch_size=16`, sabit `padding="max_length"`, `max_length=256`) çalıştırıldı; adım süresi kararlı biçimde `~0.70 sn/adım` olarak ölçüldü ve `SquadPairDataset` sabit uzunluklu dolguya geçirildi.
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 6 — İlk DistilBERT Eğitiminde Paragraf-Konu Kısayol Öğrenimi (Data Shortcut)
- **Tarih:** 2026-12-12 03:58–04:42
- **Yapılan İşlem:** İlk `10.000` train / `2.000` val / `3.000` test kümesiyle 3 epoch DistilBERT eğitimi (`lr=2e-5`) tamamlandı ve değerlendirildi.
- **Değiştirilen / Oluşturulan Dosyalar:** `src/data_loader.py`, `src/evaluate.py`, `results/metrics.json`
- **Alınan Sonuç (Başarısız Deneme):** Eğitim kaybı `0.6505 -> 0.3974` düşerken doğrulama kaybı `0.7468 -> 0.9303`'e yükseldi; test kümesinde DistilBERT yalnızca `Accuracy: 0.5390`, `F1: 0.5373` alabildi.
- **Karşılaşılan Hata (Kök Neden):** Ham SQuAD 2.0 `train` kümesindeki `19.029` paragrafın `10.328`'i yalnızca cevaplanabilir sorular (SQuAD 1.1), `8.701`'i ise her iki sınıfı içeriyordu. Bağımsız rastgele örnekleme sonucu `train.csv`'deki `7.055` paragraftan `6.009`'u tek etiketli kaldı; model soru-paragraf uyumunu değil makale/paragraf üslubunu ezberledi.
- **Çözüm:** `src/data_loader.py` içinde `_sample_contrastive_pairs` fonksiyonu yazıldı. Yalnızca hem `ANSWERABLE` hem `UNANSWERABLE` sorusu bulunan paragraflardan eşit sayıda çift seçilerek `6.000` train / `1.500` val / `3.000` test (sıfır ortak paragraf) yeniden oluşturuldu.
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 7 — Karşılaştırmalı (Contrastive) Kümede Baseline Yeniden Eğitimi
- **Tarih:** 2026-12-12 04:42
- **Yapılan İşlem:** Yeni `6.000 / 1.500 / 3.000` kümeleri üzerinde ön işleme (`src/preprocessing.py`) ve Baseline model (`src/baseline_model.py`) yeniden çalıştırıldı.
- **Değiştirilen / Oluşturulan Dosyalar:** `data/*.csv`, `data/dataset_summary.json`, `models/baseline_model.joblib`, `results/baseline_summary.json`, `results/baseline_test_predictions.csv`
- **Alınan Sonuç:** Doğrulama kümesinde `alpha=0.5`, `threshold=0.48` seçildi (`Val Acc: 0.5367`). Ortak test kümesinde `Accuracy: 0.5333`, `Precision: 0.5342`, `Recall: 0.5207`, `F1-Score: 0.5273` elde edildi.
- **Karşılaşılan Hata:** Yok.
- **Çözüm:** —
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 8 — Karşılaştırmalı Kümede DistilBERT Yeniden Eğitimi ve Ortak Test Değerlendirmesi
- **Tarih:** 2026-12-12 04:43–05:13
- **Yapılan İşlem:** DistilBERT `batch_size=16`, `epochs=4`, `max_length=256`, `lr=3e-5` ayarlarıyla Apple M2 `mps` üzerinde eğitildi ve `src/evaluate.py` ile aynı `3.000` test örneği üzerinde değerlendirildi.
- **Değiştirilen / Oluşturulan Dosyalar:** `models/distilbert_squad2/`, `results/training_history.json`, `results/metrics.json`, `results/comparison.png`, `results/confusion_matrix.png`, `results/training_loss.png`, `results/test_comparison_predictions.csv`
- **Alınan Sonuç:** Toplam eğitim süresi `1754.97 sn` (~29.2 dk). En iyi model Epoch 3'te kaydedildi (`Val Acc: 0.6613`, `Val F1: 0.6837`). Test kümesinde DistilBERT: `Accuracy: 0.6610`, `Precision: 0.6276`, `Recall: 0.7920`, `F1-Score: 0.7003`, `Macro F1: 0.6551` (Baseline'a göre Accuracy'de **+12,77 puan**, F1'de **+17,30 puan** iyileşme).
- **Karşılaşılan Hata:** `training_loss.png` grafiğinde sağ panelin y-ekseni `0.5` alt sınırında Epoch 1 `Val F1 (0.4422)` noktasını kırpıyordu.
- **Çözüm:** `src/evaluate.py` içinde `ylim(0.4, 1.0)` olarak güncellendi ve grafik yeniden üretildi.
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 9 — Streamlit Web Arayüzü, Uyarı Giderme ve Tasarım Yenilemesi
- **Tarih:** 2026-12-12 05:13–05:26
- **Yapılan İşlem:** 4 bölümlü Türkçe Streamlit arayüzü (`Ana Sayfa`, `Canlı Test`, `Model Performansı`, `Veri Seti`), 8 hazır senaryo, test kümesinden rastgele örnek yükleyici ve özel CSS/kart/sekme tasarımı geliştirildi.
- **Değiştirilen / Oluşturulan Dosyalar:** `app.py`, `README.md`
- **Alınan Sonuç:** `streamlit.testing.v1.AppTest` ile tüm 4 sayfa, sekme yapısı ve canlı tahmin akışı hatasız doğrulandı.
- **Karşılaşılan Hata:** İlk `AppTest` çalıştırmasında `use_container_width=True` kullanımına dair Streamlit 1.68 kaldırma (deprecation) uyarısı görüldü.
- **Çözüm:** Tüm `use_container_width=True` parametreleri `width="stretch"` ile değiştirildi; tekrar çalıştırmada uyarı tamamen giderildi.
- **Tamamlanma Durumu:** Tamamlandı.

---

### Kayıt 10 — Hata Analizi, Görsel Kanıtlar ve TÜBİTAK 2209-A Rapor Hazırlığı
- **Tarih:** 2026-12-12 05:28–05:38
- **Yapılan İşlem:** `tubitak.gov.tr` üzerinden resmî `2209-a_sonuc_raporu_formati.docx` şablonu indirildi ve bölüm yapısı incelendi. Gerçek test tahminleri üzerinden hata analizi (`src/error_analysis.py`), `results/figures/` görselleri (`01`–`08` ve Playwright ile çalışan Streamlit arayüzünden `09`–`11`), görsel açıklama dosyası (`results/figures/README.md`) ve 11 sayfalık resmî TÜBİTAK 2209-A PDF raporu (`TUBITAK_2209A_Sonuc_Raporu.pdf`) oluşturuldu.
- **Değiştirilen / Oluşturulan Dosyalar:** `src/error_analysis.py`, `results/error_analysis.json`, `results/figures/01..11.png`, `results/figures/README.md`, `TUBITAK_2209A_Sonuc_Raporu.pdf`, `.gitignore`, `PROJECT_LOG.md`, `TODO.md`, `README.md`
- **Alınan Sonuç:** Baseline yanlış pozitiflerinin ortalama kelime örtüşmesinin `0.8583` olduğu (yüksek kelime benzerliğine rağmen cevapsız kalan sorularda yanıldığı), DistilBERT'in `878` örnekte Baseline'ın hatasını düzelttiği nicel olarak saptandı. İlk `01` tablo görselinde sütun genişliği taşması, `04` histogramında legend eksikliği ve `11` ekran görüntüsünde kaydırma eksikliği düzeltildi.
- **Karşılaşılan Hata:** `error_analysis.py` ilk çalıştırmasında `test_preprocessed.csv` ve `baseline_test_predictions.csv` içinde ortak `word_overlap` sütunu birleştirme (`merge`) sonrası `KeyError` oluşturdu; `browser` subagent uzaktan hata ayıklamalı Chrome bulamadığı için Playwright headless Chromium ile gerçek yerel sunucudan ekran görüntüleri alındı.
- **Çözüm:** Birleştirmede yalnızca `["id", "cosine_similarity", "similarity_score"]` alınarak hata giderildi; Streamlit ekran görüntüleri Playwright ile `results/figures/` altına kaydedildi.
- **Tamamlanma Durumu:** Tamamlandı.
