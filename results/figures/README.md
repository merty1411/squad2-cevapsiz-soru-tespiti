# Görsel Kanıtlar Dizini (`results/figures/`)

Bu klasör, **SQuAD 2.0 Tabanlı Cevapsız Soru ve Metin Uygunluğu Tespit Sistemi** projesinin gerçek veriler, gerçek model çıktıları ve çalışan Streamlit web arayüzü üzerinden alınmış görsel kanıtlarını içerir.

| Dosya Adı | İçerik ve Açıklama |
|---|---|
| `01_veri_seti_ornek_gorunum.png` | `data/train.csv` dosyasından alınan örnek cevaplanabilir (`1`) ve cevapsız (`0`) SQuAD 2.0 kayıtları (`title`, `question`, `context`, `answers`, `label`). |
| `02_veri_on_isleme_asamasi.png` | Metin temizleme, stop-word çıkarımı ve tokenizasyon sonrası ham/temiz metin dönüşümü ile eğitim kümesindeki kelime örtüşme oranı yoğunluk dağılımı. |
| `03_sinif_dagilimi.png` | Ham SQuAD 2.0 (`130.319` train / `11.873` val) ile veri sızıntısız ve dengeli seçilmiş alt kümelerin (`6.000` train / `1.500` val / `3.000` test) sınıf dağılımı. |
| `04_baseline_sonuclari.png` | Baseline modelin birleşik benzerlik skoru dağılımı, doğrulama verisiyle belirlenen eşik değeri (`0.48`) ve `3.000` test örneği üzerindeki performans metrikleri. |
| `05_distilbert_egitim_ekrani.png` | Apple Silicon M2 (`mps`) üzerinde `batch_size=16`, `epochs=4`, `max_length=256`, `lr=3e-5` ayarlarıyla yürütülen DistilBERT fine-tuning eğitim kaydı. |
| `06_egitim_dogrulama_kaybi.png` | DistilBERT modelinin 4 epoch boyunca Eğitim Kaybı (`Train Loss`), Doğrulama Kaybı (`Val Loss`) ve Doğrulama Accuracy/F1 eğrileri. |
| `07_model_karsilastirma.png` | Aynı `3.000` test örneği üzerinde Baseline ve DistilBERT modellerinin Accuracy, Precision, Recall ve F1-Score karşılaştırması. |
| `08_confusion_matrix.png` | Baseline ve DistilBERT modellerinin `3.000` test örneği üzerindeki karmaşıklık matrisleri (`TN, FP, FN, TP`). |
| `09_streamlit_ana_sayfa.png` | Çalışan Streamlit uygulamasının (`app.py`) Ana Sayfa ekran görüntüsü (proje özeti, KPI kartları, yöntem açıklamaları). |
| `10_streamlit_ornek_girisler.png` | Streamlit Canlı Test sayfasında örnek senaryo seçimi (`Apollo 11`) ile soru ve paragraf giriş alanlarının görünümü. |
| `11_streamlit_tahmin_sonuclari.png` | Canlı Test sayfasında Baseline ve DistilBERT modellerinin aynı soru-paragraf çifti için ürettiği yan yana tahmin ve güven skoru kartları. |
