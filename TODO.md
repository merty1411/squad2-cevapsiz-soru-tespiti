# Yapılacaklar Listesi (`TODO.md`)

Bu dosya, henüz tamamlanmamış kullanıcı teslim adımlarını ve isteğe bağlı gelecek geliştirmeleri gerçek durumdan ayırmak amacıyla tutulmaktadır.

## Teslim Öncesi Kalan Adımlar (Kullanıcı Tarafı)
- [x] TÜBİTAK 2209-A PDF sonuç raporundaki yürütücü, kurum/bölüm ve danışman bilgilerinin işlenmesi ve imza/tarih bloğunun kaldırılması
- [ ] GitHub depo bağlantısının açık/erişilebilir olduğunun doğrulanması (`.venv`, büyük veri/model dosyaları ve kişisel veriler `.gitignore` ile hariç tutulmuştur)
- [ ] Hazırlanan TÜBİTAK 2209-A Sonuç Raporu PDF dosyası ile çalışan GitHub depo bağlantısının **22 Aralık 2026, 23:59** tarihine kadar `oaslan@aku.edu.tr` adresine gönderilmesi

## İsteğe Bağlı Gelecek Geliştirmeler (Bu Dönem Kapsamına Alınmayanlar)
- [ ] **Türkçe / Çok Dilli Destek:** `distilbert-base-multilingual-cased` veya `xlm-roberta-base` kullanılarak Türkçe soru-cevap veri setleri (ör. TQuAD) üzerinde fine-tuning yapılması veya yerel çeviri modülü (`opus-mt-tr-en`) eklenmesi
- [ ] **Çoklu Görev Eğitimi (Multi-Task QA):** Yalnızca `[CLS]` ikili sınıflandırması yerine cevap başlangıç/bitiş konumu (span extraction) kaybı ile birlikte eğitilerek cevaplanabilirlik F1 skorunun daha da yükseltilmesi
- [ ] **Hiperparametre ve Model Çeşitliliği:** `roberta-base` veya `deberta-v3-small` gibi daha güçlü Transformer modellerinin aynı veri bölünmesi üzerinde denenmesi
