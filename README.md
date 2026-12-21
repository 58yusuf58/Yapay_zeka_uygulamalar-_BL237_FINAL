[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem_v1_1.ipynb)

# BİLGEM AI — v1.1

TÜBİTAK BİLGEM tarafından geliştirilen **[BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)** modeli üzerine kurulu, bağlam duyarlı Türkçe asistan ve hibrit bilgi arama uygulaması.

## Temel Özellikler
- **İkinci LLM / Ücretli API Yok:** Metin üretimi yerine embedding tabanlı niyet algılama, bağlam takibi ve kaynak getirme kullanır.
- **Max-Sim Niyet Algılama:** Selamlaşma, hal-hatır, tanışma (`intro`), teşekkür, vedalaşma, yardım, yetenek sorgusu ve temizleme niyetlerini örnek-bazlı benzerlikle ayırır.
- **Konuşma Bağlamı (`ContextManager`):** Kısa takip sorularını (ör. *"Peki belirtileri?"*) önceki konuyla ilişkilendirir, konu değişiminde eski konuyu sıfırlayabilir.
- **Güvenli Yerel İşlevler:** `eval()` kullanmadan AST tabanlı matematik hesabı ve `Europe/Istanbul` saat/tarih sorguları.
- **Hibrit Bilgi Havuzu:** `Bilge-embedding-1B` vektör araması ile `BM25Okapi` birleşik sıralaması; `TXT`, `MD`, `CSV`, `PDF` ve `DOCX` desteği; SHA-256 mükerrer kontrolü ve `bilgem_v1_1_cache/` disk önbelleği.
- **Eşikli Web Fallback:** Yerel havuzda eşleşme çıkmadığında TR/EN Wikipedia özetleri ve DuckDuckGo sonuçlarını `Bilge-embedding-1B` ile puanlayıp düşük skorlu sonuçları eler.
- **Gradio Arayüzü:** Sohbet geçmişi, belge/elle metin ekleme, `top_k` ve minimum benzerlik eşiği ayarları, tek tuşla sohbet+bağlam temizleme ve GPU/VRAM durumu.

## Dosyalar
- `bilgem_v1_0.ipynb` — Önceki sürüm (korundu).
- `bilgem_v1_1.ipynb` — Bağlam, hibrit arama ve web fallback eklenmiş güncel sürüm.

## Kurulum ve Çalıştırma (Google Colab)
1. Çalışma zamanında **T4 GPU** (veya CPU) seçin.
2. Hücreleri yukarıdan aşağıya sırayla çalıştırın.
3. İlk kurulum hücresinde `datasets` ile `huggingface-hub` çakışma uyarısı çıkarsa model yükleme/arama akışını etkilemez; gerekirse `huggingface-hub<2.0,>=0.25.0` sabitleyebilirsiniz.
4. Hugging Face hesabınızla (`login()`) lisanslı `BILGEM-AI/Bilge-embedding-1B` erişimini doğrulayın.
5. Son hücrede açılan Gradio arayüzünden belge yükleyip sohbete başlayın.

## Teknik Sınırlar
- `Bilge-embedding-1B` üretken bir dil modeli değildir; yanıtlar kaynak pasajlarından, diyalog akışlarından veya yerel araçlardan gelir.
- Taranmış PDF'ler için OCR dahil değildir; yalnızca metin katmanı okunur.

## Değişiklik Günlüğü (v1.0 → v1.1)
- Prototip ortalaması yerine Max-Sim niyet sınıflandırma ve `intro` desteği eklendi.
- `ContextManager` ile takip sorusu birleştirme ve sohbet temizleme senkronizasyonu eklendi.
- `Bilge-embedding-1B` + `BM25` hibrit arama ve disk önbelleği eklendi.
- AST matematik hesaplayıcı ve `Europe/Istanbul` saat/tarih desteği eklendi.
- Eşikli TR/EN Wikipedia + DuckDuckGo fallback ve Gradio bellek durumu göstergesi eklendi.
