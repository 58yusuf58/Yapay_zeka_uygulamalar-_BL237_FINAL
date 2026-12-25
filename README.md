[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem.ipynb)


# BİLGEM AI v2.0 — Yerli Odaklı Çok Modlu Yapay Zekâ Asistanı

**Ders:** BL237 Yapay Zeka Uygulamaları (Final Projesi)  
**Okul / Bölüm:** Çukurova Üniversitesi Kozan MYO — Bilgisayar Programcılığı  
**Öğrenci:** YUSUFU ZİYA İNAN (2025688033)

---

## Proje Özeti

**BİLGEM AI v2.0**, TÜBİTAK BİLGEM tarafından geliştirilen **[BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)** Türkçe embedding modelini sistemin **merkez yönlendiricisi (intent router)** ve **hibrit belge arama (RAG)** motoru olarak kullanan çok modlu bir yapay zekâ asistanıdır.

Tek bir ücretsiz **Google Colab T4 GPU (15 GB VRAM)** üzerinde dinamik bellek yönetimi (*Tek Aktif Eklenti* mimarisi) ile genel sohbet, belge analizi, web araması, görsel inceleme, görsel üretme, matematik ve tarih/saat araçlarını bellek taşması (OOM) olmadan bir arada çalıştırır.

## Sistem Mimarisi ve Modeller

| Bileşen | Model / Teknoloji | Görevi |
| :--- | :--- | :--- |
| **Merkez Router & RAG** | `BILGEM-AI/Bilge-embedding-1B` | Niyet sınıflandırma, kosinüs benzerliği ve hibrit arama |
| **Türkçe LLM** | `ytu-ce-cosmos/Turkish-Llama-8b-DPO-v0.1` (4-bit NF4) | Doğal Türkçe sohbet ve belge/web bağlamı sentezleme |
| **Görsel İnceleme (VLM)** | `Qwen/Qwen2-VL-7B-Instruct` (4-bit NF4) | Yüklenen görselleri analiz etme ve Türkçe açıklama |
| **Görsel Üretme** | `stabilityai/sdxl-turbo` (FP16) | Metin istemlerinden hızlı görsel üretme |
| **Matematik & Araçlar** | Python `ast`, DuckDuckGo, Wikipedia API | Güvenli hesaplama, TR tarih/saat ve web araması |
| **Web Arayüzü** | Gradio (`gr.Blocks`) | Dosya yükleme, görsel girişi/çıkışı ve canlı sohbet paneli |

## Öne Çıkan Özellikler

- **Hibrit Belge Arama (RAG):** PDF, DOCX, TXT, MD ve CSV dosyalarını parçalayarak indeksler ve kaynak skoru ile yanıt üretir.
- **Dinamik VRAM Optimizasyonu:** `Bilge-embedding-1B` bellekte sabit kalırken, ağır modeller (LLM, VLM, SDXL-Turbo) yalnızca ilgili niyet tetiklendiğinde yüklenir; geçişlerde `clear_vram()` ile bellek temizlenir.
- **VLM Kararlılık Ayarları:** OOM hatasını önlemek için `512x512` görsel ölçekleme, tekrar döngüsünü önlemek için `repetition_penalty=1.2` ve `no_repeat_ngram_size=4` uygulanmıştır.

## Kurulum ve Çalıştırma (Google Colab)

1. Yukarıdaki **Open In Colab** butonuna tıklayarak `bilgem.ipynb` dosyasını açın.
2. Menüden **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin.
3. Gerekli paketleri kurun (`pip install -r requirements.txt`) ve hücreleri sırayla çalıştırın.
4. Son hücrede oluşan `*.gradio.live` bağlantısı üzerinden web arayüzünü kullanabilirsiniz.

## Teslim Dosyaları

- `bilgem.ipynb` — Google Colab kaynak kodu
- `BL237_Final_Raporu_Yusufu_Ziya_Inan.pdf` — 10 otomatik test senaryosunu ve mimariyi içeren final raporu
- `requirements.txt` — Python bağımlılık listesi
- `uretilen_gorsel.png` — SDXL-Turbo test çıktısı örneği
