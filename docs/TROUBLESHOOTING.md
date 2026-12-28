# Sorun Giderme (`TROUBLESHOOTING.md`)

## 1. CUDA Out of Memory (OOM) veya Yüksek VRAM Kullanımı
- **Neden:** Seçili modelin mevcut boş VRAM'i aşması veya önceki oturumdan kalan GPU tensörleri.
- **Çözüm:** `ModelManager`, yükleme ve üretim sırasında OOM yakalarsa belleği boşaltıp otomatik olarak bir alt profile (`32B → 14B → 8B → 3B`) geçer. Manuel olarak **Ayarlar → Yanıt & Kişiselleştirme** altından daha hafif bir bellek profili seçebilir veya **GPU Belleğini (VRAM) Temizle** düğmesini kullanabilirsiniz.

## 2. T4 GPU'da Çok Yavaş İlk Yanıt veya Görsel Üretme Sorunu
- **Neden:** NVIDIA T4 (~15 GB) düşük bellek ve FP16 bandı nedeniyle ilk model yüklemesinde ~4 dk (~230 sn) sürebilir ve görsel üretme için yetersizdir.
- **Çözüm:** T4'ü yalnızca basit sohbet/bağlantı testi için kullanın; **Görsel Üret** ve dengeli sohbet kalitesi için çalışma zamanını **NVIDIA L4 (Önerilen)** olarak değiştirin.

## 3. Hugging Face `401 / 403` (`GatedRepoError`)
- **Çözüm:** [huggingface.co/BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) lisansını onaylayın, **Read** yetkili token'ı Colab Secrets'a `HF_TOKEN` olarak ekleyin ve `bl237_auth` hücresini yeniden çalıştırın.

## 4. İlk Mesajda Bekleme veya Cloudflare Tünel Zaman Aşımı
- **Çözüm:** `WARMUP_ON_START = True` ile sunucu modeli ısınıp `/health` durumu `"ready"` olana kadar canlı ilerleme gösterilir; akış boyunca her 10 saniyede `event: status` ve her 5 saniyede `: keepalive` gönderilir. `cloudflared` `--protocol http2` ile art arda 2x HTTPS `200` doğrulamasından geçirilir; DNS gecikirse Colab ortamında otomatik **Sıfır-DNS Colab Proxy** bağlantısı sunulur.

## 5. Okunamayan / Taranmış PDF Dosyası
- **Çözüm:** Metin katmanı olan PDF/DOCX/TXT/MD/CSV yükleyin; taranmış sayfa görüntüleri için **Görsel İncele** modunu (`Qwen2-VL-7B` OCR) kullanın.

## 6. Yerel Bilgisayarda "CUDA GPU Bulunamadı" Uyarısı
- Bu bir hata değildir; `< 3.5 GB VRAM` veya CPU-only sistemlerde ağır modeller yüklenmez, yalnızca arayüz/RAG/test hattı çalışır. Canlı GPU çıkarımı için Colab **L4** veya **A100** kullanın.
