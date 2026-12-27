# Sorun Giderme (`TROUBLESHOOTING.md`)

## 1. CUDA Out of Memory (OOM) veya Yüksek VRAM Kullanımı
- **Neden:** T4 (16 GB) veya L4 (24 GB) üzerinde birden fazla ağır modelin aynı anda tutulmaya çalışılması veya iptal sonrası bellekte tensör kalması.
- **Çözüm:** `bilgem_core`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ve `device_map={"": 0}` ile çalışır; L4/T4'te görsel üretim öncesi aktif LLM ve VLM otomatik boşaltılır. Manuel temizlik için web arayüzünde **Ayarlar → Araçlar & Veri → GPU Belleğini (VRAM) Temizle** (`/api/vram/clear`) seçeneğini kullanabilirsiniz.

## 2. Hugging Face `401 / 403` (`GatedRepoError`)
- **Neden:** Kısıtlı erişimli `BILGEM-AI/Bilge-embedding-1B` modeli için geçerli `HF_TOKEN` tanımlanmamış veya model lisansı onaylanmamış.
- **Çözüm:** [huggingface.co/BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) sayfasında erişim iznini onaylayın, **Read** yetkili bir token oluşturup Colab **Secrets** menüsüne `HF_TOKEN` olarak ekleyin ve `bl237_auth` hücresini yeniden çalıştırın.

## 3. İlk Mesajda Bekleme veya Cloudflare Tünel Zaman Aşımı
- **Neden:** T4 ve L4 profillerinde ağır LLM ilk mesajda talep üzerine (on-demand) indirilir ve belleğe yüklenir; ayrıca yeni açılan `trycloudflare.com` adresinin DNS yayılımı 3–5 saniye sürebilir.
- **Çözüm:** Sunucu yükleme sırasında canlı durum bildirimi (`event: status`) ve her 5 saniyede bir `: keepalive` sinyali göndererek bağlantıyı açık tutar. İlk açılışta sayfa yanıt vermezse birkaç saniye bekleyip tarayıcıyı yenileyin.

## 4. SDXL Dtype Hatası veya Görsel Kalite Sapması
- **Neden:** UNet, Text Encoder ve VAE bileşenlerinde farklı veri tipi kullanımı veya `guidance_scale=0.0` nedeniyle negatif istemin devre dışı kalması.
- **Çözüm:** `_image_pipeline_dtype()`, L4 ve A100'de `bfloat16`, T4'te `float16 (variant="fp16")` uygular ve tüm bileşenleri tek seferde eşitler. `guidance_scale` A100'de `6.5`, L4/T4'te `1.5` olarak ayarlı olduğundan negatif istem korumaları her zaman etkindir.

## 5. Okunamayan veya Taranmış PDF Dosyası
- **Neden:** Metin katmanı bulunmayan taranmış görüntü PDF'lerinden metin çıkarılamaz; sahte uzantılı dosyalar ise `%PDF-` magic-byte kontrolünden geçmez.
- **Çözüm:** Metin seçilebilen PDF/DOCX/TXT/MD/CSV dosyaları yükleyin. Görüntü tabanlı belgeler için sayfa görselini **Görsel İncele** moduna yükleyerek `Qwen2-VL-7B` OCR özelliğini kullanabilirsiniz.

## 6. Yerel Bilgisayarda "CUDA GPU Bulunamadı" Uyarısı
- Bu bir hata değil, bellek koruma mekanizmasıdır. `< 10 GB VRAM` veya yalnızca CPU bulunan ortamlarda ağır dil modelleri zorla belleğe yüklenmez. Router, Hibrit RAG, Hafıza, Ground Check, AST+SymPy, Tarih/Saat ve FastAPI arayüzü CPU'da tam çalışır; canlı GPU çıkarımı için Google Colab T4/L4/A100 kullanın.

## 7. Web Araması Sonuç Döndürmüyorsa
- DuckDuckGo ve Türkçe Wikipedia aramaları ağ takılmasını önlemek için paralel ve zaman aşımı korumalı çalışır. Erişim kısıtlıysa veya dönen sonuçların `Bilge-embedding-1B` benzerliği `< 0.45` ise sistem ilgisiz verileri bağlama eklemez.
