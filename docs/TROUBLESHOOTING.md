# Sorun Giderme (`TROUBLESHOOTING.md`)

## 1. CUDA Out of Memory (OOM) veya Zombi VRAM
- **Neden:** T4 (16 GB) veya L4 (24 GB) üzerinde birden fazla ağır modelin eşzamanlı tutulmaya çalışılması veya iptal sonrası tensör kalıntıları.
- **Çözüm:** `bilgem_core` tüm giriş noktalarında `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` ve `device_map={"": 0}` kullanır; L4/T4'te SDXL öncesi LLM+VLM otomatik boşaltılır (`del` + `gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`). Manuel temizlik için Web Arayüzü **Ayarlar → 🛠️ Araçlar & Veri → GPU Belleğini (VRAM) Temizle** (`/api/vram/clear`) düğmesini kullanın.

## 2. Hugging Face `401 / 403` (`GatedRepoError`)
- **Neden:** Kısıtlı `BILGEM-AI/Bilge-embedding-1B` modeli için `HF_TOKEN` tanımlanmamış veya Hugging Face model kartındaki erişim lisansı onaylanmamış.
- **Çözüm:** [huggingface.co/BILGEM-AI/Bilge-embedding-1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) sayfasında lisansı onaylayın, **Read** yetkili token oluşturup Colab **Secrets** menüsüne `HF_TOKEN` adıyla ekleyin ve `bl237_auth` hücresini çalıştırın.

## 3. SDXL `Half/Float` Dtype Hatası veya Karakter/Cinsiyet Sapması
- **Neden:** UNet/VAE/Text Encoder katmanlarında farklı veri tipi kullanımı veya `guidance_scale=0.0` ile `negative_prompt` parametresinin etkisiz kalması.
- **Çözüm:** `_image_pipeline_dtype()` L4/A100'de tek tip `bfloat16`, T4'te `float16 (variant="fp16")` uygular (`pipe.to("cuda", dtype=img_dtype)`). `guidance_scale` A100'de `6.5` (`DPMSolverMultistepScheduler`, 20 adım), L4/T4'te `1.5` olarak ayarlıdır; böylece aktif `negative_prompt` ve Stil/Cinsiyet kilitleri her zaman devrededir.

## 4. SSE Akışında Takılma veya Cloudflare Tünel Gecikmesi
- **Neden:** Senkron model çıkarımının event loop'u bloklaması veya reverse proxy tamponlaması.
- **Çözüm:** `bilgem_core/server.py` üretimi `loop.run_in_executor` + `asyncio.Queue` ile non-blocking yürütür ve `X-Accel-Buffering: no`, `Cache-Control: no-cache` başlıklarını gönderir. Yeni açılan `trycloudflare.com` adresinin DNS yayılımı 3–5 sn sürerse sayfayı yenileyin.

## 5. Bozuk veya Taranmış (Görüntü) PDF Dosyası
- **Neden:** Dijital metin katmanı olmayan fotoğraf PDF'leri metin çıkarıcılardan boş döner; sahte uzantılı dosyalar magic-byte kontrolünden (`%PDF-`) reddedilir.
- **Çözüm:** Metin seçilebilen dijital PDF/DOCX/TXT/MD/CSV dosyaları yükleyin. Görüntü tabanlı belgeler için sayfanın ekran görüntüsünü **Görsel İncele** moduna yükleyerek `Qwen2-VL-7B` OCR yeteneğini kullanın.

## 6. Yerel Bilgisayarda "CUDA GPU Bulunamadı / Model Yüklenmedi" Mesajı
- Bu bir hata değil, bilinçli **donanım korumasıdır**: `< 10 GB VRAM` veya CPU sistemlerde ağır modeller zorla belleğe yüklenmez. Router, Hibrit RAG, Çift Katmanlı Hafıza, Ground Check, AST+SymPy, Tarih/Saat ve FastAPI Web Arayüzü CPU'da tam çalışır; canlı GPU çıkarımı için Google Colab A100/L4/T4 kullanın.

## 7. Web Araması Sonuç Dönmüyorsa
- Ağ bağlantısı kısıtlıysa veya dönen web sonuçlarının `Bilge-embedding-1B` kosinüs benzerliği `< 0.45` ise sistem alakasız veriyi bağlama zorla enjekte etmez ve halüsinasyonsuz yanıt verir.
