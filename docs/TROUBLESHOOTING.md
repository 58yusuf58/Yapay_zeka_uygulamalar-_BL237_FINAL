# Sorun Giderme (`TROUBLESHOOTING.md`)

## 1. CUDA Out of Memory (OOM) Hatası
- **Neden:** T4 (16 GB) veya L4 (24 GB) üzerinde aynı anda birden fazla ağır modelin bellekte tutulmaya çalışılması veya aşırı uzun bağlam.
- **Çözüm:** `ModelManager` OOM durumunda aktif olmayan eklentileri temizleyip daha küçük fallback modele (`Qwen3-8B` veya `512px SDXL-Turbo`) geçer. Sorun sürerse Gradio arayüzündeki **Temizle** düğmesine basın veya Colab'da **Çalışma zamanını yeniden başlat** seçeneğini kullanın.

## 2. Hugging Face `401 / 403` veya Gated Model Hatası
- **Neden:** Kısıtlı bir model için `HF_TOKEN` tanımlanmamış veya ilgili model kartındaki lisans onaylanmamış.
- **Çözüm:** Hugging Face hesabınızdan **Read** yetkili bir erişim anahtarı oluşturun, Colab sol menüsündeki **Secrets** bölümüne `HF_TOKEN` adıyla ekleyin ve **Not defteri erişimi** anahtarını açın.

## 3. Bozuk veya Taranmış (Görüntü) PDF Dosyası
- **Neden:** Dijital metin katmanı olmayan fotoğraf PDF'leri metin çıkarıcılardan boş döner; bozuk/sahte PDF'ler magic-byte kontrolünden reddedilir.
- **Çözüm:** Metin seçilebilen dijital PDF/DOCX/TXT dosyaları yükleyin. Görüntü tabanlı belgeler için sayfanın ekran görüntüsünü **Görsel İnceleme** moduna yükleyerek `Qwen2-VL-7B` OCR yeteneğini kullanabilirsiniz.

## 4. `PyMuPDF` (`fitz`) veya `hf_transfer` Uyarıları
- `bilgem_core/rag.py` modern `import pymupdf` API'sini kullanır (`fitz` deprecation uyarısı üretmez).
- `bilgem_v1.ipynb`, `HF_HUB_ENABLE_HF_TRANSFER` değişkenini yalnızca `hf_transfer` paketi kuruluysa `"1"` olarak ayarlar.

## 5. Yerel Bilgisayarda "CUDA GPU Bulunamadı / Model Yüklenmedi" Mesajı
- Bu bir hata değil, bilinçli **donanım korumasıdır**: `< 10 GB VRAM` veya CPU sistemlerde 8B/14B dil modelleri zorla belleğe yüklenmez. Tüm çekirdek modüller (Router, Hibrit RAG, Ground Check, AST+SymPy, Tarih/Saat, UI) CPU'da çalışır; canlı LLM/VLM/SDXL üretimi için Google Colab L4/A100/T4 kullanın.

## 6. Web Araması Sonuç Dönmüyorsa
- Ağ bağlantısı kısıtlı veya arama servisi zaman aşımına uğradıysa sistem bunu gizlemez; *"Canlı web aramasına şu an erişilemedi"* notuyla kullanıcıyı bilgilendirir.
