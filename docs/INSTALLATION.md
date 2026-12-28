# Kurulum ve Çalıştırma Rehberi (`INSTALLATION.md`)

## 1. Google Colab Üzerinde Çalıştırma (Önerilen)

1. [`bilgem_v1.ipynb`](../bilgem_v1.ipynb) defterini Google Colab'da açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden GPU seçin:
   - **NVIDIA L4 (~24 GB) — Önerilen:** `Qwen3-14B` (4-bit), belge analizi, görsel inceleme ve görsel üretme için dengeli seviye.
   - **NVIDIA A100 (40 GB / 80 GB) — Opsiyonel:** 32B model ile yüksek performans.
   - **NVIDIA T4 (~15 GB) — Yalnızca Temel Test:** Sadece kısa/basit sohbet ve arayüz testi içindir; ilk yanıt uzundur (~230 sn), kalite düşüktür ve **Görsel Üret desteklenmez**.
3. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin (tanımlı değilse `bl237_auth` hücresi etkileşimli giriş açar) ve `BILGEM-AI/Bilge-embedding-1B` model sayfasından erişim iznini onaylayın.
4. **Çalışma zamanı → Tümünü çalıştır** komutunu verin; kurulum sonunda `https://....trycloudflare.com` bağlantısı açılır.

## 2. Yerel Kurulum (CPU / Geliştirme)

CUDA GPU (`>= 3.5 GB VRAM`) bulunmayan ortamlarda uygulama otomatik `CPU_FALLBACK` modunda açılır; arayüz, RAG, yönlendirici ve tüm testler çalışır.

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env

pytest -v tests/
python tests/run_full_audit.py
python tests/stress_test.py

uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```
