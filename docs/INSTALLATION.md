# Kurulum ve Çalıştırma Rehberi (`INSTALLATION.md`)

## 1. Google Colab (Önerilen — Tek Tıkla Canlı GPU)

1. Ana sayfadaki **Open in Colab** bağlantısı ile [`bilgem_v1.ipynb`](../bilgem_v1.ipynb) defterini açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden:
   - **NVIDIA A100 (80 GB / 40 GB)** *(Çok-Uzmanlı sıcak VRAM profili — en yüksek performans)*,
   - **NVIDIA L4 (24 GB)** *(dengeli Pro profili)*, veya
   - **Ücretsiz NVIDIA T4 (16 GB)** *(ekonomik mod)* seçin.
3. Sol menüdeki **Secrets** bölümüne `HF_TOKEN` ekleyin (değer asla kod hücresine yazılmaz; ekli değilse `bl237_auth` hücresi etkileşimli Hugging Face giriş kutusu açar).
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğine basın.
5. Defter `bilgem_core/` paketini temiz klonlar, bağımlılıkları kurar, Hugging Face oturumunu doğrular, donanım profilini seçer ve tıklanabilir **`https://....trycloudflare.com`** FastAPI Pro Web Arayüzü bağlantısını açar.

## 2. Yerel Kurulum (Windows / Linux / macOS)

> **Not:** CUDA GPU (`≥ 10 GB VRAM`) bulunmayan yerel bilgisayarlarda uygulama kendini otomatik olarak **`CPU_FALLBACK`** profiline alır; 8B/14B/32B dil modellerini zorla RAM/VRAM'e yükleyip sistemi kilitlemez. Router, Hibrit RAG, Çift Katmanlı Hafıza, BİLGE-Ground Check, AST+SymPy matematik, tarih/saat, FastAPI SSE sunucusu ve tüm test paketleri CPU'da doğrudan çalışır.

```bash
git clone https://github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL.git
cd Yapay_zeka_uygulamalar-_BL237_FINAL

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

### Tüm Otomatik Test ve Denetim Paketlerini Çalıştırma

```bash
# 1. Pytest birim & entegrasyon testleri (31 test)
pytest -v tests/

# 2. 8 zorunlu çıkış kriteri tam otonom denetim betiği
python tests/run_full_audit.py

# 3. 5 senaryolu kapsamlı stres & bellek sızıntısı testi
python tests/stress_test.py
```

### FastAPI Pro Web Arayüzünü Yerelde Başlatma

```bash
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

Ardından tarayıcıda **`http://127.0.0.1:8000`** adresini açın.
