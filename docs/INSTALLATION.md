# Kurulum ve Çalıştırma Rehberi (`INSTALLATION.md`)

## 1. Google Colab Üzerinde Çalıştırma (Önerilen)

1. Depo ana sayfasındaki **Google Colab'da Aç** bağlantısıyla [`bilgem_v1.ipynb`](../bilgem_v1.ipynb) defterini açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden donanım seçin:
   - **NVIDIA T4 (16 GB):** Ücretsiz katman; başlangıçta yalnızca `Bilge-embedding-1B` yüklenir, diğer modeller talep üzerine açılır.
   - **NVIDIA L4 (24 GB):** `Qwen3-14B` 4-bit ile dengeli hız ve doğruluk sunar.
   - **NVIDIA A100 (40 GB / 80 GB):** `Qwen3-32B` ve (80 GB'de) çok-uzmanlı eşzamanlı çalışma sağlar.
3. Colab **Secrets** bölümüne `HF_TOKEN` ekleyin. Secret tanımlı değilse `bl237_auth` hücresi etkileşimli Hugging Face oturumu açar.
4. `BILGEM-AI/Bilge-embedding-1B` kısıtlı erişimli olduğu için Hugging Face model sayfasından erişim lisansını onaylayın.
5. **Çalışma zamanı → Tümünü çalıştır** komutunu verin. Defter depoyu indirir, gerekli paketleri kurar ve tıklanabilir `https://....trycloudflare.com` adresini ekrana yazar.

## 2. Yerel Kurulum (Windows / Linux / macOS)

> **Not:** CUDA GPU (`>= 10 GB VRAM`) bulunmayan sistemlerde uygulama otomatik olarak `CPU_FALLBACK` profilini seçer; büyük dil modellerini belleğe yüklemeden arayüzü, RAG hattını, yönlendiriciyi, deterministik araçları ve testleri çalıştırır.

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

### Otomatik Test ve Denetim Paketleri

```bash
# 1. Pytest birim ve entegrasyon testleri (34 test)
pytest -v tests/

# 2. 8 çıkış kriteri yazılım denetim betiği
python tests/run_full_audit.py

# 3. 5 senaryolu yazılım stres ve bellek sızıntısı testi
python tests/stress_test.py
```

### Web Sunucusunu Yerelde Başlatma

```bash
uvicorn bilgem_core.server:app --host 127.0.0.1 --port 8000
```

Sunucu açıldıktan sonra tarayıcıda `http://127.0.0.1:8000` adresini açabilirsiniz.
