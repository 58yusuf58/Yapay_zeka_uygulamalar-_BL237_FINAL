# Kurulum Rehberi (`INSTALLATION.md`)

## 1. Google Colab (Önerilen — Tek Tıkla)

1. Ana sayfadaki **Open in Colab** bağlantısı ile [`bilgem_v1.ipynb`](../bilgem_v1.ipynb) defterini açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden:
   - **NVIDIA L4 (24 GB)** *(ana hedef — önerilen)*,
   - **NVIDIA A100 / H100 (40–80 GB)**, veya
   - **Ücretsiz NVIDIA T4 (16 GB)** seçin.
3. *(İsteğe bağlı)* Kısıtlı modeller veya yüksek indirme hızı için sol paneldeki **Secrets** menüsüne `HF_TOKEN` ekleyin (değer asla kod hücresine yazılmaz).
4. **Çalışma zamanı → Tümünü çalıştır** seçeneğine basın.
5. Defter `bilgem_core/` paketini otomatik yükler, bağımlılıkları `%%capture` içinde kurar, donanımı ölçer ve paylaşılabilir Gradio arayüz bağlantısını oluşturur.

## 2. Yerel Kurulum (Linux / Windows / macOS)

> **Not:** CUDA GPU (≥ 10 GB VRAM) bulunmayan yerel bilgisayarlarda uygulama kendini otomatik olarak **`CPU_FALLBACK`** profiline alır; 8B/14B dil modellerini zorla RAM/VRAM'e yükleyip sistemi kilitlemez. Router, hibrit RAG, BİLGE-Ground Check, AST+SymPy matematik, tarih/saat ve tüm birim testleri CPU'da doğrudan çalışır.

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

### Test Paketini Çalıştırma

```bash
pytest -v tests/test_router.py tests/test_rag.py tests/test_ground_check.py tests/test_memory.py tests/test_hardware.py tests/test_math.py tests/test_ui.py
```

### Gradio Arayüzünü Yerelde Başlatma

```bash
python -c "from bilgem_core import BilgemPlatform; from bilgem_core.ui import build_gradio_app; build_gradio_app(BilgemPlatform()).queue().launch()"
```
