# BİLGEM AI v3.1 — Canlı Sunum ve Kod Hâkimiyeti Rehberi

Bu rehber, projenin canlı sunum sırasında sorunsuz çalıştırılması, backend + BİLGE entegrasyonunun satır satır anlaşılması ve değerlendirme sırasında gelebilecek teknik sorulara net cevap verilmesi için hazırlanmıştır.

---

## 1. Mimari Nasıl Çalışır? (Dosya Dosya, Adım Adım)

Bir kullanıcı arayüzden mesaj gönderdiğinde sistem şu sırayla çalışır:

1. **İstemci (`frontend/app.js` → `sendMessage`)**
   - `POST /api/chat/stream` adresine JSON gövdesi (`message`, `top_k`, `min_score`, `use_web`) gönderir.
   - `response.body.getReader()` ile gelen **Server-Sent Events (SSE)** akışını satır satır okur.
   - Gelen olaylara göre üst durum çubuğunu (`Embedding → Retrieval → Generation`), kaynak kartlarını, kod renklendirmeli Markdown yanıtını ve toplam `ms` süresini canlı günceller.

2. **API Katmanı (`backend/main.py`)**
   - `lifespan()` fonksiyonu sunucu başlarken `bilge_engine.initialize()` çağrısını yapar ve başlangıç bilgi havuzunu indeksler.
   - `chat_stream_endpoint()` boş veya 4000 karakteri aşan istekleri `422` ile reddeder; geçerli istekleri `StreamingResponse(media_type="text/event-stream")` olarak `bilge_engine.stream_chat()` üretecine bağlar.
   - `/api/documents/upload` ve `/api/documents/text` uçları yeni belgeleri `document_store` içine ekler ve `bilge_engine.ensure_index()` ile vektör indeksini günceller.

3. **Yapılandırma ve Gizlilik (`backend/config.py`)**
   - `load_dotenv()` ile `.env` dosyasını okur.
   - `HF_TOKEN` ve `COLAB_API_KEY` gibi tüm gizli veriler yalnızca ortam değişkeninden gelir; `safe_public_dict()` hiçbir gizli değeri dışarı sızdırmaz.

4. **Belge Depolama ve Parçalama (`backend/document_store.py`)**
   - `extract_text_from_bytes()`: Uzantıya göre TXT/MD/CSV (`utf-8`), PDF (`pypdf.PdfReader`) ve DOCX (`python-docx`) okur; izin verilmeyen uzantılarda `ValueError` fırlatır.
   - `split_into_chunks(max_chars=800, overlap=120)`: Cümle sonlarını (`. `, `? `, `! `) koruyarak örtüşmeli parçalama yapar. Örtüşme (overlap) sayesinde cümle sınırındaki bağlam kaybı önlenir.

5. **BİLGE Çekirdek Motoru (`backend/bilge_engine.py`)**
   - **Mod Seçimi (`initialize`)**:
     - `gpu_full` (veya `auto` + >=6 GB CUDA GPU): `SentenceTransformer("BILGEM-AI/Bilge-embedding-1B", trust_remote_code=True)` modelini FP16 ile (~2.4 GB), birleşik çok modlu model `Qwen/Qwen2.5-VL-7B-Instruct` modelini ise 4-bit NF4 + `max_pixels=512*28*28` ile (~6 GB) yükler (T4 15 GB GPU üzerinde toplam ~8.5–9 GB VRAM). Görsel üretme (SDXL/Diffusers) kaldırılmıştır.
     - `colab_bridge`: `.env` içindeki `COLAB_API_URL` üzerinden Colab T4 GPU sunucusuna asenkron `httpx` isteği atar.
     - `local_light` (CPU / 4 GB dizüstü GPU): `LocalTurkishSemanticEmbedder` ile birebir aynı `encode_query` / `encode_document` / `similarity` sözleşmesini milisaniyeler içinde çalıştırır.
   - **Aşama 1 — Akıllı 5 Niyetli Router (`detect_intent`)**: Görsel varsa doğrudan `vision`, belge eklendiyse `rag`, *"naber"*, *"selam"*, *"günün nasıl geçti"* gibi gündelik sohbetlerde doğrudan `chat` (Web/RAG kapalı), kod isteklerinde `code`, yalnızca güncel bilgi gerektiğinde ve havuzda yoksa `web` seçilir.
   - **Aşama 2 — Retrieval (`hybrid_search`)**:
     $$\text{Skor} = 0.76 \times \text{Vektör Kosinüs Benzerliği} + 0.24 \times \text{Türkçe Kök Anahtar Kelime Skoru}$$
     Havuzda eşik üstü sonuç yoksa ve web araması açıksa `backend/tools.py` içindeki `web_search_candidates()` asenkron olarak Türkçe Wikipedia API ve DuckDuckGo sonuçlarını getirir, BİLGE vektörleriyle yeniden sıralar.
   - **Aşama 3 — Generation (`stream_chat`)**: GPU modunda 4-bit LLM'den `TextIteratorStreamer` ile, yerel/hafif modda ise halüsinasyonsuz kaynaklı Türkçe sentezleyici ile SSE `token` olaylarını akıtır; bitişte `done` olayıyla aşama bazlı `ms` sürelerini gönderir.

6. **Güvenli Araçlar (`backend/tools.py`)**
   - `safe_math()`: `eval()` yerine Python `ast.parse(..., mode="eval")` beyaz listesi kullanır; `__import__`, `exec` ve `9**999999` gibi kod enjeksiyonu/DoS girişimlerini reddeder. Ayrıca `"Bilge-embedding-1B"` veya `"1-5 yıl"` gibi tireli metinleri yanlışlıkla çıkarma işlemi olarak almaz.

---

## 2. Projeyi Canlı Olarak Nasıl Ayağa Kaldırırsınız?

### A) Yerel Bilgisayarda (Hızlı ve İnternetsiz/Düşük VRAM Demo — Önerilen)
```powershell
# 1. Sanal ortam oluştur ve aktif et
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Bağımlılıkları kur
pip install -r requirements.txt

# 3. .env şablonunu kopyala (gerekirse düzenle; local_light modda token gerekmez)
Copy-Item .env.example .env

# 4. FastAPI sunucusunu başlat
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Tarayıcıdan **`http://localhost:8000`** adresini açın.

### B) Google Colab T4 GPU Üzerinde (Token Gerektirmeyen Cloudflare Quick Tunnel)
1. `notebooks/bilgem_colab_server.ipynb` dosyasını Colab'da açın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
3. Sol menüdeki **Secrets (Anahtar)** bölümüne yalnızca `HF_TOKEN` ekleyin (ek tünel/ngrok token'ı gerekmez).
4. Hücreleri sırayla çalıştırın; FastAPI 8000 portunda hazır olunca `cloudflared` anında tıklanabilir `https://....trycloudflare.com` canlı web arayüzü bağlantısını ekrana yazdırır.

### C) Testleri Canlı Çalıştırma
```powershell
pytest -v tests/test_suite.py
python tests/run_and_report.py
```

---

## 3. Önerilen 5 Dakikalık Canlı Demo Akışı

1. **Durum Çubuğunu Gösterin:** Sağ üstteki `Çevrimiçi`, aktif BİLGE motoru etiketi ve `Embedding → Retrieval → Generation` şeridini tanıtın.
2. **Belge Yükleyin:** Sol panelden bir PDF veya DOCX sürükleyip bırakın; parça sayısının arttığını ve kaynak listesine eklendiğini gösterin.
3. **Anlamsal Sorgu & Kaynak Kartları:** Yüklediğiniz belgeyle ilgili soru sorun; durum çubuğundaki aşama geçişlerini, ms yanıt süresini ve alttaki yüzde skorlu kaynak kartlarını gösterin.
4. **Kod Renklendirme & Kopyalama:** *"Python ile Bilge-embedding-1B kod örneği yaz"* hızlı butonuna tıklayın; sözdizimi renklendirmesini ve **Kopyala** butonunu deneyin.
5. **Güvenlik & Test Kanıtı:** Terminalde `pytest -v tests/test_suite.py` çalıştırıp 12/12 geçişi canlı gösterin.

---

## 4. Hocanın Sorabileceği Olası Teknik Sorular ve Net Cevaplar

**S1: Neden doğrudan `Bilge-embedding-1B` kullandınız, neden düz anahtar kelime araması değil?**
> `Bilge-embedding-1B`, TÜBİTAK BİLGEM tarafından Türkçe için özel olarak eğitilmiş çift yönlü bir embedding modelidir. Eş anlamlı ifadeleri ve eklemeli Türkçe yapısını anlamsal vektör uzayında yakalar. Buna %24 ağırlıkla Türkçe kök duyarlı anahtar kelime skoru ekleyerek hibrit arama yaptık; böylece hem kavram benzerliği hem de özel terim/kısaltma eşleşmesi (ör. `ML-KEM`, `BL237`) yüksek doğrulukla çalışır.

**S2: Embedding modeli metin üretmez; yanıtlar nasıl oluşuyor?**
> Sistemde iki katmanlı bir yanıt stratejisi var: Colab T4 GPU modunda (`gpu_full`), `Bilge-embedding-1B` bağlamı getiriyor ve 4-bit NF4 nicemlenmiş birleşik `Qwen/Qwen2.5-VL-7B-Instruct` modeli hem görsel hem sohbet hem kodlama hem de RAG sentezini `TextIteratorStreamer` ile gerçek zamanlı Türkçe akıtıyor. Düşük VRAM'li yerel bilgisayarlarda ise yerel hızlı sentezleyici anında yanıt veriyor.

**S3: Neden Flask veya sadece Gradio yerine FastAPI + SSE seçtiniz?**
> FastAPI ASGI tabanlı asenkron bir çerçevedir; `StreamingResponse` ile Server-Sent Events (SSE) akışını düşük gecikmeyle sunabilir. Ayrıca Pydantic ile otomatik girdi doğrulaması (boş/aşırı uzun mesaj engelleme) ve kendi modern karanlık tema Glassmorphism arayüzümüzü tam kontrolle sunma özgürlüğü verir.

**S4: `eval()` kullanmadan matematik işlemini nasıl güvenli hesaplıyorsunuz?**
> `backend/tools.py` içindeki `safe_math()` fonksiyonu Python'un `ast.parse(..., mode="eval")` soyut sözdizimi ağacını kullanır. Yalnızca toplama, çıkarma, çarpma, bölme, mod ve sınırlı üs düğümlerine izin verir. `__import__('os')` gibi kod enjeksiyonları veya `9**999999` gibi bellek taşması (DoS) saldırıları `T08` testinde kanıtlandığı gibi reddedilir.

**S5: Colab T4'ün 15 GB VRAM sınırına takılmadan modelleri nasıl yönetiyorsunuz?**
> `Bilge-embedding-1B` FP16 olarak yaklaşık 2.4 GB VRAM kaplar ve yönlendirici olarak bellekte kalır. Dil modeli ise `BitsAndBytesConfig` (4-bit NF4 + double quantization) ile ~5.5 GB VRAM'e indirilir. Ayrıca yerel 4 GB GPU'larda sistem kilitlenmesin diye `BILGE_MODE=auto` VRAM kapasitesini kontrol edip 6 GB altındaysa otomatik yerel moda geçer.

**S6: API anahtarlarının güvenliğini nasıl sağladınız?**
> Tüm gizli anahtarlar (`HF_TOKEN`, `COLAB_API_KEY`) yalnızca `.env` dosyasından veya Colab Secrets'tan okunur; Colab canlı bağlantısı için token gerektirmeyen Cloudflare Quick Tunnel (`cloudflared`) kullanılır. `.env` dosyası `.gitignore` içindedir; repoda yalnızca boş şablon olarak `.env.example` bulunur. `/api/health` ucu bile hiçbir ham anahtar döndürmez ve otomatik gizli veri taramasıyla doğrulandı.

**S7: Uzun belgelerde bağlam kopmasını nasıl engelliyorsunuz?**
> `split_into_chunks()` fonksiyonu metni 800 karakterlik parçalara bölerken cümle sonlarını (`. `, `? `, `! `) gözetir ve parçalar arasında 120 karakter örtüşme (`overlap`) bırakır. Böylece bir bilgi iki parçanın sınırına denk gelse bile kaybolmaz.

**S8: SSE streaming sırasında kullanıcı isteği yarıda keserse ne olur?**
> Frontend tarafında `AbortController` kullanılır. Kullanıcı **Durdur** butonuna bastığında fetch akışı iptal edilir, arayüz kilitlenmeden o ana kadar üretilen metin korunur ve yeni soruya hazır hâle gelir.
