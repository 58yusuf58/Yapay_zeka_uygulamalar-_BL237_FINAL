# BİLGEM AI v4.0 Pro — 3 Dakikalık YouTube Tanıtım Video Senaryosu (`video_senaryo.md`)

> **Toplam Süre:** `03:00` (180 saniye) · **Uyumlu Dosyalar:** `video_demo_bot.py` & `altyazi.srt`
> **Okuma İpucu:** Sakin, net ve doğal bir tempoda okuyun (~110–125 kelime/dakika). Her bölümün başında belirtilen saniyeye göz atarak `ses.mp3` kaydınızı ekran akışıyla birebir hizalayabilirsiniz.

---

## Sahne 1 (`0:00 – 0:30`) · GitHub Repo & README Vitrini

- **Ekranda Ne Oluyor:** `github.com/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL` açılır; banner, karşılaştırma tablosu, 5 karar katmanı ve mimari diyagramı akıcı biçimde kaydırılır.
- **Okuyacağınız Metin:**

> **(0:00 – 0:10)**
> Merhaba, ben Yusuf. Bu videoda BL237 Yapay Zekâ Uygulamaları final projem olan **BİLGEM AI v4.0 Pro** platformunu 3 dakikada tanıtıyorum.
>
> **(0:10 – 0:20)**
> BİLGEM AI, TÜBİTAK BİLGEM'in yerli `Bilge-embedding-1B` modelini sistemin 5 ayrı karar katmanına yerleştiren çok-uzmanlı bir Türkçe yapay zekâ platformudur.
>
> **(0:20 – 0:30)**
> Saf kosinüs yönlendirici, hibrit RAG, çift katmanlı hafıza, web benzerlik kapısı ve halüsinasyon önleyen BİLGE-Ground Check tek mimaride birleşiyor.

---

## Sahne 2 (`0:30 – 1:15`) · `bilgem_v1.ipynb` & Donanım / Model Mimarisi

- **Ekranda Ne Oluyor:** `bilgem_v1.ipynb` hücreleri (otomatik repo klonlama, HF girişi, `HardwareManager`, Cloudflare Tunnel) ardından `docs/HARDWARE.md` T4/L4/A100 otomatik ölçekleme matrisi gösterilir.
- **Okuyacağınız Metin:**

> **(0:30 – 0:42)**
> Şimdi projenin tek-tık Google Colab kurulum defteri olan `bilgem_v1.ipynb` dosyasına bakalım. Otomatik depo eşitleme, bağımlılık kurulumu ve Hugging Face girişi tamamen hazır gelir.
>
> **(0:42 – 0:54)**
> Defter çalıştırıldığında `HardwareManager` mevcut GPU'nun gerçek boş VRAM'ini ölçer ve T4, L4 veya A100 için en dengeli model ve 4-bit quantization ayarını otomatik seçer.
>
> **(0:54 – 1:05)**
> Ücretsiz Colab T4'te başlangıçta yalnızca `Bilge-1B` yüklenir; ağır modeller sadece çağrıldığında on-demand açılır ve geçişlerde bellekten sıfır sızıntıyla temizlenir.
>
> **(1:05 – 1:15)**
> L4'te Qwen3-14B, A100'de ise Qwen3-32B ile yerel Türkçe uzman Trendyol-LLM-8B-T1, görsel analiz ve SDXL görsel üretimi tek çatı altında çalışır.

---

## Sahne 3 (`1:15 – 2:30`) · Canlı Arayüz Uygulamalı Demo

- **Ekranda Ne Oluyor:** Canlı web arayüzüne (`GRADIO_URL` / `trycloudflare.com`) geçilir; 7 çalışma modu gösterilir, sırasıyla 2 Türkçe soru yazdırılıp canlı SSE yanıt akışı izlenir.
- **Okuyacağınız Metin:**

> **(1:15 – 1:25)**
> Şimdi canlı web arayüzümüze geçelim. Üstte canlı GPU ve VRAM telemetrisi, altta ise 7 çalışma modu ve Low-Medium-High düşünme seviyesi seçicileri yer alıyor.
>
> **(1:25 – 1:39)**
> İlk örneğimizde Hızlı Sohbet modunda BİLGEM AI'dan kendi 5 katmanlı mimarisini 3 kısa maddede özetlemesini istiyoruz.
>
> **(1:39 – 1:51)**
> Artımlı delta SSE akışı ve GPU-native Çince karakter filtresi sayesinde yanıt takılmadan, son derece akıcı ve temiz bir Türkçeyle ekrana yansıyor.
>
> **(1:52 – 2:06)**
> İkinci örneğimizde Kodlama moduna geçip Python'da bir listedeki tekrarları sırayı bozmadan temizleyen fonksiyon ve test yazmasını istiyoruz.
>
> **(2:06 – 2:18)**
> Model önce kapalı Türkçe düşünme akordeonunda çözümü planlıyor, ardından sözdizimi vurgulu ve AST doğrulamasından geçmiş temiz Python kodunu üretiyor.
>
> **(2:18 – 2:30)**
> Ayrıca PDF ve DOCX belgelerde sayfa atıflı hibrit RAG, Ground Check doğrulaması, sesli okuma, sesli yazma ve gerçek GPU durdurma desteği de doğrudan yerleşik.

---

## Sahne 4 (`2:30 – 3:00`) · Kapanış Ekranı

- **Ekranda Ne Oluyor:** BİLGEM AI Pro bakır & obsidyen temalı tam ekran kapanış slaytı (test skorları, mimari özeti, GitHub linki) ekranda durur ve 3:00'te OBS kaydı otomatik durur.
- **Okuyacağınız Metin:**

> **(2:30 – 2:44)**
> Özetle BİLGEM AI v4.0 Pro; 34 birim testi, 8 otonom denetim kriteri ve 5 stres testini sıfır hata ve sıfır bellek sızıntısıyla başarıyla geçmiştir.
>
> **(2:44 – 3:00)**
> Apache 2.0 açık kaynak koduna ve tek tık Google Colab bağlantısına açıklamadaki GitHub reposundan ulaşabilirsiniz. İzlediğiniz için teşekkürler!

---

## Hızlı Üretim Akışı (3 Adım)

1. `video_demo_bot.py` üstündeki `GRADIO_URL` değişkenine canlı Colab/Gradio bağlantınızı yapıştırın ve `python video_demo_bot.py` çalıştırın (OBS kaydı otomatik başlar ve 3:00'te biter).
2. Yukarıdaki metni seslendirip bu klasöre **`ses.mp3`** olarak kaydedin.
3. **`video_birlestir.bat`** dosyasına çift tıklayın (veya OBS videosunu üstüne sürükleyip bırakın) -> YouTube'a hazır **`BILGEM_AI_Tanitim_Final.mp4`** otomatik üretilir.
