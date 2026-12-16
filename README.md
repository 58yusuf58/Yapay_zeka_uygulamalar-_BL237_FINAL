[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/58yusuf58/Yapay_zeka_uygulamalar-_BL237_FINAL/blob/main/bilgem.ipynb)

# TÜBİTAK BİLGEM (Bilge-embedding-1B) ile Türkçe Anlamsal Arama

Bu proje, Yapay Zeka dersi kapsamında TÜBİTAK BİLGEM tarafından geliştirilen **Bilge-embedding-1B** modeli kullanılarak Google Colab (T4 GPU) üzerinde hazırlanmış temel bir Türkçe anlamsal arama (semantic retrieval) uygulamasıdır.

## Ne Yapar?
Girilen Türkçe soruyu ve hedef metin parçalarını 2048 boyutlu anlam vektörlerine (embedding) dönüştürür. Kelime eşleştirmesi yerine anlamsal yakınlığı ölçerek soruya en uygun belgeyi benzerlik skoruyla birlikte getirir.

* **Örnek Sorgu:** "Tansiyonu yüksek olan biri günlük hayatında nelere dikkat etmeli?"
* **Eşleşen Belge:** "Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli yürüyüş yapmaları ve kilo vermeleri önerilir."
* **Benzerlik Skoru:** `0.5594`

## Nasıl Çalıştırılır?
1. `bilgem.ipynb` dosyasını açın veya yukarıdaki **Open in Colab** butonuna tıklayın.
2. **Çalışma Zamanı → Çalışma zamanı türünü değiştir** menüsünden **T4 GPU** seçin.
3. Hugging Face üzerinde `BILGEM-AI/Bilge-embedding-1B` modeline erişim izni alıp **Read** token ile giriş yapın.
4. Hücreleri sırayla çalıştırın.

## Kullanılan Teknolojiler
* **Model:** `BILGEM-AI/Bilge-embedding-1B` (TÜBİTAK BİLGEM)
* **Kütüphaneler:** PyTorch, Transformers, Sentence Transformers
* **Ortam:** Google Colab (NVIDIA Tesla T4 GPU)

---
*Built with Bilge — Model, `bilge-community-1.0` lisansı kapsamında kullanılmıştır.*
