"""
BİLGEM AI — Gerçek GPU Bilimsel Değerlendirme ve Kıyaslama Betiği (`tests/run_real_colab_benchmark.py`).

SIFIR MOCK KURALI:
  - Bu betik CUDA GPU bulunamazsa veya `SentenceTransformer("BILGEM-AI/Bilge-embedding-1B")`
    gerçekten yüklenemezse CPU/Blake2b (`LocalBilgeEmbedder`) yedeğine ASLA düşmez; açık hata verip durur.
  - Tüm sonuçlar yalnızca gerçek GPU çalıştırmasında üretilir ve otomatik olarak:
      * `tests/real_gpu_benchmark_results.json`
      * `tests/real_gpu_benchmark_report.md`
    dosyalarına yazılır.

Ölçüm Bölümleri:
  A) Bilimsel Retrieval Kıyaslaması (24 Türkçe belge × 24 görülmemiş sorgu — eş anlamlı, dolaylı, günlük konuşma, yazım hatalı):
       1. Ctrl+F (birebir alt dize arama)
       2. TF-IDF (Scikit-learn kosinüs benzerliği)
       3. BM25 (Okapi BM25)
       4. Saf BILGEM-AI/Bilge-embedding-1B
       5. Hibrit RAG (BM25 + Bilge-embedding-1B)
     Metrikler: Recall@1, Recall@3, MRR, ortalama sorgu gecikmesi (ms) + tam dürüst hata analizi.
  B) Saf BİLGE-1B Niyet Yönlendirme (Router) Testi (Sıfır Regex / Sıfır Kural Boost):
       - 27 görülmemiş Türkçe cümle (9 sınıf × 3 örnek) üzerinde pure_semantic=True doğruluk,
         Macro-F1, karışıklık özeti, yanlış sınıflanan örneklerin tam listesi ve ortalama ms.
  C) Canlı LLM / VLM / Görsel Üretim & VRAM Profili:
       - L4 (önerilen) / A100 / T4 üzerinde üretim `HardwareProfile` politikasıyla (`embedding_device` dahil)
         başlangıç VRAM'i ve her çalışma modunun gerçek TTFT (ms), toplam süre (sn), token/sn ve tepe VRAM (GB) ölçümleri.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from bilgem_core.engine import BilgemPlatform
from bilgem_core.hardware import HardwareManager
from bilgem_core.rag import BM25Index, HybridRAGPipeline
from bilgem_core.router import BilgeIntentRouter, LocalBilgeEmbedder
from bilgem_core.schemas import IntentLabel, RAGSettings
from bilgem_core.tools import tr_lower


# ============================================================================
# BÖLÜM A VERİ SETİ: 24 Zengin Türkçe Belge + 24 Görülmemiş Zorlu Türkçe Sorgu
# ============================================================================

TURKISH_CORPUS: List[Dict[str, str]] = [
    {
        "doc_id": "D01_is_hukuku_izin",
        "domain": "İş Hukuku",
        "text": (
            "4857 sayılı İş Kanunu'nun 53. maddesi uyarınca aynı işverene bağlı olarak en az bir yıl "
            "çalışan işçilere yıllık ücretli izin hakkı tanınır. Kıdem süresi bir yıldan beş yıla kadar "
            "olanlara yılda en az 14 iş günü, beş yıldan fazla on beş yıldan az olanlara 20 iş günü, "
            "on beş yıl ve üzeri kıdeme sahip çalışanlara ise en az 26 iş günü dinlenme izni verilir."
        ),
    },
    {
        "doc_id": "D02_kvkk_ihlal",
        "domain": "KVKK & Veri Güvenliği",
        "text": (
            "6698 sayılı Kişisel Verilerin Korunması Kanunu kapsamında veri sorumluları, işlenen kişisel "
            "verilerin yetkisiz kişilerin eline geçmesi hâlinde durumu öğrendikleri tarihten itibaren en geç "
            "72 saat içinde Kişisel Verileri Koruma Kuruluna bildirmekle yükümlüdür. Etkilenen ilgili kişilere "
            "de makul en kısa sürede açık ve anlaşılır biçimde bilgilendirme yapılmalıdır."
        ),
    },
    {
        "doc_id": "D03_tuketici_cayma",
        "domain": "Tüketici Hukuku",
        "text": (
            "Mesafeli satış sözleşmelerinde tüketici, malın teslim alındığı veya hizmet sözleşmesinin "
            "kurulduğu günden itibaren 14 gün içinde herhangi bir gerekçe göstermeksizin ve cezai şart "
            "ödemeksizin sözleşmeden cayma hakkına sahiptir. Satıcı, cayma bildiriminin kendisine ulaşmasından "
            "itibaren 14 gün içinde tahsil edilen tüm bedeli tüketiciye tek seferde iade etmek zorundadır."
        ),
    },
    {
        "doc_id": "D04_tetanoz_asi",
        "domain": "Sağlık & Aşılama",
        "text": (
            "Yetişkin bireylerde difteri ve tetanoz bağışıklığının kalıcı biçimde sürdürülmesi amacıyla "
            "her 10 yılda bir hatırlatma (rapel) dozu uygulanması önerilir. Paslı metal veya toprak temaslı "
            "derin yaralanmalarda son dozun üzerinden beş yıldan fazla süre geçmişse acil serviste profilaktik "
            "tetanoz aşısı değerlendirilir."
        ),
    },
    {
        "doc_id": "D05_hipertansiyon_tuz",
        "domain": "Kardiyoloji & Beslenme",
        "text": (
            "Dünya Sağlık Örgütü rehberlerine göre erişkinlerde yüksek tansiyon ve kalp-damar hastalıkları "
            "riskini azaltmak için günlük sodyum klorür tüketimi 5 gramın (yaklaşık bir silme çay kaşığı) "
            "altında tutulmalıdır. İşlenmiş paketli gıdalar, turşular ve hazır soslar gizli tuz yükünün en "
            "büyük kaynağını oluşturur."
        ),
    },
    {
        "doc_id": "D06_gpu_oom_vram",
        "domain": "Derin Öğrenme & GPU",
        "text": (
            "Büyük dil modellerinin kısıtlı GPU belleğinde çalıştırılması sırasında oluşan CUDA Out-of-Memory "
            "(OOM) hatalarını önlemek için 4-bit NF4 nicemleme, gradyan kontrol noktası (gradient checkpointing), "
            "kayan bağlam penceresi ve PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ayarı uygulanır. "
            "Aktif olmayan modeller del, gc.collect() ve torch.cuda.empty_cache() ile serbest bırakılır."
        ),
    },
    {
        "doc_id": "D07_mikroservis_db",
        "domain": "Yazılım Mimarisi",
        "text": (
            "Mikroservis mimarisinde her iş alanı servisinin kendi bağımsız veri tabanına sahip olması "
            "(Database-per-Service) gevşek bağlılığı ve bağımsız ölçeklemeyi sağlar. Servisler arası dağıtık "
            "işlemlerde iki aşamalı kilitleme yerine olay güdümlü Saga deseni ve nihai tutarlılık yaklaşımı "
            "tercih edilir."
        ),
    },
    {
        "doc_id": "D08_rag_hibrit",
        "domain": "Doğal Dil İşleme",
        "text": (
            "Geri getirme destekli üretim (RAG) sistemlerinde yalnızca yoğun vektör araması özel kodları ve "
            "nadir teknik terimleri kaçırabilir; yalnızca BM25 ise eş anlamlı ifadeleri yakalayamaz. Bu iki "
            "yöntemin ağırlıklı skor füzyonu ile birleştirilmesi hem anlamsal yakınlığı hem sözcüksel keskinliği "
            "aynı anda iyileştirir."
        ),
    },
    {
        "doc_id": "D09_jwt_oturum",
        "domain": "Web Güvenliği",
        "text": (
            "JSON Web Token (JWT) tabanlı kimlik doğrulamada erişim belirteçlerinin (access token) ömrü "
            "15 dakika gibi kısa bir süreyle sınırlandırılmalı, yenileme belirteci (refresh token) ise "
            "HttpOnly, Secure ve SameSite=Strict bayraklı çerezlerde saklanarak XSS saldırılarına karşı "
            "korunmalıdır."
        ),
    },
    {
        "doc_id": "D10_sql_index",
        "domain": "Veri Tabanı Optimizasyonu",
        "text": (
            "İlişkisel veri tabanlarında B-Tree indeksleri aralık sorgularını ve sıralama işlemlerini "
            "O(log N) karmaşıklığına indirger. Ancak yüksek yazma yoğunluğuna sahip tablolarda gereksiz "
            "çok sayıda bileşik indeks tanımlamak INSERT ve UPDATE gecikmelerini belirgin biçimde artırır."
        ),
    },
    {
        "doc_id": "D11_enflasyon_faiz",
        "domain": "Makroekonomi",
        "text": (
            "Merkez bankaları talep kaynaklı fiyat artışlarını dizginlemek amacıyla politika faiz oranını "
            "yükselttiğinde kredi maliyetleri artar, tüketim ve yatırım harcamaları yavaşlar. Parasal "
            "sıkılaşmanın enflasyon üzerindeki gecikmeli etkisi genellikle iki ila dört çeyrek içinde "
            "belirginleşir."
        ),
    },
    {
        "doc_id": "D12_gunes_sicaklik",
        "domain": "Yenilenebilir Enerji",
        "text": (
            "Kristalin silikon fotovoltaik güneş panellerinin nominal elektriksel verimi 25 °C hücre "
            "sıcaklığında ölçülür. Hücre sıcaklığı bu referans değerin üzerine çıktıkça açık devre gerilimi "
            "düşer ve her 1 °C artışta panel çıkış gücü yaklaşık yüzde 0,35 ila 0,45 oranında azalır."
        ),
    },
    {
        "doc_id": "D13_lityum_batarya",
        "domain": "Enerji Depolama",
        "text": (
            "Elektrikli araçlarda kullanılan lityum-iyon batarya paketlerinin çevrim ömrünü uzatmak için "
            "günlük kullanımda şarj durumunun yüzde 20 ile yüzde 80 aralığında tutulması önerilir. Sürekli "
            "yüksek güçlü DC hızlı şarj ve aşırı sıcak ortamda tam doluluk katot bozunmasını hızlandırır."
        ),
    },
    {
        "doc_id": "D14_uzay_lagrange",
        "domain": "Astrofizik",
        "text": (
            "James Webb Uzay Teleskobu, Dünya'dan yaklaşık 1,5 milyon kilometre uzaklıktaki Güneş-Dünya "
            "L2 Lagrange noktası çevresinde yörüngede bulunur. Bu konum sayesinde beş katmanlı güneş kalkanı "
            "kızılötesi aynaları Güneş, Dünya ve Ay kaynaklı ısı ışınımından sürekli korur."
        ),
    },
    {
        "doc_id": "D15_kuantum_dolaniklik",
        "domain": "Kuantum Fiziği",
        "text": (
            "Kuantum dolanıklık durumunda iki parçacığın ortak dalga fonksiyonu birbirinden bağımsız "
            "yazılamaz; parçacıklardan birinin spin ölçümü yapıldığında diğerinin durumu aradaki mesafeden "
            "bağımsız olarak korelasyon gösterir. Ancak bu olgu ışıktan hızlı bilgi iletimine olanak tanımaz."
        ),
    },
    {
        "doc_id": "D16_damla_sulama",
        "domain": "Modern Tarım",
        "text": (
            "Basınçlı damla sulama sistemleri suyu düşük debide doğrudan bitkinin kök bölgesine ileterek "
            "buharlaşma ve yüzey akışı kayıplarını en aza indirir. Geleneksel salma sulamaya kıyasla yüzde "
            "40 ila 60 arasında su tasarrufu sağlarken gübreleme (fertigasyon) hassasiyetini de yükseltir."
        ),
    },
    {
        "doc_id": "D17_loz_antlasma",
        "domain": "Türkiye Tarihi",
        "text": (
            "24 Temmuz 1923 tarihinde İsviçre'nin Lozan kentinde imzalanan Lozan Barış Antlaşması ile "
            "Türkiye'nin çağdaş sınırları büyük ölçüde uluslararası alanda tanınmış, kapitülasyonlar tamamen "
            "kaldırılmış ve yeni devletin siyasi ile ekonomik bağımsızlığı güvence altına alınmıştır."
        ),
    },
    {
        "doc_id": "D18_kriptografi_aes",
        "domain": "Siber Güvenlik",
        "text": (
            "AES-256-GCM algoritması hem simetrik veri gizliliği hem de kimlik doğrulamalı bütünlük kontrolü "
            "(AEAD) sunar. Aynı anahtar ile üretilen başlangıç vektörünün (nonce) asla tekrar kullanılmaması "
            "gerekir; aksi hâlde şifreli metin XOR analiziyle çözülebilir ve doğrulama etiketi sahtelenebilir."
        ),
    },
    {
        "doc_id": "D19_uyku_bellek",
        "domain": "Nörobilim",
        "text": (
            "Derin yavaş dalga uykusu sırasında hipokampusta geçici olarak tutulan günlük olaylar neokortekse "
            "aktarılarak uzun süreli belleğe pekiştirilir. Kronik uyku yoksunluğu prefrontal korteks işlevlerini "
            "zayıflatarak dikkat süresini ve karar verme doğruluğunu ciddi ölçüde düşürür."
        ),
    },
    {
        "doc_id": "D20_konteyner_docker",
        "domain": "DevOps & Bulut",
        "text": (
            "Linux konteynerleri cgroups ve namespaces çekirdek özelliklerini kullanarak süreçleri izole eder "
            "ve sanal makinelerden farklı olarak ayrı bir misafir işletim sistemi çekirdeği başlatmaz. Çok "
            "aşamalı (multi-stage) Dockerfile derlemeleri yalnızca çalışma zamanı ikililerini kopyalayarak "
            "imaj boyutunu ve saldırı yüzeyini küçültür."
        ),
    },
    {
        "doc_id": "D21_deprem_tsunami",
        "domain": "Jeofizik",
        "text": (
            "Deniz tabanında meydana gelen yüksek büyüklüklü ters fay depremleri su sütununda ani dikey yer "
            "değiştirmeye yol açarak tsunami dalgalarını tetikler. Açık okyanusta yüksek hızla ancak düşük "
            "genlikle ilerleyen bu dalgalar, sığ kıyı sularına yaklaştıkça yavaşlayıp büyük yüksekliklere ulaşır."
        ),
    },
    {
        "doc_id": "D22_lisans_apache",
        "domain": "Açık Kaynak Hukuku",
        "text": (
            "Apache License 2.0, yazılımın ticari projelerde kullanılmasına, değiştirilmesine ve kapalı kaynak "
            "türev olarak dağıtılmasına izin veren esnek bir açık kaynak lisansıdır. Lisans metni ayrıca "
            "katkıda bulunanların açık patent hakkı tanımasını ve telif/değişiklik bildirimlerinin korunmasını "
            "şart koşar."
        ),
    },
    {
        "doc_id": "D23_soguk_zincir",
        "domain": "Lojistik & Tedarik",
        "text": (
            "Biyolojik ilaçların ve aşıların üretim tesisinden hastaya ulaşıncaya kadar genellikle +2 °C ile "
            "+8 °C arasındaki dar ısı bandında taşınması soğuk zincir yönetimi olarak adlandırılır. IoT tabanlı "
            "sıcaklık kaydediciler (data logger) taşıma sırasındaki termal sapmaları gerçek zamanlı raporlar."
        ),
    },
    {
        "doc_id": "D24_erasmus_akts",
        "domain": "Yükseköğretim",
        "text": (
            "Avrupa Kredi Transfer Sistemi (AKTS) kapsamında tam zamanlı bir akademik yıl 60 krediye, bir "
            "dönem ise 30 krediye karşılık gelir. Yurt dışı değişim programına katılan öğrencilerin karşı "
            "kurumda başarıyla tamamladıkları derslerin kredi denkliği öğrenim anlaşması (Learning Agreement) "
            "ile önceden güvence altına alınır."
        ),
    },
]

# 24 görülmemiş sorgu: eş anlamlılar, dolaylı ifadeler, günlük konuşma ve yazım hataları dengeli dağılımlı
RETRIEVAL_QUERIES: List[Dict[str, str]] = [
    # Eş anlamlılar (synonym)
    {
        "query_id": "Q01",
        "expected_doc": "D01_is_hukuku_izin",
        "category": "synonym",
        "query": "Bir şirkette 6 sene çalışan personelin senelik maaşlı tatil süresi kaç gündür?",
    },
    {
        "query_id": "Q02",
        "expected_doc": "D03_tuketici_cayma",
        "category": "synonym",
        "query": "İnternetten sipariş edilen ürünü sebep bildirmeden geri yollama müddeti ne kadardır?",
    },
    {
        "query_id": "Q03",
        "expected_doc": "D05_hipertansiyon_tuz",
        "category": "synonym",
        "query": "Kan basıncı rahatsızlığından korunmak için günde en çok ne kadar sofra tuzu yenmelidir?",
    },
    {
        "query_id": "Q04",
        "expected_doc": "D11_enflasyon_faiz",
        "category": "synonym",
        "query": "Borçlanma oranları artırıldığında pahalılıktaki yavaşlama ne kadar zamanda hissedilir?",
    },
    {
        "query_id": "Q05",
        "expected_doc": "D16_damla_sulama",
        "category": "synonym",
        "query": "Ziraatta su israfını en aza indirip bitkinin dibine azar azar su veren yöntem hangisidir?",
    },
    {
        "query_id": "Q06",
        "expected_doc": "D22_lisans_apache",
        "category": "synonym",
        "query": "Kaynak kodunu ticari kapalı ürüne dönüştürmeye olanak tanıyan ve patent koruması sunan özgür yazılım izni nedir?",
    },
    # Dolaylı ifadeler (indirect)
    {
        "query_id": "Q07",
        "expected_doc": "D02_kvkk_ihlal",
        "category": "indirect",
        "query": "Şirketin müşteri kayıtları çalındığında denetim makamına en geç kaç saatte haber verilmesi gerekir?",
    },
    {
        "query_id": "Q08",
        "expected_doc": "D09_jwt_oturum",
        "category": "indirect",
        "query": "Tarayıcıdaki zararlı betiklerin kullanıcı oturum anahtarını çalmasını önlemek için çerez bayrakları nasıl ayarlanır?",
    },
    {
        "query_id": "Q09",
        "expected_doc": "D14_uzay_lagrange",
        "category": "indirect",
        "query": "Kızılötesi uzay gözlemevinin Güneş ısısından korunmak için konumlandığı kütleçekim denge noktası neresidir?",
    },
    {
        "query_id": "Q10",
        "expected_doc": "D17_loz_antlasma",
        "category": "indirect",
        "query": "Yabancılara tanınan ekonomik ayrıcalıkların tamamen sonlandırıldığı ve Cumhuriyet sınırlarının onaylandığı belge hangisidir?",
    },
    {
        "query_id": "Q11",
        "expected_doc": "D18_kriptografi_aes",
        "category": "indirect",
        "query": "Aynı şifreleme anahtarıyla başlangıç sayacını iki kez üretmek neden veri gizliliğini tehlikeye atar?",
    },
    {
        "query_id": "Q12",
        "expected_doc": "D23_soguk_zincir",
        "category": "indirect",
        "query": "Aşıların fabrikadan kliniğe giderken bozulmaması için hangi sıcaklık aralığında nakledilmesi şarttır?",
    },
    # Günlük konuşma (colloquial)
    {
        "query_id": "Q13",
        "expected_doc": "D06_gpu_oom_vram",
        "category": "colloquial",
        "query": "Ekran kartının hafızası dolup yapay zeka programı patlayınca belleği nasıl rahatlatırım?",
    },
    {
        "query_id": "Q14",
        "expected_doc": "D13_lityum_batarya",
        "category": "colloquial",
        "query": "Elektrikli arabamın pili çabuk ölmesin diye şarjı hep yüzde kaçla kaç arasında tutayım?",
    },
    {
        "query_id": "Q15",
        "expected_doc": "D19_uyku_bellek",
        "category": "colloquial",
        "query": "Gece adamakıllı uyumayınca gün içinde öğrendiklerimi neden aklımda tutamıyorum?",
    },
    {
        "query_id": "Q16",
        "expected_doc": "D20_konteyner_docker",
        "category": "colloquial",
        "query": "Konteynerler klasik sanal makinelere göre neden çok daha hafif açılıp az yer kaplıyor?",
    },
    {
        "query_id": "Q17",
        "expected_doc": "D21_deprem_tsunami",
        "category": "colloquial",
        "query": "Açık denizde fark edilmeyen dev dalga sahile gelince bir anda neden apartman boyuna çıkıyor?",
    },
    {
        "query_id": "Q18",
        "expected_doc": "D24_erasmus_akts",
        "category": "colloquial",
        "query": "Avrupa'ya değişimle okumaya gidersem orada verdiğim derslerin Türkiye'de sayılması nasıl garanti oluyor?",
    },
    # Yazım hatalı (typo)
    {
        "query_id": "Q19",
        "expected_doc": "D04_tetanoz_asi",
        "category": "typo",
        "query": "paslı çivi battığında tetanos aşısı kaç ylda bir yenilenmeli?",
    },
    {
        "query_id": "Q20",
        "expected_doc": "D07_mikroservis_db",
        "category": "typo",
        "query": "mikroserivs mimarisnde her servisin kendi veritbanı olması ve saga deseni ne işe yarar?",
    },
    {
        "query_id": "Q21",
        "expected_doc": "D08_rag_hibrit",
        "category": "typo",
        "query": "vektör aramasi ile bm25 birlestirildiginde neden daha iyi sonuc veriyo?",
    },
    {
        "query_id": "Q22",
        "expected_doc": "D10_sql_index",
        "category": "typo",
        "query": "veritabaninda cok fazla indeks tanimlamak insert ve guncelleme hizini neden yavaslatir?",
    },
    {
        "query_id": "Q23",
        "expected_doc": "D12_gunes_sicaklik",
        "category": "typo",
        "query": "güneş panlelerinin verimliligi hangi sıcaklkta düser ve derece basina ne kdar guc kaybi olur?",
    },
    {
        "query_id": "Q24",
        "expected_doc": "D15_kuantum_dolaniklik",
        "category": "typo",
        "query": "kuantm dolaniklikta bir parcacigi olcunce digeri etkileniyorsa isiktan hizli mesaj atilabilir mi?",
    },
]


# ============================================================================
# BÖLÜM B VERİ SETİ: 27 Görülmemiş Türkçe Router Sorgusu (9 Sınıf × 3 Örnek)
# (Sıfır regex / sıfır kural desteği ile pure_semantic=True ölçümü için)
# ============================================================================

UNSEEN_ROUTER_QUERIES: List[Tuple[str, IntentLabel]] = [
    # 1. casual_conversation
    ("İyi akşamlar, keyfin yerinde mi?", "casual_conversation"),
    ("Çok sağ ol, sayende işim çabucak halloldu", "casual_conversation"),
    ("Sınav öncesi biraz moralim bozuk, bana iki satır destek cümlesi yazar mısın?", "casual_conversation"),
    # 2. research_analysis
    ("GraphQL ile REST mimarisinin ölçeklenebilirlik ve bakım maliyeti bakımından detaylı artı-eksi karşılaştırmasını hazırla", "research_analysis"),
    ("Nükleer enerji ile yenilenebilir enerji yatırımlarını uzun vadeli ekonomik ve çevresel etkileriyle incele", "research_analysis"),
    ("Otonom araçlarda LiDAR ve kamera tabanlı algılama yaklaşımlarını bilimsel açıdan derinlemesine kıyasla", "research_analysis"),
    # 3. coding_debugging
    ("Bağlı listedeki döngüyü O(1) ek bellekle tespit eden bir algoritma kodla", "coding_debugging"),
    ("Uygulamamda null referans istisnası alıyorum, şu metodu gözden geçirip hatayı giderir misin?", "coding_debugging"),
    ("Müşteri siparişlerini aylara göre gruplayıp toplam ciroyu getiren bir sorgu yaz", "coding_debugging"),
    # 4. document_analysis
    ("Az önce eklediğim kira sözleşmesindeki depozito ve fesih maddelerini özetle", "document_analysis"),
    ("Sisteme yüklediğim yıllık faaliyet raporunun üçüncü bölümündeki finansal riskleri çıkar", "document_analysis"),
    ("Gönderdiğim toplantı tutanağı dosyasında hangi aksiyon kararları alınmış?", "document_analysis"),
    # 5. mathematical_reasoning
    ("Üç bilinmeyenli doğrusal denklem sisteminin çözüm kümesini adım adım bul", "mathematical_reasoning"),
    ("Bir sayının küpkökü ile karesinin toplamını veren ifadeyi hesapla", "mathematical_reasoning"),
    ("İki bin dört yüz elli bölü otuz beş işleminin sonucu tam olarak nedir?", "mathematical_reasoning"),
    # 6. image_understanding
    ("Ekranda görünen tablonun üzerindeki rakamları ve yazıları okuyup açıklar mısın?", "image_understanding"),
    ("Gönderdiğim fotoğraftaki arıza ışığı hangi uyarıya işaret ediyor?", "image_understanding"),
    ("Bu görseldeki grafikte hangi yıl en yüksek zirveye ulaşılmış, yorumla", "image_understanding"),
    # 7. image_generation
    ("Yağmurlu bir akşamda neon tabelalı tarihi sokak resmi tasarla", "image_generation"),
    ("Minimalist dağ silueti içeren modern bir kahve markası amblemi oluştur", "image_generation"),
    ("Suluboya tekniğiyle karlı orman içinde ahşap kulübe görseli çiz", "image_generation"),
    # 8. web_research
    ("Bugün piyasalarda euro ve gram altın fiyatları ne durumda, çevrimiçi kontrol et", "web_research"),
    ("Son dakika dünya teknoloji gündemindeki yeni gelişmeleri internetten tarayıp getir", "web_research"),
    ("Yarın Ankara için meteoroloji hava tahmini nasıl görünüyor?", "web_research"),
    # 9. datetime_utility
    ("Şu anda yerel saat tam olarak kaçı gösteriyor?", "datetime_utility"),
    ("Takvime göre bugünden kırk beş gün önceki tarih hangi güne denk geliyor?", "datetime_utility"),
    ("Bugün haftanın hangi günü ve tam tarih nedir?", "datetime_utility"),
]


# ============================================================================
# SIFIR MOCK KAPISI: Gerçek CUDA + Gerçek BILGEM-AI/Bilge-embedding-1B Doğrulaması
# ============================================================================

def _resolve_hf_token() -> Optional[str]:
    tok = (os.getenv("HF_TOKEN") or "").strip()
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        cached = (get_token() or "").strip()
        if cached:
            return cached
    except Exception:
        pass
    return None


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _gpu_mem_snapshot() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "allocated_gb": 0.0, "peak_allocated_gb": 0.0}
    free_b, total_b = torch.cuda.mem_get_info(0)
    used_b = total_b - free_b
    return {
        "total_gb": round(total_b / (1024 ** 3), 2),
        "used_gb": round(used_b / (1024 ** 3), 2),
        "free_gb": round(free_b / (1024 ** 3), 2),
        "allocated_gb": round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2),
    }


def require_real_cuda_and_bilge() -> Tuple[Any, Dict[str, Any]]:
    """
    SIFIR MOCK KURALI:
    CUDA GPU yoksa veya `SentenceTransformer("BILGEM-AI/Bilge-embedding-1B")` gerçekten yüklenemezse
    LocalBilgeEmbedder (hash/Blake2b) yedeğine ASLA düşmeden açık hata fırlatır.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "[SIFIR MOCK KURALI] CUDA GPU bulunamadı! "
            "Gerçek BILGEM-AI/Bilge-embedding-1B kıyaslaması CPU/Blake2b mock yedeği ile çalıştırılamaz. "
            "Lütfen bu betiği Google Colab (T4 / L4 / A100) GPU çalışma zamanında çalıştırın."
        )

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        raise RuntimeError(
            f"[SIFIR MOCK KURALI] `sentence-transformers` paketi yüklenemedi: {exc}"
        ) from exc

    token = _resolve_hf_token()
    prof = HardwareManager().get_hardware_profile()
    emb_dev = prof.embedding_device if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if emb_dev == "cuda" else torch.float32
    revision = (os.getenv("BILGEM_EMBEDDING_REVISION") or "").strip() or None
    st_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "model_kwargs": {"torch_dtype": dtype},
        "device": emb_dev,
        "token": token,
    }
    if revision:
        st_kwargs["revision"] = revision
    t0 = time.perf_counter()
    try:
        embedder = SentenceTransformer("BILGEM-AI/Bilge-embedding-1B", **st_kwargs)
    except Exception as exc:
        raise RuntimeError(
            "[SIFIR MOCK KURALI] `SentenceTransformer('BILGEM-AI/Bilge-embedding-1B')` yüklenemedi "
            "(hash/Blake2b fallback kesinlikle kapalıdır). HF_TOKEN oturumunuzu ve model lisans onayını kontrol edin. "
            f"Orijinal hata: {type(exc).__name__}: {exc}"
        ) from exc

    if isinstance(embedder, LocalBilgeEmbedder):
        raise RuntimeError("[SIFIR MOCK KURALI] LocalBilgeEmbedder algılandı; gerçek Bilge-embedding-1B gereklidir!")

    _cuda_sync()
    load_sec = round(time.perf_counter() - t0, 2)
    mem = _gpu_mem_snapshot()
    meta = {
        "model_id": "BILGEM-AI/Bilge-embedding-1B",
        "embedder_class": type(embedder).__name__,
        "device": str(embedder.device),
        "dtype": str(dtype),
        "load_sec": load_sec,
        "vram_after_load_gb": mem["used_gb"],
        "allocated_after_load_gb": mem["allocated_gb"],
    }
    return embedder, meta


# ============================================================================
# BÖLÜM A: 5 YÖNTEMLİ BİLİMSEL RETRIEVAL KIYASLAMASI
# ============================================================================

def _evaluate_ranking_method(
    name: str,
    rank_fn: Any,
    queries: Sequence[Dict[str, str]],
    sync_cuda: bool = False,
    low_score_threshold: float = 0.45,
) -> Dict[str, Any]:
    # Tek bir ısınma çağrısı (ilk kernel/cache maliyetini ölçüm dışı tutar)
    if queries:
        _ = rank_fn(queries[0]["query"])
        if sync_cuda:
            _cuda_sync()

    r1_hits = 0
    r3_hits = 0
    rr_sum = 0.0
    latencies_ms: List[float] = []
    by_category: Dict[str, Dict[str, float]] = {}
    error_cases: List[Dict[str, Any]] = []
    low_score_hits: List[Dict[str, Any]] = []

    for item in queries:
        q_txt = item["query"]
        expected = item["expected_doc"]
        cat = item["category"]
        by_category.setdefault(cat, {"n": 0, "r1": 0, "r3": 0, "rr": 0.0})
        by_category[cat]["n"] += 1

        if sync_cuda:
            _cuda_sync()
        t0 = time.perf_counter()
        ranked: List[Tuple[str, float]] = rank_fn(q_txt)
        if sync_cuda:
            _cuda_sync()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        # Pozitif skorlu adaylar arasında sırayı bul
        positive_ranked = [(doc_id, float(sc)) for doc_id, sc in ranked if float(sc) > 0.0]
        top1_doc, top1_score = positive_ranked[0] if positive_ranked else (None, 0.0)

        rank_pos: Optional[int] = None
        expected_score = 0.0
        for idx, (doc_id, sc) in enumerate(positive_ranked, start=1):
            if doc_id == expected:
                rank_pos = idx
                expected_score = sc
                break

        if rank_pos == 1:
            r1_hits += 1
            by_category[cat]["r1"] += 1
        if rank_pos is not None and rank_pos <= 3:
            r3_hits += 1
            by_category[cat]["r3"] += 1
        if rank_pos is not None:
            rr = 1.0 / rank_pos
            rr_sum += rr
            by_category[cat]["rr"] += rr

        if rank_pos != 1:
            error_cases.append(
                {
                    "query_id": item["query_id"],
                    "category": cat,
                    "query": q_txt,
                    "expected_doc": expected,
                    "expected_rank": rank_pos,
                    "expected_score": round(expected_score, 4),
                    "predicted_top1": top1_doc,
                    "predicted_top1_score": round(top1_score, 4),
                }
            )
        elif expected_score < low_score_threshold:
            low_score_hits.append(
                {
                    "query_id": item["query_id"],
                    "category": cat,
                    "query": q_txt,
                    "expected_doc": expected,
                    "score": round(expected_score, 4),
                }
            )

    n = max(1, len(queries))
    cat_summary = {
        cat: {
            "count": int(v["n"]),
            "recall_at_1": round(v["r1"] / max(1, v["n"]), 4),
            "recall_at_3": round(v["r3"] / max(1, v["n"]), 4),
            "mrr": round(v["rr"] / max(1, v["n"]), 4),
        }
        for cat, v in by_category.items()
    }
    return {
        "method": name,
        "total_queries": len(queries),
        "recall_at_1": round(r1_hits / n, 4),
        "recall_at_3": round(r3_hits / n, 4),
        "mrr": round(rr_sum / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 3),
        "category_breakdown": cat_summary,
        "error_count": len(error_cases),
        "errors": error_cases,
        "low_score_hit_count": len(low_score_hits),
        "low_score_hits": low_score_hits,
    }


def run_retrieval_benchmark(embedder: Any) -> Dict[str, Any]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception as exc:
        raise RuntimeError(
            f"TF-IDF baseline için `scikit-learn` gereklidir (`pip install scikit-learn`): {exc}"
        ) from exc

    doc_ids = [d["doc_id"] for d in TURKISH_CORPUS]
    doc_texts = [d["text"] for d in TURKISH_CORPUS]
    doc_texts_lower = [tr_lower(t) for t in doc_texts]

    # 1) Ctrl+F (birebir alt dize arama)
    def _rank_ctrl_f(q: str) -> List[Tuple[str, float]]:
        qn = tr_lower(q).strip()
        scored = [(did, 1.0 if (qn and qn in d_low) else 0.0) for did, d_low in zip(doc_ids, doc_texts_lower)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    # 2) TF-IDF (Scikit-learn kosinüs)
    vectorizer = TfidfVectorizer(preprocessor=tr_lower, token_pattern=r"(?u)\b[a-zçğıöşü0-9]{2,}\b")
    tfidf_docs = vectorizer.fit_transform(doc_texts)

    def _rank_tfidf(q: str) -> List[Tuple[str, float]]:
        q_vec = vectorizer.transform([q])
        sims = cosine_similarity(q_vec, tfidf_docs)[0].tolist()
        scored = list(zip(doc_ids, [float(s) for s in sims]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    # 3) BM25 (Okapi BM25)
    bm25 = BM25Index()
    bm25.fit(doc_texts)

    def _rank_bm25(q: str) -> List[Tuple[str, float]]:
        scores = bm25.score_all(q)
        scored = list(zip(doc_ids, [float(s) for s in scores]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    # 4) Saf BILGEM-AI/Bilge-embedding-1B
    with torch.inference_mode():
        doc_embs = embedder.encode_document(doc_texts, convert_to_tensor=True, normalize_embeddings=True)
    _cuda_sync()

    def _rank_pure_bilge(q: str) -> List[Tuple[str, float]]:
        with torch.inference_mode():
            q_emb = embedder.encode_query([q], convert_to_tensor=True, normalize_embeddings=True)
            sims = embedder.similarity(q_emb, doc_embs)[0].tolist()
        scored = list(zip(doc_ids, [max(0.0, float(s)) for s in sims]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    # 5) Hibrit RAG (BM25 + Bilge-embedding-1B)
    rag = HybridRAGPipeline(
        embedder=embedder,
        rag_settings=RAGSettings(chunk_size=1800, chunk_overlap=0, similarity_threshold=0.0, top_k=len(doc_ids), enable_reranking=True),
        batch_size=32,
    )
    for d in TURKISH_CORPUS:
        rag.add_text(d["text"], source_name=d["doc_id"], page=1)
    rag.rebuild_index()
    _cuda_sync()

    def _rank_hybrid(q: str) -> List[Tuple[str, float]]:
        hits, _ = rag.search(q, top_k=len(doc_ids), threshold=0.0, enable_reranking=True)
        return [(h.source, float(h.score)) for h in hits]

    results = [
        _evaluate_ranking_method("1) Ctrl+F (Birebir Alt Dize)", _rank_ctrl_f, RETRIEVAL_QUERIES, sync_cuda=False),
        _evaluate_ranking_method("2) TF-IDF (Scikit-learn Kosinüs)", _rank_tfidf, RETRIEVAL_QUERIES, sync_cuda=False),
        _evaluate_ranking_method("3) BM25 (Okapi)", _rank_bm25, RETRIEVAL_QUERIES, sync_cuda=False),
        _evaluate_ranking_method("4) Saf BILGEM-AI/Bilge-embedding-1B", _rank_pure_bilge, RETRIEVAL_QUERIES, sync_cuda=True),
        _evaluate_ranking_method("5) Hibrit RAG (BM25 + Bilge-1B)", _rank_hybrid, RETRIEVAL_QUERIES, sync_cuda=True),
    ]
    return {
        "corpus_size": len(TURKISH_CORPUS),
        "query_count": len(RETRIEVAL_QUERIES),
        "query_categories": ["synonym", "indirect", "colloquial", "typo"],
        "methods": results,
    }


# ============================================================================
# BÖLÜM B: SAF BİLGE-1B NİYET YÖNLENDİRME TESTİ (SIFIR REGEX BOOST)
# ============================================================================

def run_pure_router_benchmark(embedder: Any) -> Dict[str, Any]:
    router = BilgeIntentRouter(embedder=embedder)

    # Isınma
    _ = router.route(UNSEEN_ROUTER_QUERIES[0][0], pure_semantic=True)
    _cuda_sync()

    tp: Dict[str, int] = {lbl: 0 for lbl in router.labels}
    fp: Dict[str, int] = {lbl: 0 for lbl in router.labels}
    fn: Dict[str, int] = {lbl: 0 for lbl in router.labels}
    confusion: Dict[str, Dict[str, int]] = {}
    latencies_ms: List[float] = []
    misroutes: List[Dict[str, Any]] = []
    correct = 0

    for text, expected in UNSEEN_ROUTER_QUERIES:
        _cuda_sync()
        t0 = time.perf_counter()
        sem_map = router._compute_semantic_scores(text)
        dec = router.route(text, manual_mode="Otomatik", has_image=False, has_documents=False, pure_semantic=True)
        _cuda_sync()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        # Yalnızca tek yönlendirme süresini (çift encode olmadan) hesapla: dec.routing_ms + sync
        latencies_ms.append(round(dec.routing_ms, 3))

        confusion.setdefault(expected, {})
        confusion[expected][dec.intent] = confusion[expected].get(dec.intent, 0) + 1
        if dec.intent == expected:
            correct += 1
            tp[expected] += 1
        else:
            fp[dec.intent] += 1
            fn[expected] += 1
            top3 = sorted(sem_map.items(), key=lambda kv: kv[1], reverse=True)[:3]
            misroutes.append(
                {
                    "text": text,
                    "expected": expected,
                    "predicted": dec.intent,
                    "confidence": dec.confidence,
                    "top3_scores": {k: round(v, 4) for k, v in top3},
                }
            )

    present = [lbl for lbl in router.labels if (tp[lbl] + fn[lbl]) > 0]
    precisions, recalls, f1s = [], [], []
    per_class: Dict[str, Dict[str, Any]] = {}
    for lbl in present:
        p = tp[lbl] / (tp[lbl] + fp[lbl]) if (tp[lbl] + fp[lbl]) > 0 else 0.0
        r = tp[lbl] / (tp[lbl] + fn[lbl]) if (tp[lbl] + fn[lbl]) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        per_class[lbl] = {
            "support": tp[lbl] + fn[lbl],
            "correct": tp[lbl],
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    n = max(1, len(UNSEEN_ROUTER_QUERIES))
    acc = correct / n
    return {
        "pure_semantic": True,
        "regex_boost_enabled": False,
        "total": len(UNSEEN_ROUTER_QUERIES),
        "correct": correct,
        "accuracy": round(acc, 4),
        "macro_precision": round(sum(precisions) / max(1, len(precisions)), 4),
        "macro_recall": round(sum(recalls) / max(1, len(recalls)), 4),
        "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "misroute_rate": round(1.0 - acc, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 3),
        "per_class": per_class,
        "confusion": confusion,
        "misroutes": misroutes,
    }


# ============================================================================
# BÖLÜM C: CANLI LLM / VLM / GÖRSEL ÜRETİM & VRAM PROFİLİ
# ============================================================================

def _measure_stream_mode(
    plat: BilgemPlatform,
    sid: str,
    mode_label: str,
    message: str,
    manual_mode: str,
    reasoning_choice: str,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    _cuda_sync()
    mem_before = _gpu_mem_snapshot()
    t0 = time.perf_counter()

    try:
        events = list(
            plat.stream_turn(
                session_id=sid,
                message=message,
                manual_mode=manual_mode,
                reasoning_choice=reasoning_choice,
                image_path=image_path,
                use_web=False,
            )
        )
        _cuda_sync()
        total_sec = round(time.perf_counter() - t0, 3)
        mem_after = _gpu_mem_snapshot()
        last = events[-1] if events else {}
        metrics = last.get("metrics") or {}
        if metrics.get("error"):
            return {
                "mode": mode_label,
                "status": "error",
                "error": str(metrics["error"]),
                "total_sec": total_sec,
                "vram_before_gb": mem_before["used_gb"],
                "vram_after_gb": mem_after["used_gb"],
                "peak_allocated_vram_gb": mem_after["peak_allocated_gb"],
            }
        return {
            "mode": mode_label,
            "status": "ok",
            "ttft_ms": metrics.get("ttft_ms"),
            "total_sec": total_sec,
            "tokens_per_sec": metrics.get("tokens_per_sec"),
            "vram_before_gb": mem_before["used_gb"],
            "vram_after_gb": mem_after["used_gb"],
            "peak_allocated_vram_gb": mem_after["peak_allocated_gb"],
            "loaded_models": dict(plat.models.get_runtime_status().get("loaded_models", {})),
            "ground_check_pct": (last.get("ground_check") or {}).get("support_ratio_pct"),
            "answer_chars": len(str(last.get("answer") or "")),
            "answer_preview": str(last.get("answer") or "")[:160].replace("\n", " "),
        }
    except Exception as exc:
        _cuda_sync()
        mem_after = _gpu_mem_snapshot()
        return {
            "mode": mode_label,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "total_sec": round(time.perf_counter() - t0, 3),
            "vram_before_gb": mem_before["used_gb"],
            "vram_after_gb": mem_after["used_gb"],
            "peak_allocated_vram_gb": mem_after["peak_allocated_gb"],
        }


def run_live_gpu_profile_benchmark(embedder: Any) -> Dict[str, Any]:
    hw_mgr = HardwareManager()
    with tempfile.TemporaryDirectory() as tmp:
        plat = BilgemPlatform(hardware_manager=hw_mgr, embedder=embedder, output_root=Path(tmp))
        # Gerçek Bilge-1B modelini embedding slotuna kaydet (ekstra kopya yüklemeden)
        plat.models._loaded["embedding"] = {
            "model_id": "BILGEM-AI/Bilge-embedding-1B",
            "artifact": embedder,
            "estimated_gb": 0.0 if plat.models.profile.embedding_device == "cpu" else 2.4,
            "loaded_at": time.time(),
        }

        startup_mem = _gpu_mem_snapshot()
        startup_status = {
            "tier": plat.models.profile.tier,
            "display_name": plat.models.profile.display_name,
            "loaded_models_at_startup": dict(plat.models.get_runtime_status().get("loaded_models", {})),
            "startup_vram_used_gb": startup_mem["used_gb"],
            "startup_vram_allocated_gb": startup_mem["allocated_gb"],
            "total_vram_gb": startup_mem["total_gb"],
        }

        sid = plat.sessions.create_session_id()
        sess = plat.sessions.get_or_create(sid)
        sample_doc = ROOT / "tests" / "ornek_belge.txt"
        if sample_doc.is_file():
            sess.rag.add_file_bytes(sample_doc.name, sample_doc.read_bytes())
        sample_img = ROOT / "assets" / "incelenen_gorsel.png"

        mode_runs: List[Dict[str, Any]] = []
        mode_runs.append(
            _measure_stream_mode(
                plat,
                sid,
                "Hızlı Sohbet (İlk Yükleme + Fast-Path Low)",
                "Merhaba, kendini tek cümleyle tanıtır mısın?",
                manual_mode="Hızlı Sohbet",
                reasoning_choice="Low",
            )
        )
        mode_runs.append(
            _measure_stream_mode(
                plat,
                sid,
                "Hızlı Sohbet (Sıcak Model · Fast-Path Low)",
                "Türkiye'nin başkenti neresidir?",
                manual_mode="Hızlı Sohbet",
                reasoning_choice="Low",
            )
        )
        mode_runs.append(
            _measure_stream_mode(
                plat,
                sid,
                "Kodlama (High + AST)",
                "Python'da ikili arama (binary search) yapan kısa ve temiz bir fonksiyon yaz.",
                manual_mode="Kodlama",
                reasoning_choice="High",
            )
        )
        mode_runs.append(
            _measure_stream_mode(
                plat,
                sid,
                "Belge İnceleme (Hibrit RAG + Ground Check)",
                "Yüklenen belgeye göre 1-5 yıl çalışanların yıllık ücretli izin süresi kaç iş günüdür?",
                manual_mode="Belge İnceleme",
                reasoning_choice="Medium",
            )
        )
        if sample_img.is_file():
            mode_runs.append(
                _measure_stream_mode(
                    plat,
                    sid,
                    "Görsel İnceleme (VLM OCR)",
                    "Bu görselde gördüğün başlık ve sayısal değerleri kısaca oku.",
                    manual_mode="Görsel İnceleme",
                    reasoning_choice="Low",
                    image_path=str(sample_img),
                )
            )
        if plat.models.profile.image_gen_supported and plat.models.profile.image_gen_model_id:
            mode_runs.append(
                _measure_stream_mode(
                    plat,
                    sid,
                    "Görsel Üretme (SDXL)",
                    "Gün batımında İstanbul Boğazı manzarası, gerçekçi fotoğraf",
                    manual_mode="Görsel Üretme",
                    reasoning_choice="Low",
                )
            )
        else:
            mode_runs.append(
                {
                    "mode": "Görsel Üretme (SDXL)",
                    "status": "skipped_unsupported",
                    "reason": f"{plat.models.profile.tier} profilinde Görsel Üret desteklenmez (en az NVIDIA L4 24 GB gerekir).",
                    "total_sec": 0.0,
                    "vram_before_gb": _gpu_mem_snapshot()["used_gb"],
                    "vram_after_gb": _gpu_mem_snapshot()["used_gb"],
                    "peak_allocated_vram_gb": 0.0,
                }
            )

        # Kapanışta ağır modelleri temizle
        plat.models.clear_vram(keep=("embedding",), force=True)
        return {
            "startup": startup_status,
            "modes": mode_runs,
        }


# ============================================================================
# MARKDOWN RAPOR ÜRETİCİ
# ============================================================================

def render_markdown_report(payload: Dict[str, Any]) -> str:
    hw = payload["hardware"]
    emb = payload["embedder"]
    ret = payload["part_a_retrieval"]
    rtr = payload["part_b_pure_router"]
    live = payload.get("part_c_live_gpu")

    lines: List[str] = [
        "# BİLGEM AI — Gerçek GPU Bilimsel Değerlendirme Raporu (Sıfır Mock)",
        "",
        "> Bu rapor, fiziksel CUDA GPU üzerinde gerçek `BILGEM-AI/Bilge-embedding-1B` ağırlıkları "
        "kullanılarak `tests/run_real_colab_benchmark.py` tarafından otomatik üretilmiştir. "
        "Hiçbir CPU/Blake2b mock verisi veya regex skor hilesi içermez.",
        "",
        "## 1. Donanım ve Çalışma Ortamı",
        "",
        f"- **Tarih (UTC):** `{payload['timestamp_utc']}`",
        f"- **GPU:** `{hw['gpu_name']}` (`{hw['total_vram_gb']} GB` VRAM · CUDA `{hw['cuda_version']}` · PyTorch `{hw['pytorch_version']}`)",
        f"- **Seçilen Profil:** `{hw['profile_tier']}` (`{hw['profile_display']}`)",
        f"- **Embedding Modeli:** `{emb['model_id']}` (`{emb['embedder_class']}`, cihaz `{emb['device']}`, dtype `{emb['dtype']}`, yükleme `{emb['load_sec']} sn`, VRAM `{emb['vram_after_load_gb']} GB`)",
        f"- **Platform:** `{hw['os_name']}` · Python `{hw['python_version']}`",
        "",
        "---",
        "",
        "## 2. Bölüm A — Bilimsel Retrieval Kıyaslaması (Baseline Comparison)",
        "",
        f"Aynı **{ret['corpus_size']} Türkçe belge** ve daha önce görülmemiş **{ret['query_count']} zorlu Türkçe sorgu** "
        "(eş anlamlılar, dolaylı ifadeler, günlük konuşma ve yazım hataları) üzerinde 5 yöntem birebir yarıştırılmıştır:",
        "",
        "| Yöntem | Recall@1 | Recall@3 | MRR | Ort. Gecikme (ms) | Hatalı Sorgu | Düşük Skorlu (<0.45) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in ret["methods"]:
        lines.append(
            f"| **{m['method']}** | `{m['recall_at_1']*100:.1f}%` | `{m['recall_at_3']*100:.1f}%` | "
            f"`{m['mrr']:.4f}` | `{m['avg_latency_ms']:.2f}` | `{m['error_count']}/{m['total_queries']}` | `{m['low_score_hit_count']}` |"
        )

    lines.extend(["", "### 2.1. Sorgu Kategorilerine Göre Recall@1 Dağılımı", ""])
    lines.append("| Yöntem | Eş Anlamlı (`synonym`) | Dolaylı (`indirect`) | Günlük Konuşma (`colloquial`) | Yazım Hatalı (`typo`) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for m in ret["methods"]:
        cb = m["category_breakdown"]
        lines.append(
            f"| {m['method']} | `{cb['synonym']['recall_at_1']*100:.1f}%` | "
            f"`{cb['indirect']['recall_at_1']*100:.1f}%` | "
            f"`{cb['colloquial']['recall_at_1']*100:.1f}%` | "
            f"`{cb['typo']['recall_at_1']*100:.1f}%` |"
        )

    lines.extend(["", "### 2.2. Dürüst Hata Analizi (Hatalı ve Düşük Skorlu Vakaların Tam Listesi)", ""])
    for m in ret["methods"]:
        lines.append(f"#### {m['method']}")
        if not m["errors"] and not m["low_score_hits"]:
            lines.append("- Tüm sorgular 1. sırada ve `>= 0.45` skor ile bulundu.")
        else:
            if m["errors"]:
                lines.append(f"- **1. Sırada Bulunamayanlar ({len(m['errors'])}):**")
                for e in m["errors"]:
                    lines.append(
                        f"  - `{e['query_id']}` (`{e['category']}`): *\"{e['query']}\"* → "
                        f"Beklenen: `{e['expected_doc']}` (sıra: `{e['expected_rank']}`, skor: `{e['expected_score']}`) | "
                        f"Gelen #1: `{e['predicted_top1']}` (`{e['predicted_top1_score']}`)"
                    )
            if m["low_score_hits"]:
                lines.append(f"- **Doğru Sırada Ancak Düşük Skorlu (`< 0.45`) Vakalar ({len(m['low_score_hits'])}):**")
                for h in m["low_score_hits"]:
                    lines.append(
                        f"  - `{h['query_id']}` (`{h['category']}`): *\"{h['query']}\"* → `{h['expected_doc']}` (skor: `{h['score']}`)"
                    )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. Bölüm B — Saf BİLGE-1B Niyet Yönlendirme (Sıfır Regex Boost)",
            "",
            f"- **Mod:** `pure_semantic=True` (tüm regex ve yapısal kurallar kapalı)",
            f"- **Sorgu Sayısı:** `{rtr['total']}` görülmemiş Türkçe cümle (9 sınıf × 3 örnek)",
            f"- **Accuracy:** **`{rtr['accuracy']*100:.2f}%`** (`{rtr['correct']}/{rtr['total']}`)",
            f"- **Macro Precision / Recall / F1:** `{rtr['macro_precision']:.4f}` / `{rtr['macro_recall']:.4f}` / **`{rtr['macro_f1']:.4f}`**",
            f"- **Yanlış Yönlendirme Oranı:** `{rtr['misroute_rate']*100:.2f}%`",
            f"- **Ortalama Yönlendirme Gecikmesi:** `{rtr['avg_latency_ms']:.2f} ms`",
            "",
            "### 3.1. Karışıklık Özeti (Beklenen → Tahmin Edilen)",
            "",
            "| Beklenen Sınıf | Tahmin Dağılımı |",
            "| :--- | :--- |",
        ]
    )
    for exp_lbl, dist in rtr["confusion"].items():
        dist_str = ", ".join(f"`{k}`: {v}" for k, v in sorted(dist.items(), key=lambda x: -x[1]))
        lines.append(f"| `{exp_lbl}` | {dist_str} |")

    lines.extend(["", "### 3.2. Yanlış Sınıflanan Örnekler (Tam Liste)", ""])
    if not rtr["misroutes"]:
        lines.append("- Yanlış sınıflanan örnek yok.")
    else:
        for mr in rtr["misroutes"]:
            top3_str = ", ".join(f"`{k}`={v:.3f}" for k, v in mr["top3_scores"].items())
            lines.append(
                f"- *\"{mr['text']}\"* → Beklenen: `{mr['expected']}` | Tahmin: `{mr['predicted']}` "
                f"(güven `{mr['confidence']:.4f}` | Top-3: {top3_str})"
            )

    lines.extend(["", "---", "", "## 4. Bölüm C — Canlı LLM / VLM / Görsel Üretim & VRAM Profili", ""])
    if not live or live.get("skipped"):
        lines.append("- Bu çalıştırmada `--skip-heavy` ile Bölüm C atlandı.")
    else:
        st = live["startup"]
        lines.append(
            f"- **Başlangıç Durumu ({st['tier']}):** Yüklü modeller `{st['loaded_models_at_startup']}` · "
            f"Kullanılan VRAM **`{st['startup_vram_used_gb']} GB`** / `{st['total_vram_gb']} GB` "
            f"(Allocated: `{st['startup_vram_allocated_gb']} GB`)."
        )
        lines.extend(
            [
                "",
                "| Mod | Durum | TTFT (ms) | Toplam Süre (sn) | Token/sn | Başlangıç VRAM (GB) | Tepe VRAM (GB) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mr in live["modes"]:
            ttft = f"{mr['ttft_ms']:.1f}" if mr.get("ttft_ms") is not None else "-"
            tps = f"{mr['tokens_per_sec']:.2f}" if mr.get("tokens_per_sec") is not None else "-"
            if mr["status"] == "ok":
                status_txt = "OK"
            elif mr["status"] == "skipped_unsupported":
                status_txt = "ATLANDI (L4+)"
            else:
                status_txt = f"HATA: {mr.get('error', '')[:40]}"
            tot_s = float(mr.get("total_sec", 0.0))
            v_bef = float(mr.get("vram_before_gb", 0.0))
            v_pk = float(mr.get("peak_allocated_vram_gb", 0.0))
            lines.append(
                f"| {mr['mode']} | `{status_txt}` | `{ttft}` | `{tot_s:.2f}` | "
                f"`{tps}` | `{v_bef:.2f}` | `{v_pk:.2f}` |"
            )

    lines.append("")
    return "\n".join(lines)


def run_benchmark(output_dir: Path, skip_heavy: bool = False) -> Dict[str, Any]:
    embedder, emb_meta = require_real_cuda_and_bilge()

    hw_mgr = HardwareManager()
    hw_info = hw_mgr.detect_hardware()
    hw_prof = hw_mgr.get_hardware_profile(hw_info)

    print(f"[GPU DOĞRULANDI] {hw_info.gpu_name} ({hw_info.total_vram_gb} GB) | Profil: {hw_prof.tier}")
    print(f"[BİLGE-1B YÜKLENDİ] {emb_meta['load_sec']} sn | VRAM: {emb_meta['vram_after_load_gb']} GB")

    print("\n--- BÖLÜM A: 5 Yöntemli Bilimsel Retrieval Kıyaslaması (24 Belge x 24 Sorgu) ---")
    part_a = run_retrieval_benchmark(embedder)
    for m in part_a["methods"]:
        print(
            f"  {m['method']:<36} | R@1={m['recall_at_1']*100:5.1f}% | "
            f"R@3={m['recall_at_3']*100:5.1f}% | MRR={m['mrr']:.4f} | {m['avg_latency_ms']:6.2f} ms"
        )

    print("\n--- BÖLÜM B: Saf BİLGE-1B Router (27 Görülmemiş Türkçe Cümle, Sıfır Regex) ---")
    part_b = run_pure_router_benchmark(embedder)
    print(
        f"  Accuracy={part_b['accuracy']*100:.2f}% ({part_b['correct']}/{part_b['total']}) | "
        f"Macro-F1={part_b['macro_f1']:.4f} | Ort={part_b['avg_latency_ms']:.2f} ms"
    )

    if skip_heavy:
        part_c: Dict[str, Any] = {"skipped": True}
    else:
        print("\n--- BÖLÜM C: Canlı LLM / VLM / Görsel Üretim & VRAM Profili ---")
        part_c = run_live_gpu_profile_benchmark(embedder)
        for m in part_c["modes"]:
            print(
                f"  {m['mode']:<42} | {m['status']:<19} | TTFT={m.get('ttft_ms')} ms | "
                f"Süre={m.get('total_sec', 0.0)} sn | tok/s={m.get('tokens_per_sec')} | TepeVRAM={m.get('peak_allocated_vram_gb', 0.0)} GB"
            )

    payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_mock_enforced": True,
        "hardware": {
            "gpu_name": hw_info.gpu_name,
            "total_vram_gb": hw_info.total_vram_gb,
            "cuda_version": hw_info.cuda_version,
            "pytorch_version": hw_info.pytorch_version,
            "bf16_supported": hw_info.bf16_supported,
            "profile_tier": hw_prof.tier,
            "profile_display": hw_prof.display_name,
            "os_name": platform.platform(),
            "python_version": platform.python_version(),
        },
        "embedder": emb_meta,
        "part_a_retrieval": part_a,
        "part_b_pure_router": part_b,
        "part_c_live_gpu": part_c,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "real_gpu_benchmark_results.json"
    md_path = output_dir / "real_gpu_benchmark_report.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    print(f"\n[OK] Sonuçlar yazıldı:\n  - {json_path}\n  - {md_path}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="BİLGEM AI — Gerçek GPU (T4/L4/A100) Bilimsel Retrieval, Saf Router & VRAM Kıyaslaması (Sıfır Mock)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "tests",
        help="JSON ve Markdown raporlarının yazılacağı klasör (varsayılan: tests/)",
    )
    parser.add_argument(
        "--skip-heavy",
        action="store_true",
        help="Yalnızca Bölüm A (Retrieval) ve Bölüm B (Saf Router) ölçümlerini çalıştır; ağır LLM/VLM/SDXL profilini atla.",
    )
    args = parser.parse_args()
    run_benchmark(output_dir=args.output_dir, skip_heavy=args.skip_heavy)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
