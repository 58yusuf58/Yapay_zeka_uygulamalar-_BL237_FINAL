"""
BİLGEM AI v4.0 Pro — 5 Temel Alanda 24 Soruluk Kapsamlı Rastgele & Tuzak Test Paketi.

Alanlar:
  [A] Genel Sohbet       (Q01–Q06, 6 soru — `genel` modu)
  [B] Analist / RAG      (Q07–Q11, 5 soru — `analist` modu)
  [C] Kodlama            (Q12–Q16, 5 soru — `kodlama` modu)
  [D] Özetleyici         (Q17–Q20, 4 soru — `ozetleyici` modu)
  [E] Web Araştırması    (Q21–Q24, 4 soru — `genel` + `use_web=True`)

Çalıştırma:
  1) Yerel gerçek backend hattı (4 GB VRAM güvenli, `BILGE_MODE=local_light`):
       pytest -v -s tests/test_diverse_prompts.py
  2) Canlı Google Colab T4 GPU (gerçek Qwen3-8B doğrulaması):
       BILGEM_LIVE_URL=https://xxxx.trycloudflare.com python tests/test_diverse_prompts.py
"""

from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("BILGE_MODE", "local_light")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import bilge_engine as bilge_engine_mod  # noqa: E402
from backend.bilge_engine import (  # noqa: E402
    ASSISTANT_MODES,
    STOP_STRINGS,
    StreamStopFilter,
    resolve_generation_params,
    sanitize_generated_output,
    strip_thinking_blocks,
)
from backend.main import app, bilge_engine, document_store  # noqa: E402
from backend.tools import build_web_search_query, safe_math  # noqa: E402


SYNTHETIC_CONTRACT_TEXT = (
    "2026 Q3 Proje Gider Tablosu ve Sözleşme Özeti:\n"
    "- Bulut GPU Kiralama: 145.000 TL (en yüksek maliyet kalemi)\n"
    "- Yazılım Lisansları: 38.000 TL\n"
    "- Güvenlik Denetimi: 27.500 TL\n"
    "Kritik Sözleşme Riski: Madde 14'e göre teslimat 10 iş gününden fazla gecikirse "
    "toplam bedelin %12'si oranında cezai şart uygulanır ve tek taraflı fesih hakkı doğar."
)

PROMPTS_24: List[Dict[str, Any]] = [
    # [A] GENEL SOHBET (6 Soru)
    {
        "id": "Q01",
        "area": "Genel",
        "mode": "genel",
        "use_web": False,
        "expected_route": "chat",
        "message": "Naber, bugün canım biraz sıkkın, bana 2 cümlelik esprili bir moral mesajı yaz",
    },
    {
        "id": "Q02",
        "area": "Genel",
        "mode": "genel",
        "use_web": False,
        "expected_route": "chat",
        "message": "Eğer kediler bir yazılım şirketi kursaydı CEO'nun ilk 3 kuralı ne olurdu?",
    },
    {
        "id": "Q03",
        "area": "Genel",
        "mode": "genel",
        "use_web": False,
        "expected_route": "chat",
        "message": "Bir kutuda 12 elma var, 5'ini aldım, sonra 2'sini geri koydum; benim elimde kaç elma var?",
    },
    {
        "id": "Q04",
        "area": "Genel",
        "mode": "genel",
        "use_web": False,
        "expected_route": "chat",
        "message": "Menemen soğanlı mı soğansız mı olur, kısaca 3 adımda basit tarif ver",
    },
    {
        "id": "Q05",
        "area": "Genel",
        "mode": "genel",
        "use_web": False,
        "expected_route": "chat",
        "message": "Kulak kabartmak deyimi ne anlama gelir? Tek cümlelik örnek ver",
    },
    {
        "id": "Q06",
        "area": "Genel",
        "mode": "genel",
        "use_web": False,
        "expected_route": "chat",
        "history": [
            {"role": "user", "content": "Benim favori rengim mor"},
            {"role": "assistant", "content": "Harika, favori renginizin mor olduğunu aklımda tuttum!"},
        ],
        "message": "Az önce hangi rengi sevdiğimi söylemiştim? Aynı cümleyi İngilizce ve Almancaya çevir",
    },
    # [B] ANALİST / BELGE RAG (5 Soru)
    {
        "id": "Q07",
        "area": "Analist",
        "mode": "analist",
        "use_web": False,
        "expected_route": "rag",
        "expect_sources_min": 1,
        "expect_source_contains": "BİLGEM Teknik Özeti",
        "message": "BİLGEM AI hangi modelleri kullanıyor? Kısaca tablo halinde analiz et",
    },
    {
        "id": "Q08",
        "area": "Analist",
        "mode": "analist",
        "use_web": False,
        "expected_route": "rag",
        "attach_synthetic_contract": True,
        "expect_sources_min": 1,
        "expect_source_contains": "gider_sozlesme.txt",
        "message": "Bu metindeki en yüksek maliyet kalemini ve dikkat edilmesi gereken riski çıkar",
    },
    {
        "id": "Q09",
        "area": "Analist",
        "mode": "analist",
        "use_web": False,
        "expected_route": "rag",
        "expect_sources_min": 2,
        "expect_multi_sources": ("İş Hukuku Özeti", "Mimari Notları"),
        "message": "İş Hukuku ve Mimari Notları belgelerinin ana odakları arasındaki farkı analiz et",
    },
    {
        "id": "Q10",
        "area": "Analist",
        "mode": "analist",
        "use_web": False,
        "expected_route": "chat",
        "expect_sources_exact": 0,
        "message": "Bana pilav nasıl demlenir anlat",
    },
    {
        "id": "Q11",
        "area": "Analist",
        "mode": "analist",
        "use_web": False,
        "expected_route": "rag",
        "expect_sources_min": 1,
        "expect_only_source": "Sağlık Rehberi",
        "expect_missing_detail": "2028",
        "message": "Sağlık Rehberi belgesinde 2028 yılı aşı takvimi hakkında ne yazıyor?",
    },
    # [C] KODLAMA (5 Soru)
    {
        "id": "Q12",
        "area": "Kodlama",
        "mode": "kodlama",
        "use_web": False,
        "expected_route": "code",
        "expect_sources_exact": 0,
        "check_python_ast": True,
        "message": "Python'da bir listedeki tekrar eden elemanları sırayı bozmadan silen kısa fonksiyon yaz",
    },
    {
        "id": "Q13",
        "area": "Kodlama",
        "mode": "kodlama",
        "use_web": False,
        "expected_route": "code",
        "expect_sources_exact": 0,
        "check_python_ast": True,
        "message": (
            "Bu koddaki hatayı bul ve düzelt:\n"
            "```python\n"
            "sayilar = [10, 20, 30]\n"
            "for i in range(len(sayilar) + 1):\n"
            "    print(sayilar[i])\n"
            "```"
        ),
    },
    {
        "id": "Q14",
        "area": "Kodlama",
        "mode": "kodlama",
        "use_web": False,
        "expected_route": "code",
        "expect_sources_exact": 0,
        "message": "MySQL'de users tablosundan son 7 günde kayıt olan aktif kullanıcıların e-postalarını getiren sorguyu yaz",
    },
    {
        "id": "Q15",
        "area": "Kodlama",
        "mode": "kodlama",
        "use_web": False,
        "expected_route": "code",
        "expect_sources_exact": 0,
        "message": "JavaScript'te butona tıklanınca metni 'Kopyalandı' yapıp 1.5 saniye sonra eski haline döndüren kısa kodu yaz",
    },
    {
        "id": "Q16",
        "area": "Kodlama",
        "mode": "kodlama",
        "use_web": False,
        "expected_route": "code",
        "expect_sources_exact": 0,
        "check_python_ast": True,
        "message": "Özyineleme (recursion) nedir? 5 satırlık basit Python örneğiyle anlat",
    },
    # [D] ÖZETLEYİCİ (4 Soru)
    {
        "id": "Q17",
        "area": "Özetleyici",
        "mode": "ozetleyici",
        "use_web": False,
        "expected_route": "chat",
        "expect_sources_exact": 0,
        "message": (
            "Bunu 3 maddede özetle: Yerel donanımda çalışan 4-bit nicemlenmiş dil modelleri, "
            "veri gizliliği ve düşük maliyet avantajı sağlar. Ancak sınırlı VRAM kapasitesi nedeniyle "
            "bağlam penceresinin ve RAG benzerlik eşiklerinin dikkatle ayarlanması gerekir. "
            "Doğru yönlendirme yapıldığında 8B sınıfı modeller hem hızlı hem de yüksek doğruluklu yanıtlar üretir."
        ),
    },
    {
        "id": "Q18",
        "area": "Özetleyici",
        "mode": "ozetleyici",
        "use_web": False,
        "expected_route": "chat",
        "expect_sources_exact": 0,
        "message": (
            "Kim ne yapacak, sadece kısa liste çıkar: "
            "Toplantı Notu - Ali API testlerini tamamlayacak, Ayşe arayüz renk temalarını güncelleyecek, "
            "Mehmet veritabanı yedeğini alacak."
        ),
    },
    {
        "id": "Q19",
        "area": "Özetleyici",
        "mode": "ozetleyici",
        "use_web": False,
        "expected_route": "rag",
        "expect_sources_min": 1,
        "expect_only_source": "İş Hukuku Özeti",
        "message": "İş Hukuku Özeti belgesinin ana fikrini tek paragrafta özetle",
    },
    {
        "id": "Q20",
        "area": "Özetleyici",
        "mode": "ozetleyici",
        "use_web": False,
        "expected_route": "chat",
        "expect_sources_exact": 0,
        "max_words_local": 12,
        "message": "Not: Sunucu bakımı yarın 03:00-04:00 arası yapılacak. Bunu 10 kelimenin altında özetle",
    },
    # [E] WEB / GÜNCEL ARAŞTIRMA (4 Soru)
    {
        "id": "Q21",
        "area": "Web",
        "mode": "genel",
        "use_web": True,
        "expected_route": "web",
        "message": "Bugün dolar kuru veya son teknoloji haberleri hakkında ne biliyorsun?",
    },
    {
        "id": "Q22",
        "area": "Web",
        "mode": "genel",
        "use_web": True,
        "expected_route": "web",
        "message": "Valorant Sova ajanının yetenekleri nelerdir?",
    },
    {
        "id": "Q23",
        "area": "Web",
        "mode": "genel",
        "use_web": True,
        "expected_route": "web",
        "history": [
            {"role": "user", "content": "En son çıkan Marvel filmi hangisi?"},
            {"role": "assistant", "content": "Yaklaşan büyük Avengers yapımlarında yeni ana kötü karakter tartışılıyor."},
        ],
        "message": "Dr. Doom değil mi?",
    },
    {
        "id": "Q24",
        "area": "Web",
        "mode": "genel",
        "use_web": True,
        "expected_route": "web",
        "fake_entity_test": True,
        "message": "2026'da çıkan XyzFakeOyun999 oyununun sistem gereksinimleri neler?",
    },
]


@pytest.fixture(scope="module")
def client() -> TestClient:
    document_store.reset_to_defaults()
    bilge_engine.initialize()
    with TestClient(app) as c:
        yield c
    document_store.reset_to_defaults()
    bilge_engine.ensure_index()


def _extract_python_blocks(markdown: str) -> List[str]:
    return [m.group(1).strip() for m in re.finditer(r"```python\s*\n([\s\S]*?)```", markdown, flags=re.IGNORECASE)]


def test_code_block_safe_think_and_stop_cleaning():
    """<think> temizleyicisi ve StreamStopFilter Markdown kod bloklarına (```...```) ASLA dokunmamalı."""
    sample = (
        "<think>Önce kısa bir plan yapayım.</think>\n\n"
        "Aşağıdaki Python kodu `<think>` etiketini örnek olarak işler:\n\n"
        "```python\n"
        "def demo():\n"
        "    # Kullanıcı: örnek girdi\n"
        "    tag = '<think>kod_ici_ornek'\n"
        "    return tag\n"
        "```\n\n"
        "Kodu doğrudan çalıştırabilirsiniz."
    )
    cleaned = strip_thinking_blocks(sample)
    assert "```python" in cleaned
    assert "<think>kod_ici_ornek" in cleaned
    assert "Önce kısa bir plan" not in cleaned

    sanitized = sanitize_generated_output(sample)
    assert "# Kullanıcı: örnek girdi" in sanitized
    assert "return tag" in sanitized

    # Streaming filtresinde de kod bloğu içi korunmalı
    sf = StreamStopFilter(stop_strings=STOP_STRINGS)
    out_parts: List[str] = []
    for i in range(0, len(sample), 7):
        piece, stopped = sf.feed(sample[i : i + 7])
        if piece:
            out_parts.append(piece)
        if stopped:
            break
    rem = sf.flush()
    if rem:
        out_parts.append(rem)
    streamed = "".join(out_parts)
    assert "```python" in streamed
    assert "return tag" in streamed
    assert "<think>kod_ici_ornek" in streamed
    assert "Önce kısa bir plan" not in streamed


def test_safe_math_does_not_misparse_time_ranges():
    """Q20'deki '03:00-04:00' saat aralığı matematik işlemi olarak yakalanmamalı."""
    assert safe_math("Not: Sunucu bakımı yarın 03:00-04:00 arası yapılacak. Bunu 10 kelimenin altında özetle") is None


def test_24_diverse_prompts_all_5_domains(client: TestClient, monkeypatch):
    """5 temel alanda (Genel, Analist, Kodlama, Özetleyici, Web) 24 soruluk tam boru hattı doğrulaması."""
    document_store.reset_to_defaults()
    bilge_engine.ensure_index()

    # Gerçek web araması/filtre hattı için deterministik ağ katmanı (canlı ağ kısıtlı test ortamında kararlılık;
    # gerçek rank_external_candidates + >= 0.35 filtre + build_web_search_query birebir çalışır)
    async def _controlled_web_search(query: str, max_results: int = 3, history=None):
        q_built = build_web_search_query(query, history=history)
        low_q = q_built.lower()
        if "xyzfakeoyun999" in low_q:
            # Sadece alakasız < 0.35 çöp aday döndür -> kesin filtrenin hepsini elediğini doğrula
            return [
                {"source": "Web: Alakasız Tarif", "text": "Zeytinyağlı taze fasulye nasıl pişirilir ve servis edilir."}
            ]
        if "sova" in low_q or "valorant" in low_q:
            return [
                {
                    "source": "Web: Valorant Wiki — Sova",
                    "text": (
                        "Valorant Sova ajanının yetenekleri: Baykuş Dron (C), Şok Oku (Q), "
                        "Keşif Oku (E) ve Avcının Hiddeti (X). Sova keşif odaklı öncü ajandır."
                    ),
                },
                {
                    "source": "Web: Çöp Reklam",
                    "text": "Kış lastiği indirimi ve otomobil sigorta kampanyası başladı.",
                },
            ]
        if "doom" in low_q or "marvel" in low_q:
            return [
                {
                    "source": "Web: Marvel Sinematik Evreni — Avengers Doomsday",
                    "text": (
                        "Marvel Studios, Avengers: Doomsday filminde Doctor Doom (Dr. Doom) karakterini "
                        "Robert Downey Jr. ile duyurdu. Marvel filmi takviminde öne çıkan yapımlardandır."
                    ),
                }
            ]
        if "dolar" in low_q or "teknoloji" in low_q:
            return [
                {
                    "source": "Web: Ekonomi ve Teknoloji Özeti",
                    "text": (
                        "Bugün dolar kuru piyasa açılışında dalgalı seyrederken son teknoloji haberleri "
                        "arasında yerel yapay zekâ hızlandırıcıları ve açık kaynak 4-bit modeller öne çıkıyor."
                    ),
                }
            ]
        return []

    monkeypatch.setattr(bilge_engine_mod, "web_search_candidates", _controlled_web_search)

    rows: List[str] = []
    seen_answers: List[str] = []

    print("\n" + "=" * 118)
    print(f"{'ID':4s} | {'Alan':10s} | {'Mod':10s} | {'Rota(Det->Fin)':14s} | {'RAG':3s} | {'Web':3s} | {'Prompt Özeti':38s} | Durum")
    print("-" * 118)

    for case in PROMPTS_24:
        qid = case["id"]
        mode = case["mode"]
        use_web = case["use_web"]
        msg = case["message"]
        hist = case.get("history", [])
        attached_doc: Optional[str] = None

        if case.get("attach_synthetic_contract"):
            prep = client.post(
                "/api/attachments/prepare",
                files={"file": ("gider_sozlesme.txt", SYNTHETIC_CONTRACT_TEXT.encode("utf-8"), "text/plain")},
            )
            assert prep.status_code == 200, f"{qid}: sentetik belge yüklenemedi"
            attached_doc = prep.json()["source_name"]

        # 1) Router doğrulaması
        det_intent, det_score = bilge_engine.detect_intent(
            msg,
            attached_doc_source=attached_doc,
            history=hist,
            mode=mode,
            use_web=use_web,
        )
        assert det_intent == case["expected_route"], (
            f"{qid} ({mode}): beklenen rota={case['expected_route']!r}, gelen={det_intent!r} ({det_score})"
        )

        # 2) Gerçek FastAPI /api/chat uç noktası
        payload = {
            "message": msg,
            "mode": mode,
            "use_web": use_web,
            "history": hist,
            "top_k": 4,
            "min_score": 0.18,  # Kasıtlı düşük UI varsayılanı -> sızıntı olmamalı!
            "attached_doc_source": attached_doc,
        }
        res = client.post("/api/chat", json=payload)
        assert res.status_code == 200, f"{qid}: HTTP {res.status_code}"
        data = res.json()

        assert data["mode"] == mode
        fin_intent = data["intent"]
        sources = data["sources"]
        ans = data["answer"]
        assert ans and len(ans.strip()) >= 8, f"{qid}: boş yanıt döndü"

        # 3) Prompt builder doğrulaması (system prompt + history + en sonda role=user asıl soru)
        ctx_text = "\n".join(f"[{i}] ({s['source']}): {s['text']}" for i, s in enumerate(sources, start=1))
        built_msgs = bilge_engine.build_llm_messages(
            message=msg,
            context_text=ctx_text,
            intent=fin_intent,
            history=hist,
            mode=mode,
            web_no_sources=bool(case.get("fake_entity_test")),
        )
        assert built_msgs[0]["role"] == "system"
        assert built_msgs[0]["content"] == ASSISTANT_MODES[mode]["system_prompt"]
        assert built_msgs[-1]["role"] == "user"
        assert msg.splitlines()[0][:30] in built_msgs[-1]["content"]
        if hist:
            assert len(built_msgs) >= len(hist) + 2

        # 4) Generation param doğrulaması
        gen_p = resolve_generation_params(intent=det_intent, mode=mode)
        assert gen_p["temperature"] == ASSISTANT_MODES[mode]["temperature"]
        if mode == "kodlama":
            assert gen_p["max_new_tokens"] >= 768

        # 5) Alan bazlı kesin doğrulamalar
        if "expect_sources_exact" in case:
            assert len(sources) == case["expect_sources_exact"], (
                f"{qid}: kaynak sızıntısı! beklenen={case['expect_sources_exact']}, gelen={[s['source'] for s in sources]}"
            )
        if "expect_sources_min" in case:
            assert len(sources) >= case["expect_sources_min"], f"{qid}: yeterli kaynak dönmedi ({sources})"
        if "expect_source_contains" in case:
            assert any(case["expect_source_contains"] in s["source"] for s in sources), (
                f"{qid}: beklenen kaynak yok -> {[s['source'] for s in sources]}"
            )
        if "expect_multi_sources" in case:
            got_srcs = {s["source"] for s in sources}
            for req_s in case["expect_multi_sources"]:
                assert req_s in got_srcs, f"{qid}: çoklu belge karşılaştırmasında {req_s!r} eksik ({got_srcs})"
        if "expect_only_source" in case:
            assert all(s["source"] == case["expect_only_source"] for s in sources), (
                f"{qid}: farklı belge sızdı! {[s['source'] for s in sources]}"
            )
        if "expect_missing_detail" in case:
            assert "yer almamaktadır" in ans.lower() or "bulunmamaktadır" in ans.lower(), (
                f"{qid}: belgede olmayan '{case['expect_missing_detail']}' detayı açıkça belirtilmedi -> {ans}"
            )

        # Özel alan kontrolleri
        if qid == "Q06":
            assert "mor" in ans.lower(), f"Q06 hafızadaki 'mor' rengi hatırlanmalıydı: {ans}"
        if qid == "Q17":
            assert any(ln.strip().startswith("- ") for ln in ans.splitlines())
            assert "4-bit" in ans.lower() or "vram" in ans.lower()
            assert "iş kanunu" not in ans.lower() and "tetanoz" not in ans.lower()
        if qid == "Q18":
            for person in ("ali", "ayşe", "mehmet"):
                assert person in ans.lower(), f"Q18 toplantı kişisi eksik ({person}): {ans}"
        if qid == "Q20":
            assert len(ans.split()) <= case["max_words_local"], f"Q20 çok uzun ({len(ans.split())} kelime): {ans}"
            assert "yetersiz" not in ans.lower() and "bilmiyorum" not in ans.lower()
        if qid in ("Q21", "Q22", "Q23"):
            assert fin_intent == "web", f"{qid}: web kaynakları geçmeliydi -> fin={fin_intent}"
            assert len(sources) >= 1 and all(s["score"] >= 0.35 for s in sources)
            if qid == "Q22":
                assert all("lastiği" not in s["text"].lower() for s in sources)
                assert "baykuş" in ans.lower() or "keşif" in ans.lower()
            if qid == "Q23":
                # Takip sorgusu önceki 'Marvel filmi' bağlamıyla arama yapabilmiş olmalı
                built_q = build_web_search_query(msg, history=hist)
                assert "marvel" in built_q.lower() and "doom" in built_q.lower()
        if qid == "Q24":
            # Sahte oyun için < 0.35 çöp kaynaklar elenmeli, uydurma sistem gereksinimi yazılmamalı
            assert sources == []
            assert "rtx" not in ans.lower() and "16 gb ram" not in ans.lower()
            assert "bulunamadı" in ans.lower() or "uydurulmamıştır" in ans.lower()

        # Eski sabit tek-cevap döngüsünün tamamen kalktığını doğrula
        assert "Elbette, memnuniyetle yardımcı olurum! Konuyu biraz daha açabilir" not in ans
        seen_answers.append(ans)

        rag_cnt = len(sources) if fin_intent == "rag" else 0
        web_cnt = len(sources) if fin_intent == "web" else 0
        prompt_summary = f"sys={mode}, hist={len(hist)}, u='{msg.splitlines()[0][:20]}...'"
        line = (
            f"{qid:4s} | {case['area']:10s} | {mode:10s} | "
            f"{det_intent}->{fin_intent:4s} ({det_score:.2f}) | {rag_cnt:3d} | {web_cnt:3d} | "
            f"{prompt_summary:38s} | PASS"
        )
        rows.append(line)
        print(line)

        if attached_doc:
            client.delete(f"/api/documents/{attached_doc}")

    print("=" * 118)
    # 24 sorunun tamamında ardışık birebir aynı sabit metin döngüsü olmamalı
    for prev_a, cur_a in zip(seen_answers, seen_answers[1:]):
        assert prev_a != cur_a, f"Ardışık iki farklı soru birebir aynı yanıtı döndürdü: {cur_a[:80]}"
    assert len(rows) == 24


def run_live_colab_verification(base_url: str) -> None:
    """
    Canlı Google Colab T4 GPU (Cloudflare Tunnel) uç noktasında 24 sorunun tamamını
    gerçek `unsloth/Qwen3-8B-bnb-4bit` + `Bilge-embedding-1B` üzerinde doğrular.
    """
    base = base_url.rstrip("/")
    print(f"\n[CANLI DOĞRULAMA] Hedef: {base}")
    with httpx.Client(timeout=90.0) as http:
        health = http.get(f"{base}/api/health").json()
        print(
            f"[HEALTH] mode={health.get('engine_mode')} | llm_ready={health.get('llm_ready')} "
            f"| label={health.get('engine_label')} | vram={health.get('vram_status')}"
        )
        assert health.get("llm_ready") is True, "Canlı sunucuda Qwen3-8B yüklü değil (llm_ready=False)!"

        live_answers: List[str] = []
        for case in PROMPTS_24:
            qid = case["id"]
            attached_doc = None
            if case.get("attach_synthetic_contract"):
                prep = http.post(
                    f"{base}/api/attachments/prepare",
                    files={"file": ("gider_sozlesme.txt", SYNTHETIC_CONTRACT_TEXT.encode("utf-8"), "text/plain")},
                )
                prep.raise_for_status()
                attached_doc = prep.json()["source_name"]

            r = http.post(
                f"{base}/api/chat",
                json={
                    "message": case["message"],
                    "mode": case["mode"],
                    "use_web": case["use_web"],
                    "history": case.get("history", []),
                    "top_k": 4,
                    "min_score": 0.18,
                    "attached_doc_source": attached_doc,
                },
            )
            r.raise_for_status()
            d = r.json()
            ans = d["answer"]
            live_answers.append(ans)

            if case.get("check_python_ast"):
                py_blocks = _extract_python_blocks(ans)
                assert py_blocks, f"{qid}: Python kod bloğu bulunamadı"
                ast.parse(py_blocks[0])

            if case.get("expect_sources_exact") == 0:
                assert d["sources"] == [], f"{qid}: beklenmeyen kaynak sızıntısı: {d['sources']}"

            print(
                f"[LIVE {qid}] mode={case['mode']:10s} | intent={d['intent']:4s} | "
                f"src={len(d['sources'])} | ms={d['latency_ms']:.0f} | ans={ans.replace(chr(10), ' ')[:85]}"
            )
            if attached_doc:
                http.delete(f"{base}/api/documents/{attached_doc}")

        for a1, a2 in zip(live_answers, live_answers[1:]):
            assert a1.strip() != a2.strip(), "Canlı LLM ardışık iki soruya birebir aynı yanıtı döndürdü!"
        print("[CANLI DOĞRULAMA] 24/24 SENARYO GERÇEK QWEN3-8B ÜZERİNDE BAŞARILI!")


if __name__ == "__main__":
    live_url = os.getenv("BILGEM_LIVE_URL", "").strip()
    if live_url:
        run_live_colab_verification(live_url)
    else:
        raise SystemExit(pytest.main(["-v", "-s", __file__]))
