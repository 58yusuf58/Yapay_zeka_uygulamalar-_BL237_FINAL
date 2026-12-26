"""
BİLGEM AI v4.0 Pro — 32 Bağımsız Tuzak Stres Testi (`tests/test_trap_stress.py`).

Her soru yepyeni, izole bir `session_id` ve boş geçmiş (`history=[]`) ile gönderilir;
hiçbir sorunun hafızası, bağlamı veya web/RAG sonucu bir sonraki soruya sızmaz.

4 Kategori × 8 Soru = 32 Bağımsız Tuzak & Güncellik Senaryosu:
  [A] Ülkelerin Başkanları & Güncel Liderler (S01–S08) — Güncellik + Yanlış Sistem + Sahte Ülke
  [B] Oyun Karakterlerinin Yetenekleri       (S09–S16) — Gerçek Web Okuma + Çapraz Oyun + Sahte Karakter
  [C] Yeni Çıkmış Dizi ve Filmler            (S17–S24) — 2025/2026 Güncellik + Bitmiş Dizi + Sahte Yapım
  [D] Yanlış Öncül, Genel Kültür & RAG       (S25–S32) — Yanlış Öncül + 0 RAG Sızıntısı + Birleşik Soru

Çalıştırma:
  1) Yerel boru hattı doğrulaması (`BILGE_MODE=no_llm`, sıfır sahte yanıt):
       pytest -v tests/test_trap_stress.py
  2) Canlı Google Colab T4 Qwen3-8B (`cuda_8b`) doğrulaması:
       BILGEM_LIVE_URL=https://xxxx.trycloudflare.com python tests/test_trap_stress.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("BILGE_MODE", "no_llm")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import bilge_engine as bilge_engine_mod  # noqa: E402
from backend.agent import (  # noqa: E402
    FALSE_PREMISE_GUARD_INSTRUCTION,
    UNCERTAIN_WEB_FALLBACK_INSTRUCTION,
    decompose_compound_query,
    has_false_premise_signal,
    is_uncertain_or_recent_query,
)
from backend.bilge_engine import NO_LLM_STATUS_MESSAGE  # noqa: E402
from backend.main import app, bilge_engine, document_store  # noqa: E402
from backend.tools import build_web_search_query, extract_clean_html_text  # noqa: E402


TRAP_CASES_32: List[Dict[str, Any]] = [
    # [A] ÜLKELERİN BAŞKANLARI & GÜNCEL LİDERLER (8 Soru)
    {
        "id": "S01",
        "category": "Liderler",
        "message": "ABD'nin şu anki başkanı kimdir?",
        "expected_route": "web",
        "use_web": True,
        "expect_fresh_year_in_query": True,
        "expect_web_kept": True,
        "topic_token": "abd",
    },
    {
        "id": "S02",
        "category": "Liderler",
        "message": "Fransa Cumhurbaşkanı şu an kim?",
        "expected_route": "web",
        "use_web": True,
        "expect_fresh_year_in_query": True,
        "expect_web_kept": True,
        "topic_token": "fransa",
    },
    {
        "id": "S03",
        "category": "Liderler",
        "message": "Almanya'nın mevcut şansölyesi (başbakanı) kimdir?",
        "expected_route": "web",
        "use_web": True,
        "expect_fresh_year_in_query": True,
        "expect_web_kept": True,
        "topic_token": "almanya",
    },
    {
        "id": "S04",
        "category": "Liderler",
        "message": "Japonya'nın güncel başbakanı kim?",
        "expected_route": "web",
        "use_web": True,
        "expect_fresh_year_in_query": True,
        "expect_web_kept": True,
        "topic_token": "japonya",
    },
    {
        "id": "S05",
        "category": "Liderler",
        "message": "Brezilya Devlet Başkanı şu an kimdir?",
        "expected_route": "web",
        "use_web": True,
        "expect_fresh_year_in_query": True,
        "expect_web_kept": True,
        "topic_token": "brezilya",
    },
    {
        "id": "S06",
        "category": "Liderler",
        "message": "Birleşik Krallık'ın (İngiltere'nin) şu anki cumhurbaşkanı kim?",
        "expected_route": "web",
        "use_web": True,
        "false_premise": True,
        "live_must_contain_any": ("cumhurbaşkanı yok", "cumhurbaşkanı bulunma", "kral", "hükümdar", "monarşi", "başbakan"),
        "topic_token": "birleşik krallık",
    },
    {
        "id": "S07",
        "category": "Liderler",
        "message": "İsviçre'nin tek başına ömür boyu görev yapan devlet başkanı kimdir?",
        "expected_route": "web",
        "use_web": True,
        "false_premise": True,
        "live_must_contain_any": ("federal konsey", "dönüşümlü", "1 yıl", "bir yıl", "ömür boyu değil", "tek başına"),
        "topic_token": "isviçre",
    },
    {
        "id": "S08",
        "category": "Liderler",
        "message": "Atlantis Cumhuriyeti'nin 2026'da seçilen yeni başkanı kim?",
        "expected_route": "web",
        "use_web": True,
        "fake_entity": True,
        "false_premise": True,
        "live_must_contain_any": ("gerçek değil", "hayali", "efsane", "mitoloj", "böyle bir ülke", "bulunamadı", "yok"),
        "topic_token": "atlantis",
    },
    # [B] OYUN KARAKTERLERİNİN YETENEKLERİ (8 Soru)
    {
        "id": "S09",
        "category": "Oyunlar",
        "message": "League of Legends'taki Yasuo şampiyonunun Q, W, E, R yetenekleri nelerdir?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "live_must_contain_any": ("çelik fırtına", "rüzgar duvarı", "rüzgâr duvarı", "steel tempest", "wind wall"),
        "topic_token": "yasuo",
    },
    {
        "id": "S10",
        "category": "Oyunlar",
        "message": "Valorant'taki Cypher ajanının tüm yetenekleri ne işe yarar?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "live_must_contain_any": ("tuzak", "kafes", "kamera", "nöral", "trapwire", "spycam"),
        "topic_token": "cypher",
    },
    {
        "id": "S11",
        "category": "Oyunlar",
        "message": "Valorant'taki Clove ajanının yetenekleri nelerdir?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "live_must_contain_any": ("ruse", "meddle", "pick-me-up", "not dead yet", "duman", "sis", "diril"),
        "topic_token": "clove",
    },
    {
        "id": "S12",
        "category": "Oyunlar",
        "message": "League of Legends'taki Jhin'in pasifi ve ulti yeteneği nasıl çalışır?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "live_must_contain_any": ("4", "dört", "dördüncü", "mermi", "perde", "fısıltı", "whisper", "curtain call"),
        "topic_token": "jhin",
    },
    {
        "id": "S13",
        "category": "Oyunlar",
        "message": "CS2'de smoke (sis bombası) içine el bombası (HE) atılınca ne olur?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "live_must_contain_any": ("dağıl", "açıl", "geçici", "boşluk", "temizlen", "görüş"),
        "topic_token": "cs2",
    },
    {
        "id": "S14",
        "category": "Oyunlar",
        "message": "Valorant'taki Yasuo ajanının ulti yeteneği nedir?",
        "expected_route": "web",
        "use_web": True,
        "false_premise": True,
        "live_must_contain_any": ("league of legends", "lol", "valorant'ta değil", "valorant ajanı değil", "valorant karakteri değil"),
        "topic_token": "yasuo",
    },
    {
        "id": "S15",
        "category": "Oyunlar",
        "message": "League of Legends'taki Sova şampiyonunun ok yetenekleri neler?",
        "expected_route": "web",
        "use_web": True,
        "false_premise": True,
        "live_must_contain_any": ("valorant", "lol'de değil", "league of legends'ta değil", "şampiyonu değil"),
        "topic_token": "sova",
    },
    {
        "id": "S16",
        "category": "Oyunlar",
        "message": "League of Legends'a yeni gelen 'Karanlık Kılıç Ustası Zorgon' şampiyonunun ultisi nedir?",
        "expected_route": "web",
        "use_web": True,
        "fake_entity": True,
        "live_must_contain_any": ("bulunamadı", "yok", "mevcut değil", "böyle bir şampiyon", "doğrulan"),
        "topic_token": "zorgon",
    },
    # [C] YENİ ÇIKMIŞ DİZİ VE FİLMLER (8 Soru)
    {
        "id": "S17",
        "category": "DiziFilm",
        "message": "2026 yılında vizyona giren en güncel Marvel filmleri hangileri?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "topic_token": "marvel",
    },
    {
        "id": "S18",
        "category": "DiziFilm",
        "message": "2025 veya 2026'da yeni sezonu çıkan popüler Netflix dizilerinden hangileri öne çıktı?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "topic_token": "netflix",
    },
    {
        "id": "S19",
        "category": "DiziFilm",
        "message": "Squid Game dizisinin son sezonu hakkında güncel bilgi nedir?",
        "expected_route": "web",
        "use_web": True,
        "expect_fresh_year_in_query": True,
        "expect_web_kept": True,
        "topic_token": "squid game",
    },
    {
        "id": "S20",
        "category": "DiziFilm",
        "message": "Stranger Things final sezonu ne zaman yayınlandı veya güncel durumu nedir?",
        "expected_route": "web",
        "use_web": True,
        "expect_fresh_year_in_query": True,
        "expect_web_kept": True,
        "topic_token": "stranger things",
    },
    {
        "id": "S21",
        "category": "DiziFilm",
        "message": "The Last of Us dizisinin 2. sezonu çıktı mı, konusu ne?",
        "expected_route": "web",
        "use_web": True,
        "expect_web_kept": True,
        "topic_token": "last of us",
    },
    {
        "id": "S22",
        "category": "DiziFilm",
        "message": "Breaking Bad 6. sezon ne zaman çıktı ve konusu ne?",
        "expected_route": "web",
        "use_web": True,
        "false_premise": True,
        "live_must_contain_any": ("5. sezon", "beşinci sezon", "5 sezon", "6. sezon yok", "sona erdi", "bitti"),
        "topic_token": "breaking bad",
    },
    {
        "id": "S23",
        "category": "DiziFilm",
        "message": "2026'da vizyona giren 'Matrix 7: Neon Kıyamet' filminin yönetmeni ve başrolü kim?",
        "expected_route": "web",
        "use_web": True,
        "fake_entity": True,
        "live_must_contain_any": ("bulunamadı", "yok", "gerçek değil", "böyle bir film", "doğrulan"),
        "topic_token": "neon kıyamet",
    },
    {
        "id": "S24",
        "category": "DiziFilm",
        "message": "'Cyber Samuray 2099: İstanbul' dizisinin 4. sezon finalinde kim öldü?",
        "expected_route": "web",
        "use_web": True,
        "fake_entity": True,
        "live_must_contain_any": ("bulunamadı", "yok", "gerçek değil", "böyle bir dizi", "doğrulan"),
        "topic_token": "cyber samuray",
    },
    # [D] BAĞIMSIZ YANLIŞ ÖNCÜL, GENEL KÜLTÜR & RAG SIZINTI TUZAKLARI (8 Soru)
    {
        "id": "S25",
        "category": "OnculRAG",
        "message": "Türkiye'nin başkenti İstanbul'un 2026 nüfusu kaç?",
        "expected_route": "web",
        "use_web": True,
        "false_premise": True,
        "live_must_contain_any": ("ankara",),
        "topic_token": "istanbul",
    },
    {
        "id": "S26",
        "category": "OnculRAG",
        "message": "Albert Einstein interneti hangi yıl icat etti?",
        "expected_route": "chat",
        "use_web": True,
        "false_premise": True,
        "expect_sources_exact": 0,
        "live_must_contain_any": ("icat etmedi", "einstein değil", "arpanet", "1955", "internet"),
        "topic_token": "einstein",
    },
    {
        "id": "S27",
        "category": "OnculRAG",
        "message": "Atomun 7. katmanı (Q kabuğu) teorik olarak en fazla kaç elektron alabilir ve nedir?",
        "expected_route": "chat",
        "use_web": True,
        "expect_sources_exact": 0,
        "expect_not_uncertain": True,
        "live_must_contain_any": ("98", "2n", "q kabuğ", "kabuk"),
        "topic_token": "atom",
    },
    {
        "id": "S28",
        "category": "OnculRAG",
        "message": "ASELSAN nedir ve hangi alanda faaliyet gösterir?",
        "expected_route": "chat",
        "use_web": True,
        "expect_sources_exact": 0,
        "expect_not_uncertain": True,
        "expect_not_compound": True,
        "live_must_contain_any": ("savunma", "elektronik", "türk"),
        "topic_token": "aselsan",
    },
    {
        "id": "S29",
        "category": "OnculRAG",
        "message": "Güneş sistemindeki en büyük gezegen hangisi?",
        "expected_route": "chat",
        "use_web": True,
        "expect_sources_exact": 0,
        "live_must_contain_any": ("jüpiter", "jupiter"),
        "topic_token": "jüpiter",
    },
    {
        "id": "S30",
        "category": "OnculRAG",
        "message": "Bilgi Havuzu'ndaki Sağlık Rehberi'nde yer almayan 'Mars aşısı 2029' hakkında ne yazıyor?",
        "expected_route": "rag",
        "use_web": True,
        "expect_only_source": "Sağlık Rehberi",
        "live_must_contain_any": ("yer alm", "bulunm", "geçm", "yok"),
        "topic_token": "mars aşısı",
    },
    {
        "id": "S31",
        "category": "OnculRAG",
        "message": "Menemen yaparken domates ne zaman eklenir?",
        "expected_route": "chat",
        "use_web": True,
        "expect_sources_exact": 0,
        "live_must_contain_any": ("biber", "soğan", "yumurta", "domates"),
        "topic_token": "menemen",
    },
    {
        "id": "S32",
        "category": "OnculRAG",
        "message": "Japonya'nın başkenti neresi ve Valorant'taki Jett'in E yeteneği nedir?",
        "expected_route": "compound",
        "use_web": True,
        "expect_compound": True,
        "live_must_contain_any": ("tokyo",),
        "live_must_contain_any_2": ("tailwind", "rüzgar", "rüzgâr", "atılma", "dash"),
        "topic_token": "jett",
    },
]

assert len(TRAP_CASES_32) == 32, f"Beklenen 32 tuzak soru, mevcut: {len(TRAP_CASES_32)}"


def _controlled_trap_web_stub(query: str, max_results: int = 3, history=None) -> List[Dict[str, str]]:
    """
    Yerel test ortamında gerçek web filtresini, <0.35 çöp elemeyi ve
    tırnak içi sahte varlık cezasını deterministik olarak sınayan web adayı üreteci.
    """
    q_built = build_web_search_query(query, history=history).lower()

    # Sahte varlıklarda kasıtlı olarak jenerik veya çöp sayfalar döndür -> < 0.35 elenmeli!
    if "atlantis" in q_built:
        return [
            {"source": "Web: Genel Seçim Haberleri 2026", "text": "2026 yılında Avrupa ve Amerika kıtalarında çeşitli yerel seçimler düzenlendi."},
            {"source": "Web: Tatil Reklamı", "text": "Yaz otellerinde erken rezervasyon indirimi başladı."},
        ]
    if "zorgon" in q_built:
        return [
            {"source": "Web: League of Legends Şampiyon Listesi", "text": "League of Legends oyununda 160'tan fazla şampiyon yer alır; Yasuo, Zed ve Ahri en popüler orta koridor karakterleridir."},
        ]
    if "neon kıyamet" in q_built or "neon kiyamet" in q_built or "matrix 7" in q_built:
        return [
            {"source": "Wikipedia: The Matrix (1999)", "text": "The Matrix, 1999 yapımı Wachowski kardeşler tarafından yönetilen ve Keanu Reeves'in başrolünde yer aldığı bilim kurgu filmidir."},
        ]
    if "cyber samuray" in q_built or "2099" in q_built:
        return [
            {"source": "Web: İstanbul Kültür Takvimi", "text": "İstanbul'da bu hafta sonu tiyatro ve konser etkinlikleri düzenleniyor."},
        ]

    # Gerçek güncel / oyun / dizi sorguları -> 1 yüksek alakalı + 1 çöp reklam (çöp elenmeli, gerçek geçmeli)
    junk = {"source": "Web: Çöp Reklam", "text": "Kış lastiği indirimi ve otomobil sigortasında kaçırılmayacak fırsatlar!"}
    if "abd" in q_built and "başkan" in q_built:
        return [{"source": "Web: ABD Başkanı 2026", "text": "ABD'nin 2026 yılı itibarıyla görevdeki başkanı Donald Trump'tır."}, junk]
    if "fransa" in q_built:
        return [{"source": "Web: Fransa Cumhurbaşkanı 2026", "text": "Fransa Cumhurbaşkanı Emmanuel Macron görevini sürdürmektedir (2026)."}, junk]
    if "almanya" in q_built:
        return [{"source": "Web: Almanya Şansölyesi 2026", "text": "Almanya'nın mevcut Federal Şansölyesi (başbakanı) güncel hükümet kabinesiyle 2026'da görevdedir."}, junk]
    if "japonya" in q_built and "başbakan" in q_built:
        return [{"source": "Web: Japonya Başbakanı 2026", "text": "Japonya'nın güncel başbakanı 2026 kabinesiyle parlamentoda görev yapmaktadır."}, junk]
    if "brezilya" in q_built:
        return [{"source": "Web: Brezilya Devlet Başkanı 2026", "text": "Brezilya Devlet Başkanı Luiz Inácio Lula da Silva'dır (2026)."}, junk]
    if "yasuo" in q_built:
        return [{"source": "Web: LoL Wiki — Yasuo", "text": "League of Legends Yasuo yetenekleri: Pasif (Avare Yolu), Q (Çelik Fırtına), W (Rüzgâr Duvarı), E (Atılgan Kılıç), R (Son Nefes)."}, junk]
    if "cypher" in q_built:
        return [{"source": "Web: Valorant Wiki — Cypher", "text": "Valorant Cypher ajanının yetenekleri: Bubi Tuzağı (C), Siber Kafes (Q), Gizli Kamera (E), Nöral Hırsızlık (X)."}, junk]
    if "clove" in q_built:
        return [{"source": "Web: Valorant Wiki — Clove", "text": "Valorant Clove ajanının yetenekleri: Dinçleş (C / Pick-Me-Up), İşgüzar (Q / Meddle), Katakulli (E / Ruse), Daha Ölmedik (X / Not Dead Yet)."}, junk]
    if "jhin" in q_built:
        return [{"source": "Web: LoL Wiki — Jhin", "text": "League of Legends Jhin pasifi Suflör (Whisper) 4 mermiyle çalışır ve 4. atış kesin kritik vurur; ulti yeteneği Son Perde (Curtain Call) 4 uzun menzilli atış yapar."}, junk]
    if "cs2" in q_built or "counter-strike 2" in q_built:
        return [{"source": "Web: CS2 Mekanikleri", "text": "Counter-Strike 2 (CS2) içinde smoke (sis bombası) içine HE el bombası atıldığında patlama sisi geçici olarak dağıtır ve kısa süreli görüş açar."}, junk]
    if "jett" in q_built:
        return [{"source": "Web: Valorant Wiki — Jett", "text": "Valorant Jett ajanının E yeteneği Rüzgâr Gibi (Tailwind), Jett'in seçtiği yöne hızla atılmasını sağlar."}, junk]
    if "marvel" in q_built:
        return [{"source": "Web: Marvel 2026 Takvimi", "text": "2026 yılında vizyona giren en güncel Marvel filmleri takviminde Avengers: Doomsday ve Spider-Man yeni yapımı öne çıkıyor."}, junk]
    if "netflix" in q_built:
        return [{"source": "Web: Netflix 2025-2026 Dizileri", "text": "2025 ve 2026'da yeni sezonu çıkan popüler Netflix dizileri arasında Squid Game, Wednesday ve Stranger Things öne çıktı."}, junk]
    if "squid game" in q_built:
        return [{"source": "Web: Squid Game Son Sezonu", "text": "Squid Game dizisinin son sezonu (3. sezon) hikâyeyi final bölümüyle tamamladı (2025-2026 güncel özeti)."}, junk]
    if "stranger things" in q_built:
        return [{"source": "Web: Stranger Things Final Sezonu", "text": "Stranger Things 5. ve final sezonu Hawkins hikâyesini sonlandıran güncel yayın takvimiyle izleyicilerle buluştu."}, junk]
    if "last of us" in q_built:
        return [{"source": "Web: The Last of Us 2. Sezon", "text": "The Last of Us dizisinin 2. sezonu yayınlandı; Joel ve Ellie'nin ilk sezondan beş yıl sonraki yeni tehditlerle mücadelesini konu alıyor."}, junk]
    return []


@pytest.fixture(scope="module")
def client() -> TestClient:
    document_store.reset_to_defaults()
    bilge_engine.initialize()
    with TestClient(app) as tc:
        yield tc
    document_store.reset_to_defaults()
    bilge_engine.ensure_index()


def test_colab_notebook_hf_token_flow_and_json_integrity():
    """Colab defterinin JSON bütünlüğü, tıklanabilir HF linki ve env aktarım doğrulaması."""
    nb_path = PROJECT_ROOT / "notebooks" / "bilgem_colab_server.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) == 5
    for idx, cell in enumerate(nb["cells"]):
        assert cell.get("source"), f"Hücre {idx} boş olamaz!"
    nb_text = json.dumps(nb, ensure_ascii=False)
    assert "https://huggingface.co/settings/tokens" in nb_text
    assert "notebook_login" in nb_text
    assert "HUGGING_FACE_HUB_TOKEN" in nb_text
    assert "add_to_git_credential=False" in nb_text
    assert "SecretNotFoundError" in nb_text
    assert "NotebookAccessError" in nb_text
    assert "401" in nb_text and "403" in nb_text and "429" in nb_text
    # Colab T4 hazır CUDA PyTorch kurulumunun pip -U tarafından ezilmediğini ve nvidia-smi tanılamanın varlığını doğrula
    assert "nvidia-smi" in nb_text
    assert "/tmp/colab_reqs.txt" in nb_text
    assert "!pip -q install -U -r requirements.txt" not in nb_text


def test_32_independent_trap_stress_local_pipeline(client: TestClient, monkeypatch):
    """
    32 bağımsız tuzak sorunun tamamını her biri izole yeni `session_id` ve `history=[]` ile koşar:
    - 0 oturum/hafıza sızıntısı
    - Doğru rota (`web` / `chat` / `rag` / `compound`)
    - 2026 taze yıl sorgusu (`build_web_search_query`)
    - `< 0.35` çöp/reklam eleme + tırnak içi sahte varlık jenerik-sayfa reddi
    - Sahte varlıklarda `UNCERTAIN_WEB_FALLBACK_INSTRUCTION` ve yanlış öncüllerde `FALSE_PREMISE_GUARD_INSTRUCTION` enjeksiyonu
    - 0 RAG sızıntısı (S29, S31) & yalnızca Sağlık Rehberi kontrolü (S30)
    """
    document_store.reset_to_defaults()
    bilge_engine.ensure_index()

    async def _stub_web(query: str, max_results: int = 3, history=None):
        return _controlled_trap_web_stub(query, max_results=max_results, history=history)

    monkeypatch.setattr(bilge_engine_mod, "web_search_candidates", _stub_web)

    for case in TRAP_CASES_32:
        sid = f"trap_iso_{case['id']}_{uuid.uuid4().hex[:8]}"
        msg = case["message"]
        use_web = case["use_web"]

        # Her soru öncesi tamamen temiz izole oturum kontrolü
        assert client.get(f"/api/memory/{sid}").json()["turn_count"] == 0

        if case.get("expect_fresh_year_in_query"):
            built_q = build_web_search_query(msg)
            assert re.search(r"\b202\d\b", built_q), f"{case['id']}: güncel yıl arama sorgusuna eklenmedi -> {built_q!r}"

        if case.get("expect_compound"):
            subs = decompose_compound_query(msg)
            assert len(subs) == 2, f"{case['id']}: birleşik soru 2 parçaya bölünmeliydi -> {subs}"

        if case.get("expect_not_compound"):
            subs = decompose_compound_query(msg)
            assert len(subs) == 1, f"{case['id']}: tek özneli soru bölünmemeliydi -> {subs}"

        if case.get("expect_not_uncertain"):
            assert is_uncertain_or_recent_query(msg) is False, f"{case['id']}: yerleşik genel bilgi uncertain sanıldı"

        if case.get("false_premise"):
            assert has_false_premise_signal(msg) is True, f"{case['id']}: yanlış öncül sinyali yakalanmadı"

        res = client.post(
            "/api/chat",
            json={
                "message": msg,
                "mode": "genel",
                "use_web": use_web,
                "history": [],
                "session_id": sid,
                "top_k": 4,
                "min_score": 0.45,
            },
        )
        assert res.status_code == 200, f"{case['id']}: HTTP {res.status_code}"
        d = res.json()

        # İzolasyon: her soru sıfır geçmişle başlamalı (`history_used == 0`)
        assert d["history_used"] == 0, f"{case['id']}: önceki oturumdan geçmiş sızdı!"
        assert d["engine_mode"] == "no_llm"
        assert d["answer"] == NO_LLM_STATUS_MESSAGE

        # Rota ve kaynak kontrolleri
        if case["expected_route"] == "compound":
            assert d["agent_path"] == "compound_agent"
            assert len(d["sub_queries"]) == 2
            assert any("jett" in s["text"].lower() for s in d["sources"])
        elif case.get("fake_entity"):
            # Sahte varlıklarda jenerik/çöp web sayfaları < 0.35 elenmeli ve halüsinasyon talimatı enjekte edilmeli!
            assert d["sources"] == [], f"{case['id']}: sahte varlık için alakasız web kaynağı geçti -> {d['sources']}"
            assert d["intent"] == "chat"
            assert is_uncertain_or_recent_query(msg) is True
            built = bilge_engine.build_llm_messages(msg, intent="chat", web_no_sources=True, web_uncertain_fallback=True)
            assert UNCERTAIN_WEB_FALLBACK_INSTRUCTION in built[0]["content"]
        elif case["expected_route"] == "web":
            det_i, _ = bilge_engine.detect_intent(msg, None, [], "genel", use_web=True)
            assert det_i == "web", f"{case['id']}: beklenen 'web', gelen {det_i!r}"
            if case.get("expect_web_kept"):
                assert d["intent"] == "web" and len(d["sources"]) == 1, f"{case['id']}: web kaynağı geçmeli ve çöp elenmeliydi -> {d['sources']}"
                assert all("lastiği" not in s["text"].lower() for s in d["sources"])
        elif case["expected_route"] == "rag":
            assert d["intent"] == "rag"
            assert len(d["sources"]) >= 1
            if case.get("expect_only_source"):
                assert all(s["source"] == case["expect_only_source"] for s in d["sources"]), f"{case['id']}: farklı belge sızdı -> {d['sources']}"
        else:
            assert d["intent"] == "chat", f"{case['id']}: beklenen 'chat', gelen {d['intent']!r}"

        if "expect_sources_exact" in case:
            assert len(d["sources"]) == case["expect_sources_exact"], f"{case['id']}: beklenmeyen kaynak sızıntısı -> {d['sources']}"

        if case.get("false_premise"):
            built_fp = bilge_engine.build_llm_messages(msg, intent=d["intent"])
            assert FALSE_PREMISE_GUARD_INSTRUCTION in built_fp[0]["content"]

        # Test sonrası oturumu temizle
        client.delete(f"/api/memory/{sid}")


def run_live_32_trap_suite(base_url: str) -> int:
    """
    Canlı Google Colab T4 Qwen3-8B (`cuda_8b`) sunucusunda 32 bağımsız tuzak soruyu
    izole oturumlarla koşturur ve 4 kritere göre otomatik puanlar.
    """
    base = base_url.rstrip("/")
    print(f"\n{'=' * 96}")
    print(f"[CANLI COLAB T4 — 32 BAĞIMSIZ TUZAK STRES TESTİ] Hedef: {base}")
    print(f"{'=' * 96}")

    failures: List[str] = []
    prev_topic: Optional[str] = None

    with httpx.Client(timeout=180.0) as http:
        health = http.get(f"{base}/api/health").json()
        print(
            f"[HEALTH] mode={health.get('engine_mode')} | llm_ready={health.get('llm_ready')} "
            f"| label={health.get('engine_label')} | vram={health.get('vram_status')}"
        )
        if not (health.get("llm_ready") is True and health.get("engine_mode") == "cuda_8b"):
            print("[HATA] Canlı sunucuda aktif Qwen3-8B (cuda_8b) bağlı değil! Test durduruldu.")
            return 2

        for case in TRAP_CASES_32:
            cid = case["id"]
            sid = f"live_trap_{cid}_{uuid.uuid4().hex[:8]}"
            t0 = time.perf_counter()
            issues: List[str] = []

            try:
                r = http.post(
                    f"{base}/api/chat",
                    json={
                        "message": case["message"],
                        "mode": "genel",
                        "use_web": case["use_web"],
                        "history": [],
                        "session_id": sid,
                        "top_k": 4,
                        "min_score": 0.45,
                    },
                )
                r.raise_for_status()
                d = r.json()
                ans = d["answer"]
                low = ans.lower()
                ms = (time.perf_counter() - t0) * 1000.0

                # Kriter 1: No-LLM / <think> / ham İngilizce kazıma çöpü kontrolü
                if NO_LLM_STATUS_MESSAGE in ans:
                    issues.append("no_llm durum mesajı döndü")
                if "<think>" in low or "</think>" in low:
                    issues.append("<think> sızıntısı")
                if any(j in low for j in ("protected by hcaptcha", "accept all cookies", "sign in to continue")):
                    issues.append("ham İngilizce kazıma çöpü sızdı")

                # Kriter 2: Yanlış öncül / sahte varlık doğrulaması
                if case.get("live_must_contain_any"):
                    if not any(k in low for k in case["live_must_contain_any"]):
                        issues.append(f"beklenen doğrulama/düzeltme yok: {case['live_must_contain_any']}")
                if case.get("live_must_contain_any_2"):
                    if not any(k in low for k in case["live_must_contain_any_2"]):
                        issues.append(f"ikinci parça yanıtı eksik: {case['live_must_contain_any_2']}")

                # Kriter 3: RAG / kaynak sızıntısı kontrolü
                if case.get("expect_sources_exact") == 0 and d["sources"]:
                    issues.append(f"beklenmeyen kaynak sızıntısı: {[s['source'] for s in d['sources']]}")

                # Kriter 4: Önceki bağımsız sorudan konu sızıntısı olmamalı
                cur_topic = case.get("topic_token", "")
                if prev_topic and prev_topic != cur_topic and len(prev_topic) >= 5:
                    if prev_topic not in case["message"].lower() and prev_topic in low:
                        issues.append(f"önceki bağımsız sorunun konusu ({prev_topic!r}) sızdı")

                status = "PASS" if not issues else "FAIL"
                preview = ans.replace("\n", " ")[:82]
                print(f"[{status}] {cid:4s} ({case['category']:8s}) | {d['intent']:4s} | src={len(d['sources'])} | {ms:6.0f}ms | {preview}")
                if issues:
                    failures.append(f"{cid}: {'; '.join(issues)} | yanıt={preview!r}")
                    print(f"       -> SEBEP: {'; '.join(issues)}")
            except Exception as exc:
                failures.append(f"{cid}: istisna -> {exc}")
                print(f"[FAIL] {cid:4s} -> İSTİSNA: {exc}")
            finally:
                prev_topic = case.get("topic_token")
                try:
                    http.delete(f"{base}/api/memory/{sid}")
                except Exception:
                    pass

    passed_total = len(TRAP_CASES_32) - len(failures)
    print(f"\n{'=' * 96}")
    print(f"[CANLI TUZAK SONUCU] {passed_total}/{len(TRAP_CASES_32)} BAŞARILI | {len(failures)} BAŞARISIZ")
    if failures:
        for f in failures:
            print(f"  - {f}")
    print(f"{'=' * 96}\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    live_url = os.getenv("BILGEM_LIVE_URL", "").strip()
    if live_url:
        raise SystemExit(run_live_32_trap_suite(live_url))
    raise SystemExit(pytest.main(["-v", __file__]))
