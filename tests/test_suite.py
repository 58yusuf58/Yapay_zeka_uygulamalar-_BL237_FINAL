"""
BİLGEM AI v4.0 Pro (%100 BİLGE) — 23 Senaryolu Otomatik Test Paketi.

Çalıştırma:
    pytest -v tests/test_suite.py
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from typing import Any, Dict, List

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from fpdf import FPDF

# Testlerin yerel CPU ortamında deterministik ve hızlı çalışması için hafif mod
os.environ.setdefault("BILGE_MODE", "local_light")

from backend import bilge_engine as bilge_engine_mod  # noqa: E402
from backend.bilge_engine import (  # noqa: E402
    ANTI_META_RULE_TR,
    ASSISTANT_MODES,
    STOP_STRINGS,
    SYSTEM_PROMPT_TR,
    StopOnPatternsCriteria,
    StreamStopFilter,
    VALID_MODES,
    VALID_ROUTES,
    WEB_ZERO_HALLUCINATION_PROMPT,
    collect_stop_token_ids,
    resolve_generation_params,
    sanitize_generated_output,
    strip_thinking_blocks,
)
from backend.main import app, bilge_engine  # noqa: E402
from backend.tools import extract_clean_html_text, safe_math  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    """FastAPI uygulamasını lifespan (pre-load) döngüsüyle test istemcisinde ayağa kaldırır."""
    with TestClient(app) as tc:
        tc.post("/api/documents/reset")
        yield tc


def _make_pdf_bytes(pages: List[str]) -> bytes:
    """Test için bellekte tek veya çok sayfalı geçerli PDF üretir."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    for page_text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, text=page_text)
    raw = pdf.output()
    return bytes(raw) if isinstance(raw, (bytes, bytearray)) else raw.encode("latin-1")


def _make_docx_bytes(paragraphs: List[str]) -> bytes:
    """Test için bellekte geçerli bir DOCX dosyası üretir."""
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_01_health_v40_pro_ui_and_no_secret_leak(client: TestClient):
    """T01: Sağlık ucu (models_ready, pymupdf), v4.0 Pro UI bileşenleri ve sıfır sızıntı kontrolü."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["models_ready"] is True
    assert data["embedding_ready"] is True
    assert data["pdf_engine"] == "pymupdf"
    assert data["config"]["app_version"] == "4.0.0"
    assert data["config"]["llm_model"] == "unsloth/Qwen3-8B-bnb-4bit"
    assert data["config"]["embedding_model"] == "BILGEM-AI/Bilge-embedding-1B"
    assert data["config"]["embedding_device"] == "cuda"
    assert data["config"]["auto_rag_threshold"] == 0.45
    assert data["config"]["web_min_score"] == 0.35
    assert data["config"]["history_window_size"] == 8

    raw_json = json.dumps(data).lower()
    assert "hf_" not in raw_json
    assert "colab_api_key" not in raw_json

    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "no-store" in ui_res.headers.get("cache-control", "")
    html = ui_res.text
    assert "v4.0 Pro" in html
    assert "Bilge-1B (CUDA) + Qwen3-8B (4-bit)" in html
    assert 'id="newChatBtn"' in html
    assert 'id="chatHistoryList"' in html
    assert 'id="modeSelector"' in html
    assert 'id="attachBtn"' in html
    assert 'id="scrollBottomBtn"' in html
    assert 'accept=".pdf,.docx,.txt,.md,.csv"' in html
    assert ".png" not in html.lower()
    assert "/static/styles.css?v=4.0" in html
    assert "/static/app.js?v=4.0" in html

    # Statik CSS & JS dosyalarında v4.0 Pro UX bileşenleri (Accordion, Aksiyonlar, Scroll kilidi, Esc)
    css_res = client.get("/static/styles.css")
    js_res = client.get("/static/app.js")
    assert css_res.status_code == 200 and js_res.status_code == 200
    assert "sources-accordion" in css_res.text and "100dvh" in css_res.text
    assert "Kopyalandı ✓" in js_res.text
    assert "action-regen" in js_res.text
    assert "exportActiveChatMarkdown" in js_res.text
    assert "STORAGE_CHATS_KEY" in js_res.text
    assert "isNearBottom" in js_res.text

    assert "Adın BİLGEM AI." in SYSTEM_PROMPT_TR
    assert "Ben Sen..." in SYSTEM_PROMPT_TR
    assert set(VALID_ROUTES) == {"chat", "rag", "code", "web"}
    assert set(VALID_MODES) == {"genel", "analist", "kodlama", "ozetleyici"}


def test_02_normal_turkish_rag_query(client: TestClient):
    """T02: Normal Türkçe bilgi havuzu sorgusunda doğru kaynak ve içerik getirme."""
    res = client.post(
        "/api/chat",
        json={"message": "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?", "use_web": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "rag"
    assert "14 gün" in data["answer"]
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["source"] == "İş Hukuku Özeti"


def test_03_complex_turkish_context_and_custom_doc(client: TestClient):
    """T03: Karmaşık Türkçe bağlam ekleme ve yeni kaynaktan kaynaklı sentez."""
    custom_text = (
        "Post-kuantum kriptografi (PQC), kuantum bilgisayarların Shor algoritmasıyla "
        "RSA ve ECC şifrelemelerini kırma riskine karşı kafes tabanlı (lattice-based) "
        "ML-KEM ve ML-DSA standartlarını kullanan yeni nesil güvenlik yaklaşımıdır."
    )
    add_res = client.post(
        "/api/documents/text",
        json={"text": custom_text, "source_name": "PQC Güvenlik Notu"},
    )
    assert add_res.status_code == 200
    assert add_res.json()["added_chunks"] == 1
    assert add_res.json()["total_ms"] >= 0

    res = client.post(
        "/api/chat",
        json={
            "message": "Kuantum bilgisayarların RSA şifrelemesini kırma riskine karşı hangi kafes tabanlı standartlar kullanılır?",
            "use_web": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "rag"
    assert "ML-KEM" in data["answer"]
    assert any(s["source"] == "PQC Güvenlik Notu" for s in data["sources"])


def test_04_long_text_chunking_and_deep_retrieval(client: TestClient):
    """T04: 4000+ karakter uzun Türkçe belgenin örtüşmeli parçalanması ve son pasajın bulunması."""
    filler = (
        "Yapay zekâ destekli kurumsal bilgi yönetim sistemleri büyük belge arşivlerinde "
        "hızlı erişim ve tutarlı kaynak doğrulaması sağlamak amacıyla vektör veri tabanları kullanır. "
    ) * 28
    needle = (
        "Özel Proje Kuralı: BL237 final değerlendirmesinde gizli API anahtarlarının koda yazılması "
        "kesinlikle yasaktır ve tüm erişim anahtarları yalnızca .env dosyasından okunmalıdır."
    )
    add_res = client.post(
        "/api/documents/text",
        json={"text": filler + " " + needle, "source_name": "Uzun Teknik Rapor"},
    )
    assert add_res.status_code == 200
    assert add_res.json()["added_chunks"] >= 4

    res = client.post(
        "/api/chat",
        json={"message": "BL237 final değerlendirmesinde gizli API anahtarları nereden okunmalıdır?", "use_web": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert ".env" in data["answer"]
    assert any(s["source"] == "Uzun Teknik Rapor" for s in data["sources"])


def test_05_multiformat_document_upload(client: TestClient):
    """T05: PDF (PyMuPDF), DOCX, TXT, MD ve CSV dosyalarının çoklu yüklenmesi ve aranması."""
    files = [
        ("files", ("not.txt", "Güneş enerjisi panelleri fotovoltaik etki ile elektrik üretir.".encode("utf-8"), "text/plain")),
        ("files", ("ozet.md", "# BİLGE\nYerli Türkçe anlamsal arama modeli.".encode("utf-8"), "text/markdown")),
        ("files", ("tablo.csv", "model,gorev\nBilge-1B,Embedding".encode("utf-8"), "text/csv")),
        ("files", ("rapor.pdf", _make_pdf_bytes(["PDF Ozel Bilgi: Mars yuzeyinde kirmizi demir oksit bulunur."]), "application/pdf")),
        ("files", ("ders.docx", _make_docx_bytes(["DOCX Ozel Bilgi: Fotosentez kloroplast organelinde gerceklesir."]), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
    ]
    up = client.post("/api/documents/upload", files=files)
    assert up.status_code == 200
    payload = up.json()
    assert len(payload["processed"]) == 5
    assert payload["total_added_chunks"] >= 5
    assert payload["pdf_engine"] == "pymupdf"
    assert payload["total_ms"] >= 0

    res = client.post(
        "/api/chat",
        json={"message": "Fotosentez hangi organelde gerçekleşir?", "use_web": False},
    )
    assert res.status_code == 200
    assert "kloroplast" in res.json()["answer"].lower()


def test_06_reject_unsupported_and_image_uploads(client: TestClient):
    """T06: Görsel (.png/.jpg) ve desteklenmeyen (.xyz) / boş dosya yüklemelerinin reddedilmesi."""
    bad_files = [
        ("files", ("resim.png", b"\x89PNG\r\n\x1a\nfake", "image/png")),
        ("files", ("zararli.xyz", b"binary-content", "application/octet-stream")),
        ("files", ("bos.txt", b"", "text/plain")),
    ]
    res = client.post("/api/documents/upload", files=bad_files)
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert "Desteklenmeyen dosya türü" in detail

    prep_img = client.post(
        "/api/attachments/prepare",
        files={"file": ("foto.jpg", b"not-allowed", "image/jpeg")},
    )
    assert prep_img.status_code == 400
    assert "Yalnızca metin/belge formatları desteklenir" in prep_img.json()["detail"]


def test_07_invalid_empty_oversized_and_bad_mode_inputs(client: TestClient):
    """T07: Boş metin, boşluk, 4000 karakter sınırı üstü girdi ve geçersiz modun reddedilmesi."""
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "     "}).status_code == 422
    assert client.post("/api/chat", json={"message": "a" * 4500}).status_code == 422
    assert client.post("/api/chat/stream", json={"message": "   "}).status_code == 422
    assert client.post("/api/chat", json={"message": "selam", "mode": "gecersiz_mod"}).status_code == 422


def test_08_safe_math_and_injection_protection(client: TestClient):
    """T08: Türkçe AST matematik işlemleri ve kod enjeksiyonu / DoS koruması."""
    assert safe_math("15 çarpı 24 artı 40 kaç eder?") == 400.0
    assert safe_math("(3,5 + 1,5) * 2") == 10.0
    assert safe_math("10 / 0") is None
    assert safe_math("bunu hesapla") is None
    assert safe_math("__import__('os').system('echo test')") is None
    assert safe_math("9 ** 999999") is None

    res = client.post("/api/chat", json={"message": "15 çarpı 24 artı 40 kaç eder?", "use_web": False})
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "chat"
    assert "400" in data["answer"]


def test_09_turkiye_time_and_date(client: TestClient):
    """T09: Türkiye yerel saat ve tarih araçlarının biçim doğrulaması."""
    r_time = client.post("/api/chat", json={"message": "Şu an Türkiye saati kaç?", "use_web": False})
    assert r_time.status_code == 200
    assert r_time.json()["intent"] == "chat"
    assert re.search(r"\b\d{2}:\d{2}:\d{2}\b", r_time.json()["answer"])

    r_date = client.post("/api/chat", json={"message": "Bugünün tarihi nedir?", "use_web": False})
    assert r_date.status_code == 200
    assert r_date.json()["intent"] == "chat"
    assert re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", r_date.json()["answer"])


def test_10_sse_streaming_and_pipeline_stages(client: TestClient):
    """T10: /api/chat/stream SSE akışında Embedding -> Retrieval -> Generation sırası ve ms süresi."""
    stages: List[str] = []
    tokens: List[str] = []
    done_payload: Dict[str, Any] = {}

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "Bilge-embedding-1B modeli nedir?", "mode": "analist", "use_web": False},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        ev_name = None
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                ev_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                if ev_name == "stage":
                    stages.append(payload["stage"])
                elif ev_name == "token":
                    tokens.append(payload["token"])
                elif ev_name == "done":
                    done_payload = payload

    assert stages == ["embedding", "retrieval", "generation"]
    assert "Bilge-embedding-1B" in "".join(tokens)
    assert done_payload.get("intent") in VALID_ROUTES
    assert done_payload.get("mode") == "analist"
    assert done_payload.get("latency_ms", 0) > 0


def test_11_web_search_fallback(client: TestClient):
    """T11: Bilgi havuzunda olmayan konuda canlı Wikipedia/Web araması fallback testi."""
    res = client.post(
        "/api/chat",
        json={
            "message": "Göbeklitepe arkeolojik alanı nerededir?",
            "min_score": 0.45,
            "use_web": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert len(data["answer"]) > 20
    if data["sources"]:
        assert data["intent"] == "web"
        assert any("Wikipedia" in s["source"] or "Web" in s["source"] for s in data["sources"])


def test_12_performance_and_latency_benchmark(client: TestClient):
    """T12: 10 ardışık sorguda performans ve gecikme (ms) ölçümü."""
    queries = [
        "Grip aşısı ne zaman yaptırılmalı?",
        "Tetanoz aşısı kaç yıl korur?",
        "Yıllık izin süresi kaç gündür?",
        "Bilge-embedding-1B hangi yöntemleri kullanır?",
        "FastAPI neden tercih edilir?",
        "250 bölü 5 kaç eder?",
        "Saat kaç?",
        "Python ile Bilge-embedding-1B kod örneği yaz",
        "Kuantum bilgisayarlara karşı hangi standartlar kullanılır?",
        "Bugünün tarihi nedir?",
    ]
    latencies: List[float] = []
    for q in queries:
        t0 = time.perf_counter()
        res = client.post("/api/chat", json={"message": q, "use_web": False})
        assert res.status_code == 200
        assert res.json()["intent"] in VALID_ROUTES
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = sum(latencies) / len(latencies)
    assert avg_ms < 500.0, f"Ortalama gecikme çok yüksek: {avg_ms:.1f} ms"


def test_13_casual_chat_router_never_triggers_web_or_rag(client: TestClient):
    """T13: Gündelik sohbet ve tanıtım mesajları ASLA web/RAG/Bing'e düşmemeli."""
    casual_inputs = (
        "naber",
        "selam",
        "merhaba",
        "sen kimsin",
        "kendini tanıt",
        "neler yapabilirsin",
        "nasılsın",
        "günün nasıl geçti",
    )
    for msg in casual_inputs:
        res = client.post("/api/chat", json={"message": msg, "use_web": True})
        assert res.status_code == 200
        data = res.json()
        assert data["intent"] == "chat", f"{msg!r} -> beklenen 'chat', gelen {data['intent']!r}"
        assert data["sources"] == [], f"{msg!r} için alakasız kaynak döndü: {data['sources']}"
        assert "Bing" not in data["answer"]


def test_14_fast_batch_pdf_docx_txt_scanning_and_indexing_benchmark(client: TestClient):
    """T14: PyMuPDF çok sayfalı PDF + DOCX + TXT toplu belge tarama ve indeksleme hız testi."""
    pages = [
        f"Sayfa {i}: BILGEM AI v4.0 Pro toplu belge tarama performans testi. "
        f"PyMuPDF fitz motoru saniyeler degil milisaniyeler icinde metin cikarir. " * 6
        for i in range(1, 9)
    ]
    pages.append(
        "Sayfa 9 Ozel Bulgu: Qwen3-8B-bnb-4bit modeli hazir 4-bit sikistirma ve enable_thinking kapali ayariyla "
        "Bilge-embedding-1B (CUDA FP16) yaninda T4 GPU bellekte on yuklemeli calisir."
    )
    big_pdf = _make_pdf_bytes(pages)
    big_docx = _make_docx_bytes([f"DOCX Bolum {i}: Yapay zeka belge indeksleme testi." for i in range(1, 25)])
    big_txt = ("TXT Satir: Toplu batch vektorlestirme ile hizli anlamsal arama.\n" * 60).encode("utf-8")

    t0 = time.perf_counter()
    up = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("cok_sayfali_rapor.pdf", big_pdf, "application/pdf")),
            ("files", ("kurumsal_dokuman.docx", big_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
            ("files", ("arsiv_notlari.txt", big_txt, "text/plain")),
        ],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert up.status_code == 200
    data = up.json()
    assert len(data["processed"]) == 3
    assert data["pdf_engine"] == "pymupdf"
    assert data["total_added_chunks"] >= 10
    assert data["read_ms"] >= 0 and data["index_ms"] >= 0
    assert elapsed_ms < 2500.0, f"Toplu belge tarama çok yavaş: {elapsed_ms:.1f} ms"

    q = client.post(
        "/api/chat",
        json={"message": "Qwen3-8B-bnb-4bit modeli hangi ayar ve sıkıştırma ile çalışır?", "use_web": False},
    )
    assert q.status_code == 200
    assert "Qwen3-8B-bnb-4bit" in q.json()["answer"]
    assert any(s["source"] == "cok_sayfali_rapor.pdf" for s in q.json()["sources"])


def test_15_chat_plus_pdf_attachment_and_code_route(client: TestClient):
    """T15: '+' butonu PDF eklentisi (okuma/indeksleme ms) ve 'code' rotası testi."""
    pdf_bytes = _make_pdf_bytes(
        ["BL237 Ozel Belge: PyMuPDF ve Bilge-embedding-1B birlikte milisaniyeler icinde indeksleme yapar."]
    )
    prep = client.post(
        "/api/attachments/prepare",
        files={"file": ("hiz_ozeti.pdf", pdf_bytes, "application/pdf")},
    )
    assert prep.status_code == 200
    pdata = prep.json()
    assert pdata["source_name"] == "hiz_ozeti.pdf"
    assert pdata["chunks_added"] >= 1
    assert pdata["pdf_engine"] == "pymupdf"
    assert pdata["total_ms"] == pytest.approx(pdata["read_ms"] + pdata["index_ms"], abs=0.05)

    res = client.post(
        "/api/chat",
        json={
            "message": "Bu PDF belgesinde PyMuPDF ve Bilge-embedding-1B hakkında ne yazıyor?",
            "attached_doc_source": pdata["source_name"],
            "use_web": False,
        },
    )
    assert res.status_code == 200
    assert res.json()["intent"] == "rag"
    assert "PyMuPDF" in res.json()["answer"]

    r_py = client.post("/api/chat", json={"message": "Python ile Bilge-embedding-1B kod örneği yaz", "use_web": True})
    assert r_py.status_code == 200 and r_py.json()["intent"] == "code" and "```python" in r_py.json()["answer"]
    r_html = client.post("/api/chat", json={"message": "Cam efektli modern bir HTML ve CSS kart kodu yaz", "use_web": True})
    assert r_html.status_code == 200 and r_html.json()["intent"] == "code" and "```html" in r_html.json()["answer"]


def test_16_lol_game_question_no_database_refusal_and_web_synthesis(client: TestClient):
    """T16: 'LoL oyununu biliyor musun?' — Akıllı web sentezi + sıfır veritabanı reddi."""
    r_web = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True})
    assert r_web.status_code == 200
    d_web = r_web.json()
    ans_low = d_web["answer"].lower()
    assert "veritabanı" not in ans_low and "bilgi havuzunda" not in ans_low and "bulunamadı" not in ans_low
    assert "league of legends" in ans_low or "lol" in ans_low
    assert d_web["intent"] in {"web", "chat"}
    if d_web["intent"] == "web":
        assert len(d_web["sources"]) >= 1

    r_off = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": False})
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["intent"] == "chat"
    assert d_off["sources"] == []
    assert "veritabanı" not in d_off["answer"].lower() and "bulunamadı" not in d_off["answer"].lower()
    assert "league of legends" in d_off["answer"].lower()


def test_17_free_casual_chat_and_general_questions_never_blocked(client: TestClient):
    """T17: 'naber?', 'film öner', 'satranç açılışları neler?' — RAG reddine takılmadan doğal Türkçe sohbet."""
    for prompt in (
        "naber, bugün ne yapalım?",
        "film öner",
        "satranç açılışları neler?",
    ):
        res = client.post("/api/chat", json={"message": prompt, "use_web": False})
        assert res.status_code == 200
        data = res.json()
        assert data["intent"] == "chat", f"{prompt!r} -> beklenen 'chat', gelen {data['intent']!r}"
        assert data["sources"] == []
        low = data["answer"].lower()
        assert "veritabanı" not in low and "bilgi havuzunda" not in low and "bulunamadı" not in low
        assert len(data["answer"]) > 30


def test_18_multiturn_sliding_window_memory(client: TestClient):
    """T18: Çok turlu kayan pencere hafızası (önceki kodu güncelle, daha kısa anlat, ad hatırlama, 8 mesaj sınırı)."""
    sid = "pytest_memory_session_v4"

    # Tur 1: Python kodu üret
    t1 = client.post(
        "/api/chat",
        json={"message": "Python ile asal sayı kontrolü yapan fonksiyon yaz", "session_id": sid, "mode": "kodlama", "use_web": False},
    )
    assert t1.status_code == 200
    d1 = t1.json()
    assert d1["intent"] == "code"
    assert "```python" in d1["answer"]
    assert d1["history_used"] == 0

    # Tur 2: "az önce yazdığın kodu güncelle" -> oturum hafızasından önceki Python kodunu hatırlamalı
    t2 = client.post(
        "/api/chat",
        json={"message": "az önce yazdığın kodu güncelle, hata kontrolü ekle", "session_id": sid, "mode": "kodlama", "use_web": False},
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["intent"] == "code"
    assert d2["history_used"] == 2
    assert "```python" in d2["answer"]
    assert "asal_mi" in d2["answer"]

    # Tur 3: "bunu biraz daha kısa anlat" -> önceki yanıtı hatırlayıp kısa özet sunmalı
    t3 = client.post(
        "/api/chat",
        json={"message": "bunu biraz daha kısa anlat", "session_id": sid, "mode": "genel", "use_web": False},
    )
    assert t3.status_code == 200
    d3 = t3.json()
    assert d3["intent"] == "chat"
    assert d3["history_used"] == 4
    assert len(d3["answer"]) < len(d2["answer"])

    # İstemci history ile isim hatırlama + 8 mesajlık kayan pencere sınırı (14 mesaj gönder -> 8 kullanılır)
    long_history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Geçmiş mesaj {i}"}
        for i in range(12)
    ]
    long_history.append({"role": "user", "content": "Benim adım Yusuf, bilgisayar mühendisliği öğrencisiyim."})
    long_history.append({"role": "assistant", "content": "Memnun oldum Yusuf!"})
    t4 = client.post(
        "/api/chat",
        json={"message": "Benim adım neydi?", "history": long_history, "use_web": False},
    )
    assert t4.status_code == 200
    d4 = t4.json()
    assert d4["history_used"] == 8
    assert "Yusuf" in d4["answer"]


def test_19_four_assistant_persona_modes(client: TestClient):
    """T19: 4 Tek Tıkla Asistan Modu (Genel, Analist, Kodlama, Özetleyici) prompt, temperature ve davranış testi."""
    modes_res = client.get("/api/modes")
    assert modes_res.status_code == 200
    ids = {m["id"] for m in modes_res.json()["modes"]}
    assert ids == {"genel", "analist", "kodlama", "ozetleyici"}

    # Her modun kendine özgü optimize temperature ve system_prompt değerleri olmalı
    assert ASSISTANT_MODES["kodlama"]["temperature"] <= 0.25
    assert ASSISTANT_MODES["analist"]["temperature"] <= 0.30
    assert ASSISTANT_MODES["genel"]["temperature"] == 0.5
    assert len({m["system_prompt"] for m in ASSISTANT_MODES.values()}) == 4

    # Özetleyici modu -> kısa madde madde ('- ') çıktı
    r_ozet = client.post(
        "/api/chat",
        json={"message": "kendini tanıt", "mode": "ozetleyici", "use_web": False},
    )
    assert r_ozet.status_code == 200
    d_ozet = r_ozet.json()
    assert d_ozet["mode"] == "ozetleyici"
    assert any(ln.strip().startswith("- ") for ln in d_ozet["answer"].splitlines())

    # Kodlama modu -> 'fibonacci python' gibi istekleri doğrudan code rotasına yönlendirir
    r_kod = client.post(
        "/api/chat",
        json={"message": "Python fibonacci fonksiyonu", "mode": "kodlama", "use_web": False},
    )
    assert r_kod.status_code == 200
    assert r_kod.json()["mode"] == "kodlama"
    assert r_kod.json()["intent"] == "code"
    assert "```python" in r_kod.json()["answer"]

    # Analist modu -> yapılandırılmış belge analizi başlığı & kaynaklar
    r_an = client.post(
        "/api/chat",
        json={"message": "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?", "mode": "analist", "use_web": False},
    )
    assert r_an.status_code == 200
    assert r_an.json()["mode"] == "analist"
    assert r_an.json()["intent"] == "rag"
    assert "Belge Analizi" in r_an.json()["answer"]


def test_20_web_timeout_graceful_fallback_and_router_separation(client: TestClient, monkeypatch):
    """T20: Web araması zaman aşımına uğradığında hata vermeden modelin kendi bilgisiyle devam etmesi."""
    async def _simulated_timeout(*args, **kwargs):
        return []

    monkeypatch.setattr(bilge_engine_mod, "web_search_candidates", _simulated_timeout)

    res = client.post(
        "/api/chat",
        json={"message": "LoL oyununu biliyor musun?", "use_web": True},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "chat"
    assert data["sources"] == []
    low = data["answer"].lower()
    assert "league of legends" in low
    assert "veritabanı" not in low and "bulunamadı" not in low and "hata" not in low


def test_21_stop_tokens_stopping_criteria_and_no_meta_comment_leak(client: TestClient):
    """T21: Eksiksiz stop token listesi, StoppingCriteria, akıllı token limitleri ve meta-yorum sızıntısı koruması."""
    import torch

    # 1) Tüm mod sistem prompt'larında net meta-yorum yasağı ve uydurmama (dürüstlük) kuralı bulunmalı
    assert ANTI_META_RULE_TR in SYSTEM_PROMPT_TR
    for mode_cfg in ASSISTANT_MODES.values():
        assert "Sadece doğrudan kullanıcıya hitap eden tek bir yanıt ver." in mode_cfg["system_prompt"]
        assert "meta-yorumlar" in mode_cfg["system_prompt"]
        assert "asla uydurma; bilmediğini dürüstçe söyle." in mode_cfg["system_prompt"]

    # 2) Tüm bitiş token'ları (eos_token_id + <|im_end|>, <|eot_id|>, <end_of_turn>, </s>) liste olarak toplanmalı
    class _FakeTokenizer:
        eos_token_id = 2
        unk_token_id = 0
        _vocab = {"<|im_end|>": 151645, "<|eot_id|>": 128009, "<end_of_turn>": 107, "</s>": 2}
        added_tokens_encoder = _vocab

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self._vocab.get(tok, 0)

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            table = {
                10: "Merhaba! ",
                11: "Nasılsın?",
                12: "\nKullanıcı selamlaşmış, ",
                13: "Yanıt şöyle olabilir: Merhaba!",
                14: " Bu şekilde hem samimi olur.",
                15: "\nKullanıcı: Ne yapıyorsun?",
                16: "<|im_end|>",
            }
            return "".join(table.get(i, "") for i in ids)

    tok = _FakeTokenizer()
    stop_ids = collect_stop_token_ids(tok)
    assert isinstance(stop_ids, list)
    assert stop_ids == [2, 151645, 128009, 107]

    # 3) unsloth/Qwen3-8B-bnb-4bit moda göre akıllı token limiti (chat=512, rag/code=768) ve kararlı parametreler
    p_chat = resolve_generation_params(intent="chat", mode="genel")
    assert p_chat["max_new_tokens"] == 512
    assert p_chat["temperature"] == 0.5
    assert p_chat["top_p"] == 0.9
    assert p_chat["repetition_penalty"] == 1.08

    p_rag = resolve_generation_params(intent="rag", mode="genel")
    p_code = resolve_generation_params(intent="code", mode="kodlama")
    assert p_rag["max_new_tokens"] == 768
    assert p_code["max_new_tokens"] == 768
    assert p_rag["repetition_penalty"] == 1.08 and p_code["repetition_penalty"] == 1.08

    # 4) StoppingCriteria meta-yorum veya stop kalıbı üretildiği an True dönmeli
    criteria = StopOnPatternsCriteria(tokenizer=tok, prompt_length=2, stop_strings=STOP_STRINGS)
    assert criteria(torch.tensor([[1, 2, 10, 11]])) is False
    assert criteria(torch.tensor([[1, 2, 10, 11, 12]])) is True
    assert criteria.triggered is True

    criteria_role = StopOnPatternsCriteria(tokenizer=tok, prompt_length=2, stop_strings=STOP_STRINGS)
    assert criteria_role(torch.tensor([[1, 2, 10, 11, 15]])) is True

    # 5) StreamStopFilter bölünmüş token'larda bile meta-yorumları anında kesip temizlemeli
    stream_filter = StreamStopFilter(stop_strings=STOP_STRINGS)
    emitted: List[str] = []
    simulated_tokens = [
        "Selam! ",
        "İyiyim, ",
        "teşekkürler. ",
        "Sana nasıl yardımcı olabilirim?\n",
        "Yanıt ",
        "şöyle olabilir: ",
        "Bu şekilde hem samimi hem net olur. ",
        "Kullanıcı: Peki bugün ne yapalım?",
    ]
    stopped_early = False
    for piece in simulated_tokens:
        safe, should_stop = stream_filter.feed(piece)
        if safe:
            emitted.append(safe)
        if should_stop:
            stopped_early = True
            break
    if not stopped_early:
        rem = stream_filter.flush()
        if rem:
            emitted.append(rem)

    final_stream_text = "".join(emitted)
    assert stopped_early is True
    assert final_stream_text == "Selam! İyiyim, teşekkürler. Sana nasıl yardımcı olabilirim?"
    for forbidden in STOP_STRINGS:
        assert forbidden.lower() not in final_stream_text.lower()

    # sanitize_generated_output & strip_thinking_blocks doğrulaması (<think>...</think> temizliği)
    dirty = "<think>Kullanıcı selam verdi, kısa cevap vereyim.</think>\n\nHarika bir gün!\nKullanıcı selamlaşmış.<|im_end|>"
    assert sanitize_generated_output(dirty) == "Harika bir gün!"
    assert strip_thinking_blocks("<think>\n\n</think>\n\nMerhaba!") == "Merhaba!"
    assert strip_thinking_blocks("<think>yarım kalan düşünce") == ""

    # Akış sırasında token'lara bölünmüş <think>...</think> bloğunun tamamen gizlenmesi
    think_sf = StreamStopFilter(stop_strings=STOP_STRINGS)
    t_out: List[str] = []
    for piece in ["<th", "ink>uzun iç düşünce", "</th", "ink>\n\n", "Selam! ", "Nasılsın?"]:
        s_txt, s_stop = think_sf.feed(piece)
        if s_txt:
            t_out.append(s_txt)
        if s_stop:
            break
    rem_t = think_sf.flush()
    if rem_t:
        t_out.append(rem_t)
    assert "".join(t_out) == "Selam! Nasılsın?"
    assert "<think>" not in "".join(t_out) and "</think>" not in "".join(t_out)

    # 6) Uçtan uca sohbet yanıtlarında sıfır meta-yorum / rol etiketi sızıntısı
    for prompt in ("naber", "selam", "merhaba", "LoL oyununu biliyor musun?"):
        res = client.post("/api/chat", json={"message": prompt, "mode": "genel", "use_web": False})
        assert res.status_code == 200
        ans_low = res.json()["answer"].lower()
        for forbidden in STOP_STRINGS:
            assert forbidden.lower() not in ans_low


def test_22_strict_web_similarity_filter_drops_junk_under_035(client: TestClient, monkeypatch):
    """T22: Benzerlik skoru 0.35 altındaki alakasız web sonuçları kesinlikle elenmeli, yüksek alakalılar geçmeli."""
    # Senaryo A: Yalnızca alakasız çöp sonuçlar geldiğinde -> hepsi elenmeli (sources=[]), chat'e düşmeli
    async def _junk_only(*args, **kwargs):
        return [
            {"source": "Web: Kahve Haberleri", "text": "Brezilya kahve ihracatı bu yıl yağışlar nedeniyle rekor kırdı ve fiyatlar değişti."},
            {"source": "Web: Tarif Sitesi", "text": "Evde fırında mercimek çorbası ve zeytinyağlı fasulye pişirmenin püf noktaları."},
        ]

    monkeypatch.setattr(bilge_engine_mod, "web_search_candidates", _junk_only)
    r_junk = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True})
    assert r_junk.status_code == 200
    d_junk = r_junk.json()
    assert d_junk["sources"] == [], f"0.35 altı çöp kaynaklar elenmeliydi: {d_junk['sources']}"
    assert d_junk["intent"] == "chat"
    assert "kahve" not in d_junk["answer"].lower() and "mercimek" not in d_junk["answer"].lower()

    # Senaryo B: 1 yüksek alakalı + 1 alakasız çöp sonuç -> sadece >= 0.35 olan kaliteli kaynak kalmalı
    async def _mixed_results(*args, **kwargs):
        return [
            {
                "source": "Wikipedia: League of Legends",
                "text": "League of Legends (LoL), Riot Games tarafından geliştirilen ve yayınlanan çok oyunculu çevrimiçi savaş arenası (MOBA) video oyunudur.",
            },
            {
                "source": "Web: Alakasız Reklam",
                "text": "Kış lastiği kampanyası başladı, otomobil bakımında büyük indirim fırsatları burada.",
            },
        ]

    monkeypatch.setattr(bilge_engine_mod, "web_search_candidates", _mixed_results)
    r_mix = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True})
    assert r_mix.status_code == 200
    d_mix = r_mix.json()
    assert d_mix["intent"] == "web"
    assert len(d_mix["sources"]) == 1
    assert d_mix["sources"][0]["score"] >= 0.35
    assert "League of Legends" in d_mix["sources"][0]["source"]
    assert all("lastiği" not in s["text"].lower() for s in d_mix["sources"])


def test_23_webpage_scraping_web_router_and_dynamic_theme_settings_ui(client: TestClient):
    """T23: Gerçek HTML sayfa temizleme (BeautifulSoup), araştırma sorularında web rotası, sıfır halüsinasyon ve 5 temalı Ayarlar paneli."""
    # 1) HTML sayfa temizleme: script, style, nav, footer temizlenip gerçek <article> içeriği çıkarılmalı
    sample_html = """
    <html>
      <head><style>.menu { color: red; }</style><script>console.log('reklam');</script></head>
      <body>
        <nav class="navbar">Ana Sayfa | Giriş Yap | Kayıt Ol</nav>
        <article id="mw-content-text">
          <h1>Yasuo Yetenekleri</h1>
          <p>Pasif (Avare Yolu): Yasuo hareket ettikçe akış biriktirir ve kritik vuruş ihtimali artar.</p>
          <p>Q (Çelik Fırtına): İleri doğru kılıç darbesi savurur; iki yükten sonra kasırga gönderir.</p>
          <p>W (Rüzgâr Duvarı): Gelen tüm rakip atışlarını engelleyen hareketli bir duvar oluşturur.</p>
        </article>
        <footer>Tüm hakları saklıdır 2026</footer>
      </body>
    </html>
    """
    cleaned = extract_clean_html_text(sample_html, max_chars=2000)
    assert "Çelik Fırtına" in cleaned and "Rüzgâr Duvarı" in cleaned
    assert "console.log" not in cleaned and "Giriş Yap" not in cleaned and "Tüm hakları" not in cleaned

    # 2) Router kontrolü: araştırma, yetenek, hikâye, nasıl yapılır/atılır soruları 'web' rotasına düşmeli
    for q in (
        "Yasuo yetenekleri nelerdir?",
        "Göbeklitepe hikayesi nedir?",
        "Satrançta rok nasıl yapılır?",
        "Basketbolda turnike nasıl atılır?",
        "Yapay zeka tarihi araştırma",
    ):
        intent, _ = bilge_engine.detect_intent(q, attached_doc_source=None, history=[], mode="genel")
        assert intent == "web", f"{q!r} -> beklenen 'web', gelen {intent!r}"

    # 3) Web rotası sıfır halüsinasyon kuralı
    assert "Sadece aşağıda verilen gerçek web metnindeki bilgileri kullan." in WEB_ZERO_HALLUCINATION_PROMPT
    assert "hiçbir yetenek, tuş veya detay uydurma" in WEB_ZERO_HALLUCINATION_PROMPT

    # 4) Dinamik 5 Temalı Ayarlar (⚙️) Paneli ve klişe mavisiz CSS değişken mimarisi
    html = client.get("/").text
    css = client.get("/static/styles.css").text
    js = client.get("/static/app.js").text
    assert 'id="settingsBtn"' in html and 'id="settingsDrawer"' in html
    assert 'type="color"' in html and 'id="resetThemeBtn"' in html
    assert 'id="fontSizeControl"' in html and 'id="densityControl"' in html and 'id="bgGridToggle"' in html
    assert "Plus+Jakarta+Sans" in html and "Plus Jakarta Sans" in css and "bilgem_ai_v4_appearance" in html
    for theme_id in ("copper-graphite", "forest-sage", "night-indigo", "bordeaux-anthracite", "paper-light"):
        assert f'data-theme-id="{theme_id}"' in html
        assert f'[data-theme="{theme_id}"]' in css
    assert "#0f172a" not in css.lower() and "#38bdf8" not in css.lower()
    assert "--bg-main" in css and "--ai-line" in css and "--user-bubble" in css
    assert "STORAGE_APPEARANCE_KEY" in js and "applyAppearance" in js



