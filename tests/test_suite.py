"""
BİLGEM AI v4.0 Pro — 23 Senaryolu Çekirdek Otomatik Test Paketi.

Yerel boru hattı doğrulaması (`BILGE_MODE=no_llm`):
- Gerçek FastAPI uç noktaları, PyMuPDF, hibrit RAG, AST güvenlik, TR zaman,
  3 katmanlı hafıza, hafif T4 ajan (birleşik soru, kod doğrulayıcı, output_guard),
  dinamik Qwen3 `stop_ids`, `<think>` temizliği, `0.45` eşiği ve sıfır sahte yanıt.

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

os.environ.setdefault("BILGE_MODE", "no_llm")

from backend import bilge_engine as bilge_engine_mod  # noqa: E402
from backend.agent import (  # noqa: E402
    UNCERTAIN_WEB_FALLBACK_INSTRUCTION,
    decompose_compound_query,
    is_uncertain_or_recent_query,
    output_guard,
    validate_generated_code,
)
from backend.bilge_engine import (  # noqa: E402
    ANTI_META_RULE_TR,
    ASSISTANT_MODES,
    NO_LLM_STATUS_MESSAGE,
    STOP_STRINGS,
    SYSTEM_PROMPT_TR,
    StopOnPatternsCriteria,
    StreamStopFilter,
    VALID_ENGINE_MODES,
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
    """FastAPI uygulamasını lifespan döngüsüyle test istemcisinde ayağa kaldırır."""
    with TestClient(app) as tc:
        tc.post("/api/documents/reset")
        yield tc


def _make_pdf_bytes(pages: List[str]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=12)
    for page_text in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, text=page_text)
    raw = pdf.output()
    return bytes(raw) if isinstance(raw, (bytes, bytearray)) else raw.encode("latin-1")


def _make_docx_bytes(paragraphs: List[str]) -> bytes:
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_01_health_v40_pro_ui_and_no_secret_leak(client: TestClient):
    """T01: Sağlık ucu (`no_llm` | `cuda_8b`, `0.45` eşiği), v4.0 Pro UI ve gizlilik kontrolü."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["models_ready"] is True
    assert data["embedding_ready"] is True
    assert data["engine_mode"] in VALID_ENGINE_MODES
    assert data["engine_mode"] == "no_llm"
    assert data["llm_ready"] is False
    assert data["engine_label"] == "LLM Bağlı Değil"
    assert data["pdf_engine"] == "pymupdf"
    assert data["config"]["app_version"] == "4.0.0"
    assert data["config"]["llm_model"] == "unsloth/Qwen3-8B-bnb-4bit"
    assert data["config"]["embedding_model"] == "BILGEM-AI/Bilge-embedding-1B"
    assert data["config"]["embedding_device"] == "cuda"
    assert data["config"]["default_min_score"] == 0.45
    assert data["config"]["auto_rag_threshold"] == 0.45
    assert data["config"]["web_min_score"] == 0.35
    assert data["config"]["history_window_size"] == 10

    raw_json = json.dumps(data).lower()
    assert "hf_" not in raw_json
    assert "colab_api_key" not in raw_json

    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "no-store" in ui_res.headers.get("cache-control", "")
    html = ui_res.text
    assert "v4.0 Pro" in html
    assert 'id="brandEngineSub"' in html
    assert 'id="llmNoticeBanner"' in html
    assert 'id="memoryBtn"' in html
    assert 'id="memoryPopover"' in html
    assert 'value="0.45"' in html
    assert 'value="0.18"' not in html
    assert 'id="newChatBtn"' in html
    assert 'id="chatHistoryList"' in html
    assert 'id="modeSelector"' in html
    assert 'id="attachBtn"' in html
    assert 'id="scrollBottomBtn"' in html
    assert 'accept=".pdf,.docx,.txt,.md,.csv"' in html
    assert ".png" not in html.lower()

    css_res = client.get("/static/styles.css")
    js_res = client.get("/static/app.js")
    assert css_res.status_code == 200 and js_res.status_code == 200
    assert "sources-accordion" in css_res.text and "100dvh" in css_res.text
    assert "Kopyalandı ✓" in js_res.text
    assert "action-regen" in js_res.text
    assert "exportActiveChatMarkdown" in js_res.text
    assert "STORAGE_CHATS_KEY" in js_res.text
    assert "isNearBottom" in js_res.text
    assert "memoryPopover" in js_res.text

    assert "Adın BİLGEM AI." in SYSTEM_PROMPT_TR
    assert set(VALID_ROUTES) == {"chat", "rag", "code", "web"}
    assert set(VALID_MODES) == {"genel", "analist", "kodlama", "ozetleyici"}


def test_02_normal_turkish_rag_query(client: TestClient):
    """T02: Normal Türkçe bilgi havuzu sorgusunda doğru kaynak getirme ve dürüst no_llm durumu."""
    res = client.post(
        "/api/chat",
        json={"message": "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?", "use_web": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "rag"
    assert data["engine_mode"] == "no_llm"
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["source"] == "İş Hukuku Özeti"
    assert "14 gün" in data["sources"][0]["text"]
    assert NO_LLM_STATUS_MESSAGE in data["answer"]


def test_03_complex_turkish_context_and_custom_doc(client: TestClient):
    """T03: Karmaşık Türkçe bağlam ekleme ve yeni kaynaktan doğru pasaj getirme."""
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
    assert any(s["source"] == "PQC Güvenlik Notu" and "ML-KEM" in s["text"] for s in data["sources"])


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
    assert any(s["source"] == "Uzun Teknik Rapor" and ".env" in s["text"] for s in data["sources"])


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

    res = client.post(
        "/api/chat",
        json={"message": "Fotosentez hangi organelde gerçekleşir?", "use_web": False},
    )
    assert res.status_code == 200
    assert any("kloroplast" in s["text"].lower() for s in res.json()["sources"])


def test_06_reject_unsupported_and_image_uploads(client: TestClient):
    """T06: Görsel (.png/.jpg) ve desteklenmeyen (.xyz) / boş dosya yüklemelerinin reddedilmesi."""
    bad_files = [
        ("files", ("resim.png", b"\x89PNG\r\n\x1a\nfake", "image/png")),
        ("files", ("zararli.xyz", b"binary-content", "application/octet-stream")),
        ("files", ("bos.txt", b"", "text/plain")),
    ]
    res = client.post("/api/documents/upload", files=bad_files)
    assert res.status_code == 400
    assert "Desteklenmeyen dosya türü" in res.json()["detail"]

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
    """T09: Türkiye yerel saat ve tarih araçlarının biçim doğrulaması (UTC+3)."""
    r_time = client.post("/api/chat", json={"message": "Şu an Türkiye saati kaç?", "use_web": False})
    assert r_time.status_code == 200
    assert r_time.json()["intent"] == "chat"
    assert re.search(r"\b\d{2}:\d{2}:\d{2}\b", r_time.json()["answer"])

    r_date = client.post("/api/chat", json={"message": "Bugünün tarihi nedir?", "use_web": False})
    assert r_date.status_code == 200
    assert r_date.json()["intent"] == "chat"
    assert re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", r_date.json()["answer"])


def test_10_sse_streaming_and_pipeline_stages(client: TestClient):
    """T10: /api/chat/stream SSE akışında Embedding -> Retrieval -> Generation sırası ve kaynak akışı."""
    stages: List[str] = []
    tokens: List[str] = []
    sources_ev: List[Dict[str, Any]] = []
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
                elif ev_name == "sources":
                    sources_ev = payload.get("sources", [])
                elif ev_name == "token":
                    tokens.append(payload["token"])
                elif ev_name == "done":
                    done_payload = payload

    assert stages == ["embedding", "retrieval", "generation"]
    assert any("Bilge-embedding-1B" in s["text"] for s in sources_ev)
    assert NO_LLM_STATUS_MESSAGE in "".join(tokens)
    assert done_payload.get("intent") == "rag"
    assert done_payload.get("mode") == "analist"
    assert done_payload.get("latency_ms", 0) > 0


def test_11_web_search_fallback_and_general_vs_uncertain_distinction(client: TestClient):
    """T11: Genel bilgi vs. güncel/sahte varlık web fallback ayrımı ve birleşik soru ayrıştırıcı."""
    # Yerleşik genel bilgi -> uncertain_or_recent False
    assert is_uncertain_or_recent_query("aselsan kim?") is False
    assert is_uncertain_or_recent_query("atomun 7.katmanı nedir") is False
    assert bilge_engine.detect_intent("aselsan kim?", None, [], "genel", use_web=True)[0] == "chat"
    assert bilge_engine.detect_intent("atomun 7.katmanı nedir", None, [], "genel", use_web=True)[0] == "chat"

    # Güncel/sentetik bilinmeyen -> uncertain_or_recent True -> sistem talimatı enjekte edilmeli
    q_fake = "2026'da çıkan XyzFakeOyun999 oyununun sistem gereksinimleri neler?"
    assert is_uncertain_or_recent_query(q_fake) is True
    msgs_fake = bilge_engine.build_llm_messages(q_fake, intent="chat", web_no_sources=True, web_uncertain_fallback=True)
    assert UNCERTAIN_WEB_FALLBACK_INSTRUCTION in msgs_fake[0]["content"]

    # Birleşik soru ayrıştırıcı ("aselsan kimdir en son ki çıkan marvel filmi ne?")
    subs = decompose_compound_query("aselsan kimdir en son ki çıkan marvel filmi ne?")
    assert len(subs) == 2
    assert "aselsan" in subs[0].lower()
    assert "marvel" in subs[1].lower()


def test_12_performance_and_latency_benchmark(client: TestClient):
    """T12: 10 ardışık sorguda boru hattı gecikme ölçümü."""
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
    assert avg_ms < 500.0, f"Ortalama boru hattı gecikmesi çok yüksek: {avg_ms:.1f} ms"


def test_13_casual_chat_router_never_triggers_web_or_rag(client: TestClient):
    """T13: Gündelik sohbet ve tanıtım mesajları ASLA web/RAG'a düşmemeli ve sahte şablon üretmemeli."""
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
        assert data["sources"] == []
        assert data["answer"] == NO_LLM_STATUS_MESSAGE


def test_14_fast_batch_pdf_docx_txt_scanning_and_indexing_benchmark(client: TestClient):
    """T14: PyMuPDF çok sayfalı PDF + DOCX + TXT toplu belge tarama ve indeksleme hız testi."""
    pages = [
        f"Sayfa {i}: BILGEM AI v4.0 Pro toplu belge tarama performans testi. "
        f"PyMuPDF fitz motoru milisaniyeler icinde metin cikarir. " * 6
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
    assert elapsed_ms < 2500.0

    q = client.post(
        "/api/chat",
        json={"message": "Qwen3-8B-bnb-4bit modeli hangi ayar ve sıkıştırma ile çalışır?", "use_web": False},
    )
    assert q.status_code == 200
    assert any(s["source"] == "cok_sayfali_rapor.pdf" and "Qwen3-8B-bnb-4bit" in s["text"] for s in q.json()["sources"])


def test_15_chat_plus_pdf_attachment_and_no_fake_code_card(client: TestClient):
    """T15: '+' PDF eklentisi (ms raporu), `code` rotası ve eski mavi sahte kartın tamamen silindiği doğrulaması."""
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
    assert any("PyMuPDF" in s["text"] for s in res.json()["sources"])

    # Eski mavi önizleme kartı (#38bdf8, "Test Et") KESİNLİKLE dönmemeli!
    r_snake = client.post("/api/chat", json={"message": "html ile basit bir yılan oyunu yap", "use_web": True})
    assert r_snake.status_code == 200
    sd = r_snake.json()
    assert sd["intent"] == "code"
    assert "#38bdf8" not in sd["answer"]
    assert "Test Et" not in sd["answer"]
    assert sd["answer"] == NO_LLM_STATUS_MESSAGE


def test_16_code_validator_and_output_guard(client: TestClient):
    """T16: Kod doğrulayıcı (Python AST + HTML yılan oyunu canvas/keydown/skor) ve output_guard testi."""
    # Eski mavi kartı reddetmeli
    bad_card = "```html\n<style>.x{color:#38bdf8}</style><h2>BİLGEM AI v4.0 Pro</h2><button>Test Et</button>\n```"
    v_bad = validate_generated_code(bad_card, "html ile basit bir yılan oyunu yap")
    assert v_bad.ok is False

    # Geçerli yılan oyunu HTML kodu geçmeli
    good_snake = (
        "```html\n<!DOCTYPE html><html><body><canvas id='c' width='400' height='400'></canvas>"
        "<div id='skor'>Skor: 0</div><script>"
        "let score=0; document.addEventListener('keydown', e=>{});"
        "function loop(){ if(false){ gameOver(); } } setInterval(loop, 120);"
        "</script></body></html>\n```"
    )
    v_good = validate_generated_code(good_snake, "html ile basit bir yılan oyunu yap")
    assert v_good.ok is True, f"Geçerli yılan oyunu geçmeliydi: {v_good.issues}"

    # Python sözdizimi hatasını yakalamalı
    v_py_err = validate_generated_code("```python\ndef f(:\n  pass\n```", "Python fonksiyon yaz")
    assert v_py_err.ok is False
    assert any("sözdizimi" in i.lower() for i in v_py_err.issues)

    # output_guard: kapanmamış kod bloğunu kapatmalı ve <think> + çöp satırı temizlemeli
    dirty = "<think>gizli</think>\nProtected by hCaptcha\n```python\nprint(1)"
    cleaned, notes = output_guard(dirty, sanitize_generated_output)
    assert "<think>" not in cleaned
    assert "hCaptcha" not in cleaned
    assert cleaned.count("```") == 2
    assert "unclosed_code_fence_closed" in notes


def test_17_free_casual_chat_and_general_questions_never_rag_locked(client: TestClient):
    """T17: Özgür gündelik sohbet ve genel bilgi soruları RAG kilidine düşmeden Fast-Path chat rotasında olmalı."""
    for prompt in (
        "naber, bugün ne yapalım?",
        "film öner",
        "satranç açılışları neler?",
        "aselsan kim?",
        "atomun 7.katmanı nedir",
    ):
        res = client.post("/api/chat", json={"message": prompt, "use_web": False})
        assert res.status_code == 200
        data = res.json()
        assert data["intent"] == "chat", f"{prompt!r} -> beklenen 'chat', gelen {data['intent']!r}"
        assert data["sources"] == []
        assert data["agent_path"] == "fast_path"


def test_18_three_layer_memory_isolation_and_api(client: TestClient):
    """T18: 3 katmanlı hafıza (çalışma penceresi, kalıcı gerçekler, semantik geri çağırma, izolasyon, silme API)."""
    sid_a = "pytest_3layer_session_a"
    sid_b = "pytest_3layer_session_b"
    client.delete(f"/api/memory/{sid_a}")
    client.delete(f"/api/memory/{sid_b}")

    # Tur 1: Kalıcı gerçekleri ver
    r1 = client.post(
        "/api/chat",
        json={
            "message": "Bana Kaptan de. Kodlarda yalnızca Türkçe yorum yaz. Favori rengim turkuaz ve sayım 42.",
            "session_id": sid_a,
            "mode": "genel",
            "use_web": False,
        },
    )
    assert r1.status_code == 200
    facts = r1.json()["memory_facts"]
    assert facts.get("kullanici_adi") == "Kaptan"
    assert facts.get("favori_renk") == "turkuaz"
    assert facts.get("ozel_sayi") == "42"
    assert "Türkçe" in facts.get("kod_yorum_kisiti", "")

    # 8 ara tur ile çalışma penceresini doldur & taşır (mod geçişleriyle)
    for i in range(2, 10):
        m = "kodlama" if i == 5 else ("analist" if i == 7 else "genel")
        client.post(
            "/api/chat",
            json={"message": f"Tur {i} hakkında genel konuşma konusu {i}", "session_id": sid_a, "mode": m, "use_web": False},
        )

    # Hafıza snapshot API kontrolü
    snap = client.get(f"/api/memory/{sid_a}").json()
    assert snap["turn_count"] == 9
    assert snap["facts"]["kullanici_adi"] == "Kaptan"
    assert snap["facts"]["ozel_sayi"] == "42"
    assert snap["rolling_summary_count"] >= 1
    assert snap["semantic_indexed_turns"] == 9

    # İzolasyon: yeni oturuma (sid_b) eski gerçekler ASLA sızmamalı!
    snap_b = client.get(f"/api/memory/{sid_b}").json()
    assert snap_b["facts"] == {}
    assert snap_b["turn_count"] == 0

    # Silme API: oturum temizlenince 0'lanmalı
    del_r = client.delete(f"/api/memory/{sid_a}")
    assert del_r.status_code == 200 and del_r.json()["cleared"] is True
    assert client.get(f"/api/memory/{sid_a}").json()["turn_count"] == 0


def test_19_four_assistant_persona_modes(client: TestClient):
    """T19: 4 Tek Tıkla Asistan Modu prompt, temperature ve yönlendirme doğrulaması."""
    modes_res = client.get("/api/modes")
    assert modes_res.status_code == 200
    ids = {m["id"] for m in modes_res.json()["modes"]}
    assert ids == {"genel", "analist", "kodlama", "ozetleyici"}

    assert ASSISTANT_MODES["kodlama"]["temperature"] <= 0.25
    assert ASSISTANT_MODES["analist"]["temperature"] <= 0.30
    assert ASSISTANT_MODES["genel"]["temperature"] == 0.5
    assert len({m["system_prompt"] for m in ASSISTANT_MODES.values()}) == 4

    r_kod = client.post("/api/chat", json={"message": "Python fibonacci fonksiyonu", "mode": "kodlama", "use_web": False})
    assert r_kod.status_code == 200 and r_kod.json()["intent"] == "code"

    r_an = client.post(
        "/api/chat",
        json={"message": "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?", "mode": "analist", "use_web": False},
    )
    assert r_an.status_code == 200 and r_an.json()["intent"] == "rag" and len(r_an.json()["sources"]) >= 1


def test_20_web_timeout_graceful_fallback_and_router_separation(client: TestClient, monkeypatch):
    """T20: Web zaman aşımında hata vermeden güvenli sohbete düşmesi ve genel bilgi / belirsiz ayrımı."""
    async def _simulated_timeout(*args, **kwargs):
        return []

    monkeypatch.setattr(bilge_engine_mod, "web_search_candidates", _simulated_timeout)

    res = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True})
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "chat"
    assert data["sources"] == []
    assert data["answer"] == NO_LLM_STATUS_MESSAGE


def test_21_dynamic_qwen3_stop_ids_and_think_filter(client: TestClient):
    """T21: Dinamik Qwen3 stop_ids (yabancı/normal metin token ID yasağı), `<think>` temizliği ve meta-yorum koruması."""
    import torch

    assert ANTI_META_RULE_TR in SYSTEM_PROMPT_TR
    for mode_cfg in ASSISTANT_MODES.values():
        assert "Sadece doğrudan kullanıcıya hitap eden tek bir yanıt ver." in mode_cfg["system_prompt"]
        assert "asla uydurma; bilmediğini dürüstçe söyle." in mode_cfg["system_prompt"]

    # Gerçek Qwen3 tokenizer davranışı: token ID 2 -> '#' (normal metin!), 151645 -> '<|im_end|>', 151643 -> '<|endoftext|>'
    class _Qwen3MockTokenizer:
        eos_token_id = 151645
        unk_token_id = None
        all_special_ids = [151643, 151645]
        added_tokens_encoder = {"<|endoftext|>": 151643, "<|im_end|>": 151645}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.added_tokens_encoder.get(tok, 2)  # bilinmeyen token normal ID'ye düşse bile elenmeli

        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            if skip_special_tokens:
                plain = {2: "#", 107: "k", 128009: "x", 10: "Merhaba! ", 11: "Nasılsın?"}
                return "".join(plain.get(i, "") for i in ids)
            table = {
                10: "Merhaba! ",
                11: "Nasılsın?",
                12: "\nKullanıcı selamlaşmış, ",
                15: "\nKullanıcı: Ne yapıyorsun?",
                151645: "<|im_end|>",
            }
            return "".join(table.get(i, "") for i in ids)

    tok = _Qwen3MockTokenizer()
    stop_ids = collect_stop_token_ids(tok)
    assert stop_ids == [151645, 151643]
    # Başka model ailelerinin sabit ID'leri (2, 128009, 107) KESİNLİKLE olmamalı!
    assert 2 not in stop_ids and 107 not in stop_ids and 128009 not in stop_ids

    p_chat = resolve_generation_params(intent="chat", mode="genel")
    p_rag = resolve_generation_params(intent="rag", mode="genel")
    p_code = resolve_generation_params(intent="code", mode="kodlama")
    p_game = resolve_generation_params(intent="code", mode="kodlama", message="html ile basit bir yılan oyunu yap")
    assert p_chat["max_new_tokens"] == 512
    assert p_rag["max_new_tokens"] == 768
    assert p_code["max_new_tokens"] == 768
    assert p_game["max_new_tokens"] == 1280

    criteria = StopOnPatternsCriteria(tokenizer=tok, prompt_length=2, stop_strings=STOP_STRINGS)
    assert criteria(torch.tensor([[1, 2, 10, 11]])) is False
    assert criteria(torch.tensor([[1, 2, 10, 11, 12]])) is True

    # Bölünmüş token'larda <think> temizliği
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
    assert strip_thinking_blocks("<think>\n\n</think>\n\nMerhaba!") == "Merhaba!"
    assert sanitize_generated_output("<think>düşünce</think>\nHarika!\nKullanıcı: test<|im_end|>") == "Harika!"


def test_22_strict_web_similarity_filter_drops_junk_under_035(client: TestClient, monkeypatch):
    """T22: Benzerlik skoru 0.35 altındaki alakasız web sonuçları kesinlikle elenmeli, yüksek alakalılar geçmeli."""
    async def _junk_only(*args, **kwargs):
        return [
            {"source": "Web: Kahve Haberleri", "text": "Brezilya kahve ihracatı bu yıl yağışlar nedeniyle rekor kırdı."},
            {"source": "Web: Tarif Sitesi", "text": "Evde fırında mercimek çorbası ve zeytinyağlı fasulye pişirmenin püf noktaları."},
        ]

    monkeypatch.setattr(bilge_engine_mod, "web_search_candidates", _junk_only)
    r_junk = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True})
    assert r_junk.status_code == 200
    assert r_junk.json()["sources"] == []
    assert r_junk.json()["intent"] == "chat"

    async def _mixed_results(*args, **kwargs):
        return [
            {
                "source": "Wikipedia: League of Legends",
                "text": "League of Legends (LoL), Riot Games tarafından geliştirilen çok oyunculu çevrimiçi savaş arenası (MOBA) video oyunudur.",
            },
            {
                "source": "Web: Alakasız Reklam",
                "text": "Kış lastiği kampanyası başladı, otomobil bakımında büyük indirim fırsatları.",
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


def test_23_webpage_scraping_web_router_and_dynamic_theme_settings_ui(client: TestClient):
    """T23: Gerçek HTML sayfa temizleme (BeautifulSoup), araştırma sorularında web rotası ve 5 temalı Ayarlar UI."""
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
    assert "console.log" not in cleaned and "Giriş Yap" not in cleaned

    web_qs = (
        "Yasuo yetenekleri nelerdir?",
        "Göbeklitepe hikayesi nedir?",
        "Satrançta rok nasıl yapılır?",
        "Basketbolda turnike nasıl atılır?",
        "Yapay zeka tarihi araştırma",
    )
    for q in web_qs:
        assert bilge_engine.detect_intent(q, None, [], "genel", use_web=True)[0] == "web"

    assert "Metinde geçmeyen hiçbir yetenek" in WEB_ZERO_HALLUCINATION_PROMPT

    css_text = client.get("/static/styles.css").text
    for theme_id in ("copper-graphite", "forest-sage", "night-indigo", "bordeaux-anthracite", "paper-light"):
        assert f'[data-theme="{theme_id}"]' in css_text
    assert "#38bdf8" not in css_text.lower()
