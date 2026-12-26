"""
BİLGEM AI v3.0 — 12 Senaryolu Kapsamlı Otomatik Test Paketi.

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
from PIL import Image

# Testlerin yerel CPU ortamında deterministik ve hızlı çalışması için hafif mod
os.environ.setdefault("BILGE_MODE", "local_light")

from backend.bilge_engine import SYSTEM_PROMPT_TR  # noqa: E402
from backend.main import app  # noqa: E402
from backend.tools import safe_math  # noqa: E402


@pytest.fixture(scope="module")
def client() -> TestClient:
    """FastAPI uygulamasını lifespan yaşam döngüsüyle test istemcisinde ayağa kaldırır."""
    with TestClient(app) as tc:
        tc.post("/api/documents/reset")
        yield tc


def _make_pdf_bytes(text: str) -> bytes:
    """Test için bellekte geçerli bir PDF dosyası üretir."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, text=text)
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


def _make_png_bytes(width: int = 320, height: int = 200) -> bytes:
    """Test için bellekte geçerli bir PNG görseli üretir."""
    img = Image.new("RGB", (width, height), color=(32, 110, 210))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_01_health_frontend_and_no_secret_leak(client: TestClient):
    """T01: Sağlık ucu, frontend statik servisi ve gizli anahtar sızdırmama kontrolü."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["total_chunks"] >= 5
    # Hiçbir ham token/şifre anahtarı genel sağlık yanıtında dönmemeli
    raw_json = json.dumps(data).lower()
    assert "hf_" not in raw_json
    assert "colab_api_key" not in raw_json

    # Modern karanlık tema arayüzü, v3.1 etiketi, '+' butonu ve önbelleksiz servis kontrolü
    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert "no-store" in ui_res.headers.get("cache-control", "")
    html = ui_res.text
    assert "v3.1" in html
    assert 'id="attachBtn"' in html
    assert 'id="attachmentStrip"' in html
    assert 'id="chatAttachInput"' in html
    assert "/static/styles.css?v=3.1" in html
    assert "/static/app.js?v=3.1" in html
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # Doğal Türkçe sistem prompt kontrolü
    assert "Adın BİLGEM AI." in SYSTEM_PROMPT_TR
    assert "Ben Sen..." in SYSTEM_PROMPT_TR
    assert "tasarlanmışım" in SYSTEM_PROMPT_TR


def test_02_normal_turkish_rag_query(client: TestClient):
    """T02: Normal Türkçe bilgi havuzu sorgusunda doğru kaynak ve içerik getirme."""
    res = client.post(
        "/api/chat",
        json={"message": "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?", "use_web": False},
    )
    assert res.status_code == 200
    data = res.json()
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

    res = client.post(
        "/api/chat",
        json={
            "message": "Kuantum bilgisayarların RSA şifrelemesini kırma riskine karşı hangi kafes tabanlı standartlar kullanılır?",
            "use_web": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert "ML-KEM" in data["answer"]
    assert any(s["source"] == "PQC Güvenlik Notu" for s in data["sources"])


def test_04_long_text_chunking_and_deep_retrieval(client: TestClient):
    """T04: 3000+ karakter uzun Türkçe belgenin örtüşmeli parçalanması ve son pasajın bulunması."""
    filler = (
        "Yapay zekâ destekli kurumsal bilgi yönetim sistemleri büyük belge arşivlerinde "
        "hızlı erişim ve tutarlı kaynak doğrulaması sağlamak amacıyla vektör veri tabanları kullanır. "
    ) * 28
    needle = (
        "Özel Proje Kuralı: BL237 final değerlendirmesinde gizli API anahtarlarının koda yazılması "
        "kesinlikle yasaktır ve tüm erişim anahtarları yalnızca .env dosyasından okunmalıdır."
    )
    long_doc = filler + " " + needle

    add_res = client.post(
        "/api/documents/text",
        json={"text": long_doc, "source_name": "Uzun Teknik Rapor"},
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


def test_05_multiformat_file_upload(client: TestClient):
    """T05: TXT, MD, CSV, PDF ve DOCX dosyalarının çoklu yüklenmesi ve aranması."""
    files = [
        ("files", ("not.txt", "Güneş enerjisi panelleri fotovoltaik etki ile elektrik üretir.".encode("utf-8"), "text/plain")),
        ("files", ("ozet.md", "# BİLGE\nYerli Türkçe anlamsal arama modeli.".encode("utf-8"), "text/markdown")),
        ("files", ("tablo.csv", "model,gorev\nBilge-1B,Embedding".encode("utf-8"), "text/csv")),
        ("files", ("rapor.pdf", _make_pdf_bytes("PDF Ozel Bilgi: Mars yuzeyinde kirmizi demir oksit bulunur."), "application/pdf")),
        ("files", ("ders.docx", _make_docx_bytes(["DOCX Ozel Bilgi: Fotosentez kloroplast organelinde gerceklesir."]), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
    ]
    up = client.post("/api/documents/upload", files=files)
    assert up.status_code == 200
    payload = up.json()
    assert len(payload["processed"]) == 5
    assert payload["total_added_chunks"] >= 5

    res = client.post(
        "/api/chat",
        json={"message": "Fotosentez hangi organelde gerçekleşir?", "use_web": False},
    )
    assert res.status_code == 200
    assert "kloroplast" in res.json()["answer"].lower()


def test_06_invalid_and_empty_file_upload_guard(client: TestClient):
    """T06: Desteklenmeyen uzantı (.xyz) ve boş dosya yüklemelerinin güvenli reddedilmesi."""
    bad_files = [
        ("files", ("zararli.xyz", b"binary-content", "application/octet-stream")),
        ("files", ("bos.txt", b"", "text/plain")),
    ]
    res = client.post("/api/documents/upload", files=bad_files)
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert "Desteklenmeyen dosya türü" in detail
    assert "boş" in detail.lower()


def test_07_invalid_empty_and_oversized_inputs(client: TestClient):
    """T07: Boş metin, yalnızca boşluk ve 4000 karakter sınırı üstü girdilerin reddedilmesi."""
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={"message": "     "}).status_code == 422
    assert client.post("/api/chat", json={"message": "a" * 4500}).status_code == 422
    assert client.post("/api/chat/stream", json={"message": "   "}).status_code == 422


def test_08_safe_math_and_injection_protection(client: TestClient):
    """T08: Türkçe AST matematik işlemleri ve kod enjeksiyonu / DoS koruması."""
    assert safe_math("15 çarpı 24 artı 40 kaç eder?") == 400.0
    assert safe_math("(3,5 + 1,5) * 2") == 10.0
    assert safe_math("10 / 0") is None
    assert safe_math("bunu hesapla") is None
    # Güvenlik: kod enjeksiyonu ve aşırı üs alma kesinlikle reddedilmeli
    assert safe_math("__import__('os').system('echo test')") is None
    assert safe_math("9 ** 999999") is None

    res = client.post("/api/chat", json={"message": "15 çarpı 24 artı 40 kaç eder?", "use_web": False})
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "math"
    assert "400" in data["answer"]


def test_09_turkiye_time_and_date(client: TestClient):
    """T09: Türkiye yerel saat ve tarih araçlarının biçim doğrulaması."""
    r_time = client.post("/api/chat", json={"message": "Şu an Türkiye saati kaç?", "use_web": False})
    assert r_time.status_code == 200
    assert r_time.json()["intent"] == "time"
    assert re.search(r"\b\d{2}:\d{2}:\d{2}\b", r_time.json()["answer"])

    r_date = client.post("/api/chat", json={"message": "Bugünün tarihi nedir?", "use_web": False})
    assert r_date.status_code == 200
    assert r_date.json()["intent"] == "date"
    assert re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", r_date.json()["answer"])


def test_10_sse_streaming_and_pipeline_stages(client: TestClient):
    """T10: /api/chat/stream SSE akışında Embedding -> Retrieval -> Generation sırası ve ms süresi."""
    stages: List[str] = []
    tokens: List[str] = []
    done_payload: Dict[str, Any] = {}

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "Bilge-embedding-1B modeli nedir?", "use_web": False},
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
    assert done_payload.get("latency_ms", 0) > 0
    assert "embedding_ms" in done_payload.get("stage_timings", {})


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
    # İnternet erişimi açıksa Wikipedia/Web kaynakları dönmeli
    if data["sources"]:
        assert any("Wikipedia" in s["source"] or "Web" in s["source"] for s in data["sources"])


def test_12_performance_and_latency_benchmark(client: TestClient):
    """T12: 10 ardışık anlamsal sorguda performans ve gecikme (ms) ölçümü."""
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
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = sum(latencies) / len(latencies)
    assert avg_ms < 500.0, f"Ortalama gecikme çok yüksek: {avg_ms:.1f} ms"


def test_13_casual_chat_router_never_triggers_web_or_rag(client: TestClient):
    """T13: Gündelik sohbet ve tanıtım mesajları ASLA web/RAG'a düşmemeli."""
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
        assert "Web" not in data["origin"] or "Kapalı" in data["origin"]


def test_14_image_upload_and_multimodal_vision_analysis(client: TestClient):
    """T14: '+' butonu akışıyla PNG görsel hazırlama ve multimodal vision analizi."""
    png_bytes = _make_png_bytes(320, 200)
    prep = client.post(
        "/api/attachments/prepare",
        files={"file": ("ornek_sahne.png", png_bytes, "image/png")},
    )
    assert prep.status_code == 200
    pdata = prep.json()
    assert pdata["kind"] == "image"
    assert pdata["width"] == 320 and pdata["height"] == 200
    assert pdata["image_base64"]

    chat_res = client.post(
        "/api/chat",
        json={
            "message": "Bu görselde neler var?",
            "image_base64": pdata["image_base64"],
            "image_name": pdata["filename"],
            "use_web": True,
        },
    )
    assert chat_res.status_code == 200
    cdata = chat_res.json()
    assert cdata["intent"] == "vision"
    assert cdata["sources"] == []
    assert "320 × 200" in cdata["answer"]
    assert "Qwen2.5-VL" in cdata["answer"]


def test_15_chat_pdf_attachment_auto_index_and_context(client: TestClient):
    """T15: Sohbet içi '+' ile PDF yüklendiğinde Bilge-1B'ye otomatik eklenme ve bağlamlı yanıt."""
    pdf_bytes = _make_pdf_bytes("BL237 Ozel Notu: Qwen2.5-VL-7B modeli 4-bit NF4 ile T4 GPU uzerinde calisir.")
    prep = client.post(
        "/api/attachments/prepare",
        files={"file": ("proje_ozeti.pdf", pdf_bytes, "application/pdf")},
    )
    assert prep.status_code == 200
    pdata = prep.json()
    assert pdata["kind"] == "document"
    assert pdata["chunks_added"] >= 1
    assert pdata["source_name"] == "proje_ozeti.pdf"

    res = client.post(
        "/api/chat",
        json={
            "message": "Bu PDF belgesinde Qwen2.5-VL-7B hakkında ne yazıyor?",
            "attached_doc_source": pdata["source_name"],
            "use_web": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "rag"
    assert "4-bit NF4" in data["answer"]
    assert any(s["source"] == "proje_ozeti.pdf" for s in data["sources"])


def test_16_code_intent_python_and_previewable_html(client: TestClient):
    """T16: Kodlama niyeti (code) — Python ve canlı önizlenebilir HTML/CSS bloğu üretimi."""
    r_py = client.post("/api/chat", json={"message": "Python ile Bilge-embedding-1B kod örneği yaz", "use_web": True})
    assert r_py.status_code == 200
    d_py = r_py.json()
    assert d_py["intent"] == "code"
    assert "```python" in d_py["answer"]
    assert d_py["sources"] == []

    r_html = client.post("/api/chat", json={"message": "Cam efektli modern bir HTML ve CSS kart kodu yaz", "use_web": True})
    assert r_html.status_code == 200
    d_html = r_html.json()
    assert d_html["intent"] == "code"
    assert "```html" in d_html["answer"]
    assert d_html["sources"] == []

