"""
BİLGEM AI v4.0 Pro (%100 BİLGE) — Otomatik Test Çalıştırıcı ve `docs/test_raporu.md` Üreticisi.

23 farklı senaryoyu gerçek FastAPI uygulaması üzerinde çalıştırır;
girdi, beklenen çıktı, gerçek çıktı, gecikme süresi (ms) ve karşılaşılan
durumları otomatik olarak `docs/test_raporu.md` dosyasına kaydeder.
"""

from __future__ import annotations

import io
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("BILGE_MODE", "local_light")

from docx import Document as DocxDocument  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from fpdf import FPDF  # noqa: E402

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
from backend.tools import extract_clean_html_text, get_tr_date_str, get_tr_time_str, safe_math  # noqa: E402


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


def _shorten(text: str, limit: int = 155) -> str:
    clean = re.sub(r"\s+", " ", str(text)).strip().replace("|", "\\|")
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def run_all_scenarios() -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    def record(tid: str, name: str, inp: str, expected: str, actual: str, ms: float, passed: bool, note: str = "Sorun yok"):
        results.append(
            {
                "id": tid,
                "name": name,
                "input": inp,
                "expected": expected,
                "actual": actual,
                "ms": round(ms, 2),
                "status": "BAŞARILI" if passed else "BAŞARISIZ",
                "note": note,
            }
        )

    with TestClient(app) as client:
        client.post("/api/documents/reset")

        # T01 — Sağlık, Pre-Load, v4.0 Pro UI & Gizlilik
        t0 = time.perf_counter()
        r = client.get("/api/health")
        r_ui = client.get("/")
        r_js = client.get("/static/app.js")
        ms = (time.perf_counter() - t0) * 1000
        d = r.json()
        no_secret = ("hf_" not in json.dumps(d).lower()) and ("colab_api_key" not in json.dumps(d).lower())
        ok = (
            r.status_code == 200
            and r_ui.status_code == 200
            and r_js.status_code == 200
            and d["models_ready"] is True
            and d["pdf_engine"] == "pymupdf"
            and d["config"]["app_version"] == "4.0.0"
            and "v4.0 Pro" in r_ui.text
            and 'id="newChatBtn"' in r_ui.text
            and 'id="modeSelector"' in r_ui.text
            and "Kopyalandı ✓" in r_js.text
            and no_secret
            and set(VALID_ROUTES) == {"chat", "rag", "code", "web"}
            and set(VALID_MODES) == {"genel", "analist", "kodlama", "ozetleyici"}
            and "Adın BİLGEM AI." in SYSTEM_PROMPT_TR
        )
        record(
            "T01",
            "Sağlık (Pre-Load & PyMuPDF), v4.0 Pro UI & Gizlilik Kontrolü",
            "GET /api/health, GET / ve GET /static/app.js",
            "version=4.0.0, models_ready=True, pymupdf, Multi-Chat/Mod/Accordion/Aksiyon UI, sıfır sızıntı",
            f"HTTP {r.status_code}/{r_ui.status_code}, ver={d['config']['app_version']}, pdf={d['pdf_engine']}, llm={d['config']['llm_model']}",
            ms,
            ok,
        )

        # T02 — Normal Türkçe RAG
        t0 = time.perf_counter()
        r = client.post(
            "/api/chat",
            json={"message": "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?", "use_web": False},
        )
        ms = (time.perf_counter() - t0) * 1000
        d = r.json()
        src = d["sources"][0]["source"] if d["sources"] else "Yok"
        score = d["sources"][0]["score"] if d["sources"] else 0.0
        ok = r.status_code == 200 and d["intent"] == "rag" and "14 gün" in d["answer"] and src == "İş Hukuku Özeti"
        record(
            "T02",
            "Normal Türkçe Belge Sorgusu (RAG)",
            "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?",
            "intent='rag', İş Hukuku Özeti kaynağından '14 gün' bilgisini getirme",
            f"Kaynak: {src} (skor={score:.2f}) | Yanıt: {_shorten(d['answer'], 100)}",
            ms,
            ok,
        )

        # T03 — Karmaşık Türkçe Bağlam
        t0 = time.perf_counter()
        client.post(
            "/api/documents/text",
            json={
                "text": (
                    "Post-kuantum kriptografi (PQC), kuantum bilgisayarların Shor algoritmasıyla "
                    "RSA ve ECC şifrelemelerini kırma riskine karşı kafes tabanlı ML-KEM ve ML-DSA "
                    "standartlarını kullanan yeni nesil güvenlik yaklaşımıdır."
                ),
                "source_name": "PQC Güvenlik Notu",
            },
        )
        r = client.post(
            "/api/chat",
            json={
                "message": "Kuantum bilgisayarların RSA şifrelemesini kırma riskine karşı hangi kafes tabanlı standartlar kullanılır?",
                "use_web": False,
            },
        )
        ms = (time.perf_counter() - t0) * 1000
        d = r.json()
        ok = r.status_code == 200 and "ML-KEM" in d["answer"]
        record(
            "T03",
            "Karmaşık Türkçe Bağlam & Özel Metin İndeksleme",
            "Özel PQC metni ekleme + çok yan tümceli teknik soru",
            "PQC Güvenlik Notu kaynağından ML-KEM / ML-DSA bilgisini döndürme",
            f"Kaynak sayısı: {len(d['sources'])} | Yanıt: {_shorten(d['answer'], 100)}",
            ms,
            ok,
        )

        # T04 — Uzun Metin Parçalama
        t0 = time.perf_counter()
        filler = (
            "Yapay zekâ destekli kurumsal bilgi yönetim sistemleri büyük belge arşivlerinde "
            "hızlı erişim ve tutarlı kaynak doğrulaması sağlamak amacıyla vektör veri tabanları kullanır. "
        ) * 28
        needle = (
            "Özel Proje Kuralı: BL237 final değerlendirmesinde gizli API anahtarlarının koda yazılması "
            "kesinlikle yasaktır ve tüm erişim anahtarları yalnızca .env dosyasından okunmalıdır."
        )
        up_long = client.post(
            "/api/documents/text",
            json={"text": filler + " " + needle, "source_name": "Uzun Teknik Rapor"},
        )
        r = client.post(
            "/api/chat",
            json={"message": "BL237 final değerlendirmesinde gizli API anahtarları nereden okunmalıdır?", "use_web": False},
        )
        ms = (time.perf_counter() - t0) * 1000
        d = r.json()
        added_chunks = up_long.json().get("added_chunks", 0)
        ok = added_chunks >= 4 and ".env" in d["answer"]
        record(
            "T04",
            "Uzun Metin Parçalama (4900+ krk) & Derin Arama",
            f"{len(filler + needle)} karakterlik belge + metin sonundaki kural sorgusu",
            "En az 4 parçaya bölünme ve '.env' bilgisini doğru geri getirme",
            f"Oluşan parça: {added_chunks} | Yanıt: {_shorten(d['answer'], 100)}",
            ms,
            ok,
        )

        # T05 — Çoklu Belge Yükleme
        t0 = time.perf_counter()
        files = [
            ("files", ("not.txt", "Güneş enerjisi panelleri fotovoltaik etki ile elektrik üretir.".encode("utf-8"), "text/plain")),
            ("files", ("ozet.md", "# BİLGE\nYerli Türkçe anlamsal arama modeli.".encode("utf-8"), "text/markdown")),
            ("files", ("tablo.csv", "model,gorev\nBilge-1B,Embedding".encode("utf-8"), "text/csv")),
            ("files", ("rapor.pdf", _make_pdf_bytes(["PDF Ozel Bilgi: Mars yuzeyinde kirmizi demir oksit bulunur."]), "application/pdf")),
            ("files", ("ders.docx", _make_docx_bytes(["DOCX Ozel Bilgi: Fotosentez kloroplast organelinde gerceklesir."]), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
        ]
        up = client.post("/api/documents/upload", files=files)
        r = client.post("/api/chat", json={"message": "Fotosentez hangi organelde gerçekleşir?", "use_web": False})
        ms = (time.perf_counter() - t0) * 1000
        up_d = up.json()
        d = r.json()
        ok = up.status_code == 200 and len(up_d["processed"]) == 5 and "kloroplast" in d["answer"].lower()
        record(
            "T05",
            "Çoklu Belge Yükleme (PDF, DOCX, TXT, MD, CSV)",
            "5 farklı belge formatı yükleme + DOCX içeriğinden sorgu",
            "5/5 dosya PyMuPDF+Bilge-1B ile indekslenmeli, 'kloroplast' bulunmalı",
            f"İşlenen: 5 belge (+{up_d['total_added_chunks']} parça, {up_d['total_ms']} ms) | Yanıt: {_shorten(d['answer'], 80)}",
            ms,
            ok,
        )

        # T06 — Görsel & Desteklenmeyen Uzantı Reddi
        t0 = time.perf_counter()
        bad_up = client.post(
            "/api/documents/upload",
            files=[
                ("files", ("resim.png", b"\x89PNG\r\n\x1a\nfake", "image/png")),
                ("files", ("zararli.xyz", b"binary", "application/octet-stream")),
                ("files", ("bos.txt", b"", "text/plain")),
            ],
        )
        bad_att = client.post("/api/attachments/prepare", files={"file": ("foto.jpg", b"nope", "image/jpeg")})
        ms = (time.perf_counter() - t0) * 1000
        ok = bad_up.status_code == 400 and bad_att.status_code == 400
        record(
            "T06",
            "Görsel (.png/.jpg) & Desteklenmeyen/Boş Dosya Reddi",
            "resim.png, foto.jpg, zararli.xyz ve 0 baytlık bos.txt yükleme",
            "Tüm görsel/geçersiz dosyalar HTTP 400 ile reddedilmeli (Vision kapalı)",
            f"upload={bad_up.status_code}, attach_jpg={bad_att.status_code} | {_shorten(bad_att.json().get('detail', ''), 100)}",
            ms,
            ok,
        )

        # T07 — Hatalı, Boş, Aşırı Uzun Girdi ve Geçersiz Mod
        t0 = time.perf_counter()
        c1 = client.post("/api/chat", json={"message": ""}).status_code
        c2 = client.post("/api/chat", json={"message": "   "}).status_code
        c3 = client.post("/api/chat", json={"message": "a" * 4500}).status_code
        c4 = client.post("/api/chat", json={"message": "selam", "mode": "gecersiz"}).status_code
        ms = (time.perf_counter() - t0) * 1000
        ok = (c1, c2, c3, c4) == (422, 422, 422, 422)
        record(
            "T07",
            "Boş, Aşırı Uzun Girdi ve Geçersiz Mod Doğrulaması",
            "'' , '   ', 4500 krk metin ve mode='gecersiz'",
            "Tümünde HTTP 422 doğrulama yanıtı",
            f"HTTP kodları: boş={c1}, boşluk={c2}, 4500krk={c3}, mod={c4}",
            ms,
            ok,
        )

        # T08 — Güvenli AST Matematik & Kod Enjeksiyonu Engelleme
        t0 = time.perf_counter()
        v1 = safe_math("15 çarpı 24 artı 40 kaç eder?")
        v2 = safe_math("(3,5 + 1,5) * 2")
        v_inj = safe_math("__import__('os').system('echo test')")
        v_dos = safe_math("9 ** 999999")
        r = client.post("/api/chat", json={"message": "15 çarpı 24 artı 40 kaç eder?", "use_web": False})
        ms = (time.perf_counter() - t0) * 1000
        ok = v1 == 400.0 and v2 == 10.0 and v_inj is None and v_dos is None and "400" in r.json()["answer"]
        record(
            "T08",
            "Güvenli AST Matematik & Kod Enjeksiyonu Koruması",
            "15 çarpı 24 artı 40 | (3,5+1,5)*2 | __import__('os') | 9**999999",
            "400.0, 10.0 hesaplanmalı; zararlı/DoS ifadeleri None dönmeli",
            f"Sonuçlar: v1={v1}, v2={v2}, injection={v_inj}, pow_dos={v_dos}",
            ms,
            ok,
        )

        # T09 — Türkiye Tarih & Saat
        t0 = time.perf_counter()
        rt = client.post("/api/chat", json={"message": "Şu an Türkiye saati kaç?", "use_web": False}).json()
        rd = client.post("/api/chat", json={"message": "Bugünün tarihi nedir?", "use_web": False}).json()
        ms = (time.perf_counter() - t0) * 1000
        ok = bool(re.search(r"\b\d{2}:\d{2}:\d{2}\b", rt["answer"]) and re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", rd["answer"]))
        record(
            "T09",
            "Türkiye Yerel Tarih ve Saat (UTC+3)",
            "'Şu an Türkiye saati kaç?' ve 'Bugünün tarihi nedir?'",
            "Geçerli HH:MM:SS ve DD.MM.YYYY Türkiye zamanı",
            f"Saat: {_shorten(rt['answer'], 60)} | Tarih: {_shorten(rd['answer'], 60)}",
            ms,
            ok,
        )

        # T10 — SSE Streaming & 3 Aşamalı BİLGE Durum Çubuğu
        t0 = time.perf_counter()
        stages: List[str] = []
        tok_count = 0
        done_meta: Dict[str, Any] = {}
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"message": "Bilge-embedding-1B modeli nedir?", "mode": "analist", "use_web": False},
        ) as resp:
            ev_name = None
            for line in resp.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    ev_name = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    p = json.loads(line.split(":", 1)[1].strip())
                    if ev_name == "stage":
                        stages.append(p["stage"])
                    elif ev_name == "token":
                        tok_count += 1
                    elif ev_name == "done":
                        done_meta = p
        ms = (time.perf_counter() - t0) * 1000
        ok = (
            stages == ["embedding", "retrieval", "generation"]
            and tok_count > 0
            and done_meta.get("mode") == "analist"
            and done_meta.get("latency_ms", 0) > 0
        )
        record(
            "T10",
            "SSE Streaming & 3 Aşamalı BİLGE Pipeline Takibi",
            "POST /api/chat/stream (mode='analist') -> 'Bilge-embedding-1B modeli nedir?'",
            "Sırasıyla embedding -> retrieval -> generation olayları, mod ve latency_ms",
            f"Aşamalar: {' -> '.join(stages)} | Mod: {done_meta.get('mode')} | Token paketi: {tok_count}",
            ms,
            ok,
        )

        # T11 — Canlı Web / Wikipedia Fallback
        t0 = time.perf_counter()
        rw = client.post(
            "/api/chat",
            json={"message": "Göbeklitepe arkeolojik alanı nerededir?", "min_score": 0.45, "use_web": True},
        )
        ms = (time.perf_counter() - t0) * 1000
        wd = rw.json()
        web_srcs = [s["source"] for s in wd["sources"]]
        ok = rw.status_code == 200 and len(wd["answer"]) > 20
        note = "Wikipedia/Web canlı erişimi doğrulandı" if web_srcs else "Ağ kısıtı nedeniyle model bilgisiyle devam edildi"
        record(
            "T11",
            "Canlı Web / Wikipedia Araması Sentezi (web rotası)",
            "Havuz dışı sorgu: 'Göbeklitepe arkeolojik alanı nerededir?' (use_web=True)",
            "Havuzda eşleşme olmadığında 'web' rotasında doğal Türkçe özet sentezleme",
            f"Rota: {wd['intent']} | Kaynak: {wd['origin']} ({len(web_srcs)} sonuç: {web_srcs[:2]})",
            ms,
            ok,
            note,
        )

        # T12 — Performans & Hız Testi (10 Ardışık Sorgu)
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
        times_ms: List[float] = []
        for q in queries:
            q0 = time.perf_counter()
            rq = client.post("/api/chat", json={"message": q, "use_web": False})
            assert rq.status_code == 200
            times_ms.append((time.perf_counter() - q0) * 1000.0)
        sorted_t = sorted(times_ms)
        avg_ms = sum(times_ms) / len(times_ms)
        p95_ms = sorted_t[int(0.95 * (len(sorted_t) - 1))]
        max_ms = max(times_ms)
        ok = avg_ms < 500.0
        record(
            "T12",
            "Performans ve Gecikme Benchmark — 10 Ardışık Sorgu",
            "10 farklı RAG, kod, sohbet ve araç sorgusu",
            "Ortalama yanıt süresi < 500 ms ve %100 HTTP 200 başarısı",
            f"Ortalama: {avg_ms:.2f} ms | Min: {min(times_ms):.2f} ms | P95: {p95_ms:.2f} ms | Maks: {max_ms:.2f} ms",
            sum(times_ms),
            ok,
        )

        # T13 — Gündelik Sohbet & Tanıtım Router Koruması
        t0 = time.perf_counter()
        casual_msgs = [
            "naber", "selam", "merhaba", "sen kimsin",
            "kendini tanıt", "neler yapabilirsin", "nasılsın", "günün nasıl geçti",
        ]
        casual_ok = True
        casual_summary = []
        for cm in casual_msgs:
            rc = client.post("/api/chat", json={"message": cm, "use_web": True}).json()
            if rc["intent"] != "chat" or rc["sources"] != [] or "Bing" in rc["answer"]:
                casual_ok = False
            casual_summary.append(f"{cm!r}->{rc['intent']}(src={len(rc['sources'])})")
        ms = (time.perf_counter() - t0) * 1000
        record(
            "T13",
            "4 Rotalı Akıllı Router — Gündelik Sohbet & Tanıtım Koruması",
            ", ".join(repr(x) for x in casual_msgs) + " (use_web=True)",
            "Tümünde intent='chat', sources=[] ve sıfır Web/Bing sızıntısı",
            " | ".join(casual_summary),
            ms,
            casual_ok,
        )

        # T14 — PyMuPDF Hızlı Toplu Belge Tarama & İndeksleme Hız Testi
        pages = [
            f"Sayfa {i}: BILGEM AI v4.0 Pro toplu belge tarama performans testi. "
            f"PyMuPDF fitz motoru saniyeler degil milisaniyeler icinde metin cikarir. " * 6
            for i in range(1, 9)
        ]
        pages.append(
            "Sayfa 9 Ozel Bulgu: Qwen3-8B-bnb-4bit modeli hazir 4-bit sikistirma ve enable_thinking kapali ayariyla "
            "Bilge-embedding-1B (CUDA FP16) yaninda T4 GPU bellekte on yuklemeli calisir."
        )
        t0 = time.perf_counter()
        up_bench = client.post(
            "/api/documents/upload",
            files=[
                ("files", ("cok_sayfali_rapor.pdf", _make_pdf_bytes(pages), "application/pdf")),
                ("files", ("kurumsal_dokuman.docx", _make_docx_bytes([f"DOCX Bolum {i}: Belge indeksleme testi." for i in range(1, 25)]), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
                ("files", ("arsiv_notlari.txt", ("TXT Satir: Toplu batch vektorlestirme testi.\n" * 60).encode("utf-8"), "text/plain")),
            ],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        bd = up_bench.json()
        q_bench = client.post(
            "/api/chat",
            json={"message": "Qwen3-8B-bnb-4bit modeli hangi ayar ve sıkıştırma ile çalışır?", "use_web": False},
        ).json()
        ok = (
            up_bench.status_code == 200
            and bd["pdf_engine"] == "pymupdf"
            and bd["total_added_chunks"] >= 10
            and elapsed_ms < 2500.0
            and "Qwen3-8B-bnb-4bit" in q_bench["answer"]
        )
        record(
            "T14",
            "PyMuPDF (fitz) Toplu PDF/DOCX/TXT Tarama & İndeksleme Hız Testi",
            "9 sayfalık PDF + 24 paragraflık DOCX + 60 satırlık TXT toplu yükleme ve sorgulama",
            "< 2500 ms içinde PyMuPDF okuma + toplu indeksleme ve 9. sayfa bulgusunu getirme",
            f"Motor={bd['pdf_engine']} | +{bd['total_added_chunks']} parça | Okuma={bd['read_ms']}ms | İndeks={bd['index_ms']}ms | Toplam={elapsed_ms:.1f}ms",
            elapsed_ms,
            ok,
        )

        # T15 — '+' Butonu PDF Eklentisi (ms ölçümü) & Kodlama Rotası ('code')
        t0 = time.perf_counter()
        prep_pdf = client.post(
            "/api/attachments/prepare",
            files={
                "file": (
                    "hiz_ozeti.pdf",
                    _make_pdf_bytes(["BL237 Ozel Belge: PyMuPDF ve Bilge-embedding-1B birlikte milisaniyeler icinde indeksleme yapar."]),
                    "application/pdf",
                )
            },
        ).json()
        rp = client.post(
            "/api/chat",
            json={
                "message": "Bu PDF belgesinde PyMuPDF ve Bilge-embedding-1B hakkında ne yazıyor?",
                "attached_doc_source": prep_pdf["source_name"],
                "use_web": False,
            },
        ).json()
        r_py = client.post("/api/chat", json={"message": "Python ile Bilge-embedding-1B kod örneği yaz", "use_web": True}).json()
        r_html = client.post("/api/chat", json={"message": "Cam efektli modern bir HTML ve CSS kart kodu yaz", "use_web": True}).json()
        ms = (time.perf_counter() - t0) * 1000
        ok = (
            prep_pdf["pdf_engine"] == "pymupdf"
            and rp["intent"] == "rag"
            and "PyMuPDF" in rp["answer"]
            and r_py["intent"] == "code"
            and "```python" in r_py["answer"]
            and r_html["intent"] == "code"
            and "```html" in r_html["answer"]
        )
        record(
            "T15",
            "Sohbet İçi '+' PDF Eklentisi (ms Raporu) & Kodlama Rotası (code)",
            "hiz_ozeti.pdf -> /api/attachments/prepare + Python & HTML kodlama sorguları",
            "Okuma/indeksleme ms raporu + RAG kaynağı + Python/HTML 'code' blokları",
            f"PDF: read={prep_pdf['read_ms']}ms, idx={prep_pdf['index_ms']}ms | RAG={rp['intent']} | Python={r_py['intent']} | HTML={r_html['intent']}",
            ms,
            ok,
        )

        # T16 — LoL Oyunu Sorusu (Web Sentezi + Sıfır Veritabanı Reddi)
        t0 = time.perf_counter()
        r_lol_web = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True}).json()
        r_lol_chat = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": False}).json()
        ms = (time.perf_counter() - t0) * 1000
        no_refusal = (
            "veritabanı" not in r_lol_web["answer"].lower()
            and "bilgi havuzunda" not in r_lol_web["answer"].lower()
            and "veritabanı" not in r_lol_chat["answer"].lower()
            and "bulunamadı" not in r_lol_chat["answer"].lower()
        )
        ok = (
            no_refusal
            and ("league of legends" in r_lol_web["answer"].lower() or "lol" in r_lol_web["answer"].lower())
            and r_lol_chat["intent"] == "chat"
            and r_lol_chat["sources"] == []
        )
        record(
            "T16",
            "Oyun & Genel Bilgi ('LoL oyununu biliyor musun?') — Web Sentezi & Sıfır RAG Reddi",
            "'LoL oyununu biliyor musun?' (use_web=True ve use_web=False)",
            "Web açıkken doğal web sentezi, kapalıyken doğrudan chat; asla 'veritabanı yok' reddi yok",
            f"web_on={r_lol_web['intent']}(src={len(r_lol_web['sources'])}) | web_off={r_lol_chat['intent']} | Yanıt: {_shorten(r_lol_web['answer'], 95)}",
            ms,
            ok,
        )

        # T17 — Özgür Gündelik Sohbet & Genel Sorular
        t0 = time.perf_counter()
        free_prompts = ["naber, bugün ne yapalım?", "film öner", "satranç açılışları neler?"]
        free_ok = True
        free_summary = []
        for fp in free_prompts:
            rf = client.post("/api/chat", json={"message": fp, "use_web": False}).json()
            low = rf["answer"].lower()
            if rf["intent"] != "chat" or rf["sources"] != [] or "veritabanı" in low or "bulunamadı" in low:
                free_ok = False
            free_summary.append(f"{fp!r}->{rf['intent']}(len={len(rf['answer'])})")
        ms = (time.perf_counter() - t0) * 1000
        record(
            "T17",
            "Özgür Gündelik Sohbet & Genel Kültür (Katı RAG Kilidi Kaldırıldı)",
            ", ".join(repr(x) for x in free_prompts),
            "Tümünde intent='chat', sources=[], 'veritabanı yok' reddi olmadan akıcı Türkçe yanıt",
            " | ".join(free_summary),
            ms,
            free_ok,
        )

        # T18 — Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory)
        t0 = time.perf_counter()
        sid = "report_memory_session_v4"
        m1 = client.post(
            "/api/chat",
            json={"message": "Python ile asal sayı kontrolü yapan fonksiyon yaz", "session_id": sid, "mode": "kodlama", "use_web": False},
        ).json()
        m2 = client.post(
            "/api/chat",
            json={"message": "az önce yazdığın kodu güncelle, hata kontrolü ekle", "session_id": sid, "mode": "kodlama", "use_web": False},
        ).json()
        m3 = client.post(
            "/api/chat",
            json={"message": "bunu biraz daha kısa anlat", "session_id": sid, "mode": "genel", "use_web": False},
        ).json()
        long_hist = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Mesaj {i}"} for i in range(12)
        ] + [
            {"role": "user", "content": "Benim adım Deniz."},
            {"role": "assistant", "content": "Memnun oldum Deniz!"},
        ]
        m4 = client.post("/api/chat", json={"message": "Benim adım neydi?", "history": long_hist, "use_web": False}).json()
        ms = (time.perf_counter() - t0) * 1000
        ok = (
            m1["intent"] == "code"
            and m2["intent"] == "code"
            and m2["history_used"] == 2
            and "asal_mi" in m2["answer"]
            and m3["intent"] == "chat"
            and m3["history_used"] == 4
            and len(m3["answer"]) < len(m2["answer"])
            and m4["history_used"] == 8
            and "Deniz" in m4["answer"]
        )
        record(
            "T18",
            "Çok Turlu Kayan Pencere Hafızası (Sliding Window Memory · 8 Mesaj)",
            "Kod yaz -> 'az önce yazdığın kodu güncelle' -> 'bunu biraz daha kısa anlat' + 14 mesajlık geçmiş",
            "Önceki kodu/bağlamı hatırlama, kısaltma ve pencereyi son 8 mesajla sınırlama",
            f"t2_hist={m2['history_used']}(asal_mi={('asal_mi' in m2['answer'])}) | t3_hist={m3['history_used']} | cap={m4['history_used']}(Deniz={('Deniz' in m4['answer'])})",
            ms,
            ok,
        )

        # T19 — 4 Tek Tıkla Asistan Modu (Persona Selector)
        t0 = time.perf_counter()
        modes_api = client.get("/api/modes").json()
        r_oz = client.post("/api/chat", json={"message": "kendini tanıt", "mode": "ozetleyici", "use_web": False}).json()
        r_kd = client.post("/api/chat", json={"message": "Python fibonacci fonksiyonu", "mode": "kodlama", "use_web": False}).json()
        r_an = client.post(
            "/api/chat",
            json={"message": "1-5 yıl çalışan işçinin yıllık ücretli izin süresi kaç gündür?", "mode": "analist", "use_web": False},
        ).json()
        ms = (time.perf_counter() - t0) * 1000
        mode_ids = {m["id"] for m in modes_api.get("modes", [])}
        ok = (
            mode_ids == {"genel", "analist", "kodlama", "ozetleyici"}
            and len({m["system_prompt"] for m in ASSISTANT_MODES.values()}) == 4
            and any(ln.strip().startswith("- ") for ln in r_oz["answer"].splitlines())
            and r_kd["intent"] == "code" and "```python" in r_kd["answer"]
            and r_an["intent"] == "rag" and "Belge Analizi" in r_an["answer"]
        )
        record(
            "T19",
            "4 Tek Tıkla Asistan Modu (Genel, Analist, Kodlama, Özetleyici)",
            "GET /api/modes + ozetleyici, kodlama ve analist mod çağrıları",
            "Her modda özel system prompt/temperature, Özetleyici'de madde listesi, Kodlama'da kod, Analist'te kaynaklı analiz",
            f"Modlar={sorted(mode_ids)} | Özetleyici=madde | Kodlama={r_kd['intent']} | Analist={r_an['intent']}",
            ms,
            ok,
        )

        # T20 — Web Zaman Aşımı Dayanıklılığı (Graceful Fallback)
        t0 = time.perf_counter()
        orig_web_fn = bilge_engine_mod.web_search_candidates

        async def _timeout_stub(*args, **kwargs):
            return []

        bilge_engine_mod.web_search_candidates = _timeout_stub
        try:
            r_to = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True})
        finally:
            bilge_engine_mod.web_search_candidates = orig_web_fn
        ms = (time.perf_counter() - t0) * 1000
        d_to = r_to.json()
        ok = (
            r_to.status_code == 200
            and d_to["intent"] == "chat"
            and "league of legends" in d_to["answer"].lower()
            and "veritabanı" not in d_to["answer"].lower()
        )
        record(
            "T20",
            "Web Zaman Aşımı Dayanıklılığı & Router Kesin Ayrımı",
            "Simüle edilmiş web zaman aşımında 'LoL oyununu biliyor musun?' (use_web=True)",
            "Hata vermeden HTTP 200 ile modelin kendi genel bilgisinden doğal Türkçe yanıt",
            f"HTTP {r_to.status_code} | Rota={d_to['intent']} | Yanıt: {_shorten(d_to['answer'], 100)}",
            ms,
            ok,
        )

        # T21 — Stop Token Listesi, StoppingCriteria, Token Limitleri & Meta-Yorum Koruması
        import torch

        t0 = time.perf_counter()

        class _MockTok:
            eos_token_id = 2
            unk_token_id = 0
            added_tokens_encoder = {"<|im_end|>": 151645, "<|eot_id|>": 128009, "<end_of_turn>": 107, "</s>": 2}

            def convert_tokens_to_ids(self, tok: str) -> int:
                return self.added_tokens_encoder.get(tok, 0)

            def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
                return "".join({10: "Merhaba! ", 11: "Yanıt şöyle olabilir: test"}.get(i, "") for i in ids)

        mt = _MockTok()
        stop_ids = collect_stop_token_ids(mt)
        p_chat = resolve_generation_params("chat", "genel")
        p_rag = resolve_generation_params("rag", "genel")
        p_code = resolve_generation_params("code", "kodlama")
        crit = StopOnPatternsCriteria(mt, prompt_length=2, stop_strings=STOP_STRINGS)
        crit_before = crit(torch.tensor([[1, 2, 10]]))
        crit_after = crit(torch.tensor([[1, 2, 10, 11]]))

        sf = StreamStopFilter(STOP_STRINGS)
        chunks_out: List[str] = []
        cut_triggered = False
        for tok_piece in ["Selam! ", "İyiyim, ", "teşekkürler.\n", "Kullanıcı ", "selamlaşmış, ", "Bu şekilde hem..."]:
            s_out, s_stop = sf.feed(tok_piece)
            if s_out:
                chunks_out.append(s_out)
            if s_stop:
                cut_triggered = True
                break
        cleaned_stream = "".join(chunks_out)
        cleaned_direct = sanitize_generated_output("<think>iç düşünce</think>\n\nMerhaba!\nKullanıcı: test<|im_end|>")
        think_clean = strip_thinking_blocks("<think>\n\n</think>\nSelam!")
        ms = (time.perf_counter() - t0) * 1000
        ok = (
            ANTI_META_RULE_TR in SYSTEM_PROMPT_TR
            and "asla uydurma; bilmediğini dürüstçe söyle." in SYSTEM_PROMPT_TR
            and stop_ids == [2, 151645, 128009, 107]
            and p_chat["max_new_tokens"] == 512
            and p_rag["max_new_tokens"] == 768
            and p_code["max_new_tokens"] == 768
            and p_chat["repetition_penalty"] == 1.08
            and p_chat["temperature"] == 0.5
            and p_chat["top_p"] == 0.9
            and (not crit_before)
            and crit_after
            and cut_triggered
            and cleaned_stream == "Selam! İyiyim, teşekkürler."
            and cleaned_direct == "Merhaba!"
            and think_clean == "Selam!"
        )
        record(
            "T21",
            "Qwen3-8B Stop Token Listesi, <think> Filtresi & Meta-Yorum Koruması",
            "unsloth/Qwen3-8B-bnb-4bit stop token ID'leri, <think>...</think> temizliği, StoppingCriteria & limitler",
            "chat=512 / rag&code=768, rep=1.08, T=0.5, top_p=0.9, <think> ve meta-yorum anında temizlenmeli",
            f"stop_ids={stop_ids} | chat={p_chat['max_new_tokens']}, rag={p_rag['max_new_tokens']} | cut={cut_triggered} | think='{think_clean}'",
            ms,
            ok,
        )

        # T22 — Kesin Web Kalite Filtresi (>= 0.35 Benzerlik Eşiği)
        t0 = time.perf_counter()
        orig_web_fn2 = bilge_engine_mod.web_search_candidates

        async def _junk_only(*args, **kwargs):
            return [
                {"source": "Web: Kahve Haberleri", "text": "Brezilya kahve ihracatı bu yıl yağışlar nedeniyle rekor kırdı."},
                {"source": "Web: Tarif Sitesi", "text": "Evde mercimek çorbası ve zeytinyağlı fasulye pişirmenin püf noktaları."},
            ]

        async def _mixed(*args, **kwargs):
            return [
                {
                    "source": "Wikipedia: League of Legends",
                    "text": "League of Legends (LoL), Riot Games tarafından geliştirilen çok oyunculu çevrimiçi savaş arenası (MOBA) video oyunudur.",
                },
                {"source": "Web: Alakasız Reklam", "text": "Kış lastiği kampanyası başladı, otomobil bakımında büyük indirim fırsatları."},
            ]

        try:
            bilge_engine_mod.web_search_candidates = _junk_only
            rj = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True}).json()
            bilge_engine_mod.web_search_candidates = _mixed
            rm = client.post("/api/chat", json={"message": "LoL oyununu biliyor musun?", "use_web": True}).json()
        finally:
            bilge_engine_mod.web_search_candidates = orig_web_fn2

        ms = (time.perf_counter() - t0) * 1000
        ok = (
            rj["sources"] == []
            and rj["intent"] == "chat"
            and rm["intent"] == "web"
            and len(rm["sources"]) == 1
            and rm["sources"][0]["score"] >= 0.35
            and "League of Legends" in rm["sources"][0]["source"]
        )
        record(
            "T22",
            "Kesin Web Kalite Filtresi (>= 0.35 Benzerlik Eşiği ile Çöp Eleme)",
            "Sadece çöp web sonuçları vs. 1 alakalı + 1 alakasız web sonucu ('LoL oyununu biliyor musun?')",
            "0.35 altı tüm çöp sonuçlar elenmeli (sources=[]); karma senaryoda yalnızca >= 0.35 kaynak kalmalı",
            f"junk_kept={len(rj['sources'])} (rota={rj['intent']}) | mix_kept={len(rm['sources'])} (skor={rm['sources'][0]['score'] if rm['sources'] else 0})",
            ms,
            ok,
        )

        # T23 — Gerçek HTML Sayfa Okuma (BeautifulSoup), Web Router & 5 Temalı Ayarlar Paneli
        t0 = time.perf_counter()
        sample_html = (
            "<html><head><script>bad()</script><style>x{}</style></head><body>"
            "<nav>Menü Giriş</nav><article id='mw-content-text'>"
            "<p>Q (Çelik Fırtına): İleri doğru kılıç darbesi savurur; iki yükten sonra kasırga gönderir.</p>"
            "<p>W (Rüzgâr Duvarı): Gelen tüm rakip atışlarını engelleyen bir duvar oluşturur.</p>"
            "</article><footer>Alt Bilgi</footer></body></html>"
        )
        scraped = extract_clean_html_text(sample_html, max_chars=2000)
        web_qs = [
            "Yasuo yetenekleri nelerdir?",
            "Göbeklitepe hikayesi nedir?",
            "Satrançta rok nasıl yapılır?",
            "Basketbolda turnike nasıl atılır?",
            "Yapay zeka tarihi araştırma",
        ]
        router_ok = all(bilge_engine.detect_intent(q, None, [], "genel")[0] == "web" for q in web_qs)
        ui_html = client.get("/").text
        ui_css = client.get("/static/styles.css").text
        themes_ok = all(
            f'[data-theme="{tid}"]' in ui_css
            for tid in ("copper-graphite", "forest-sage", "night-indigo", "bordeaux-anthracite", "paper-light")
        )
        no_cliche_blue = ("#0f172a" not in ui_css.lower()) and ("#38bdf8" not in ui_css.lower())
        ms = (time.perf_counter() - t0) * 1000
        ok = (
            "Çelik Fırtına" in scraped
            and "bad()" not in scraped
            and router_ok
            and "Sadece aşağıda verilen gerçek web metnindeki bilgileri kullan." in WEB_ZERO_HALLUCINATION_PROMPT
            and 'id="settingsDrawer"' in ui_html
            and themes_ok
            and no_cliche_blue
        )
        record(
            "T23",
            "Gerçek Web Sayfası Okuma (BeautifulSoup), Router & 5 Temalı Ayarlar UI",
            "HTML temizleme + 5 araştırma/yetenek sorusu + 5 temalı CSS değişken & Ayarlar çekmecesi kontrolü",
            "Temiz HTML metni, 5/5 web rotası, sıfır halüsinasyon talimatı, 5 tema & klişe mavisiz CSS",
            f"scraped_len={len(scraped)} | router_5of5={router_ok} | themes_5of5={themes_ok} | no_cliche_blue={no_cliche_blue}",
            ms,
            ok,
        )

        client.post("/api/documents/reset")

    return results


def run_24_diverse_scenarios() -> List[Dict[str, Any]]:
    """5 temel alanda (Genel, Analist, Kodlama, Özetleyici, Web) 24 soruluk hattı gerçek backend koduyla koşar."""
    from tests.test_diverse_prompts import PROMPTS_24, SYNTHETIC_CONTRACT_TEXT
    from backend.main import document_store
    from backend.tools import build_web_search_query

    rows: List[Dict[str, Any]] = []
    document_store.reset_to_defaults()
    bilge_engine.initialize()

    orig_web_fn = bilge_engine_mod.web_search_candidates

    async def _controlled_web_search(query: str, max_results: int = 3, history=None):
        q_built = build_web_search_query(query, history=history)
        low_q = q_built.lower()
        if "xyzfakeoyun999" in low_q:
            return [{"source": "Web: Alakasız Tarif", "text": "Zeytinyağlı taze fasulye nasıl pişirilir ve servis edilir."}]
        if "sova" in low_q or "valorant" in low_q:
            return [
                {
                    "source": "Web: Valorant Wiki — Sova",
                    "text": "Valorant Sova ajanının yetenekleri: Baykuş Dron (C), Şok Oku (Q), Keşif Oku (E) ve Avcının Hiddeti (X).",
                },
                {"source": "Web: Çöp Reklam", "text": "Kış lastiği indirimi ve otomobil sigorta kampanyası başladı."},
            ]
        if "doom" in low_q or "marvel" in low_q:
            return [
                {
                    "source": "Web: Marvel Sinematik Evreni — Avengers Doomsday",
                    "text": "Marvel Studios, Avengers: Doomsday filminde Doctor Doom (Dr. Doom) karakterini duyurdu.",
                }
            ]
        if "dolar" in low_q or "teknoloji" in low_q:
            return [
                {
                    "source": "Web: Ekonomi ve Teknoloji Özeti",
                    "text": "Bugün dolar kuru piyasa açılışında dalgalı seyrederken son teknoloji haberleri arasında 4-bit yerel yapay zekâ modelleri öne çıkıyor.",
                }
            ]
        return []

    bilge_engine_mod.web_search_candidates = _controlled_web_search
    try:
        with TestClient(app) as client:
            for case in PROMPTS_24:
                qid = case["id"]
                mode = case["mode"]
                use_web = case["use_web"]
                msg = case["message"]
                hist = case.get("history", [])
                attached_doc = None
                if case.get("attach_synthetic_contract"):
                    prep = client.post(
                        "/api/attachments/prepare",
                        files={"file": ("gider_sozlesme.txt", SYNTHETIC_CONTRACT_TEXT.encode("utf-8"), "text/plain")},
                    )
                    attached_doc = prep.json()["source_name"]

                det_intent, det_score = bilge_engine.detect_intent(
                    msg, attached_doc_source=attached_doc, history=hist, mode=mode, use_web=use_web
                )
                resp = client.post(
                    "/api/chat",
                    json={
                        "message": msg,
                        "mode": mode,
                        "use_web": use_web,
                        "history": hist,
                        "top_k": 4,
                        "min_score": 0.18,
                        "attached_doc_source": attached_doc,
                    },
                )
                d = resp.json()
                fin_intent = d["intent"]
                sources = d["sources"]
                rag_cnt = len(sources) if fin_intent == "rag" else 0
                web_cnt = len(sources) if fin_intent == "web" else 0
                ok = resp.status_code == 200 and det_intent == case["expected_route"] and d["mode"] == mode
                if case.get("expect_sources_exact") == 0:
                    ok = ok and len(sources) == 0
                if case.get("expect_only_source"):
                    ok = ok and all(s["source"] == case["expect_only_source"] for s in sources)
                if case.get("fake_entity_test"):
                    ok = ok and len(sources) == 0

                rows.append(
                    {
                        "id": qid,
                        "area": case["area"],
                        "mode": mode,
                        "route": f"{det_intent}→{fin_intent} ({det_score:.2f})",
                        "rag_cnt": rag_cnt,
                        "web_cnt": web_cnt,
                        "prompt_summary": f"sys={mode}, hist={len(hist)}, u='{msg.splitlines()[0][:28]}...'",
                        "status": "BAŞARILI" if ok else "BAŞARISIZ",
                    }
                )
                if attached_doc:
                    client.delete(f"/api/documents/{attached_doc}")
            client.post("/api/documents/reset")
    finally:
        bilge_engine_mod.web_search_candidates = orig_web_fn
    return rows


def write_markdown_report(
    results: List[Dict[str, Any]],
    out_path: Path,
    diverse_rows: List[Dict[str, Any]] | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "BAŞARILI")
    failed = total - passed
    div_rows = diverse_rows or []
    div_passed = sum(1 for r in div_rows if r["status"] == "BAŞARILI")

    lines: List[str] = [
        "# BİLGEM AI v4.0 Pro (%100 BİLGE) — Otomatik Test ve Değerlendirme Raporu",
        "",
        f"- **Rapor Tarihi:** {get_tr_date_str()} {get_tr_time_str()} (TR / UTC+3)",
        f"- **Çalışma Ortamı:** {platform.platform()} · Python {platform.python_version()}",
        f"- **Test Modu:** `BILGE_MODE=local_light` (4 GB VRAM güvenli yerel gerçek backend boru hattı · FastAPI `TestClient`)",
        f"- **Çekirdek API Testleri:** **{passed}/{total} BAŞARILI** (`{failed}` başarısız)",
        f"- **5 Alanlı 24 Soruluk Test Seti (`tests/test_diverse_prompts.py`):** **{div_passed}/{len(div_rows)} BAŞARILI**",
        "",
        "> Bu rapor [`tests/run_and_report.py`](../tests/run_and_report.py) betiği tarafından gerçek backend kodu ve FastAPI uç noktaları üzerinden otomatik olarak üretilmiştir. Yerel bilgisayarda 4 GB VRAM sınırı nedeniyle 8B LLM yüklenmemiştir; gerçek `Qwen3-8B` canlı doğrulaması için Colab Tunnel URL'i ile `BILGEM_LIVE_URL=<URL> python tests/test_diverse_prompts.py` çalıştırılır.",
        "",
        "## Test Senaryoları Özet Tablosu",
        "",
        "| ID | Senaryo | Süre (ms) | Durum | Not |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for r in results:
        lines.append(f"| `{r['id']}` | {r['name']} | {r['ms']} | **{r['status']}** | {r['note']} |")

    lines.extend(["", "## Detaylı Girdi / Beklenen Çıktı / Gerçek Çıktı Kayıtları", ""])
    for r in results:
        lines.extend(
            [
                f"### {r['id']} — {r['name']}",
                f"- **Girdi (Input):** {r['input']}",
                f"- **Beklenen Çıktı:** {r['expected']}",
                f"- **Gerçek Çıktı:** {r['actual']}",
                f"- **Süre:** `{r['ms']} ms`",
                f"- **Durum:** `{r['status']}`",
                f"- **Karşılaşılan Sorun / Not:** {r['note']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Sabit Yanıt Döngüsü Kök Sebep Teşhisi ve Uygulanan Düzeltmeler",
            "",
            "### Tespit Edilen Kök Sebepler",
            "1. **Sessiz LLM Yükleme Düşüşü + Tek Kalıp Yedek Metin:** GPU'da `Qwen3-8B` yükleme hatası olduğunda (veya yerel `local_light` modunda `llm_model is None` iken) `models_ready=True` dönüyor, Colab notebook `llm_ready` kontrolü yapmadan tüneli açıyor ve `_synthesize_casual_chat()` / `_synthesize_code_answer()` son satırları 24 sorudan 22'sine birebir aynı kalıp metni döndürüyordu.",
            "2. **Dense Embedding Kosinüs Şişmesi & `min_score=0.18` RAG Sızıntısı:** `Bilge-embedding-1B` benzerliği kelime örtüşmesi olmadan da yüksek (`>= 0.45`) çıkabildiği ve `stream_chat()` düşük UI kaydırıcı eşiğini (`0.18`) doğrudan uyguladığı için normal Türkçe sorular örnek belge havuzuna kilitleniyordu.",
            "3. **Mod ve Router Çakışmaları:** `_EXPLICIT_WEB_RESEARCH_PATTERNS` içindeki `'rehberi'` kelimesi `'Sağlık Rehberi belgesinde...'` sorusunu `web` rotasına kaçırıyor; geniş `'nedir'/'kimdir'/'oyun'` kelimeleri normal soruları yanlış rotaya sürüklüyor; `kodlama` ve `ozetleyici` modları kendi özel yönlendirmesine sahip olmadığı için eziliyordu. Kısa web takip soruları (`'Dr. Doom değil mi?'`) önceki tur bağlamını almıyordu.",
            "4. **`<think>` Temizleyici & GPU Akış Hata Yutma:** `StreamStopFilter` ve `strip_thinking_blocks()` kod blokları/satır içi `` `<think>` `` etiketlerini yanlışlıkla kesebiliyor; `_run_generate()` içindeki hatalar sessizce yutulabiliyordu.",
            "",
            "### Uygulanan Düzeltmeler",
            "- **Mod-Öncelikli Sızıntısız Router:** `kodlama` modu doğrudan `code`, `ozetleyici` yapıştırılan metinlerde sıfır RAG ile `chat` (belge adı verilirse yalnızca o belgeye `rag`), `analist` adı geçen belge filtreli (`allowed_sources`) ve sıkı eşikli (`min_kw_score` korumalı) `rag`, `genel` ise yüksek eşikli korumalı `chat` / bağlamlı `web` rotasına alındı.",
            "- **Kod-Bloğu-Korumalı `<think>` & Stop Temizliği:** `strip_thinking_blocks()` ve `StreamStopFilter` yalnızca yanıt başındaki Qwen3 `<think>` bloğunu temizler; Markdown `` ```...``` `` ve satır içi kodlara dokunmaz.",
            "- **Şeffaf `[BİLGE DEBUG]` Loglama & Güvenli GPU Üretimi:** Tüm `except` blokları `[BİLGE DEBUG]` ile loglandı; `_run_generate()` `model.device` + `streamer.end()` + `enable_thinking=False` fallback ön-dolgusu ile güçlendirildi; Colab notebook `llm_ready=False` durumunda kritik uyarı verir; frontend SSE ayrıştırıcı `\r\n` ve boş akış koruması eklendi.",
            "",
        ]
    )

    if div_rows:
        lines.extend(
            [
                "## 5 Temel Alan — 24 Soruluk Rastgele & Tuzak Test Tablosu",
                "",
                "| ID | Alan | Mod | Seçilen Rota | RAG Parça | Web Sonuç | Prompt Özeti | Durum |",
                "| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |",
            ]
        )
        for dr in div_rows:
            lines.append(
                f"| `{dr['id']}` | {dr['area']} | `{dr['mode']}` | `{dr['route']}` | "
                f"{dr['rag_cnt']} | {dr['web_cnt']} | `{dr['prompt_summary']}` | **{dr['status']}** |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    all_results = run_all_scenarios()
    diverse_results = run_24_diverse_scenarios()
    report_file = PROJECT_ROOT / "docs" / "test_raporu.md"
    write_markdown_report(all_results, report_file, diverse_rows=diverse_results)
    passed_cnt = sum(1 for r in all_results if r["status"] == "BAŞARILI")
    div_ok = sum(1 for r in diverse_results if r["status"] == "BAŞARILI")
    print(f"TEST REPORT GENERATED: {report_file} ({passed_cnt}/{len(all_results)} CORE + {div_ok}/{len(diverse_results)} DIVERSE PASSED)")
    if passed_cnt != len(all_results) or div_ok != len(diverse_results):
        sys.exit(1)
