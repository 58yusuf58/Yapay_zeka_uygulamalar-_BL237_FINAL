# Güvenlik Politikası (`SECURITY.md`)

## 1. Gizli Anahtar ve Veri Koruması
- Kodda, notebook'ta, testlerde ve belgelerde API anahtarı, `HF_TOKEN`, şifre veya kişisel veri tutulmaz.
- `HF_TOKEN` yalnızca Colab Secrets veya Git dışındaki yerel `.env` dosyasından okunur.
- CI iş akışları (`.github/workflows/`) her gönderimde gizli anahtar ve yerel dosya yolu taraması yapar.

## 2. Dosya Yükleme Güvenliği (`DocumentProcessor`)
- **İzinli uzantılar:** Belge `.pdf`, `.docx`, `.txt`, `.md`, `.csv` (en fazla `20 MB`); görsel `.png`, `.jpg`, `.jpeg`, `.webp` (en fazla `15 MB`).
- **İçerik doğrulama:** PDF `%PDF-` başlığı, DOCX ZIP/OOXML yapısı, düz metin null-byte kontrolü, görseller `PIL.Image.verify()`.
- **Yol güvenliği:** `sanitize_filename()` `../` ve geçersiz yol karakterlerini engeller.

## 3. Prompt Injection ve Kod Güvenliği
- Yüklenen belgeler ve web sayfaları yalnızca bilgi kaynağı olarak işlenir; bilinen enjeksiyon kalıpları `detect_prompt_injection()` ile işaretlenir.
- **Belge** modunda kaynak bulunamazsa belge dışı yanıt üretilmez.
- Matematik motoru `eval()`/`exec()` kullanmaz; yalnızca kısıtlı `ast` ve `SymPy` çalıştırır. Kod blokları çalıştırılmaz, yalnızca `ast.parse()` ile doğrulanır.

## 4. Model Beyaz Listesi ve Oturum İzolasyonu
- `ModelManager.validate_model_id()` yalnızca `TRUSTED_MODEL_IDS` listesindeki modelleri kabul eder.
- Her oturumun geçmişi, RAG indeksi ve geçici dosyaları ayrı `SessionContext` alanında izole edilir.
