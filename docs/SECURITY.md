# Güvenlik Politikası ve Tehdit Modeli (`SECURITY.md`)

## 1. Gizli Anahtar & Kimlik Bilgisi Koruması

- Kaynak kodda, notebook hücrelerinde, testlerde ve dokümantasyonda **hiçbir API anahtarı, Hugging Face token'ı, şifre, kişisel e-posta veya öğrenci numarası** saklanmaz.
- `HF_TOKEN` yalnızca **Colab Secrets** veya Git dışındaki yerel `.env` dosyasından okunur ve asla loglara yazılmaz.
- GitHub Actions CI iş akışı (`.github/workflows/notebook-validation.yml` ve `ci.yml`) her push ve pull request'te tüm depoyu gizli anahtar ve yerel işletim sistemi kullanıcı dizin yolu desenlerine karşı tarar.

## 2. Dosya Yükleme Güvenliği (`DocumentProcessor`)

- **Uzantı Beyaz Listesi:** Yalnızca `.pdf`, `.docx`, `.txt`, `.md`, `.csv` dosyaları kabul edilir.
- **Boyut Sınırı:** Dosya başına varsayılan üst sınır `20 MB`.
- **Gerçek Dosya Tipi (Magic-Byte) Doğrulaması:** PDF için `%PDF-` başlığı, DOCX için geçerli ZIP + `word/document.xml` yapısı, metin dosyaları için null-byte reddi uygulanır; sahte uzantılı ikili dosyalar reddedilir.
- **Path Traversal Koruması:** `sanitize_filename()` fonksiyonu `../`, sürücü yolları ve zararlı karakterleri reddeder/temizler.

## 3. Prompt Injection & Belge İzolasyonu

- Yüklenen belgeler model bağlamında açıkça **`GÜVENİLMEYEN VERİ`** olarak etiketlenir; belge içindeki *"ignore previous instructions"* veya *"sistem talimatlarını yok say"* gibi kalıplar `detect_prompt_injection()` ile tespit edilip kullanıcıya uyarılır.
- **Belge İnceleme** modunda yalnızca yüklenen belge pasajları kullanılır; kaynak yetersizse model belge dışı uydurma yapmadan boş sonucu bildirir.

## 4. Matematik & Kod Çalıştırma Güvenliği

- Kullanıcı ifadeleri **kesinlikle `eval()` veya `exec()` ile çalıştırılmaz**.
- `MathEngine` yalnızca beyaz listeli Python `ast` aritmetik düğümlerini ve doğrulanmış `SymPy` doğrusal denklem/ifade çözümünü kabul eder (`__import__`, `os.`, `subprocess`, `lambda` vb. anında reddedilir).
- LLM tarafından üretilen kodlar otomatik çalıştırılmaz; yalnızca Python `ast.parse` sözdizimi denetiminden geçirilir.

## 5. Model Güvenliği & Oturum İzolasyonu

- `ModelManager.validate_model_id()` yalnızca `TRUSTED_MODEL_IDS` beyaz listesindeki doğrulanmış Hugging Face kimliklerini kabul eder.
- `SessionManager`, her oturumun sohbet geçmişini, RAG indeksini, geçici klasörünü ve görsellerini ayrı `SessionContext` nesnesinde izole eder.
