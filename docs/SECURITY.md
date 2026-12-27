# Güvenlik Politikası (`SECURITY.md`)

## 1. Gizli Anahtar ve Kişisel Veri Koruması

- Kaynak kodda, Jupyter defterinde, test dosyalarında ve dokümantasyonda API anahtarı, Hugging Face token'ı, şifre veya kişisel bilgi saklanmaz.
- `HF_TOKEN` yalnızca Colab Secrets üzerinden veya Git dışındaki yerel `.env` dosyasından okunur ve log çıktılarına yazılmaz.
- GitHub Actions CI iş akışları (`.github/workflows/ci.yml` ve `notebook-validation.yml`), her gönderimde tüm depoyu gizli anahtar ve yerel işletim sistemi yol desenlerine karşı otomatik olarak tarar.

## 2. Dosya Yükleme Güvenliği (`DocumentProcessor`)

- **Uzantı Beyaz Listesi:** Belgeler için yalnızca `.pdf`, `.docx`, `.txt`, `.md`, `.csv`; görseller için `.png`, `.jpg`, `.jpeg`, `.webp` kabul edilir.
- **Boyut Sınırları:** Belge başına en fazla `20 MB`, görsel başına en fazla `15 MB`.
- **Magic-Byte Doğrulaması:** PDF dosyaları `%PDF-` başlığı, DOCX dosyaları geçerli ZIP/OOXML ve `word/document.xml` içeriği, düz metin dosyaları null-byte kontrolü, görseller ise `PIL.Image.verify()` ile doğrulanır.
- **Path Traversal Koruması:** `sanitize_filename()`, `../`, sürücü yolları ve zararlı karakterleri reddeder veya güvenli hâle getirir.

## 3. Prompt Injection ve Belge İzolasyonu

- Sistem talimatı, yüklenen belgeler ve web sayfalarının yalnızca bilgi kaynağı olduğunu açıkça belirtir ve belge içi yönlendirme girişimlerini yok sayar.
- `detect_prompt_injection()`, bilinen talimat enjeksiyonu kalıplarını parça düzeyinde işaretleyerek yükleme yanıtında raporlar.
- **Belge** modunda yalnızca yüklenen belgelerden gelen pasajlar kullanılır; yeterli kaynak yoksa sistem belge dışı üretim yapmaz.

## 4. Matematik ve Kod Doğrulama Güvenliği

- Kullanıcı girdileri kesinlikle `eval()` veya `exec()` ile çalıştırılmaz.
- `MathEngine`, yalnızca izin verilen Python `ast` aritmetik düğümlerini ve kısıtlı `SymPy` doğrusal denklem çözümünü değerlendirir.
- Kodlama modunda üretilen Python blokları çalıştırılmaz; yalnızca `ast.parse()` ile sözdizimi açısından denetlenir.

## 5. Model Beyaz Listesi ve Oturum İzolasyonu

- `ModelManager.validate_model_id()`, yalnızca `TRUSTED_MODEL_IDS` beyaz listesindeki doğrulanmış Hugging Face model kimliklerinin yüklenmesine izin verir.
- `SessionManager`, her kullanıcı oturumunun sohbet geçmişini, RAG indeksini, anlamsal belleğini ve geçici dosyalarını ayrı `SessionContext` alanlarında izole eder; oturum silindiğinde geçici dizinler temizlenir.
