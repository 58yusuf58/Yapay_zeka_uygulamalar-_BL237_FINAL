"""FastAPI istek ve yanıt şemaları (Pydantic v2 — v4.0 Pro)."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    """Sohbet geçmişindeki tek bir mesajı temsil eder."""

    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., max_length=8000)


class ChatRequest(BaseModel):
    """Sohbet, belge RAG, 3 katmanlı hafıza ve mod seçicili akış giriş şeması."""

    message: str = Field(default="", description="Kullanıcının Türkçe veya teknik sorgusu.")
    history: List[HistoryMessage] = Field(default_factory=list)
    session_id: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Üç katmanlı oturum hafızası için izole oturum kimliği.",
    )
    mode: str = Field(
        default="genel",
        pattern="^(genel|analist|kodlama|ozetleyici)$",
        description="Asistan modu: genel | analist | kodlama | ozetleyici.",
    )
    top_k: int = Field(default=4, ge=1, le=10)
    min_score: float = Field(default=0.45, ge=0.0, le=0.95)
    use_web: bool = Field(default=True, description="Güncel bilgi gerektiğinde web araması yap.")
    # '+' butonuyla eklenen belge kaynağı (yalnızca PDF/DOCX/TXT/MD/CSV)
    attached_doc_source: Optional[str] = Field(default=None, max_length=160)


class SourceItem(BaseModel):
    """Anlamsal aramada bulunan kaynak pasaj bilgisi."""

    text: str
    source: str
    score: float
    vec_score: float
    kw_score: float


class ChatResponse(BaseModel):
    """Tek seferlik sohbet (non-streaming) yanıt modeli."""

    answer: str
    intent: str
    intent_score: float
    origin: str
    mode: str = "genel"
    history_used: int = 0
    sources: List[SourceItem] = Field(default_factory=list)
    latency_ms: float
    stage_timings: Dict[str, float] = Field(default_factory=dict)
    engine_mode: str
    agent_path: str = "fast_path"
    sub_queries: List[str] = Field(default_factory=list)
    memory_facts: Dict[str, str] = Field(default_factory=dict)


class MemorySnapshotResponse(BaseModel):
    """Belirli bir oturumun 3 katmanlı hafıza özeti (UI popover ve testler için)."""

    session_id: str
    facts: Dict[str, str] = Field(default_factory=dict)
    turn_count: int = 0
    window_messages: int = 0
    rolling_summary_count: int = 0
    rolling_summary: List[str] = Field(default_factory=list)
    semantic_indexed_turns: int = 0
    last_topic: str = ""
    has_code: bool = False


class AttachmentPrepareResponse(BaseModel):
    """Sohbet içi '+' butonuyla yüklenen belgenin okuma ve indeksleme sonucu."""

    status: str
    filename: str
    source_name: str
    chunks_added: int
    total_chunks: int
    read_ms: float
    index_ms: float
    total_ms: float
    pdf_engine: str
    preview: str


class AddTextRequest(BaseModel):
    """Bilgi havuzuna elle metin ekleme isteği."""

    text: str = Field(..., min_length=1, max_length=200_000)
    source_name: str = Field(default="Kullanıcı Metni", min_length=1, max_length=120)


class DocumentSourceInfo(BaseModel):
    """İndekslenmiş tek bir belgenin özet bilgisi."""

    source: str
    chunk_count: int
    char_count: int


class DocumentListResponse(BaseModel):
    """Bilgi havuzu özet yanıtı."""

    total_sources: int
    total_chunks: int
    sources: List[DocumentSourceInfo]
    embedding_ready: bool
    pdf_engine: str


class HealthResponse(BaseModel):
    """Sistem sağlık, pre-load hazır durumu ve aktif motor özeti."""

    status: str
    models_ready: bool
    embedding_ready: bool
    llm_ready: bool
    pdf_engine: str
    engine_mode: str
    engine_label: str
    device: str
    vram_status: str
    total_chunks: int
    total_sources: int
    config: Dict[str, object]
    server_time_tr: str
