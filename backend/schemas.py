"""FastAPI istek ve yanıt şemaları (Pydantic v2)."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class HistoryMessage(BaseModel):
    """Sohbet geçmişindeki tek bir mesajı temsil eder."""

    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., max_length=8000)


class ChatRequest(BaseModel):
    """Sohbet ve akış (streaming) uç noktaları için giriş şeması."""

    message: str = Field(..., description="Kullanıcının Türkçe veya teknik sorgusu.")
    history: List[HistoryMessage] = Field(default_factory=list)
    top_k: int = Field(default=4, ge=1, le=10)
    min_score: float = Field(default=0.18, ge=0.0, le=0.95)
    use_web: bool = Field(default=True, description="Havuzda sonuç yoksa web araması yap.")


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
    sources: List[SourceItem] = Field(default_factory=list)
    latency_ms: float
    stage_timings: Dict[str, float] = Field(default_factory=dict)
    engine_mode: str


class AddTextRequest(BaseModel):
    """Bilgi havuzuna elle metin ekleme isteği."""

    text: str = Field(..., min_length=1, max_length=100_000)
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


class HealthResponse(BaseModel):
    """Sistem sağlık ve aktif BİLGE çalışma durumu yanıtı."""

    status: str
    engine_mode: str
    engine_label: str
    device: str
    vram_status: str
    total_chunks: int
    total_sources: int
    config: Dict[str, object]
    server_time_tr: str
