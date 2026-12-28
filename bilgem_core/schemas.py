"""Doğrulamalı Pydantic v2 veri modelleri (bilgem_core)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

BILGEM_CORE_VERSION = "5.5.0"


IntentLabel = Literal[
    "casual_conversation",
    "research_analysis",
    "coding_debugging",
    "document_analysis",
    "mathematical_reasoning",
    "image_understanding",
    "image_generation",
    "web_research",
    "datetime_utility",
]

ReasoningLevel = Literal["low", "medium", "high"]
HardwareTier = Literal["A100_80GB_ULTRA", "A100_40GB", "L4_PRO", "T4_ECO", "CPU_FALLBACK"]
MemoryProfileKey = Literal["auto", "pro_32b", "balanced_14b", "fast_8b", "ultra_light", "cpu_fallback"]
RuntimeHealthStatus = Literal["loading", "ready", "switching", "error"]


class HardwareInfo(BaseModel):
    """Çalışma anında gerçek ölçümlerle tespit edilen donanım bilgisi."""

    gpu_name: str = "CPU"
    cuda_available: bool = False
    total_vram_gb: float = 0.0
    free_vram_gb: float = 0.0
    used_vram_gb: float = 0.0
    cuda_version: Optional[str] = None
    pytorch_version: str = ""
    compute_capability: Optional[Tuple[int, int]] = None
    bf16_supported: bool = False
    tf32_enabled: bool = False
    system_ram_gb: float = 0.0
    available_ram_gb: float = 0.0
    os_name: str = ""


class HardwareProfile(BaseModel):
    """Donanıma göre otomatik seçilen model, bellek ve üretim profili."""

    tier: HardwareTier
    display_name: str
    embedding_model_id: str = "BILGEM-AI/Bilge-embedding-1B"
    embedding_device: str = "cuda"
    llm_model_id: str
    llm_load_in_4bit: bool = True
    llm_backend: Literal["transformers", "llama_cpp"] = "transformers"
    llm_gguf_filename: Optional[str] = None
    t4_llm_preset: str = "bilge_9b_q4"
    tr_specialist_model_id: Optional[str] = None
    tr_specialist_load_in_4bit: bool = False
    vlm_model_id: Optional[str] = "Qwen/Qwen2-VL-7B-Instruct"
    vlm_supported: bool = True
    image_gen_model_id: Optional[str] = "stabilityai/sdxl-turbo"
    image_gen_supported: bool = True
    compute_dtype: str = "float16"
    use_sdpa: bool = True
    max_context_tokens: int = 4096
    max_new_tokens_cap: int = 1024
    embed_batch_size: int = 32
    vlm_max_resolution: Tuple[int, int] = (512, 512)
    vlm_max_new_tokens: int = 256
    image_gen_resolution: Tuple[int, int] = (512, 512)
    image_gen_steps: int = 4
    image_gen_guidance: float = 0.0
    allow_concurrent_models: bool = False
    warm_preload_experts: bool = False
    safety_margin_gb: float = 2.0
    memory_profile_key: str = "fast_8b"
    vram_ceiling_ratio: float = 0.85


class RouteDecision(BaseModel):
    """BİLGE-1B 9 sınıflı akıllı yönlendiricinin doğrulamalı karar çıktısı."""

    intent: IntentLabel
    secondary_intents: List[IntentLabel] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_level: ReasoningLevel = "low"
    requires_rag: bool = False
    requires_web: bool = False
    requires_vision: bool = False
    requires_image_generation: bool = False
    requires_math: bool = False
    requires_datetime: bool = False
    selected_model: str = "bilgem-cekirdek"
    max_new_tokens: int = 512
    overridden_by_mode: Optional[str] = None
    routing_ms: float = 0.0
    rationale: str = ""


class ChunkRecord(BaseModel):
    """Belge işleme hattından çıkan sayfa numaralı metin parçası."""

    chunk_id: str
    source: str
    page: int = 1
    text: str
    char_count: int = 0
    has_injection_warning: bool = False


class SearchResult(BaseModel):
    """Hibrit arama (Semantik + BM25) veya canlı web sonucu."""

    chunk_id: str
    source: str
    page: int = 1
    text: str
    score: float = Field(ge=0.0, le=1.0)
    semantic_score: float = Field(ge=0.0, le=1.0)
    keyword_score: float = Field(ge=0.0, le=1.0)
    relation_note: str = ""
    url: Optional[str] = None


class ClaimVerification(BaseModel):
    """BİLGE-Ground Check tekil iddia doğrulama kaydı."""

    claim: str
    status: Literal["supported", "partially_supported", "unsupported"]
    similarity_score: float = Field(ge=0.0, le=1.0)
    lexical_overlap: float = Field(ge=0.0, le=1.0)
    best_source: Optional[str] = None
    best_page: Optional[int] = None
    negation_warning: bool = False


class GroundCheckReport(BaseModel):
    """BİLGE-Ground Check kaynak tutarlılık raporu (kalibre edilmemiş örtüşme uyarısı dahil)."""

    support_ratio_pct: float = Field(ge=0.0, le=100.0)
    supported_count: int = 0
    partially_supported_count: int = 0
    unsupported_count: int = 0
    total_claims: int = 0
    truncated_claims: int = 0
    negation_warnings: int = 0
    status_label: str = "Kaynak yetersiz"
    needs_regeneration: bool = False
    disclaimer: str = (
        "Not: Kaynak desteği skoru anlamsal + sözcüksel örtüşme ölçümüdür; "
        "istatistiksel olarak kalibre edilmiş kesin doğruluk olasılığı değildir."
    )
    claims: List[ClaimVerification] = Field(default_factory=list)


class RAGSettings(BaseModel):
    """Kullanıcı tarafından özelleştirilebilir RAG parametreleri."""

    chunk_size: int = Field(default=800, ge=200, le=2000)
    chunk_overlap: int = Field(default=120, ge=0, le=500)
    similarity_threshold: float = Field(default=0.25, ge=0.0, le=0.95)
    top_k: int = Field(default=5, ge=1, le=12)
    enable_reranking: bool = True
    max_sources_display: int = Field(default=5, ge=1, le=10)


class TelemetryEvent(BaseModel):
    """Çalışma zamanı performans ölçüm kaydı."""

    operation: str
    duration_ms: float
    ttft_ms: Optional[float] = None
    tokens_per_sec: Optional[float] = None
    vram_used_gb: float = 0.0
    ram_used_gb: float = 0.0
    extra: Dict[str, Any] = Field(default_factory=dict)
