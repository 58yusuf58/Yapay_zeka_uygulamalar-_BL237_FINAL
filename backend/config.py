"""
Uygulama yapılandırma modülü (v4.0 Pro — Colab T4 GPU · Qwen3-8B + Bilge-embedding-1B).

Tüm gizli anahtarlar (`HF_TOKEN` vb.) yalnızca `.env` dosyası veya işletim sistemi
ortam değişkenlerinden okunur; kaynak kod içine kesinlikle yazılmaz.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Proje kök dizinindeki .env dosyasını yükle (varsa)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Hugging Face yüksek hızlı paralel model indirme (hf_transfer) varsayılan aktif
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def _get_env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def _get_env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Merkezi uygulama ayarları (salt okunur)."""

    app_name: str = "BİLGEM AI v4.0 Pro"
    app_version: str = "4.0.0"

    # Çalışma modu: auto | gpu_full | no_llm (yerel boru hattı testi için)
    bilge_mode: str = os.getenv("BILGE_MODE", "auto").strip().lower()

    # Çekirdek modeller (Colab T4 15 GB VRAM): Bilge-embedding-1B (CUDA FP16) + unsloth/Qwen3-8B-bnb-4bit
    bilge_embedding_model: str = os.getenv(
        "BILGE_EMBEDDING_MODEL", "BILGEM-AI/Bilge-embedding-1B"
    ).strip()
    bilge_embedding_device: str = os.getenv("BILGE_EMBEDDING_DEVICE", "cuda").strip().lower()
    bilge_llm_model: str = os.getenv(
        "BILGE_LLM_MODEL", "unsloth/Qwen3-8B-bnb-4bit"
    ).strip()
    enable_llm_generation: str = os.getenv("ENABLE_LLM_GENERATION", "auto").strip().lower()
    embed_batch_size: int = _get_env_int("EMBED_BATCH_SIZE", 64)

    # Gizli erişim anahtarı — HF_TOKEN veya HUGGING_FACE_HUB_TOKEN ortam değişkeninden okunur
    hf_token: str = (
        os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGING_FACE_HUB_TOKEN", "").strip()
    )

    # Sunucu, 3 katmanlı hafıza, router ve güvenlik sınırları
    host: str = os.getenv("HOST", "0.0.0.0").strip()
    port: int = _get_env_int("PORT", 8000)
    cors_origins: str = os.getenv("CORS_ORIGINS", "*").strip()
    default_top_k: int = _get_env_int("DEFAULT_TOP_K", 4)
    default_min_score: float = _get_env_float("DEFAULT_MIN_SCORE", 0.45)
    auto_rag_threshold: float = _get_env_float("AUTO_RAG_THRESHOLD", 0.45)
    web_min_score: float = _get_env_float("WEB_MIN_SCORE", 0.35)
    history_window_size: int = _get_env_int("HISTORY_WINDOW_SIZE", 10)
    max_upload_mb: int = _get_env_int("MAX_UPLOAD_MB", 20)
    max_message_chars: int = _get_env_int("MAX_MESSAGE_CHARS", 4000)

    def safe_public_dict(self) -> dict:
        """Gizli anahtarları dışarı sızdırmadan genel yapılandırmayı döndürür."""
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "configured_mode": self.bilge_mode,
            "embedding_model": self.bilge_embedding_model,
            "embedding_device": self.bilge_embedding_device,
            "llm_model": self.bilge_llm_model,
            "embed_batch_size": self.embed_batch_size,
            "huggingface_auth_ready": bool(self.hf_token),
            "default_top_k": self.default_top_k,
            "default_min_score": self.default_min_score,
            "auto_rag_threshold": self.auto_rag_threshold,
            "web_min_score": self.web_min_score,
            "history_window_size": self.history_window_size,
            "max_upload_mb": self.max_upload_mb,
        }


settings = Settings()
