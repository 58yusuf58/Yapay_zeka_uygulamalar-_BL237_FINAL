"""
Uygulama yapılandırma modülü (v3.1).

Tüm gizli anahtarlar (HF_TOKEN, COLAB_API_KEY vb.) yalnızca `.env` dosyası veya
işletim sistemi ortam değişkenlerinden okunur; kaynak kod içine kesinlikle yazılmaz.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Proje kök dizinindeki .env dosyasını yükle (varsa)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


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

    app_name: str = "BİLGEM AI v3.1 — Multimodal BİLGE Asistan"
    app_version: str = "3.1.0"

    # Çalışma modu: auto | gpu_full | local_light | colab_bridge
    bilge_mode: str = os.getenv("BILGE_MODE", "auto").strip().lower()

    # Çekirdek modeller: Bilge-embedding-1B (FP16) + Qwen2.5-VL-7B-Instruct (4-bit NF4)
    bilge_embedding_model: str = os.getenv(
        "BILGE_EMBEDDING_MODEL", "BILGEM-AI/Bilge-embedding-1B"
    ).strip()
    bilge_vlm_model: str = os.getenv(
        "BILGE_VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"
    ).strip()
    enable_vlm_generation: str = os.getenv("ENABLE_VLM_GENERATION", "auto").strip().lower()

    # Hız ve VRAM optimizasyonu: Qwen2.5-VL görsel üst piksel sınırı (512 * 28 * 28)
    vlm_max_pixels: int = _get_env_int("VLM_MAX_PIXELS", 512 * 28 * 28)

    # Gizli erişim anahtarları — yalnızca ortam değişkeninden okunur
    hf_token: str = os.getenv("HF_TOKEN", "").strip()
    colab_api_url: str = os.getenv("COLAB_API_URL", "").strip().rstrip("/")
    colab_api_key: str = os.getenv("COLAB_API_KEY", "").strip()

    # Sunucu ve güvenlik sınırları
    host: str = os.getenv("HOST", "0.0.0.0").strip()
    port: int = _get_env_int("PORT", 8000)
    cors_origins: str = os.getenv("CORS_ORIGINS", "*").strip()
    default_top_k: int = _get_env_int("DEFAULT_TOP_K", 4)
    default_min_score: float = _get_env_float("DEFAULT_MIN_SCORE", 0.18)
    max_upload_mb: int = _get_env_int("MAX_UPLOAD_MB", 10)
    max_message_chars: int = _get_env_int("MAX_MESSAGE_CHARS", 4000)

    def safe_public_dict(self) -> dict:
        """Gizli anahtarları dışarı sızdırmadan genel yapılandırmayı döndürür."""
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "configured_mode": self.bilge_mode,
            "embedding_model": self.bilge_embedding_model,
            "multimodal_model": self.bilge_vlm_model,
            "vlm_max_pixels": self.vlm_max_pixels,
            "image_generation_enabled": False,
            "huggingface_auth_ready": bool(self.hf_token),
            "colab_bridge_configured": bool(self.colab_api_url),
            "default_top_k": self.default_top_k,
            "default_min_score": self.default_min_score,
            "max_upload_mb": self.max_upload_mb,
        }


settings = Settings()
