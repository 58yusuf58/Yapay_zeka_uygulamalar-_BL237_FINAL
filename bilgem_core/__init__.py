"""
BİLGEM AI — Modüler Çekirdek Mimari Paketi (`bilgem_core`).

TÜBİTAK BİLGEM `Bilge-embedding-1B` merkez yönlendiricisi, hibrit RAG (Semantik + BM25),
BİLGE-Ground Check, donanım duyarlı model/VRAM yöneticisi (A100/H100/L4/T4/CPU),
7 çalışma modu, oturum izolasyonu, canlı SSE streaming motoru ve Pro Web Arayüzünü içerir.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from bilgem_core.schemas import BILGEM_CORE_VERSION

__version__ = BILGEM_CORE_VERSION

from bilgem_core.hardware import HardwareManager, ModelManager
from bilgem_core.router import BilgeIntentRouter, LocalBilgeEmbedder, has_live_web_trigger
from bilgem_core.rag import BM25Index, DocumentProcessor, HybridRAGPipeline
from bilgem_core.ground_check import BilgeGroundChecker
from bilgem_core.tools import DateTimeTool, MathEngine, WebResearchTool, safe_math
from bilgem_core.modes import (
    OPERATING_MODES,
    REASONING_PROFILES,
    build_analysis_summary,
    extract_thinking_and_answer,
    format_thinking_details,
    strip_internal_reasoning,
)
from bilgem_core.session import DualLayerMemory, SessionManager, TelemetryTracker
from bilgem_core.engine import BilgemPlatform
from bilgem_core.server import create_app, start_colab_web_server, stop_web_server

__all__ = [
    "__version__",
    "HardwareManager",
    "ModelManager",
    "BilgeIntentRouter",
    "LocalBilgeEmbedder",
    "has_live_web_trigger",
    "BM25Index",
    "DocumentProcessor",
    "HybridRAGPipeline",
    "BilgeGroundChecker",
    "DateTimeTool",
    "MathEngine",
    "WebResearchTool",
    "safe_math",
    "OPERATING_MODES",
    "REASONING_PROFILES",
    "build_analysis_summary",
    "extract_thinking_and_answer",
    "format_thinking_details",
    "strip_internal_reasoning",
    "DualLayerMemory",
    "SessionManager",
    "TelemetryTracker",
    "BilgemPlatform",
    "create_app",
    "start_colab_web_server",
    "stop_web_server",
]
