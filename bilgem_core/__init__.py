"""
BİLGEM AI — Modüler Çekirdek Mimari Paketi (`bilgem_core`).

TÜBİTAK BİLGEM `Bilge-embedding-1B` merkez yönlendiricisi, hibrit RAG (Semantik + BM25),
BİLGE-Ground Check, donanım duyarlı model/VRAM yöneticisi (A100/H100/L4/T4/CPU),
7 çalışma modu, oturum izolasyonu, canlı streaming motoru ve modern Gradio arayüzünü içerir.
"""

__version__ = "5.1.0"

from bilgem_core.hardware import HardwareManager, ModelManager
from bilgem_core.router import BilgeIntentRouter, LocalBilgeEmbedder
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
from bilgem_core.session import SessionManager, TelemetryTracker
from bilgem_core.engine import BilgemPlatform
from bilgem_core.server import create_app, start_colab_web_server, stop_web_server
from bilgem_core.ui import build_gradio_app, build_ui, launch_gradio_app

__all__ = [
    "__version__",
    "HardwareManager",
    "ModelManager",
    "BilgeIntentRouter",
    "LocalBilgeEmbedder",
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
    "SessionManager",
    "TelemetryTracker",
    "BilgemPlatform",
    "create_app",
    "start_colab_web_server",
    "stop_web_server",
    "build_gradio_app",
    "build_ui",
    "launch_gradio_app",
]
