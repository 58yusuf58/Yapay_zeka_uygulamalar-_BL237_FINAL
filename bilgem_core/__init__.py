"""
BİLGEM AI — Modüler Çekirdek Mimari Paketi (`bilgem_core`).

TÜBİTAK BİLGEM `Bilge-embedding-1B` merkez yönlendiricisi, hibrit RAG (Semantik + BM25),
BİLGE-Ground Check, donanım duyarlı model/VRAM yöneticisi (A100/H100/L4/T4/CPU),
7 çalışma modu, oturum izolasyonu ve canlı streaming motorunu içerir.
"""

__version__ = "5.0.0"

from bilgem_core.hardware import HardwareManager, ModelManager
from bilgem_core.router import BilgeIntentRouter, LocalBilgeEmbedder
from bilgem_core.rag import BM25Index, DocumentProcessor, HybridRAGPipeline
from bilgem_core.ground_check import BilgeGroundChecker
from bilgem_core.tools import DateTimeTool, MathEngine, WebResearchTool
from bilgem_core.modes import OPERATING_MODES, REASONING_PROFILES, build_analysis_summary, strip_internal_reasoning
from bilgem_core.session import SessionManager, TelemetryTracker
from bilgem_core.engine import BilgemPlatform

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
    "OPERATING_MODES",
    "REASONING_PROFILES",
    "build_analysis_summary",
    "strip_internal_reasoning",
    "SessionManager",
    "TelemetryTracker",
    "BilgemPlatform",
]
