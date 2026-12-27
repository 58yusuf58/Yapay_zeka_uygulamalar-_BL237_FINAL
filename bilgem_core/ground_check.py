"""
BİLGE-Ground Check — İddia Bazlı Kaynak Doğrulama Motoru (`BilgeGroundChecker`).

Pipeline:
  1. LLM cevabından doğrulanabilir cümle/iddiaları çıkarır (kod blokları ve süs başlıkları hariç).
  2. Her iddiayı BİLGE-1B anlamsal benzerliği + Türkçe sözcüksel örtüşme ile kaynak pasajlarla karşılaştırır.
  3. İddiaları `supported`, `partially_supported`, `unsupported` olarak sınıflandırır.
  4. Destek oranını, sayı dağılımını, yeniden üretim gereksinimini ve kalibrasyon uyarısını döner.
"""

from __future__ import annotations

import re
from typing import Any, List, Sequence

import torch

from bilgem_core.rag import tokenize_bm25
from bilgem_core.router import LocalBilgeEmbedder
from bilgem_core.schemas import ClaimVerification, GroundCheckReport, SearchResult


class BilgeGroundChecker:
    """Üretilen yanıtın kaynak pasajlarla tutarlılığını iddia düzeyinde ölçer."""

    def __init__(
        self,
        embedder: Any = None,
        supported_threshold: float = 0.56,
        partial_threshold: float = 0.34,
    ) -> None:
        self.embedder = embedder or LocalBilgeEmbedder()
        self.supported_threshold = supported_threshold
        self.partial_threshold = partial_threshold

    @staticmethod
    def extract_claims(answer_text: str) -> List[str]:
        """Yanıttan doğrulanabilir cümle/madde iddialarını ayıklar."""
        # Kod bloklarını ve markdown süslemelerini temizle
        plain = re.sub(r"```[\s\S]*?```", " ", str(answer_text or ""))
        plain = re.sub(r"<details[\s\S]*?</details>", " ", plain, flags=re.IGNORECASE)
        plain = re.sub(r"^#{1,6}\s+.*$", " ", plain, flags=re.MULTILINE)
        plain = re.sub(r"\*\*|\*|`|\[(\d+)\]", "", plain)

        raw_parts = re.split(r"(?<=[.!?])\s+|\n+", plain)
        claims: List[str] = []
        for part in raw_parts:
            c = re.sub(r"^[\-\•\d\.\)\s]+", "", part).strip()
            if len(c) < 20:
                continue
            # Saf sohbet kapanışlarını iddia sayma
            low = c.lower()
            if any(skip in low for skip in ("başka sorunuz", "yardımcı olabilir", "iyi günler", "not: yanıt")):
                continue
            claims.append(c)
        return claims[:16]

    def verify(self, answer_text: str, sources: Sequence[SearchResult]) -> GroundCheckReport:
        """Cevaptaki her iddiayı getirilen kaynaklarla karşılaştırıp `GroundCheckReport` döner."""
        if not sources:
            return GroundCheckReport(
                support_ratio_pct=0.0,
                status_label="Kaynak bulunamadı (doğrulama yapılamadı)",
                needs_regeneration=False,
            )

        claims = self.extract_claims(answer_text)
        if not claims:
            return GroundCheckReport(
                support_ratio_pct=0.0,
                status_label="Doğrulanabilir metin iddiası tespit edilmedi",
                needs_regeneration=False,
            )

        src_texts = [s.text for s in sources]
        with torch.inference_mode():
            c_embs = self.embedder.encode_query(claims, convert_to_tensor=True, normalize_embeddings=True)
            s_embs = self.embedder.encode_document(src_texts, convert_to_tensor=True, normalize_embeddings=True)
            sim_matrix = self.embedder.similarity(c_embs, s_embs).tolist()

        src_tok_sets = [set(tokenize_bm25(t)) for t in src_texts]
        verifications: List[ClaimVerification] = []
        sup, part, unsup = 0, 0, 0

        for claim, row_sims in zip(claims, sim_matrix):
            c_toks = set(tokenize_bm25(claim))
            best_score = -1.0
            best_sem = 0.0
            best_lex = 0.0
            best_src: SearchResult | None = None

            for src, sem_val, s_toks in zip(sources, row_sims, src_tok_sets):
                sem_c = max(0.0, min(1.0, float(sem_val)))
                lex_c = (len(c_toks & s_toks) / len(c_toks)) if c_toks else 0.0
                # Sayısal değerler varsa (yıl, gün, tutar) sayısal çelişki kontrolü
                claim_nums = set(re.findall(r"\b\d+\b", claim))
                src_nums = set(re.findall(r"\b\d+\b", src.text))
                num_penalty = 0.0
                if claim_nums and not claim_nums.issubset(src_nums):
                    # İddiada geçip kaynakta hiç olmayan sayısal değer varsa cezalandır
                    missing_ratio = len(claim_nums - src_nums) / len(claim_nums)
                    num_penalty = 0.35 * missing_ratio

                combined = max(0.0, min(1.0, 0.55 * sem_c + 0.45 * lex_c - num_penalty))
                if combined > best_score:
                    best_score = combined
                    best_sem = sem_c
                    best_lex = lex_c
                    best_src = src

            if best_score >= self.supported_threshold:
                status = "supported"
                sup += 1
            elif best_score >= self.partial_threshold:
                status = "partially_supported"
                part += 1
            else:
                status = "unsupported"
                unsup += 1

            verifications.append(
                ClaimVerification(
                    claim=claim,
                    status=status,
                    similarity_score=round(best_sem, 4),
                    lexical_overlap=round(best_lex, 4),
                    best_source=best_src.source if best_src else None,
                    best_page=best_src.page if best_src else None,
                )
            )

        total = len(verifications)
        weighted_support = (sup + 0.5 * part) / max(1, total)
        pct = round(weighted_support * 100.0, 1)

        if unsup == 0 and pct >= 75.0:
            label = "Kaynaklarla uyumlu"
        elif pct >= 50.0:
            label = "Kısmen uyumlu — desteklenmeyen detayları kontrol edin"
        else:
            label = "Düşük kaynak desteği — yeniden doğrulama önerilir"

        return GroundCheckReport(
            support_ratio_pct=pct,
            supported_count=sup,
            partially_supported_count=part,
            unsupported_count=unsup,
            total_claims=total,
            status_label=label,
            needs_regeneration=(unsup > 0 and pct < 50.0),
            claims=verifications,
        )

    @staticmethod
    def format_report_block(report: GroundCheckReport) -> str:
        """Section 4.4 formatına uygun BİLGE-GROUND CHECK bloğu döndürür."""
        return (
            "```text\n"
            "BİLGE-GROUND CHECK\n\n"
            f"Kaynak desteği: %{report.support_ratio_pct:.0f}\n"
            f"Desteklenen iddialar: {report.supported_count}\n"
            f"Kısmen desteklenen: {report.partially_supported_count}\n"
            f"Desteklenmeyen: {report.unsupported_count}\n\n"
            f"Durum: {report.status_label}\n"
            "```\n"
            f"*{report.disclaimer}*"
        )
