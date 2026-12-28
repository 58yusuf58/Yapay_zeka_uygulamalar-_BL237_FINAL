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


_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_THOUSANDS_INT_RE = re.compile(r"\d{1,3}(?:\.\d{3})+")
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_DETAILS_TAG_RE = re.compile(r"<details[\s\S]*?</details>", flags=re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+.*$", flags=re.MULTILINE)
_MD_INLINE_RE = re.compile(r"\*\*|\*|`|\[(\d+)\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAIM_PREFIX_RE = re.compile(r"^[\-\•\s]+|^\d+[\)\.]\s+")
_TR_ABBREV_DOT_RE = re.compile(
    r"\b(Dr|Prof|Doç|Yrd|Av|Uzm|Arş|Gör|s|sf|vb|vs|vd|bkz|örn|mad|md|no|sy|yy|st|m|km|cm|kg|tl)\.(?=\s)",
    flags=re.IGNORECASE,
)
_TR_ORDINAL_DOT_RE = re.compile(r"\b(\d+)\.(?=\s+[a-zçğıöşü])")
_DOT_PLACEHOLDER = "\u2024"
_MAX_GROUND_ANSWER_CHARS = 24000
_TR_NEGATION_RE = re.compile(
    r"\b(değil(?:dir)?|degil(?:dir)?|yok(?:tur)?|yasak(?:tır|tir)?|hariç(?:tir)?|haric(?:tir)?|"
    r"olmaz|olamaz|bulunmaz|verilmez|edilmez|hiçbir|hicbir)\b",
    flags=re.IGNORECASE,
)


def _extract_normalized_numbers(text: str) -> set[str]:
    """Ondalık ve binlik ayırıcılı sayıları (1.5, 0,35, 70.500) normalize ederek çıkarır."""
    nums: set[str] = set()
    for raw in _NUMBER_TOKEN_RE.findall(text or ""):
        nums.add(raw.replace(",", "."))
        # Binlik noktalı tam sayıları da eşleştir (örn. 70.500 <-> 70500)
        if _THOUSANDS_INT_RE.fullmatch(raw):
            nums.add(raw.replace(".", ""))
    return nums


class BilgeGroundChecker:
    """Üretilen yanıtın kaynak pasajlarla tutarlılığını iddia düzeyinde ölçer."""

    MAX_CLAIMS: int = 16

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
    def _extract_all_claims(answer_text: str) -> List[str]:
        """Yanıttan tüm doğrulanabilir cümle/madde iddialarını ayıklar."""
        plain = _CODE_FENCE_RE.sub(" ", str(answer_text or "")[:_MAX_GROUND_ANSWER_CHARS])
        plain = _DETAILS_TAG_RE.sub(" ", plain)
        plain = _MD_HEADING_RE.sub(" ", plain)
        plain = _MD_INLINE_RE.sub("", plain)
        # Türkçe kısaltmalarda (Dr., s., vb.) ve sıra sayılarında (53. madde) hatalı cümle bölmesini önle
        protected = _TR_ABBREV_DOT_RE.sub(lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}", plain)
        protected = _TR_ORDINAL_DOT_RE.sub(lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}", protected)

        raw_parts = _SENT_SPLIT_RE.split(protected)
        claims: List[str] = []
        for part in raw_parts:
            restored = part.replace(_DOT_PLACEHOLDER, ".")
            c = _CLAIM_PREFIX_RE.sub("", restored).strip()
            if len(c) < 20:
                continue
            low = c.lower()
            if any(skip in low for skip in ("başka sorunuz", "yardımcı olabilir", "iyi günler", "not: yanıt")):
                continue
            claims.append(c)
        return claims

    @classmethod
    def extract_claims(cls, answer_text: str) -> List[str]:
        """Yanıttan en fazla `MAX_CLAIMS` (16) doğrulanabilir cümle/madde iddiasını ayıklar."""
        return cls._extract_all_claims(answer_text)[: cls.MAX_CLAIMS]

    def verify(self, answer_text: str, sources: Sequence[SearchResult]) -> GroundCheckReport:
        """Cevaptaki her iddiayı getirilen kaynaklarla karşılaştırıp `GroundCheckReport` döner."""
        if not sources:
            return GroundCheckReport(
                support_ratio_pct=0.0,
                status_label="Kaynak bulunamadı (doğrulama yapılamadı)",
                needs_regeneration=False,
            )

        all_claims = self._extract_all_claims(answer_text)
        truncated_claims = max(0, len(all_claims) - self.MAX_CLAIMS)
        claims = all_claims[: self.MAX_CLAIMS]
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
        if not isinstance(c_embs, torch.Tensor):
            c_embs = torch.tensor(c_embs, dtype=torch.float32)
        if not isinstance(s_embs, torch.Tensor):
            s_embs = torch.tensor(s_embs, dtype=torch.float32)
        c_embs = c_embs.detach().to("cpu", dtype=torch.float32)
        s_embs = s_embs.detach().to("cpu", dtype=torch.float32)
        if c_embs.ndim == 1:
            c_embs = c_embs.unsqueeze(0)
        if s_embs.ndim == 1:
            s_embs = s_embs.unsqueeze(0)
        c_embs = c_embs / c_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        s_embs = s_embs / s_embs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        sim_matrix = (c_embs @ s_embs.T).tolist()

        src_tok_sets = [set(tokenize_bm25(t)) for t in src_texts]
        src_num_sets = [_extract_normalized_numbers(t) for t in src_texts]
        src_has_neg = [bool(_TR_NEGATION_RE.search(t)) for t in src_texts]
        verifications: List[ClaimVerification] = []
        sup, part, unsup, neg_warn_count = 0, 0, 0, 0

        for claim, row_sims in zip(claims, sim_matrix):
            c_toks = set(tokenize_bm25(claim))
            claim_nums = _extract_normalized_numbers(claim)
            claim_neg = bool(_TR_NEGATION_RE.search(claim))
            best_score = -1.0
            best_sem = 0.0
            best_lex = 0.0
            best_neg_warn = False
            best_src: SearchResult | None = None

            for src, sem_val, s_toks, s_nums, s_neg in zip(sources, row_sims, src_tok_sets, src_num_sets, src_has_neg):
                sem_c = max(0.0, min(1.0, float(sem_val)))
                lex_c = (len(c_toks & s_toks) / len(c_toks)) if c_toks else 0.0
                # Ondalık ve binlik ayırıcılı sayılar dahil sayısal çelişki kontrolü
                num_penalty = 0.0
                if claim_nums and not claim_nums.issubset(s_nums):
                    missing_ratio = len(claim_nums - s_nums) / len(claim_nums)
                    num_penalty = 0.35 * missing_ratio

                # Temel Türkçe olumsuzlama uyuşmazlığı uyarısı ve hafif cezası
                neg_mismatch = (claim_neg != s_neg) and (sem_c >= 0.35 or lex_c >= 0.30)
                neg_penalty = 0.25 if neg_mismatch else 0.0

                combined = max(0.0, min(1.0, 0.55 * sem_c + 0.45 * lex_c - num_penalty - neg_penalty))
                if combined > best_score:
                    best_score = combined
                    best_sem = sem_c
                    best_lex = lex_c
                    best_neg_warn = neg_mismatch
                    best_src = src

            if best_neg_warn:
                neg_warn_count += 1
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
                    negation_warning=best_neg_warn,
                )
            )

        total = len(verifications)
        weighted_support = (sup + 0.5 * part) / max(1, total)
        pct = round(weighted_support * 100.0, 1)

        if unsup == 0 and neg_warn_count == 0 and pct >= 75.0:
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
            truncated_claims=truncated_claims,
            negation_warnings=neg_warn_count,
            status_label=label,
            needs_regeneration=(unsup > 0 and pct < 50.0),
            claims=verifications,
        )

    @staticmethod
    def format_report_block(report: GroundCheckReport) -> str:
        """Section 4.4 formatına uygun BİLGE-GROUND CHECK bloğu döndürür."""
        extra_lines: List[str] = []
        if report.negation_warnings > 0:
            extra_lines.append(
                f"Olumsuzlama uyarısı: {report.negation_warnings} iddiada kaynakla olumlu/olumsuz ifade farkı tespit edildi"
            )
        if report.truncated_claims > 0:
            extra_lines.append(
                f"Kapsam notu: İlk {report.total_claims} iddia denetlendi ({report.truncated_claims} ek cümle sınır nedeniyle atlandı)"
            )
        extra_block = ("\n" + "\n".join(extra_lines)) if extra_lines else ""
        return (
            "```text\n"
            "BİLGE-GROUND CHECK\n\n"
            f"Kaynak desteği: %{report.support_ratio_pct:.0f}\n"
            f"Desteklenen iddialar: {report.supported_count}\n"
            f"Kısmen desteklenen: {report.partially_supported_count}\n"
            f"Desteklenmeyen: {report.unsupported_count}{extra_block}\n\n"
            f"Durum: {report.status_label}\n"
            "```\n"
            f"*{report.disclaimer}*"
        )
