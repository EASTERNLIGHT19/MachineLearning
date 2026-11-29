"""Weak supervision and self-reported age labeling utilities for unlabeled text streams.

Combines three complementary strategies:
1. Self-reported age regex extraction (with strict masking of the age phrase to prevent leakage).
2. Lexical + temporal + stylistic weak labeling via LexicalTemporalScorer.
3. Optional domain/platform proxy labeling (e.g., Everytime -> 20대 unless overridden by self-report).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from config import DEFAULT_YEAR
from models.scoring import LexicalTemporalScorer, age_to_generation_index

# Explicit self-reported age patterns (ordered from highest specificity to lowest)
_SELF_REPORT_PATTERNS = [
    # Birth year e.g., "98년생", "03년생", "1985년생"
    (re.compile(r"(?:나|저|본인|올해)?\s*(19[4-9]\d|200\d|201[0-5]|[5-9]\d|0\d)\s*년생"), "birth_year"),
    # Explicit age e.g., "24살", "35세", "만 28세"
    (re.compile(r"(?:나|저|올해|현재|만)?\s*([1-8]\d)\s*(?:살|세)(?:\s*(?:인데|입니다|임|이고|남|여|남자|여자))?"), "exact_age"),
    # Explicit decade e.g., "20대 초반", "40대 중반", "50대 이상"
    (re.compile(r"(10|20|30|40|50|60|70)\s*대(?:\s*(?:초반|중반|후반|이상|남|여|직장인|주부|아재))?"), "decade"),
    # School grade e.g., "중2", "고3", "고등학생"
    (re.compile(r"(초\s*[4-6]|중\s*[1-3]|고\s*[1-3]|중학생|고등학생|중딩|고딩)"), "teen_school"),
]

# Explicit Korean age string parser (for AI Hub / NIKL metadata fields)
_META_AGE_RE = re.compile(r"(\d{1,2})")


def parse_metadata_age_to_label(raw_age: object, text_year: int = DEFAULT_YEAR) -> Optional[int]:
    """Parse structured metadata age values (from AI Hub / NIKL) into 5-class index 0..4."""
    if raw_age is None:
        return None
    s = str(raw_age).strip()
    if not s or s.lower() in {"na", "none", "unknown", "미상", "무응답", "-"}:
        return None

    # Handle birth year metadata like "1995"
    if re.fullmatch(r"(19\d{2}|20[0-2]\d)", s):
        age = text_year - int(s)
        return age_to_generation_index(age)

    # Handle decade strings like "10대", "20대", "50대 이상", "60대", or numeric age "27"
    if "청소년" in s or "10대" in s:
        return 0
    if "20대" in s:
        return 1
    if "30대" in s:
        return 2
    if "40대" in s:
        return 3
    if any(k in s for k in ("50대", "60대", "70대", "80대", "노년", "시니어", "장년")):
        return 4

    m = _META_AGE_RE.search(s)
    if m:
        val = int(m.group(1))
        if 8 <= val <= 99:
            return age_to_generation_index(val)
    return None


@dataclass
class WeakLabelResult:
    cleaned_text: str
    label: Optional[int]
    confidence: float
    method: str  # "self_report", "proxy", "lexical", "unlabeled"


class WeakGenerationLabeler:
    """Assigns generation labels (0..4) to unlabeled texts with leakage protection."""

    def __init__(
        self,
        scorer: Optional[LexicalTemporalScorer] = None,
        lexical_margin_threshold: float = 0.55,
    ) -> None:
        self.scorer = scorer or LexicalTemporalScorer()
        self.lexical_margin_threshold = lexical_margin_threshold

    def extract_self_reported_age(self, text: str, text_year: int = DEFAULT_YEAR) -> Tuple[Optional[int], str]:
        """Extract explicit self-reported generation and remove the age mention to prevent leakage."""
        for pattern, kind in _SELF_REPORT_PATTERNS:
            m = pattern.search(text)
            if not m:
                continue

            label: Optional[int] = None
            if kind == "birth_year":
                raw = m.group(1)
                if len(raw) == 2:
                    yy = int(raw)
                    birth_year = 1900 + yy if yy >= 35 else 2000 + yy
                else:
                    birth_year = int(raw)
                age = text_year - birth_year
                if 10 <= age <= 90:
                    label = age_to_generation_index(age)
            elif kind == "exact_age":
                age = int(m.group(1))
                if 10 <= age <= 90:
                    label = age_to_generation_index(age)
            elif kind == "decade":
                dec = int(m.group(1))
                label = age_to_generation_index(dec + 2)
            elif kind == "teen_school":
                label = 0

            if label is not None:
                # Mask the literal age mention so the neural network learns style/context, not digits
                masked = (text[: m.start()] + " " + text[m.end() :]).strip()
                masked = re.sub(r"\s{2,}", " ", masked)
                return label, masked

        return None, text

    def label_text(
        self,
        text: str,
        year: int = DEFAULT_YEAR,
        proxy_label: Optional[int] = None,
        proxy_confidence: float = 0.80,
    ) -> WeakLabelResult:
        """Run cascaded weak labeling: self-report -> lexical strong match -> proxy domain."""
        text = text.strip()
        if not text:
            return WeakLabelResult(cleaned_text="", label=None, confidence=0.0, method="unlabeled")

        # 1. Self-reported age (highest precision; strips age phrase)
        sr_label, masked_text = self.extract_self_reported_age(text, text_year=year)
        if sr_label is not None and len(masked_text) >= 6:
            return WeakLabelResult(
                cleaned_text=masked_text,
                label=sr_label,
                confidence=0.92,
                method="self_report",
            )

        # 2. Lexical + temporal strong signal (excluding domain prior so it relies purely on text)
        lex = self.scorer.score(text, year=year, doc_type_probs=None)
        combined = lex.year_logits + lex.age_logits
        if np.any(combined != 0):
            sorted_idx = np.argsort(combined)[::-1]
            top_idx = int(sorted_idx[0])
            second_idx = int(sorted_idx[1])
            margin = float(combined[top_idx] - combined[second_idx])
            if margin >= self.lexical_margin_threshold and float(combined[top_idx]) > 0.35:
                # If proxy agrees, boost confidence; if proxy exists & disagrees with weak margin, prefer proxy
                if proxy_label is not None and proxy_label != top_idx and margin < 1.2:
                    return WeakLabelResult(
                        cleaned_text=text,
                        label=proxy_label,
                        confidence=proxy_confidence,
                        method="proxy",
                    )
                conf = float(min(0.85, 0.55 + 0.12 * margin))
                return WeakLabelResult(
                    cleaned_text=text,
                    label=top_idx,
                    confidence=conf,
                    method="lexical",
                )

        # 3. Proxy platform/community label (e.g., Everytime -> 20대)
        if proxy_label is not None:
            return WeakLabelResult(
                cleaned_text=text,
                label=proxy_label,
                confidence=proxy_confidence,
                method="proxy",
            )

        return WeakLabelResult(cleaned_text=text, label=None, confidence=0.0, method="unlabeled")
