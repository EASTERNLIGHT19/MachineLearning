"""Lexical, temporal, common-word exclusion, and domain-age association scorer.

Implements required domain features:
1. Detect era/year-characteristic expressions and estimate cohort age from text creation year.
2. Detect generation-characteristic expressions/styles and boost matching generation weights.
3. Detect age-agnostic common expressions and exclude them from age criteria (attenuating score).
5. Apply text-type <-> generation association priors into the final prediction.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import (
    DEFAULT_YEAR,
    DOC_TYPE_LABELS,
    GENERATION_CENTER_AGES,
    GENERATION_LABELS,
    LEXICON_DIR,
    NUM_GENERATIONS,
)

# Mild Domain-to-Generation Association Prior Matrix (shape: [4 doc_types, 5 generations])
# Acts as a calibrated tie-breaker when text is ambiguous without overpowering lexical/neural cues.
DOMAIN_AGE_PRIOR: np.ndarray = np.array(
    [
        [-0.18, 0.00, 0.12, 0.12, 0.06],   # news
        [-0.15, 0.00, 0.10, 0.10, 0.10],   # novel
        [0.12, 0.16, 0.05, -0.05, -0.12],  # community
        [0.02, 0.02, 0.02, 0.00, 0.00],    # dialogue
    ],
    dtype=np.float32,
)

# Compound false-positive guards for short Korean keywords
_FALSE_POSITIVE_COMPOUNDS: Dict[str, Tuple[str, ...]] = {
    "전세": ("전세계", "전세권", "전세버스"),
    "수시": ("수시로", "수시채용"),
    "정시": ("정시에", "정시퇴근", "정시출근", "정시도착"),
    "과장": ("과장하", "과장되", "과장된", "과장법"),
    "대리": ("대리운전", "대리만족", "대리구매"),
    "아싸": ("잡아싸", "싸우"),
    "즐~": ("즐거", "즐기", "즐겨"),
}

_TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9]+|[ㅋㅎㅠㅜㅇㄹㄱㅅㅂㅈㄷ]{2,}|\^{2,}|~{2,}|\.{3,}")
_JOSA_SUFFIX_RE = re.compile(
    r"(은|는|이|가|을|를|의|에|에서|에게|한테|으로|로|과|와|도|만|부터|까지|처럼|보다|조차|마저|랑|이랑)$"
)


@dataclass
class YearExpressionMatch:
    expression: str
    peak_year: int
    usage_window: Tuple[int, int]
    core_age_at_peak: int
    estimated_writer_age: float
    inferred_generation: str


@dataclass
class LexicalScoreResult:
    adjustment_logits: np.ndarray
    year_logits: np.ndarray
    age_logits: np.ndarray
    domain_prior_logits: np.ndarray
    common_ratio: float
    common_attenuation: float
    evidence_strength: float
    excluded_common_words: List[str] = field(default_factory=list)
    year_evidence: List[YearExpressionMatch] = field(default_factory=list)
    age_evidence: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "common_ratio": round(float(self.common_ratio), 4),
            "common_attenuation": round(float(self.common_attenuation), 4),
            "evidence_strength": round(float(self.evidence_strength), 4),
            "excluded_common_words": self.excluded_common_words,
            "year_evidence": [
                {
                    "expression": m.expression,
                    "peak_year": m.peak_year,
                    "usage_window": list(m.usage_window),
                    "core_age_at_peak": m.core_age_at_peak,
                    "estimated_writer_age": round(m.estimated_writer_age, 1),
                    "inferred_generation": m.inferred_generation,
                }
                for m in self.year_evidence
            ],
            "age_evidence": self.age_evidence,
            "adjustment_logits": [round(float(x), 4) for x in self.adjustment_logits],
            "domain_prior_logits": [round(float(x), 4) for x in self.domain_prior_logits],
        }


def age_to_generation_index(age: float) -> int:
    """Convert numeric age to one of the 5 generation indices (0..4)."""
    if age < 20:
        return 0  # 10대
    if age < 30:
        return 1  # 20대
    if age < 40:
        return 2  # 30대
    if age < 50:
        return 3  # 40대
    return 4      # 50대 이상


def _age_gaussian_distribution(estimated_age: float, sigma: float = 7.2) -> np.ndarray:
    """Smooth Gaussian distribution across the 5 generation centers for an estimated age."""
    centers = np.array(GENERATION_CENTER_AGES, dtype=np.float32)
    clamped = float(np.clip(estimated_age, 12.0, 72.0))
    weights = np.exp(-0.5 * ((centers - clamped) / sigma) ** 2)
    total = float(weights.sum())
    if total > 0:
        weights /= total
    return weights.astype(np.float32)


def _safe_keyword_match(keyword: str, text: str) -> bool:
    """Match keyword while blocking known compound false positives for short Korean words."""
    if keyword not in text:
        return False
    blocked = _FALSE_POSITIVE_COMPOUNDS.get(keyword)
    if not blocked:
        return True
    cleaned = text
    for fp in blocked:
        cleaned = cleaned.replace(fp, " ")
    return keyword in cleaned


class LexicalTemporalScorer:
    """Computes interpretable lexical, temporal, and domain-age adjustment logits."""

    def __init__(
        self,
        lexicon_dir: Path = LEXICON_DIR,
        year_weight: float = 1.20,
        age_weight: float = 0.95,
        domain_prior_weight: float = 0.25,
        common_attenuation_strength: float = 0.45,
    ) -> None:
        self.lexicon_dir = Path(lexicon_dir)
        self.year_weight = year_weight
        self.age_weight = age_weight
        self.domain_prior_weight = domain_prior_weight
        self.common_attenuation_strength = common_attenuation_strength

        self.common_words = self._load_common_words(self.lexicon_dir / "common_words.txt")
        self.age_lexicon = self._load_json(self.lexicon_dir / "age_keywords.json")
        self.year_lexicon = self._load_json(self.lexicon_dir / "year_keywords.json")

        self._compiled_age_regex: Dict[int, List[Tuple[re.Pattern, float, str]]] = {}
        for gen_idx, label in enumerate(GENERATION_LABELS):
            entries = self.age_lexicon.get(label, {}).get("regex_patterns", [])
            self._compiled_age_regex[gen_idx] = [
                (re.compile(pattern), float(weight), pattern) for pattern, weight in entries
            ]

    @staticmethod
    def _load_common_words(path: Path) -> set[str]:
        if not path.exists():
            return set()
        words = set()
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    words.add(line)
        return words

    @staticmethod
    def _load_json(path: Path) -> Dict:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def is_common_word(self, token: str) -> bool:
        cleaned = re.sub(r"[^\w가-힣]", "", token)
        if not cleaned:
            return False
        stem = _JOSA_SUFFIX_RE.sub("", cleaned) if len(cleaned) >= 2 else cleaned
        return cleaned in self.common_words or stem in self.common_words

    def extract_tokens_and_common_words(self, text: str) -> Tuple[List[str], List[str], float]:
        """Extract surface tokens and identify age-agnostic common words (Feature 3)."""
        raw_tokens = _TOKEN_RE.findall(text)
        excluded_common: List[str] = []
        seen_common = set()
        common_count = 0

        for tok in raw_tokens:
            stem = _JOSA_SUFFIX_RE.sub("", tok) if len(tok) >= 2 else tok
            if tok in self.common_words or stem in self.common_words:
                common_count += 1
                matched = tok if tok in self.common_words else stem
                if matched not in seen_common:
                    seen_common.add(matched)
                    excluded_common.append(matched)

        common_ratio = common_count / max(len(raw_tokens), 1)
        return raw_tokens, excluded_common, common_ratio

    def _strip_common_words_from_text(self, text: str) -> str:
        """Return text with standalone common-word tokens filtered out for lexical matching."""
        tokens = text.split()
        kept: List[str] = []
        for tok in tokens:
            if self.is_common_word(tok):
                continue
            kept.append(tok)
        return " ".join(kept)

    def score(
        self,
        text: str,
        year: Optional[int] = None,
        doc_type_probs: Optional[Sequence[float]] = None,
    ) -> LexicalScoreResult:
        """Compute lexical/temporal/domain score adjustments for 5 generations."""
        text_year = int(year) if year is not None else DEFAULT_YEAR
        _, excluded_common, common_ratio = self.extract_tokens_and_common_words(text)

        # Feature 3: Common words are excluded from age-evidence scoring and attenuate confidence
        filtered_text = self._strip_common_words_from_text(text)
        common_attenuation = max(0.35, 1.0 - self.common_attenuation_strength * common_ratio)

        # Feature 1: Era/year-characteristic expressions -> cohort age estimation
        year_logits = np.zeros(NUM_GENERATIONS, dtype=np.float32)
        year_evidence: List[YearExpressionMatch] = []

        for expr, meta in self.year_lexicon.items():
            if expr in self.common_words:
                continue
            if _safe_keyword_match(expr, text):
                peak_year = int(meta["peak_year"])
                start_year = int(meta.get("start_year", peak_year - 3))
                end_year = int(meta.get("end_year", peak_year + 3))
                core_age = int(meta.get("core_age_at_peak", 20))

                delta_years = max(-5, text_year - peak_year)
                estimated_age = float(core_age + delta_years)
                dist = _age_gaussian_distribution(estimated_age, sigma=7.2)
                year_logits += (dist - (1.0 / NUM_GENERATIONS)) * 3.8

                inferred_gen = GENERATION_LABELS[age_to_generation_index(estimated_age)]
                year_evidence.append(
                    YearExpressionMatch(
                        expression=expr,
                        peak_year=peak_year,
                        usage_window=(start_year, end_year),
                        core_age_at_peak=core_age,
                        estimated_writer_age=estimated_age,
                        inferred_generation=inferred_gen,
                    )
                )

        # Feature 2: Generation-characteristic expressions & stylistic regexes
        age_logits = np.zeros(NUM_GENERATIONS, dtype=np.float32)
        age_evidence: Dict[str, List[str]] = {}

        for gen_idx, label in enumerate(GENERATION_LABELS):
            matched_terms: List[str] = []
            kw_map = self.age_lexicon.get(label, {}).get("keywords", {})
            for kw, w in kw_map.items():
                if kw in self.common_words:
                    continue
                if _safe_keyword_match(kw, filtered_text) or (len(kw) >= 3 and _safe_keyword_match(kw, text)):
                    age_logits[gen_idx] += float(w)
                    matched_terms.append(kw)

            for regex, w, raw_pat in self._compiled_age_regex[gen_idx]:
                if regex.search(text):
                    age_logits[gen_idx] += float(w)
                    matched_terms.append(f"pattern:{raw_pat}")

            if matched_terms:
                age_evidence[label] = matched_terms

        raw_evidence_strength = float(np.max(np.abs(year_logits)) + np.max(age_logits))
        if np.any(age_logits > 0):
            age_logits = np.tanh(age_logits / 3.2) * 2.5

        # Feature 5: Text-type <-> Generation association prior
        if doc_type_probs is not None and len(doc_type_probs) == len(DOC_TYPE_LABELS):
            probs_arr = np.asarray(doc_type_probs, dtype=np.float32)
            probs_sum = float(probs_arr.sum())
            if probs_sum > 0:
                probs_arr = probs_arr / probs_sum
            domain_prior_logits = probs_arr @ DOMAIN_AGE_PRIOR
        else:
            domain_prior_logits = np.zeros(NUM_GENERATIONS, dtype=np.float32)

        adjustment_logits = (
            common_attenuation * (self.year_weight * year_logits + self.age_weight * age_logits)
            + self.domain_prior_weight * domain_prior_logits
        ).astype(np.float32)

        return LexicalScoreResult(
            adjustment_logits=adjustment_logits,
            year_logits=year_logits,
            age_logits=age_logits,
            domain_prior_logits=domain_prior_logits,
            common_ratio=common_ratio,
            common_attenuation=common_attenuation,
            evidence_strength=raw_evidence_strength,
            excluded_common_words=excluded_common,
            year_evidence=year_evidence,
            age_evidence=age_evidence,
        )
