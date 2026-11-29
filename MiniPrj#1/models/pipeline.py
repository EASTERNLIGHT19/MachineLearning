"""End-to-end Author Generation Prediction Pipeline connecting all 3 Hugging Face models.

Workflow:
1. Input: Korean text + creation year.
2. Stage 1 (klue/roberta-base): Classify document type (news/novel/community/dialogue) & clean probability.
3. Stage 2 (Conditional Routing):
   - If refined/clean text (news, novel)      -> monologg/koelectra-base-v3-discriminator + Fusion Head
   - If unrefined/noisy text (community, sns) -> beomi/KcELECTRA-base-v2022 + Fusion Head
   (Also supports soft_routing to blend both specialist models by clean_prob.)
4. Stage 3 (LexicalTemporalScorer):
   - Evaluate era/year-characteristic expressions (cohort age estimation)
   - Evaluate generation-characteristic expressions (boost matching generation)
   - Exclude age-agnostic common words (attenuate generic text confidence)
   - Incorporate document-type <-> generation association prior
5. Output: Final predicted generation among [10대, 20대, 30대, 40대, 50대 이상] + full explainability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

from config import (
    CHECKPOINT_DIR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_YEAR,
    DOC_TYPE_LABELS,
    GENERATION_LABELS,
    ID2DOCTYPE,
    ID2GEN,
    MODEL_ID_CLEAN,
    MODEL_ID_NOISY,
    MODEL_ID_TYPE,
)
from models.generation_models import (
    GenerationFusionClassifier,
    TextTypeClassifier,
    build_clean_generation_model,
    build_noisy_generation_model,
)
from models.scoring import LexicalTemporalScorer


def _merge_subword_attentions(
    tokens: List[str],
    weights: np.ndarray,
    special_tokens: set[str],
    top_k: int = 6,
) -> List[Dict[str, float]]:
    """Merge WordPiece subword tokens ('##' prefixes) and return top-K attended expressions."""
    words: List[Tuple[str, float]] = []
    cur_word = ""
    cur_weight = 0.0

    for tok, w in zip(tokens, weights):
        if tok in special_tokens:
            continue
        if tok.startswith("##"):
            cur_word += tok[2:]
            cur_weight += float(w)
        else:
            if cur_word:
                words.append((cur_word, cur_weight))
            cur_word = tok
            cur_weight = float(w)
    if cur_word:
        words.append((cur_word, cur_weight))

    # Filter trivial punctuation-only tokens and sort by descending attention
    filtered = [(w, score) for w, score in words if len(w.strip()) >= 1 and any(c.isalnum() or "가" <= c <= "힣" or "ㄱ" <= c <= "ㅎ" for c in w)]
    filtered.sort(key=lambda x: x[1], reverse=True)

    result = []
    seen = set()
    for word, score in filtered:
        if word in seen:
            continue
        seen.add(word)
        result.append({"token": word, "attention": round(float(score), 4)})
        if len(result) >= top_k:
            break
    return result


class AuthorGenerationPipeline:
    """Unified inference pipeline orchestrating KLUE-RoBERTa, KoELECTRA, KcELECTRA, and LexicalScorer."""

    def __init__(
        self,
        checkpoint_dir: Path = CHECKPOINT_DIR,
        device: Optional[str] = None,
        max_length: int = DEFAULT_MAX_LENGTH,
        lexical_weight: float = 0.70,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = max_length
        self.lexical_weight = lexical_weight

        # Load Tokenizers directly from Hugging Face Hub
        self.type_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_TYPE)
        self.clean_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_CLEAN)
        self.noisy_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_NOISY)

        # Build the 3 Hugging Face Models + Generation Fusion Heads
        self.type_model = TextTypeClassifier(MODEL_ID_TYPE, unfreeze_last_n=0)
        self.clean_model = build_clean_generation_model(unfreeze_last_n=0)
        self.noisy_model = build_noisy_generation_model(unfreeze_last_n=0)

        # Load trained checkpoints if available
        self.loaded_checkpoints = {
            "type_classifier": self.type_model.load_checkpoint(
                self.checkpoint_dir / "type_classifier", map_location=str(self.device)
            ),
            "clean_predictor": self.clean_model.load_checkpoint(
                self.checkpoint_dir / "clean_predictor", map_location=str(self.device)
            ),
            "noisy_predictor": self.noisy_model.load_checkpoint(
                self.checkpoint_dir / "noisy_predictor", map_location=str(self.device)
            ),
        }

        self.type_model.to(self.device).eval()
        self.clean_model.to(self.device).eval()
        self.noisy_model.to(self.device).eval()

        self.scorer = LexicalTemporalScorer()

    def _run_type_classifier(self, text: str) -> Tuple[np.ndarray, float, str]:
        enc = self.type_tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = self.type_model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
            )
        probs = out["probs"][0].cpu().numpy()
        clean_prob = float(out["clean_prob"][0].item())
        pred_type = ID2DOCTYPE[int(np.argmax(probs))]
        return probs, clean_prob, pred_type

    def _run_generation_model(
        self,
        model: GenerationFusionClassifier,
        tokenizer,
        text: str,
        year: int,
        doc_type_probs: np.ndarray,
    ) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        year_tensor = torch.tensor([year], dtype=torch.float32, device=self.device)
        type_tensor = torch.as_tensor(doc_type_probs, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            out = model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
                years=year_tensor,
                doc_type_probs=type_tensor,
                token_type_ids=enc.get("token_type_ids").to(self.device) if "token_type_ids" in enc else None,
            )

        logits = out["logits"][0].cpu().numpy()
        attn_weights = out["token_weights"][0].cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
        specials = set(tokenizer.all_special_tokens)
        top_tokens = _merge_subword_attentions(tokens, attn_weights, specials, top_k=6)
        return logits, top_tokens

    def predict(
        self,
        text: str,
        year: int = DEFAULT_YEAR,
        routing_mode: str = "hard",
        lexical_weight: Optional[float] = None,
    ) -> Dict:
        """Predict author's generation among 5 classes: 10대, 20대, 30대, 40대, 50대 이상."""
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        lex_w = self.lexical_weight if lexical_weight is None else float(lexical_weight)

        # Stage 1: Document type & clean/noisy routing via KLUE-RoBERTa
        doc_type_probs, clean_prob, doc_type = self._run_type_classifier(text)
        is_clean = clean_prob >= 0.5

        # Stage 2: Route to KoELECTRA (clean) or KcELECTRA (noisy), or soft-blend both
        if routing_mode == "soft":
            clean_logits, clean_tokens = self._run_generation_model(
                self.clean_model, self.clean_tokenizer, text, year, doc_type_probs
            )
            noisy_logits, noisy_tokens = self._run_generation_model(
                self.noisy_model, self.noisy_tokenizer, text, year, doc_type_probs
            )
            neural_logits = clean_prob * clean_logits + (1.0 - clean_prob) * noisy_logits
            top_attended = clean_tokens if is_clean else noisy_tokens
            routed_model = f"soft-blend({MODEL_ID_CLEAN}:{clean_prob:.2f} + {MODEL_ID_NOISY}:{1-clean_prob:.2f})"
        else:
            if is_clean:
                neural_logits, top_attended = self._run_generation_model(
                    self.clean_model, self.clean_tokenizer, text, year, doc_type_probs
                )
                routed_model = MODEL_ID_CLEAN
            else:
                neural_logits, top_attended = self._run_generation_model(
                    self.noisy_model, self.noisy_tokenizer, text, year, doc_type_probs
                )
                routed_model = MODEL_ID_NOISY

        # Stage 3: Lexical, temporal, common-word exclusion, and domain-age association adjustment
        lex_res = self.scorer.score(text, year=year, doc_type_probs=doc_type_probs)

        # Combine neural logits + lexical/temporal adjustments
        final_logits = neural_logits + lex_w * lex_res.adjustment_logits
        shifted = final_logits - np.max(final_logits)
        exp_l = np.exp(shifted)
        final_probs = exp_l / np.sum(exp_l)

        pred_idx = int(np.argmax(final_probs))
        pred_label = ID2GEN[pred_idx]

        return {
            "input_text": text,
            "input_year": int(year),
            "predicted_generation": pred_label,
            "confidence": round(float(final_probs[pred_idx]), 4),
            "generation_probabilities": {
                GENERATION_LABELS[i]: round(float(final_probs[i]), 4)
                for i in range(len(GENERATION_LABELS))
            },
            "text_type_analysis": {
                "predicted_type": doc_type,
                "is_clean_text": bool(is_clean),
                "clean_probability": round(clean_prob, 4),
                "type_probabilities": {
                    DOC_TYPE_LABELS[i]: round(float(doc_type_probs[i]), 4)
                    for i in range(len(DOC_TYPE_LABELS))
                },
            },
            "routed_backbone_model": routed_model,
            "checkpoints_loaded": self.loaded_checkpoints,
            "transformer_top_attended_tokens": top_attended,
            "lexical_temporal_analysis": lex_res.to_dict(),
        }
