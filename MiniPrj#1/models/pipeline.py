"""End-to-end Author Generation Prediction Pipeline connecting all 3 Hugging Face models.

Enhanced with:
- Validation-calibrated temperature scaling per specialist model (reduces ECE & overconfidence)
- Feature 3 Common-Word Entropy Gate: excludes common words from attended evidence and
  dynamically softens prediction confidence when text consists mainly of age-agnostic words
- Hard and Soft conditional routing between KoELECTRA (clean) and KcELECTRA (unrefined)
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
    scorer: Optional[LexicalTemporalScorer] = None,
    top_k: int = 6,
) -> List[Dict[str, float]]:
    """Merge WordPiece subwords, exclude age-agnostic common words (Feature 3), and return top-K."""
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

    filtered = []
    for w, score in words:
        if not (len(w.strip()) >= 1 and any(c.isalnum() or "가" <= c <= "힣" or "ㄱ" <= c <= "ㅎ" for c in w)):
            continue
        # Feature 3: exclude generic common words from generation-evidence attention display
        if scorer is not None and scorer.is_common_word(w):
            continue
        filtered.append((w, score))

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
        lexical_weight: float = 0.85,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = max_length
        self.lexical_weight = lexical_weight

        self.type_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_TYPE)
        self.clean_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_CLEAN)
        self.noisy_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_NOISY)

        self.type_model = TextTypeClassifier(MODEL_ID_TYPE, unfreeze_last_n=0)
        self.clean_model = build_clean_generation_model(unfreeze_last_n=0)
        self.noisy_model = build_noisy_generation_model(unfreeze_last_n=0)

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

        # Apply validation-calibrated temperature scaling so neural logits stay well-calibrated
        temp = max(float(getattr(model, "temperature", 1.0)), 0.5)
        calibrated_logits = (out["logits"][0].cpu().numpy()) / temp

        attn_weights = out["token_weights"][0].cpu().numpy()
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
        specials = set(tokenizer.all_special_tokens)
        top_tokens = _merge_subword_attentions(tokens, attn_weights, specials, scorer=self.scorer, top_k=6)
        return calibrated_logits, top_tokens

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

        # Fuse calibrated neural logits + lexical/temporal adjustments
        final_logits = neural_logits + lex_w * lex_res.adjustment_logits

        # Feature 3 Common-Word Entropy Gate:
        # When text is dominated by age-agnostic common words AND lacks specific age/era evidence,
        # increase softmax temperature to prevent overconfident hallucinations on neutral text.
        is_ambiguous_common = (lex_res.common_ratio >= 0.35) and (lex_res.evidence_strength < 0.4)
        if is_ambiguous_common:
            neutrality_temp = 1.0 + 4.5 * (lex_res.common_ratio ** 1.3)
            final_logits = final_logits / neutrality_temp
        elif lex_res.common_ratio >= 0.25 and lex_res.evidence_strength < 0.8:
            final_logits = final_logits / (1.0 + 1.2 * lex_res.common_ratio)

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
            "is_ambiguous_common_text": bool(is_ambiguous_common),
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
