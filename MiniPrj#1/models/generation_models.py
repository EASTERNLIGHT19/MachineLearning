"""Three Hugging Face Transformer models enhanced for Korean Author Generation Prediction.

Backbone models loaded from Hugging Face Hub:
1. klue/roberta-base                         -> TextTypeClassifier (4 doc types + clean/noisy routing)
2. monologg/koelectra-base-v3-discriminator  -> GenerationFusionClassifier (clean texts: news/novel)
3. beomi/KcELECTRA-base-v2022                -> GenerationFusionClassifier (unrefined texts: community/dialogue)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel

from config import (
    DEFAULT_YEAR,
    DOC_TYPE_LABELS,
    GENERATION_LABELS,
    MODEL_ID_CLEAN,
    MODEL_ID_NOISY,
    MODEL_ID_TYPE,
    NUM_DOC_TYPES,
    NUM_GENERATIONS,
)


def configure_backbone_freezing(backbone: nn.Module, unfreeze_last_n: int = 1) -> int:
    """Freeze/unfreeze Transformer encoder layers flexibly for CPU or GPU training."""
    if unfreeze_last_n < 0:
        for p in backbone.parameters():
            p.requires_grad = True
        return sum(p.numel() for p in backbone.parameters() if p.requires_grad)

    for p in backbone.parameters():
        p.requires_grad = False

    if unfreeze_last_n > 0:
        encoder = getattr(backbone, "encoder", None)
        layers = getattr(encoder, "layer", None) if encoder is not None else None
        if layers is not None and len(layers) > 0:
            for layer in layers[-unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad = True
        pooler = getattr(backbone, "pooler", None)
        if pooler is not None:
            for p in pooler.parameters():
                p.requires_grad = True

    return sum(p.numel() for p in backbone.parameters() if p.requires_grad)


def get_differential_param_groups(
    model: nn.Module,
    backbone_lr: float = 3e-5,
    head_lr: float = 4e-4,
    weight_decay: float = 0.01,
) -> List[Dict]:
    """Use gentler learning rate for pretrained Transformer layers and faster LR for fusion heads."""
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    return groups


def encode_year_features(years: torch.Tensor) -> torch.Tensor:
    """Convert raw integer years [B] into 4 normalized + periodic temporal features [B, 4]."""
    y = years.float()
    norm_linear = (y - 2010.0) / 20.0
    norm_recent = (y - 2020.0) / 10.0
    phase = math.pi * (y - 1990.0) / 40.0
    return torch.stack(
        [norm_linear, norm_recent, torch.sin(phase), torch.cos(phase)],
        dim=-1,
    )


class AttentionPooler(nn.Module):
    """Additive attention pooling returning both pooled vector and token attention weights."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.proj(hidden_states).squeeze(-1)  # [B, L]
        mask = attention_mask.bool()
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1)  # [B, L]
        pooled = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)  # [B, H]
        return pooled, weights


class TextTypeClassifier(nn.Module):
    """Model 1: klue/roberta-base document type classifier (news/novel vs community/dialogue)."""

    def __init__(
        self,
        model_id: str = MODEL_ID_TYPE,
        num_doc_types: int = NUM_DOC_TYPES,
        dropout: float = 0.2,
        unfreeze_last_n: int = 1,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.num_doc_types = num_doc_types
        self.temperature: float = 1.0
        self.config = AutoConfig.from_pretrained(model_id)
        self.backbone = AutoModel.from_pretrained(model_id)
        configure_backbone_freezing(self.backbone, unfreeze_last_n=unfreeze_last_n)

        hidden_size = self.config.hidden_size
        self.pooler = AttentionPooler(hidden_size)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_doc_types),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = outputs.last_hidden_state
        cls_vec = seq_out[:, 0, :]
        attn_vec, attn_weights = self.pooler(seq_out, attention_mask)
        fused = torch.cat([cls_vec, attn_vec], dim=-1)
        logits = self.classifier(fused)
        probs = torch.softmax(logits / max(self.temperature, 0.25), dim=-1)
        clean_prob = probs[:, 0] + probs[:, 1]
        return {
            "logits": logits,
            "probs": probs,
            "clean_prob": clean_prob,
            "token_weights": attn_weights,
        }

    def save_checkpoint(self, save_dir: Path, unfreeze_last_n: int = 1, temperature: float = 1.0) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.temperature = float(temperature)
        state = {
            name: tensor.detach().cpu()
            for name, tensor in self.named_parameters()
            if tensor.requires_grad or not name.startswith("backbone.")
        }
        torch.save(state, save_dir / "model_delta.pt")
        meta = {
            "model_class": "TextTypeClassifier",
            "model_id": self.model_id,
            "num_doc_types": self.num_doc_types,
            "doc_type_labels": DOC_TYPE_LABELS,
            "unfreeze_last_n": unfreeze_last_n,
            "temperature": round(self.temperature, 4),
        }
        (save_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_checkpoint(self, save_dir: Path, map_location: str = "cpu") -> bool:
        save_dir = Path(save_dir)
        ckpt_path = save_dir / "model_delta.pt"
        if not ckpt_path.exists():
            return False
        state = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        self.load_state_dict(state, strict=False)
        meta_path = save_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.temperature = float(meta.get("temperature", 1.0))
        return True


class GenerationFusionClassifier(nn.Module):
    """Model 2 (KoELECTRA) & Model 3 (KcELECTRA) with Temporal + Domain Feature Fusion for 5 Generations."""

    def __init__(
        self,
        model_id: str,
        domain_role: str = "noisy",
        num_generations: int = NUM_GENERATIONS,
        num_doc_types: int = NUM_DOC_TYPES,
        dropout: float = 0.25,
        unfreeze_last_n: int = 1,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.domain_role = domain_role
        self.num_generations = num_generations
        self.num_doc_types = num_doc_types
        self.temperature: float = 1.0

        self.config = AutoConfig.from_pretrained(model_id)
        self.backbone = AutoModel.from_pretrained(model_id)
        configure_backbone_freezing(self.backbone, unfreeze_last_n=unfreeze_last_n)

        hidden_size = self.config.hidden_size
        self.pooler = AttentionPooler(hidden_size)
        self.text_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Higher metadata dropout prevents shortcutting on year/doc_type instead of reading text
        self.year_encoder = nn.Sequential(
            nn.Linear(4, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Dropout(0.35),
        )

        self.type_encoder = nn.Sequential(
            nn.Linear(num_doc_types, 32),
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Dropout(0.35),
        )

        fusion_dim = hidden_size + 32 + 32
        self.classifier = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_generations),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        years: Optional[torch.Tensor] = None,
        doc_type_probs: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = input_ids.size(0)
        device = input_ids.device

        backbone_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and getattr(self.config, "type_vocab_size", 0) > 1:
            backbone_kwargs["token_type_ids"] = token_type_ids

        outputs = self.backbone(**backbone_kwargs)
        seq_out = outputs.last_hidden_state
        cls_vec = seq_out[:, 0, :]
        attn_vec, attn_weights = self.pooler(seq_out, attention_mask)
        text_vec = self.text_proj(torch.cat([cls_vec, attn_vec], dim=-1))

        if years is None:
            years = torch.full((batch_size,), DEFAULT_YEAR, device=device, dtype=torch.float32)
        year_feats = encode_year_features(years.to(device))
        year_emb = self.year_encoder(year_feats)

        if doc_type_probs is None:
            doc_type_probs = torch.full(
                (batch_size, self.num_doc_types),
                1.0 / self.num_doc_types,
                device=device,
                dtype=torch.float32,
            )
        type_emb = self.type_encoder(doc_type_probs.to(device).float())

        # During training, randomly drop metadata vectors 25% of the time so text representation stays primary
        if self.training:
            meta_keep = (torch.rand((batch_size, 1), device=device) > 0.25).float()
            year_emb = year_emb * meta_keep
            type_emb = type_emb * meta_keep

        fused = torch.cat([text_vec, year_emb, type_emb], dim=-1)
        logits = self.classifier(fused)
        probs = torch.softmax(logits / max(self.temperature, 0.25), dim=-1)

        return {
            "logits": logits,
            "probs": probs,
            "token_weights": attn_weights,
        }

    def save_checkpoint(self, save_dir: Path, unfreeze_last_n: int = 1, temperature: float = 1.0) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.temperature = float(temperature)
        state = {
            name: tensor.detach().cpu()
            for name, tensor in self.named_parameters()
            if tensor.requires_grad or not name.startswith("backbone.")
        }
        torch.save(state, save_dir / "model_delta.pt")
        meta = {
            "model_class": "GenerationFusionClassifier",
            "model_id": self.model_id,
            "domain_role": self.domain_role,
            "num_generations": self.num_generations,
            "generation_labels": GENERATION_LABELS,
            "unfreeze_last_n": unfreeze_last_n,
            "temperature": round(self.temperature, 4),
        }
        (save_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_checkpoint(self, save_dir: Path, map_location: str = "cpu") -> bool:
        save_dir = Path(save_dir)
        ckpt_path = save_dir / "model_delta.pt"
        if not ckpt_path.exists():
            return False
        state = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        self.load_state_dict(state, strict=False)
        meta_path = save_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.temperature = float(meta.get("temperature", 1.0))
        return True


def build_clean_generation_model(unfreeze_last_n: int = 1) -> GenerationFusionClassifier:
    """Factory for Model 2: KoELECTRA Clean Text Generation Classifier."""
    return GenerationFusionClassifier(
        model_id=MODEL_ID_CLEAN,
        domain_role="clean",
        unfreeze_last_n=unfreeze_last_n,
    )


def build_noisy_generation_model(unfreeze_last_n: int = 1) -> GenerationFusionClassifier:
    """Factory for Model 3: KcELECTRA Unrefined/Community Text Generation Classifier."""
    return GenerationFusionClassifier(
        model_id=MODEL_ID_NOISY,
        domain_role="noisy",
        unfreeze_last_n=unfreeze_last_n,
    )
