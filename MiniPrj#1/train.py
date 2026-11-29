"""Zero-local-storage streaming training script for the 3-Model Generation Prediction System.

Trains:
1. Stage 1 (type):  klue/roberta-base                        -> 4-class Document Type Classifier
2. Stage 2 (clean): monologg/koelectra-base-v3-discriminator -> 5-class Clean Text Generation Classifier
3. Stage 3 (noisy): beomi/KcELECTRA-base-v2022               -> 5-class Unrefined Text Generation Classifier

All remote datasets (Hugging Face streaming=True & GitHub HTTPS streams, plus optional authorized
NIKL Modu Corpus & AI Hub 71678 archive streams) are loaded directly into RAM with zero local
dataset files written to disk.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from config import (
    CHECKPOINT_DIR,
    DEFAULT_MAX_LENGTH,
    DOC_TYPE_LABELS,
    GENERATION_LABELS,
    MODEL_ID_CLEAN,
    MODEL_ID_NOISY,
    MODEL_ID_TYPE,
    NUM_DOC_TYPES,
    NUM_GENERATIONS,
)
from data.streaming_loader import (
    StreamingGenerationIterableDataset,
    TextSample,
    collect_streaming_samples,
)
from models.generation_models import (
    GenerationFusionClassifier,
    TextTypeClassifier,
    build_clean_generation_model,
    build_noisy_generation_model,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deduplicated_stratified_split(
    samples: Sequence[TextSample],
    label_fn,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[TextSample], List[TextSample]]:
    """Split samples into leak-free train/val sets grouped by unique text and stratified by label."""
    unique_by_text: Dict[str, TextSample] = {}
    for s in samples:
        lbl = label_fn(s)
        if lbl is None:
            continue
        if s.text not in unique_by_text or s.weight > unique_by_text[s.text].weight:
            unique_by_text[s.text] = s

    by_class: Dict[int, List[TextSample]] = {}
    for s in unique_by_text.values():
        lbl = int(label_fn(s))
        by_class.setdefault(lbl, []).append(s)

    rng = random.Random(seed)
    train_unique: List[TextSample] = []
    val_unique: List[TextSample] = []

    for lbl, items in sorted(by_class.items()):
        rng.shuffle(items)
        if len(items) <= 1:
            train_unique.extend(items)
            continue
        n_val = max(1, int(round(len(items) * val_ratio)))
        n_val = min(n_val, len(items) - 1)
        val_unique.extend(items[:n_val])
        train_unique.extend(items[n_val:])

    rng.shuffle(train_unique)
    rng.shuffle(val_unique)
    return train_unique, val_unique


def balance_training_samples(
    samples: Sequence[TextSample],
    label_fn,
    target_per_class: Optional[int] = None,
    max_cap_per_class: int = 250,
    seed: int = 42,
) -> List[TextSample]:
    """Oversample minority classes and cap dominant classes ONLY on the training split."""
    by_class: Dict[int, List[TextSample]] = {}
    for s in samples:
        lbl = int(label_fn(s))
        by_class.setdefault(lbl, []).append(s)

    if not by_class:
        return []

    counts = [len(v) for v in by_class.values()]
    p75 = int(np.percentile(counts, 75))
    auto_target = int(min(max_cap_per_class, max(90, p75)))
    target = target_per_class or auto_target

    rng = random.Random(seed)
    balanced: List[TextSample] = []
    for lbl, items in sorted(by_class.items()):
        rng.shuffle(items)
        if len(items) >= target:
            balanced.extend(items[:target])
        else:
            reps = target // len(items)
            rem = target % len(items)
            balanced.extend(items * reps + items[:rem])

    rng.shuffle(balanced)
    return balanced


def compute_class_weights(samples: Sequence[TextSample], label_fn, num_classes: int) -> torch.Tensor:
    counts = Counter(int(label_fn(s)) for s in samples)
    total = sum(counts.values())
    weights = []
    for c in range(num_classes):
        cnt = counts.get(c, 0)
        if cnt == 0:
            weights.append(1.0)
        else:
            w = total / (num_classes * cnt)
            weights.append(min(3.5, max(0.3, w)))
    return torch.tensor(weights, dtype=torch.float32)


def _one_hot_doc_type(doc_type_id: int) -> List[float]:
    vec = [0.0] * NUM_DOC_TYPES
    vec[doc_type_id] = 1.0
    return vec


def train_type_classifier(
    all_samples: Sequence[TextSample],
    device: torch.device,
    checkpoint_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    unfreeze_last_n: int,
    seed: int,
) -> Dict:
    print("\n" + "=" * 72)
    print(f"[Stage 1/3] Training Document Type Classifier: {MODEL_ID_TYPE}")
    print("=" * 72)

    train_raw, val_samples = deduplicated_stratified_split(
        all_samples, label_fn=lambda s: s.doc_type_id, val_ratio=0.2, seed=seed
    )
    train_samples = balance_training_samples(
        train_raw, label_fn=lambda s: s.doc_type_id, max_cap_per_class=160, seed=seed
    )

    print("Train doc_type distribution:", {DOC_TYPE_LABELS[k]: v for k, v in sorted(Counter(s.doc_type_id for s in train_samples).items())})
    print("Val   doc_type distribution:", {DOC_TYPE_LABELS[k]: v for k, v in sorted(Counter(s.doc_type_id for s in val_samples).items())})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_TYPE)
    model = TextTypeClassifier(MODEL_ID_TYPE, unfreeze_last_n=unfreeze_last_n).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    def collate_fn(batch: List[TextSample]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [s.text for s in batch],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([s.doc_type_id for s in batch], dtype=torch.long),
        }

    train_ds = StreamingGenerationIterableDataset(train_samples, shuffle_buffer_size=128, seed=seed)
    val_ds = StreamingGenerationIterableDataset(val_samples, shuffle_buffer_size=1, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate_fn)

    class_weights = compute_class_weights(train_samples, lambda s: s.doc_type_id, NUM_DOC_TYPES).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_samples) / batch_size) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1 = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss = criterion(out["logits"], batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(1, steps)

        # Validation
        model.eval()
        y_true, y_pred = [], []
        clean_true, clean_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                preds = torch.argmax(out["logits"], dim=-1).cpu().tolist()
                labels = batch["labels"].tolist()
                y_true.extend(labels)
                y_pred.extend(preds)
                clean_true.extend([1 if l in (0, 1) else 0 for l in labels])
                clean_pred.extend([1 if p >= 0.5 else 0 for p in out["clean_prob"].cpu().tolist()])

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        clean_acc = float(accuracy_score(clean_true, clean_pred))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(acc, 4), "val_macro_f1": round(macro_f1, 4), "clean_routing_acc": round(clean_acc, 4)})
        print(f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={acc:.4f} | val_macro_f1={macro_f1:.4f} | clean_routing_acc={clean_acc:.4f}")

        if macro_f1 >= best_f1:
            best_f1 = macro_f1
            model.save_checkpoint(checkpoint_dir / "type_classifier", unfreeze_last_n=unfreeze_last_n)

    return {"model_id": MODEL_ID_TYPE, "best_val_macro_f1": round(best_f1, 4), "history": history}


def train_generation_specialist(
    stage_label: str,
    domain_role: str,
    model_id: str,
    model: GenerationFusionClassifier,
    candidate_samples: Sequence[TextSample],
    device: torch.device,
    save_subdir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    unfreeze_last_n: int,
    seed: int,
) -> Dict:
    print("\n" + "=" * 72)
    print(f"[{stage_label}] Training 5-Generation Fusion Model ({domain_role}): {model_id}")
    print("=" * 72)

    labeled = [s for s in candidate_samples if s.generation_label is not None]
    train_raw, val_samples = deduplicated_stratified_split(
        labeled, label_fn=lambda s: s.generation_label, val_ratio=0.2, seed=seed
    )
    train_samples = balance_training_samples(
        train_raw, label_fn=lambda s: s.generation_label, max_cap_per_class=140, seed=seed
    )

    print("Train 5-gen distribution:", {GENERATION_LABELS[k]: v for k, v in sorted(Counter(s.generation_label for s in train_samples).items())})
    print("Val   5-gen distribution:", {GENERATION_LABELS[k]: v for k, v in sorted(Counter(s.generation_label for s in val_samples).items())})

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = model.to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    def collate_fn(batch: List[TextSample]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [s.text for s in batch],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        out_batch = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "years": torch.tensor([s.year for s in batch], dtype=torch.float32),
            "doc_type_probs": torch.tensor([_one_hot_doc_type(s.doc_type_id) for s in batch], dtype=torch.float32),
            "labels": torch.tensor([int(s.generation_label) for s in batch], dtype=torch.long),
            "weights": torch.tensor([float(s.weight) for s in batch], dtype=torch.float32),
        }
        if "token_type_ids" in enc:
            out_batch["token_type_ids"] = enc["token_type_ids"]
        return out_batch

    train_ds = StreamingGenerationIterableDataset(train_samples, shuffle_buffer_size=128, seed=seed)
    val_ds = StreamingGenerationIterableDataset(val_samples, shuffle_buffer_size=1, seed=seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate_fn)

    class_weights = compute_class_weights(train_samples, lambda s: s.generation_label, NUM_GENERATIONS).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none", label_smoothing=0.1)
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_samples) / batch_size) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1 = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                years=batch["years"].to(device),
                doc_type_probs=batch["doc_type_probs"].to(device),
                token_type_ids=batch["token_type_ids"].to(device) if "token_type_ids" in batch else None,
            )
            per_sample_loss = criterion(out["logits"], batch["labels"].to(device))
            sample_w = batch["weights"].to(device)
            loss = (per_sample_loss * sample_w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(1, steps)

        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    years=batch["years"].to(device),
                    doc_type_probs=batch["doc_type_probs"].to(device),
                    token_type_ids=batch["token_type_ids"].to(device) if "token_type_ids" in batch else None,
                )
                preds = torch.argmax(out["logits"], dim=-1).cpu().tolist()
                y_true.extend(batch["labels"].tolist())
                y_pred.extend(preds)

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        composite = 0.6 * macro_f1 + 0.4 * acc
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(acc, 4), "val_macro_f1": round(macro_f1, 4)})
        print(f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={acc:.4f} | val_macro_f1={macro_f1:.4f}", flush=True)

        if composite >= best_f1:
            best_f1 = composite
            model.save_checkpoint(save_subdir, unfreeze_last_n=unfreeze_last_n)

    best_macro = max(h["val_macro_f1"] for h in history) if history else 0.0
    best_acc = max(h["val_acc"] for h in history) if history else 0.0
    return {"model_id": model_id, "domain_role": domain_role, "best_val_macro_f1": round(best_macro, 4), "best_val_acc": round(best_acc, 4), "history": history}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream-train 3 Hugging Face NLP models for 5-generation prediction.")
    parser.add_argument("--stage", choices=["all", "type", "clean", "noisy"], default="all")
    parser.add_argument("--max_per_source", type=int, default=250, help="Max samples streamed per remote source.")
    parser.add_argument("--nikl_sources", nargs="*", default=None, help="Authorized NIKL Modu URLs or .zip/.tar.gz paths (streamed without unpacking).")
    parser.add_argument("--aihub_sources", nargs="*", default=None, help="Authorized AI Hub 71678 URLs or .zip/.tar.gz paths (streamed without unpacking).")
    parser.add_argument("--no_hf_clean_supplement", action="store_true", help="Disable klue/ynat streaming fallback when NIKL is absent.")
    parser.add_argument("--no_calibration_seeds", action="store_true", help="Disable in-memory 5-generation calibration seeds.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument(
        "--unfreeze_last_n",
        type=int,
        default=1,
        help="Number of top Transformer layers to unfreeze (-1 for full fine-tuning on GPU, 0 for head-only, 1 for fast CPU/GPU fine-tuning).",
    )
    parser.add_argument("--checkpoint_dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | unfreeze_last_n={args.unfreeze_last_n}")

    print("\nStreaming datasets directly into RAM (zero local dataset storage)...")
    samples, source_counts = collect_streaming_samples(
        max_per_source=args.max_per_source,
        nikl_sources=args.nikl_sources,
        aihub_sources=args.aihub_sources,
        include_hf_unsmile=True,
        include_github_everytime=True,
        include_hf_clean_supplement=not args.no_hf_clean_supplement,
        include_calibration_seeds=not args.no_calibration_seeds,
        seed=args.seed,
    )

    print("Streamed sample counts per source:")
    for src, cnt in source_counts.items():
        print(f"  - {src}: {cnt}")
    print(f"Total streamed samples in RAM: {len(samples)}")

    labeled_counts = Counter(s.generation_label for s in samples if s.generation_label is not None)
    print(
        "Labeled 5-generation counts:",
        {GENERATION_LABELS[k]: v for k, v in sorted(labeled_counts.items())},
    )

    # Preserve existing metrics from other stages if running a single stage
    metrics_path = args.checkpoint_dir / "training_metrics.json"
    if metrics_path.exists():
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    else:
        existing = {}
    metrics: Dict = {
        "device": str(device),
        "source_counts": source_counts,
        "stages": existing.get("stages", {}),
    }

    # Stage 1: KLUE-RoBERTa (Document Type & Clean/Noisy Routing)
    if args.stage in ("all", "type"):
        metrics["stages"]["type_classifier"] = train_type_classifier(
            all_samples=samples,
            device=device,
            checkpoint_dir=args.checkpoint_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_length=args.max_length,
            unfreeze_last_n=args.unfreeze_last_n,
            seed=args.seed,
        )

    # Stage 2: KoELECTRA (Clean Text Generation Classifier)
    if args.stage in ("all", "clean"):
        clean_labeled = [s for s in samples if s.is_clean == 1 and s.generation_label is not None]
        # Ensure all 5 classes exist for KoELECTRA by supplementing with down-weighted general labeled samples if sparse
        present_classes = {s.generation_label for s in clean_labeled}
        if len(clean_labeled) < 80 or len(present_classes) < NUM_GENERATIONS:
            supplement = [
                TextSample(
                    text=s.text,
                    year=s.year,
                    doc_type=s.doc_type,
                    is_clean=s.is_clean,
                    generation_label=s.generation_label,
                    source=s.source,
                    weight=s.weight * 0.65,
                )
                for s in samples
                if s.is_clean == 0 and s.generation_label is not None
            ]
            clean_pool = clean_labeled + supplement
        else:
            clean_pool = clean_labeled

        clean_model = build_clean_generation_model(unfreeze_last_n=args.unfreeze_last_n)
        metrics["stages"]["clean_predictor"] = train_generation_specialist(
            stage_label="Stage 2/3",
            domain_role="clean",
            model_id=MODEL_ID_CLEAN,
            model=clean_model,
            candidate_samples=clean_pool,
            device=device,
            save_subdir=args.checkpoint_dir / "clean_predictor",
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_length=args.max_length,
            unfreeze_last_n=args.unfreeze_last_n,
            seed=args.seed,
        )

    # Stage 3: KcELECTRA (Unrefined/Community Text Generation Classifier)
    if args.stage in ("all", "noisy"):
        noisy_pool = [s for s in samples if s.is_clean == 0 and s.generation_label is not None]
        noisy_model = build_noisy_generation_model(unfreeze_last_n=args.unfreeze_last_n)
        metrics["stages"]["noisy_predictor"] = train_generation_specialist(
            stage_label="Stage 3/3",
            domain_role="noisy",
            model_id=MODEL_ID_NOISY,
            model=noisy_model,
            candidate_samples=noisy_pool,
            device=device,
            save_subdir=args.checkpoint_dir / "noisy_predictor",
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_length=args.max_length,
            unfreeze_last_n=args.unfreeze_last_n,
            seed=args.seed,
        )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.checkpoint_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTraining complete. Summary saved to: {metrics_path}")


if __name__ == "__main__":
    main()
