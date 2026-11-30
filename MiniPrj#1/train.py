"""Zero-local-storage streaming training script for the 3-Model Generation Prediction System.

Upgrades included:
- Differential learning rates (backbone_lr=3e-5 vs head_lr=4e-4) to prevent catastrophic forgetting
- Leak-free deduplicated stratified train/validation splitting
- Balanced multi-length & multi-genre sampling across all 5 generations
- Validation-set Temperature Scaling (NLL minimization) saved per checkpoint to reduce ECE
- Optional Teacher-Student Pseudo-Labeling on unlabeled real streams (kor_unsmile, Chatbot_data)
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
from scipy.optimize import minimize_scalar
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
    get_differential_param_groups,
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
    max_cap_per_class: int = 120,
    prioritize_high_weight: bool = True,
    seed: int = 42,
) -> List[TextSample]:
    """Balance classes on the training split while prioritizing cleaner/higher-weight samples."""
    by_class: Dict[int, List[TextSample]] = {}
    for s in samples:
        lbl = int(label_fn(s))
        by_class.setdefault(lbl, []).append(s)

    if not by_class:
        return []

    counts = [len(v) for v in by_class.values()]
    p75 = int(np.percentile(counts, 75))
    auto_target = int(min(max_cap_per_class, max(75, p75)))
    target = target_per_class or auto_target

    rng = random.Random(seed)
    balanced: List[TextSample] = []
    for lbl, items in sorted(by_class.items()):
        rng.shuffle(items)
        if prioritize_high_weight:
            # Keep high-weight samples (clean/ground-truth/self-report) first when capping large classes
            items.sort(key=lambda x: x.weight, reverse=True)
        if len(items) >= target:
            # Mix top high-weight items with random diversity from the rest
            top_half = items[: target // 2]
            rest = items[target // 2 :]
            rng.shuffle(rest)
            balanced.extend(top_half + rest[: target - len(top_half)])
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
            weights.append(min(3.0, max(0.35, w)))
    return torch.tensor(weights, dtype=torch.float32)


def calibrate_temperature(logits_list: List[np.ndarray], labels_list: List[int]) -> float:
    """Fit post-hoc scalar temperature T minimizing validation NLL to improve calibration (ECE)."""
    if len(logits_list) < 5:
        return 1.2
    logits_t = torch.tensor(np.stack(logits_list), dtype=torch.float32)
    labels_t = torch.tensor(labels_list, dtype=torch.long)
    ce = nn.CrossEntropyLoss()

    def nll(temp: float) -> float:
        with torch.no_grad():
            return float(ce(logits_t / temp, labels_t).item())

    res = minimize_scalar(nll, bounds=(0.8, 3.5), method="bounded")
    return float(np.clip(res.x, 0.8, 3.5))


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
    backbone_lr: float,
    head_lr: float,
    max_length: int,
    unfreeze_last_n: int,
    patience: int,
    seed: int,
) -> Dict:
    print("\n" + "=" * 72, flush=True)
    print(f"[Stage 1/3] Training Document Type Classifier: {MODEL_ID_TYPE}", flush=True)
    print("=" * 72, flush=True)

    train_raw, val_samples = deduplicated_stratified_split(
        all_samples, label_fn=lambda s: s.doc_type_id, val_ratio=0.2, seed=seed
    )
    train_samples = balance_training_samples(
        train_raw, label_fn=lambda s: s.doc_type_id, max_cap_per_class=140, seed=seed
    )

    print("Train doc_type distribution:", {DOC_TYPE_LABELS[k]: v for k, v in sorted(Counter(s.doc_type_id for s in train_samples).items())}, flush=True)
    print("Val   doc_type distribution:", {DOC_TYPE_LABELS[k]: v for k, v in sorted(Counter(s.doc_type_id for s in val_samples).items())}, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID_TYPE)
    model = TextTypeClassifier(MODEL_ID_TYPE, unfreeze_last_n=unfreeze_last_n).to(device)

    param_groups = get_differential_param_groups(model, backbone_lr=backbone_lr, head_lr=head_lr)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,} (backbone_lr={backbone_lr}, head_lr={head_lr})", flush=True)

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
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(param_groups)
    total_steps = max(1, math.ceil(len(train_samples) / batch_size) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_score = -1.0
    best_temp = 1.0
    no_improve = 0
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

        model.eval()
        y_true, y_pred = [], []
        clean_true, clean_pred = [], []
        val_logits: List[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                logits_np = out["logits"].cpu().numpy()
                val_logits.extend(list(logits_np))
                preds = np.argmax(logits_np, axis=-1).tolist()
                labels = batch["labels"].tolist()
                y_true.extend(labels)
                y_pred.extend(preds)
                clean_true.extend([1 if l in (0, 1) else 0 for l in labels])
                clean_pred.extend([1 if p >= 0.5 else 0 for p in out["clean_prob"].cpu().tolist()])

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        clean_acc = float(accuracy_score(clean_true, clean_pred))
        composite = 0.5 * macro_f1 + 0.5 * clean_acc
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_acc": round(acc, 4),
                "val_macro_f1": round(macro_f1, 4),
                "clean_routing_acc": round(clean_acc, 4),
            }
        )
        print(
            f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={acc:.4f} | val_macro_f1={macro_f1:.4f} | clean_routing_acc={clean_acc:.4f}",
            flush=True,
        )

        if composite >= best_score:
            best_score = composite
            best_temp = calibrate_temperature(val_logits, y_true)
            no_improve = 0
            model.save_checkpoint(checkpoint_dir / "type_classifier", unfreeze_last_n=unfreeze_last_n, temperature=best_temp)
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"  [Early Stopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.", flush=True)
                break

    return {
        "model_id": MODEL_ID_TYPE,
        "best_val_macro_f1": round(max(h["val_macro_f1"] for h in history), 4),
        "best_clean_routing_acc": round(max(h["clean_routing_acc"] for h in history), 4),
        "calibrated_temperature": round(best_temp, 4),
        "history": history,
    }


def _generate_pseudo_labeled_samples(
    model: GenerationFusionClassifier,
    tokenizer,
    unlabeled_pool: Sequence[TextSample],
    device: torch.device,
    max_length: int,
    conf_threshold: float = 0.86,
    max_per_class: int = 25,
) -> List[TextSample]:
    """Teacher-Student pseudo-labeling on high-confidence unlabeled real community/dialogue rows."""
    model.eval()
    collected_per_class: Dict[int, List[TextSample]] = {c: [] for c in range(NUM_GENERATIONS)}
    batch_size = 32
    candidates = list(unlabeled_pool)[:400]

    with torch.no_grad():
        for i in range(0, len(candidates), batch_size):
            chunk = candidates[i : i + batch_size]
            enc = tokenizer(
                [s.text for s in chunk],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            years = torch.tensor([s.year for s in chunk], dtype=torch.float32, device=device)
            doc_probs = torch.tensor([_one_hot_doc_type(s.doc_type_id) for s in chunk], dtype=torch.float32, device=device)
            out = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
                years=years,
                doc_type_probs=doc_probs,
                token_type_ids=enc["token_type_ids"].to(device) if "token_type_ids" in enc else None,
            )
            probs = torch.softmax(out["logits"], dim=-1).cpu().numpy()
            for s, p in zip(chunk, probs):
                cls = int(np.argmax(p))
                conf = float(p[cls])
                if conf >= conf_threshold and len(collected_per_class[cls]) < max_per_class:
                    collected_per_class[cls].append(
                        TextSample(
                            text=s.text,
                            year=s.year,
                            doc_type=s.doc_type,
                            is_clean=s.is_clean,
                            generation_label=cls,
                            source=f"pseudo:{s.source}",
                            weight=0.65,
                        )
                    )

    result: List[TextSample] = []
    for items in collected_per_class.values():
        result.extend(items)
    return result


def train_generation_specialist(
    stage_label: str,
    domain_role: str,
    model_id: str,
    model: GenerationFusionClassifier,
    candidate_samples: Sequence[TextSample],
    unlabeled_pool: Sequence[TextSample],
    device: torch.device,
    save_subdir: Path,
    epochs: int,
    batch_size: int,
    backbone_lr: float,
    head_lr: float,
    max_length: int,
    unfreeze_last_n: int,
    enable_pseudo_label: bool,
    patience: int,
    seed: int,
) -> Dict:
    print("\n" + "=" * 72, flush=True)
    print(f"[{stage_label}] Training 5-Generation Fusion Model ({domain_role}): {model_id}", flush=True)
    print("=" * 72, flush=True)

    labeled = [s for s in candidate_samples if s.generation_label is not None]
    train_raw, val_samples = deduplicated_stratified_split(
        labeled, label_fn=lambda s: s.generation_label, val_ratio=0.2, seed=seed
    )
    train_samples = balance_training_samples(
        train_raw, label_fn=lambda s: s.generation_label, max_cap_per_class=110, seed=seed
    )

    print("Train 5-gen distribution:", {GENERATION_LABELS[k]: v for k, v in sorted(Counter(s.generation_label for s in train_samples).items())}, flush=True)
    print("Val   5-gen distribution:", {GENERATION_LABELS[k]: v for k, v in sorted(Counter(s.generation_label for s in val_samples).items())}, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = model.to(device)
    param_groups = get_differential_param_groups(model, backbone_lr=backbone_lr, head_lr=head_lr)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,} (backbone_lr={backbone_lr}, head_lr={head_lr})", flush=True)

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

    val_ds = StreamingGenerationIterableDataset(val_samples, shuffle_buffer_size=1, seed=seed)
    val_loader = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate_fn)

    class_weights = compute_class_weights(train_samples, lambda s: s.generation_label, NUM_GENERATIONS).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none", label_smoothing=0.1)
    optimizer = torch.optim.AdamW(param_groups)
    total_steps = max(1, math.ceil(len(train_samples) / batch_size) * epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_score = -1.0
    best_temp = 1.2
    no_improve = 0
    history = []
    pseudo_added = 0
    active_train_samples = list(train_samples)

    for epoch in range(1, epochs + 1):
        # Optional Teacher-Student pseudo-labeling halfway through training
        if enable_pseudo_label and epoch == max(2, epochs // 2 + 1) and unlabeled_pool:
            pseudo = _generate_pseudo_labeled_samples(
                model, tokenizer, unlabeled_pool, device, max_length=max_length
            )
            if pseudo:
                val_texts = {s.text for s in val_samples}
                pseudo = [p for p in pseudo if p.text not in val_texts]
                pseudo_added = len(pseudo)
                active_train_samples = balance_training_samples(
                    list(train_raw) + pseudo,
                    label_fn=lambda s: s.generation_label,
                    max_cap_per_class=115,
                    seed=seed + epoch,
                )
                print(f"  [Pseudo-Labeling] Added {pseudo_added} high-confidence real samples from unlabeled stream.", flush=True)

        train_ds = StreamingGenerationIterableDataset(active_train_samples, shuffle_buffer_size=128, seed=seed + epoch)
        train_loader = DataLoader(train_ds, batch_size=batch_size, collate_fn=collate_fn)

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
            loss = (per_sample_loss * batch["weights"].to(device)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(1, steps)

        model.eval()
        y_true, y_pred = [], []
        val_logits: List[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    years=batch["years"].to(device),
                    doc_type_probs=batch["doc_type_probs"].to(device),
                    token_type_ids=batch["token_type_ids"].to(device) if "token_type_ids" in batch else None,
                )
                logits_np = out["logits"].cpu().numpy()
                val_logits.extend(list(logits_np))
                preds = np.argmax(logits_np, axis=-1).tolist()
                y_true.extend(batch["labels"].tolist())
                y_pred.extend(preds)

        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        composite = 0.65 * macro_f1 + 0.35 * acc
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_acc": round(acc, 4), "val_macro_f1": round(macro_f1, 4)})
        print(f"Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={acc:.4f} | val_macro_f1={macro_f1:.4f}", flush=True)

        if composite >= best_score:
            best_score = composite
            best_temp = calibrate_temperature(val_logits, y_true)
            no_improve = 0
            model.save_checkpoint(save_subdir, unfreeze_last_n=unfreeze_last_n, temperature=best_temp)
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"  [Early Stopping] No improvement for {patience} epochs. Stopping at epoch {epoch}.", flush=True)
                break

    best_macro = max(h["val_macro_f1"] for h in history) if history else 0.0
    best_acc = max(h["val_acc"] for h in history) if history else 0.0
    print(f"  Calibrated validation temperature T={best_temp:.3f}", flush=True)
    return {
        "model_id": model_id,
        "domain_role": domain_role,
        "best_val_macro_f1": round(best_macro, 4),
        "best_val_acc": round(best_acc, 4),
        "calibrated_temperature": round(best_temp, 4),
        "pseudo_labeled_added": pseudo_added,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream-train 3 Hugging Face NLP models for 5-generation prediction.")
    parser.add_argument("--stage", choices=["all", "type", "clean", "noisy"], default="all")
    parser.add_argument("--max_per_source", type=int, default=250, help="Max samples streamed per remote source.")
    parser.add_argument("--nikl_sources", nargs="*", default=None, help="Authorized NIKL Modu URLs or .zip/.tar.gz paths.")
    parser.add_argument("--aihub_sources", nargs="*", default=None, help="Authorized AI Hub 71678 URLs or .zip/.tar.gz paths.")
    parser.add_argument("--no_hf_clean_supplement", action="store_true")
    parser.add_argument("--no_public_supplements", action="store_true")
    parser.add_argument("--no_calibration_seeds", action="store_true")
    parser.add_argument("--no_pseudo_label", action="store_true")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience (0 to disable).")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--backbone_lr", type=float, default=4e-5)
    parser.add_argument("--head_lr", type=float, default=5e-4)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--unfreeze_last_n", type=int, default=1)
    parser.add_argument("--checkpoint_dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | unfreeze_last_n={args.unfreeze_last_n}", flush=True)

    print("\nStreaming datasets directly into RAM (zero local dataset storage)...", flush=True)
    samples, source_counts = collect_streaming_samples(
        max_per_source=args.max_per_source,
        nikl_sources=args.nikl_sources,
        aihub_sources=args.aihub_sources,
        include_hf_unsmile=True,
        include_github_everytime=True,
        include_hf_clean_supplement=not args.no_hf_clean_supplement,
        include_public_supplements=not args.no_public_supplements,
        include_calibration_seeds=not args.no_calibration_seeds,
        seed=args.seed,
    )

    print("Streamed sample counts per source:", flush=True)
    for src, cnt in source_counts.items():
        print(f"  - {src}: {cnt}", flush=True)
    print(f"Total streamed samples in RAM: {len(samples)}", flush=True)

    labeled_counts = Counter(s.generation_label for s in samples if s.generation_label is not None)
    print(
        "Labeled 5-generation counts:",
        {GENERATION_LABELS[k]: v for k, v in sorted(labeled_counts.items())},
        flush=True,
    )

    metrics_path = args.checkpoint_dir / "training_metrics.json"
    existing = {}
    if metrics_path.exists():
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    metrics: Dict = {
        "device": str(device),
        "source_counts": source_counts,
        "stages": existing.get("stages", {}),
    }

    if args.stage in ("all", "type"):
        metrics["stages"]["type_classifier"] = train_type_classifier(
            all_samples=samples,
            device=device,
            checkpoint_dir=args.checkpoint_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            max_length=args.max_length,
            unfreeze_last_n=args.unfreeze_last_n,
            patience=args.patience,
            seed=args.seed,
        )

    if args.stage in ("all", "clean"):
        clean_labeled = [
            TextSample(
                text=s.text,
                year=s.year,
                doc_type=s.doc_type,
                is_clean=s.is_clean,
                generation_label=s.generation_label,
                source=s.source,
                weight=min(1.3, s.weight * 1.25),  # Emphasize true clean texts (news/novel)
            )
            for s in samples
            if s.is_clean == 1 and s.generation_label is not None
        ]
        # Supplement with general labeled texts (lower weight) for rich 5-generation semantics
        general_supp = [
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
        clean_unlabeled = [s for s in samples if s.is_clean == 1 and s.generation_label is None]
        clean_model = build_clean_generation_model(unfreeze_last_n=args.unfreeze_last_n)
        metrics["stages"]["clean_predictor"] = train_generation_specialist(
            stage_label="Stage 2/3",
            domain_role="clean",
            model_id=MODEL_ID_CLEAN,
            model=clean_model,
            candidate_samples=clean_labeled + general_supp,
            unlabeled_pool=clean_unlabeled,
            device=device,
            save_subdir=args.checkpoint_dir / "clean_predictor",
            epochs=args.epochs,
            batch_size=args.batch_size,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            max_length=args.max_length,
            unfreeze_last_n=args.unfreeze_last_n,
            enable_pseudo_label=not args.no_pseudo_label,
            patience=args.patience,
            seed=args.seed,
        )

    if args.stage in ("all", "noisy"):
        noisy_pool = [s for s in samples if s.is_clean == 0 and s.generation_label is not None]
        noisy_unlabeled = [s for s in samples if s.is_clean == 0 and s.generation_label is None]
        noisy_model = build_noisy_generation_model(unfreeze_last_n=args.unfreeze_last_n)
        metrics["stages"]["noisy_predictor"] = train_generation_specialist(
            stage_label="Stage 3/3",
            domain_role="noisy",
            model_id=MODEL_ID_NOISY,
            model=noisy_model,
            candidate_samples=noisy_pool,
            unlabeled_pool=noisy_unlabeled,
            device=device,
            save_subdir=args.checkpoint_dir / "noisy_predictor",
            epochs=args.epochs,
            batch_size=args.batch_size,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            max_length=args.max_length,
            unfreeze_last_n=args.unfreeze_last_n,
            enable_pseudo_label=not args.no_pseudo_label,
            patience=args.patience,
            seed=args.seed,
        )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTraining complete. Summary saved to: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
