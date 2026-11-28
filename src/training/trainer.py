"""Trainer and evaluator for joint SpanNER + Clavien-Dindo classification (`detector_gemma2.py`).

Run directly or as a module:
    uv run python -m src.training.trainer
    uv run python -m src.training.trainer --epochs 10 --batch-size 2 --grad-accum-steps 4
    uv run python -m src.training.trainer --data-paths data/parquet --val-paths data/parquet_synth_vaclav1

By default, trains on `data/parquet*` folders, excluding validation and UI examples.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import dataclasses
import math
from pathlib import Path
import random
import sys
from typing import Any, Sequence

import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from tqdm import tqdm
from transformers import AutoTokenizer

# Allow running directly as `python src/training/trainer.py` from repo root or anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.datasets.dataset import (
    CLASSES,
    CLASS_IGNORE_INDEX,
    ID2CLASS,
    ID2IMPROVEMENT,
    IMPROVEMENT,
    LABELS,
    Dataset,
    SpanCollator,
    align_char_spans_to_words,
    resolve_class_label,
    resolve_parquet_paths,
    split_words,
)
from src.modeling.detector_gemma2 import get_embedding_gemma2_spanner
from src.modeling.focal_loss import focal_loss


LABEL_STYLES = {
    "IMPORTANT": "bold black on yellow",
}


DATA_ROOT = Path("data")
VALIDATION_DIR = DATA_ROOT / "parquet_validation"


def default_train_dirs(data_root: Path = DATA_ROOT, validation_dir: Path = VALIDATION_DIR) -> list[str]:
    """Find training Parquets while keeping validation and UI examples out of the training set."""
    excluded_dirs = {validation_dir.resolve(), (data_root / "parquet_good_examples").resolve()}
    return [
        str(d)
        for d in sorted(data_root.glob("parquet*"))
        if d.is_dir() and d.resolve() not in excluded_dirs and any(d.glob("*.parquet"))
    ]


def default_val_dirs(validation_dir: Path = VALIDATION_DIR) -> list[str] | None:
    """Use the held-out validation folder if it exists, else fall back to a stratified split."""
    return [str(validation_dir)] if validation_dir.is_dir() and any(validation_dir.glob("*.parquet")) else None


@dataclasses.dataclass
class TrainingConfig:
    model_path: str = "google/embeddinggemma-2"
    data_paths: list[str] = dataclasses.field(default_factory=default_train_dirs)
    val_paths: list[str] | None = dataclasses.field(default_factory=default_val_dirs)
    val_ratio: float = 0.15
    seed: int = 42

    # Dataset / windowing
    postop_only: bool = False
    # Train-only augmentation: drop final report ("ZÁVĚREČNÁ ZPRÁVA") / up to N% newest D+X docs.
    augment: bool = True
    final_report_drop_prob: float = 0.5
    max_drop_newest_frac: float = 0.5
    # 22 covers all gold spans in data/parquet except one 26-word span (18 dropped 35 spans / 0.8%).
    max_width: int = 22
    span_hidden: int = 256
    max_length: int = 8192
    stride: int = 128

    # Optimization
    batch_size: int = 2
    grad_accum_steps: int = 4
    head_lr: float = 5e-4
    encoder_lr: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    epochs: int = 10

    # LR schedule (stepped per optimizer step, i.e. after grad accumulation)
    lr_schedule: str = "cosine"  # "cosine", "linear", or "constant" (after warmup)
    warmup_ratio: float = 0.1  # fraction of total optimizer steps used for linear warmup
    warmup_steps: int = 0  # if > 0, overrides warmup_ratio
    min_lr_ratio: float = 0.0  # floor for decay, as a fraction of each group's peak LR

    # Loss weights
    span_loss_weight: float = 1.0
    cls_loss_weight: float = 1.0
    # Improvement head ("no improvement" / "better" / "worse" at the latest visible day); 0 disables it.
    imp_loss_weight: float = 1.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    use_class_weights: bool = False

    # Model / runtime
    dropout: float = 0.1
    freeze_encoder: bool = False
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True
    device: str = "auto"  # "auto", "cuda", "mps", or "cpu"
    dtype: str = "bfloat16"  # "bfloat16", "float16", or "float32"
    num_workers: int = 0

    # Evaluation & checkpointing
    threshold: float = 0.3
    # Span thresholds evaluated each epoch; the best exact F1 among them drives checkpoint selection.
    threshold_sweep: list[float] = dataclasses.field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    )
    eval_show_docs: int = 5
    eval_show_text: bool = False
    save_path: str = "models/gemma2_spanner.pth"


def resolve_device(device_setting: str) -> torch.device:
    if device_setting != "auto":
        return torch.device(device_setting)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_name, torch.float32)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _peek_parquet_class_label(path: Path) -> int:
    """Quickly read only grade/dindo_clavien from the first row group for stratified splitting."""
    pf = pq.ParquetFile(path)
    cols = [c for c in ("grade", "dindo_clavien") if c in pf.schema_arrow.names]
    if not cols or pf.num_row_groups == 0:
        return CLASS_IGNORE_INDEX
    table = pf.read_row_group(0, columns=cols)
    if table.num_rows == 0:
        return CLASS_IGNORE_INDEX
    grade = table["grade"][0].as_py() if "grade" in table.column_names else None
    dc = table["dindo_clavien"][0].as_py() if "dindo_clavien" in table.column_names else None
    return resolve_class_label(grade, dc)


def stratified_split_paths(
    paths: Sequence[Path],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Split patient Parquet paths into train/val stratified by Clavien-Dindo class."""
    all_paths = list(paths)
    if len(all_paths) <= 1 or val_ratio <= 0.0:
        return all_paths, list(all_paths)

    buckets: dict[int, list[Path]] = defaultdict(list)
    for p in all_paths:
        buckets[_peek_parquet_class_label(p)].append(p)

    rng = random.Random(seed)
    train_paths: list[Path] = []
    val_paths: list[Path] = []
    for cls_id in sorted(buckets):
        bucket = list(buckets[cls_id])
        rng.shuffle(bucket)
        if len(bucket) == 1:
            train_paths.extend(bucket)
            continue
        n_val = max(1, min(len(bucket) - 1, round(len(bucket) * val_ratio)))
        val_paths.extend(bucket[:n_val])
        train_paths.extend(bucket[n_val:])

    if not val_paths:
        val_paths = [train_paths[-1]]
    return sorted(train_paths), sorted(val_paths)


def build_lr_scheduler(
    optimizer: optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.0,
) -> optim.lr_scheduler.LambdaLR:
    """Linear warmup from 0 to each param group's peak LR, then cosine/linear decay to `min_lr_ratio`."""
    if schedule not in ("cosine", "linear", "constant"):
        raise ValueError(f"Unknown lr_schedule {schedule!r}; expected cosine, linear, or constant.")
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "constant":
            return 1.0
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        decay = 0.5 * (1.0 + math.cos(math.pi * progress)) if schedule == "cosine" else 1.0 - progress
        return min_lr_ratio + (1.0 - min_lr_ratio) * decay

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_class_weights(class_labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency balanced class weights normalized to mean 1.0 over present classes."""
    counts = Counter(c for c in class_labels if 0 <= c < num_classes)
    weights = torch.ones(num_classes, dtype=torch.float32)
    present = [c for c, n in counts.items() if n > 0]
    if not present:
        return weights
    total = sum(counts[c] for c in present)
    for c in present:
        weights[c] = total / (len(present) * counts[c])
    mean_w = weights[present].mean().clamp(min=1e-6)
    weights = weights / mean_w
    return weights


@torch.no_grad()
def decode(logits: torch.Tensor, valid: torch.Tensor, K: int, thr: float = 0.3) -> list[list[tuple[int, int, str, float]]]:
    """Greedy 1D NMS: highest-scoring spans first, reject any overlap."""
    probs = logits.sigmoid() * valid[..., None]
    out: list[list[tuple[int, int, str, float]]] = []
    for pb in probs:
        score, label = pb.max(-1)
        idx = (score > thr).nonzero().squeeze(-1)
        idx = idx[score[idx].argsort(descending=True)]
        taken: set[int] = set()
        spans: list[tuple[int, int, str, float]] = []
        for n in idx.tolist():
            s, e = n // K, n // K + n % K
            if taken.isdisjoint(range(s, e + 1)):
                taken.update(range(s, e + 1))
                spans.append((s, e, LABELS[int(label[n])], float(score[n].item())))
        out.append(sorted(spans))
    return out


def dedup_char_spans(
    spans: Sequence[tuple],
) -> list[tuple[int, int, str, float]]:
    """Keep non-overlapping character spans across overlapping windows.

    Accepts `(start, end, label, score)` or `(start, end, label, score, clipped)` tuples. Spans
    flagged `clipped` touch an internal window boundary and may be truncated, so every unclipped
    span is preferred over any clipped one; ties within each group are broken by score.
    """
    def _key(x: tuple) -> tuple[bool, float]:
        clipped = bool(x[4]) if len(x) > 4 else False
        return (clipped, -x[3])

    kept: list[tuple[int, int, str, float]] = []
    for sp in sorted(spans, key=_key):
        s, e, label, score = sp[:4]
        if all(e <= ks or s >= ke for ks, ke, _, _ in kept):
            kept.append((s, e, label, score))
    return sorted(kept)


def filter_gold_by_width(
    gold_entities: Sequence[Sequence[dict[str, Any]]],
    texts: Sequence[str],
    max_width: int,
) -> tuple[list[list[dict[str, Any]]], int]:
    """Drop gold entities wider than `max_width` words (unreachable for the model, and excluded from
    training targets). Returns the kept entities per doc and the number skipped."""
    kept_all: list[list[dict[str, Any]]] = []
    skipped = 0
    for ents, text in zip(gold_entities, texts):
        _, word_chars = split_words(str(text))
        kept: list[dict[str, Any]] = []
        for en in ents:
            aligned = align_char_spans_to_words([en], word_chars)
            if aligned and aligned[0][1] - aligned[0][0] < max_width:
                kept.append(en)
            else:
                skipped += 1
        kept_all.append(kept)
    return kept_all, skipped


def span_metrics(
    preds: Sequence[Sequence[tuple[int, int, str, float]]],
    gold_entities: Sequence[Sequence[dict[str, Any]]],
) -> dict[str, float | int]:
    """Compute exact-match and overlap (relaxed) character-span Precision/Recall/F1."""
    exact_tp = overlap_tp = n_pred = n_gold = 0

    for pred_spans, ents in zip(preds, gold_entities):
        gold: list[tuple[int, int, str]] = []
        for en in ents:
            t = str(en["text"])
            gs = int(en["start"]) + len(t) - len(t.lstrip())
            ge = int(en["end"]) - len(t) + len(t.rstrip())
            gold.append((gs, ge, str(en["label"])))
        gold_set = set(gold)
        pred_list = [(int(s), int(e), str(label)) for s, e, label, _ in pred_spans]
        pred_set = set(pred_list)

        exact_tp += len(gold_set & pred_set)
        n_pred += len(pred_set)
        n_gold += len(gold_set)

        # Greedy 1-to-1 overlap match for relaxed span F1
        matched_gold: set[int] = set()
        gold_unique = sorted(gold_set)
        for ps, pe, plbl in sorted(pred_set):
            for gi, (gs, ge, glbl) in enumerate(gold_unique):
                if gi in matched_gold or plbl != glbl:
                    continue
                if ps < ge and gs < pe:
                    matched_gold.add(gi)
                    overlap_tp += 1
                    break

    def _prf(tp: int, p_cnt: int, g_cnt: int) -> tuple[float, float, float]:
        p = tp / max(p_cnt, 1)
        r = tp / max(g_cnt, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        return p, r, f1

    ep, er, ef1 = _prf(exact_tp, n_pred, n_gold)
    op, or_, of1 = _prf(overlap_tp, n_pred, n_gold)
    return {
        "exact_p": ep,
        "exact_r": er,
        "exact_f1": ef1,
        "exact_tp": exact_tp,
        "overlap_p": op,
        "overlap_r": or_,
        "overlap_f1": of1,
        "overlap_tp": overlap_tp,
        "n_pred": n_pred,
        "n_gold": n_gold,
    }


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = len(CLASSES),
    names: dict[int, str] = ID2CLASS,
) -> dict[str, Any]:
    """Compute multi-class accuracy, macro/weighted F1, per-class metrics, confusion matrix, binary F1, and grade MAE."""
    pairs = [(int(t), int(p)) for t, p in zip(y_true, y_pred) if 0 <= int(t) < num_classes]
    total = len(pairs)
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in pairs:
        if 0 <= p < num_classes:
            cm[t][p] += 1

    correct = sum(cm[i][i] for i in range(num_classes))
    accuracy = correct / max(total, 1)
    grade_mae = sum(abs(t - p) for t, p in pairs) / max(total, 1)

    per_class: dict[int, dict[str, float | int]] = {}
    macro_p_vals: list[float] = []
    macro_r_vals: list[float] = []
    macro_f1_vals: list[float] = []
    weighted_f1_sum = 0.0

    for c in range(num_classes):
        tp = cm[c][c]
        support = sum(cm[c])
        pred_cnt = sum(cm[r][c] for r in range(num_classes))
        p = tp / max(pred_cnt, 1)
        r = tp / max(support, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        per_class[c] = {
            "name": names.get(c, str(c)),
            "support": support,
            "pred": pred_cnt,
            "tp": tp,
            "precision": p,
            "recall": r,
            "f1": f1,
        }
        if support > 0:
            macro_p_vals.append(p)
            macro_r_vals.append(r)
            macro_f1_vals.append(f1)
            weighted_f1_sum += f1 * support

    macro_p = sum(macro_p_vals) / max(len(macro_p_vals), 1)
    macro_r = sum(macro_r_vals) / max(len(macro_r_vals), 1)
    macro_f1 = sum(macro_f1_vals) / max(len(macro_f1_vals), 1)
    weighted_f1 = weighted_f1_sum / max(total, 1)

    # Binary complication detection: NO ISSUE (0) vs Any Complication (>= 1)
    bin_tp = sum(1 for t, p in pairs if t > 0 and p > 0)
    bin_fp = sum(1 for t, p in pairs if t == 0 and p > 0)
    bin_fn = sum(1 for t, p in pairs if t > 0 and p == 0)
    bin_tn = sum(1 for t, p in pairs if t == 0 and p == 0)
    bin_acc = (bin_tp + bin_tn) / max(total, 1)
    bin_p = bin_tp / max(bin_tp + bin_fp, 1)
    bin_r = bin_tp / max(bin_tp + bin_fn, 1)
    bin_f1 = 2 * bin_p * bin_r / max(bin_p + bin_r, 1e-9)

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "macro_p": macro_p,
        "macro_r": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "grade_mae": grade_mae,
        "binary_acc": bin_acc,
        "binary_p": bin_p,
        "binary_r": bin_r,
        "binary_f1": bin_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


class SpanNERTrainer:
    def __init__(
        self,
        config: TrainingConfig,
        *,
        model: torch.nn.Module | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.config = config
        self.console = Console()
        seed_everything(config.seed)

        self.device = resolve_device(config.device)
        self.amp_dtype = resolve_dtype(config.dtype, self.device)
        self.use_amp = self.device.type in ("cuda", "mps") and self.amp_dtype != torch.float32

        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.model_path)
        self.model = model or get_embedding_gemma2_spanner(
            model_path=config.model_path,
            num_labels=len(LABELS),
            num_classes=len(CLASSES),
            max_width=config.max_width,
            span_hidden=config.span_hidden,
            dropout=config.dropout,
            gradient_checkpointing=config.gradient_checkpointing,
            freeze_encoder=config.freeze_encoder,
        )
        # The span target layout (`s * K + width`) must match the model head; trust the model's K.
        model_k = int(getattr(self.model, "K", config.max_width))
        if model_k != config.max_width:
            self.console.print(
                f"[bold yellow]config.max_width={config.max_width} != model.K={model_k}; using {model_k}[/bold yellow]"
            )
            config.max_width = model_k
        self.model.to(self.device)
        # Keep trainable weights in fp32 so small AdamW updates do not underflow in bf16;
        # only cast a frozen encoder to amp_dtype.
        if config.freeze_encoder and self.use_amp:
            self.model.enc.to(self.amp_dtype)

        # Build train/val Parquet splits
        if config.val_paths:
            self.train_paths = resolve_parquet_paths(config.data_paths)
            self.val_paths = resolve_parquet_paths(config.val_paths)
        else:
            all_paths = resolve_parquet_paths(config.data_paths)
            self.train_paths, self.val_paths = stratified_split_paths(
                all_paths,
                val_ratio=config.val_ratio,
                seed=config.seed,
            )

        self.train_dataset = Dataset(
            self.train_paths,
            tokenizer=self.tokenizer,
            max_width=config.max_width,
            max_length=config.max_length,
            stride=config.stride,
            postop_only=config.postop_only,
            augment=config.augment,
            final_report_drop_prob=config.final_report_drop_prob,
            max_drop_newest_frac=config.max_drop_newest_frac,
        )
        self.val_dataset = Dataset(
            self.val_paths,
            tokenizer=self.tokenizer,
            max_width=config.max_width,
            max_length=config.max_length,
            stride=config.stride,
            postop_only=config.postop_only,
        )
        self.collate = SpanCollator(
            pad_token_id=self.tokenizer.pad_token_id,
            max_width=config.max_width,
            num_labels=len(LABELS),
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            collate_fn=self.collate,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            collate_fn=self.collate,
        )

        self.class_weights: torch.Tensor | None = None
        if config.use_class_weights:
            self.class_weights = compute_class_weights(
                self.train_dataset.data["class_label"].tolist(),
                num_classes=len(CLASSES),
            ).to(self.device)
        self.imp_weights: torch.Tensor | None = None
        if config.use_class_weights:
            self.imp_weights = compute_class_weights(
                self.train_dataset.data["improvement_label"].tolist(),
                num_classes=len(IMPROVEMENT),
            ).to(self.device)

        enc_params = [p for p in self.model.enc.parameters() if p.requires_grad]
        enc_ids = {id(p) for p in enc_params}
        head_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in enc_ids]
        groups = [
            {"params": head_params, "lr": config.head_lr},
            {"params": enc_params, "lr": config.encoder_lr},
        ]
        self.optimizer = optim.AdamW(
            [g for g in groups if g["params"]],
            weight_decay=config.weight_decay,
        )
        self.scheduler: optim.lr_scheduler.LambdaLR | None = None
        self.best_score = -1.0

        self.console.print(
            f"[bold cyan]Device:[/bold cyan] {self.device} (amp={self.amp_dtype if self.use_amp else 'fp32'}) | "
            f"[bold cyan]Train:[/bold cyan] {len(self.train_dataset.data)} patients ({len(self.train_dataset)} windows) | "
            f"[bold cyan]Val:[/bold cyan] {len(self.val_dataset.data)} patients ({len(self.val_dataset)} windows)"
        )

    def to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def forward(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            span_logits, valid, class_logits, imp_logits = self.model(
                batch["input_ids"],
                batch["attention_mask"],
                batch["word_pos"],
                batch["word_mask"],
            )
        return span_logits.float(), valid, class_logits.float(), imp_logits.float()

    def compute_losses(
        self,
        span_logits: torch.Tensor,
        valid: torch.Tensor,
        class_logits: torch.Tensor,
        imp_logits: torch.Tensor,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_span = focal_loss(
            span_logits,
            batch["targets"],
            valid,
            alpha=self.config.focal_alpha,
            gamma=self.config.focal_gamma,
        )
        class_labels = batch["class_labels"]
        if (class_labels != CLASS_IGNORE_INDEX).any():
            loss_cls = F.cross_entropy(
                class_logits,
                class_labels,
                weight=self.class_weights,
                ignore_index=CLASS_IGNORE_INDEX,
            )
        else:
            loss_cls = class_logits.sum() * 0.0
        imp_labels = batch["improvement_labels"]
        if self.config.imp_loss_weight > 0 and (imp_labels != CLASS_IGNORE_INDEX).any():
            loss_imp = F.cross_entropy(
                imp_logits,
                imp_labels,
                weight=self.imp_weights,
                ignore_index=CLASS_IGNORE_INDEX,
            )
        else:
            loss_imp = imp_logits.sum() * 0.0
        total_loss = (
            self.config.span_loss_weight * loss_span
            + self.config.cls_loss_weight * loss_cls
            + self.config.imp_loss_weight * loss_imp
        )
        return total_loss, loss_span, loss_cls, loss_imp

    def save_checkpoint(self, epoch: int, metrics: dict[str, Any]) -> None:
        save_file = Path(self.config.save_path)
        save_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
                "config": dataclasses.asdict(self.config),
                "metrics": metrics,
                "labels": LABELS,
                "classes": CLASSES,
                "improvement": IMPROVEMENT,
            },
            save_file,
        )
        self.console.print(f"[bold green]Saved best checkpoint -> {save_file}[/bold green]")

    def _set_train_mode(self) -> None:
        self.model.train()
        if self.config.freeze_encoder:
            self.model.enc.eval()

    def train(self, epochs: int | None = None) -> list[dict[str, Any]]:
        num_epochs = self.config.epochs if epochs is None else epochs
        grad_accum = max(1, self.config.grad_accum_steps)
        history: list[dict[str, Any]] = []

        steps_per_epoch = math.ceil(len(self.train_loader) / grad_accum)
        total_steps = steps_per_epoch * num_epochs
        warmup_steps = (
            self.config.warmup_steps
            if self.config.warmup_steps > 0
            else round(self.config.warmup_ratio * total_steps)
        )
        self.scheduler = build_lr_scheduler(
            self.optimizer,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            schedule=self.config.lr_schedule,
            min_lr_ratio=self.config.min_lr_ratio,
        )
        self.console.print(
            f"[bold cyan]LR schedule:[/bold cyan] {self.config.lr_schedule} | "
            f"{total_steps} optimizer steps ({steps_per_epoch}/epoch) | warmup {warmup_steps} | "
            f"min_lr_ratio {self.config.min_lr_ratio}"
        )

        for epoch in range(1, num_epochs + 1):
            self._set_train_mode()
            self.optimizer.zero_grad(set_to_none=True)

            running_total = 0.0
            running_span = 0.0
            running_cls = 0.0
            running_imp = 0.0
            cls_correct = 0
            cls_seen = 0
            imp_correct = 0
            imp_seen = 0
            n_batches = 0

            bar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{num_epochs}")
            for step, batch in enumerate(bar, start=1):
                batch = self.to_device(batch)
                span_logits, valid, class_logits, imp_logits = self.forward(batch)
                total_loss, loss_span, loss_cls, loss_imp = self.compute_losses(
                    span_logits, valid, class_logits, imp_logits, batch
                )

                (total_loss / grad_accum).backward()

                if step % grad_accum == 0 or step == len(self.train_loader):
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                    )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)

                running_total += float(total_loss.detach().item())
                running_span += float(loss_span.detach().item())
                running_cls += float(loss_cls.detach().item())
                running_imp += float(loss_imp.detach().item())
                n_batches += 1

                labels = batch["class_labels"]
                valid_cls = labels != CLASS_IGNORE_INDEX
                if valid_cls.any():
                    preds = class_logits.detach().argmax(dim=-1)
                    cls_correct += int((preds[valid_cls] == labels[valid_cls]).sum().item())
                    cls_seen += int(valid_cls.sum().item())
                imp_labels = batch["improvement_labels"]
                valid_imp = imp_labels != CLASS_IGNORE_INDEX
                if valid_imp.any():
                    imp_preds = imp_logits.detach().argmax(dim=-1)
                    imp_correct += int((imp_preds[valid_imp] == imp_labels[valid_imp]).sum().item())
                    imp_seen += int(valid_imp.sum().item())

                bar.set_postfix(
                    {
                        "loss": f"{running_total / n_batches:.4f}",
                        "span": f"{running_span / n_batches:.4f}",
                        "cls": f"{running_cls / n_batches:.4f}",
                        "acc": f"{cls_correct / max(cls_seen, 1):.3f}",
                        "imp": f"{running_imp / n_batches:.4f}",
                        "imp_acc": f"{imp_correct / max(imp_seen, 1):.3f}",
                        "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
                    }
                )

            train_stats = {
                "train_loss": running_total / max(n_batches, 1),
                "train_span_loss": running_span / max(n_batches, 1),
                "train_cls_loss": running_cls / max(n_batches, 1),
                "train_cls_acc": cls_correct / max(cls_seen, 1),
                "train_imp_loss": running_imp / max(n_batches, 1),
                "train_imp_acc": imp_correct / max(imp_seen, 1),
            }
            self.console.print(
                f"[bold]Epoch {epoch}/{num_epochs} Train[/bold] | "
                f"loss={train_stats['train_loss']:.4f} "
                f"(span={train_stats['train_span_loss']:.4f}, cls={train_stats['train_cls_loss']:.4f}, "
                f"imp={train_stats['train_imp_loss']:.4f}) | "
                f"win_acc={train_stats['train_cls_acc']:.3f} | imp_win_acc={train_stats['train_imp_acc']:.3f}"
            )

            eval_metrics = self.evaluate(
                thr=self.config.threshold,
                n_docs=self.config.eval_show_docs,
                show_text=self.config.eval_show_text,
                epoch=epoch,
            )
            epoch_record = {"epoch": epoch, **train_stats, **eval_metrics}
            history.append(epoch_record)

            # Select on class macro F1, span F1 at the best swept threshold (metrics["best_threshold"])
            # and, when the improvement head is trained, improvement macro F1.
            scores = [
                eval_metrics["classification"]["macro_f1"],
                eval_metrics["best_span_exact_f1"],
            ]
            if self.config.imp_loss_weight > 0:
                scores.append(eval_metrics["improvement"]["macro_f1"])
            combined = sum(scores) / len(scores)
            if combined > self.best_score:
                self.best_score = combined
                self.save_checkpoint(epoch, epoch_record)

        return history

    @torch.no_grad()
    def predict_dataset(
        self,
        dataset: Dataset,
        thr: float | None = None,
        batch_size: int | None = None,
        sweep_thresholds: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Run inference over a tokenized `Dataset`, aggregating spans and class logits per patient.

        Window-level NMS is run once at the lowest requested threshold; per-threshold results are then
        obtained by filtering by score (equivalent to re-decoding, since greedy NMS processes spans in
        descending score order) followed by cross-window dedup.
        """
        self.model.eval()
        threshold = self.config.threshold if thr is None else thr
        thresholds = sorted({float(threshold), *(float(t) for t in (sweep_thresholds or []))})
        decode_thr = thresholds[0]
        bs = self.config.batch_size if batch_size is None else batch_size
        K = self.model.K
        n_docs = len(dataset.data)
        n_items = len(dataset)

        # (char_start, char_end, label, score, clipped)
        found_spans: list[list[tuple[int, int, str, float, bool]]] = [[] for _ in range(n_docs)]
        doc_class_logits: list[list[torch.Tensor]] = [[] for _ in range(n_docs)]
        doc_imp_logits: list[list[torch.Tensor]] = [[] for _ in range(n_docs)]

        val_total_loss = 0.0
        val_span_loss = 0.0
        val_cls_loss = 0.0
        val_imp_loss = 0.0
        n_batches = 0

        for b0 in range(0, len(dataset), bs):
            items = dataset.items[b0 : b0 + bs]
            batch = self.to_device(self.collate(items))
            span_logits, valid, class_logits, imp_logits = self.forward(batch)
            total_loss, loss_span, loss_cls, loss_imp = self.compute_losses(
                span_logits, valid, class_logits, imp_logits, batch
            )
            val_total_loss += float(total_loss.item())
            val_span_loss += float(loss_span.item())
            val_cls_loss += float(loss_cls.item())
            val_imp_loss += float(loss_imp.item())
            n_batches += 1

            span_logits_cpu = span_logits.cpu()
            valid_cpu = valid.cpu()
            class_logits_cpu = class_logits.cpu()
            imp_logits_cpu = imp_logits.cpu()

            for j, spans in enumerate(decode(span_logits_cpu, valid_cpu, K, decode_thr)):
                item_i = b0 + j
                doc_i = dataset.doc_index[item_i]
                chars = items[j]["word_chars"]
                n_win_words = int(chars.shape[0])
                first_win = int(items[j].get("word_offset", 0)) == 0
                last_win = item_i + 1 >= n_items or dataset.doc_index[item_i + 1] != doc_i
                for s, e, label, score in spans:
                    # A span touching an internal window edge may be truncated by the window cut.
                    clipped = (not first_win and s == 0) or (not last_win and e == n_win_words - 1)
                    found_spans[doc_i].append(
                        (int(chars[s, 0].item()), int(chars[e, 1].item()), label, score, clipped)
                    )
                doc_class_logits[doc_i].append(class_logits_cpu[j])
                doc_imp_logits[doc_i].append(imp_logits_cpu[j])

        spans_by_thr = {
            t: [dedup_char_spans([sp for sp in doc if sp[3] > t]) for doc in found_spans]
            for t in thresholds
        }
        pred_spans = spans_by_thr[float(threshold)]

        pred_classes: list[int] = []
        pred_probs: list[list[float]] = []
        pred_confs: list[float] = []
        for logits_list in doc_class_logits:
            if logits_list:
                mean_logits = torch.stack(logits_list, dim=0).mean(dim=0)
                probs = F.softmax(mean_logits, dim=-1)
                cls_id = int(probs.argmax().item())
                conf = float(probs[cls_id].item())
                pred_classes.append(cls_id)
                pred_probs.append([float(x) for x in probs.tolist()])
                pred_confs.append(conf)
            else:
                pred_classes.append(0)
                pred_probs.append([0.0] * len(CLASSES))
                pred_confs.append(0.0)

        imp_preds: list[int] = []
        imp_probs: list[list[float]] = []
        imp_confs: list[float] = []
        for logits_list in doc_imp_logits:
            if logits_list:
                probs = F.softmax(torch.stack(logits_list, dim=0).mean(dim=0), dim=-1)
                imp_id = int(probs.argmax().item())
                imp_preds.append(imp_id)
                imp_probs.append([float(x) for x in probs.tolist()])
                imp_confs.append(float(probs[imp_id].item()))
            else:
                imp_preds.append(0)
                imp_probs.append([0.0] * len(IMPROVEMENT))
                imp_confs.append(0.0)

        return {
            "spans": pred_spans,
            "spans_by_thr": spans_by_thr,
            "class_preds": pred_classes,
            "class_probs": pred_probs,
            "class_confs": pred_confs,
            "imp_preds": imp_preds,
            "imp_probs": imp_probs,
            "imp_confs": imp_confs,
            "val_loss": val_total_loss / max(n_batches, 1),
            "val_span_loss": val_span_loss / max(n_batches, 1),
            "val_cls_loss": val_cls_loss / max(n_batches, 1),
            "val_imp_loss": val_imp_loss / max(n_batches, 1),
        }

    @torch.no_grad()
    def predict(
        self,
        source: str | Path | Sequence[str | Path] | pd.DataFrame,
        thr: float | None = None,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        """Run inference on arbitrary Parquet path(s) or a DataFrame."""
        ds = Dataset(
            source,
            tokenizer=self.tokenizer,
            max_width=self.model.K,
            max_length=self.config.max_length,
            stride=self.config.stride,
            postop_only=self.config.postop_only,
        )
        return self.predict_dataset(ds, thr=thr, batch_size=batch_size)

    def evaluate(
        self,
        dataset: Dataset | None = None,
        *,
        thr: float | None = None,
        n_docs: int | None = None,
        show_text: bool | None = None,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate on the validation split and print span + classification metrics and examples."""
        eval_ds = self.val_dataset if dataset is None else dataset
        threshold = self.config.threshold if thr is None else thr
        preview_n = self.config.eval_show_docs if n_docs is None else n_docs
        render_text = self.config.eval_show_text if show_text is None else show_text

        outputs = self.predict_dataset(
            eval_ds, thr=threshold, sweep_thresholds=self.config.threshold_sweep
        )
        pred_spans = outputs["spans"]
        pred_classes = outputs["class_preds"]
        pred_confs = outputs["class_confs"]

        gold_entities = eval_ds.data["entities"].tolist()
        gold_classes = eval_ds.data["class_label"].tolist()
        gold_imps = (
            eval_ds.data["improvement_label"].tolist()
            if "improvement_label" in eval_ds.data.columns
            else [CLASS_IGNORE_INDEX] * len(eval_ds.data)
        )
        pred_imps = outputs["imp_preds"]
        # Score spans against the gold the model can actually produce (width <= K), as in training.
        gold_reachable, n_gold_skipped = filter_gold_by_width(
            gold_entities, eval_ds.data["text"].tolist(), self.model.K
        )

        span_sweep: dict[float, dict[str, float | int]] = {}
        for t, spans_t in outputs["spans_by_thr"].items():
            m = span_metrics(spans_t, gold_reachable)
            m["n_gold_skipped"] = n_gold_skipped
            m["exact_r_all"] = m["exact_tp"] / max(m["n_gold"] + n_gold_skipped, 1)
            span_sweep[t] = m
        s_metrics = span_sweep[float(threshold)]
        best_thr = max(span_sweep, key=lambda t: (span_sweep[t]["exact_f1"], -abs(t - threshold)))
        best_s = span_sweep[best_thr]
        c_metrics = classification_metrics(gold_classes, pred_classes, num_classes=len(CLASSES))
        i_metrics = classification_metrics(
            gold_imps, pred_imps, num_classes=len(IMPROVEMENT), names=ID2IMPROVEMENT
        )

        header = f"Validation (epoch {epoch}, thr={threshold})" if epoch is not None else f"Validation (thr={threshold})"
        self.console.rule(f"[bold magenta]{header}[/bold magenta]")

        # 1. Overall summary table
        summary = Table(title="Evaluation Summary", show_lines=False)
        summary.add_column("Metric", style="bold")
        summary.add_column("Value", justify="right")
        summary.add_row(
            "Val Loss (total / span / cls / imp)",
            f"{outputs['val_loss']:.4f} / {outputs['val_span_loss']:.4f} / {outputs['val_cls_loss']:.4f} / "
            f"{outputs['val_imp_loss']:.4f}",
        )
        summary.add_row(
            "Classification Accuracy",
            f"{c_metrics['accuracy']:.3f} ({c_metrics['correct']}/{c_metrics['total']})",
        )
        summary.add_row(
            "Classification Macro / Weighted F1",
            f"{c_metrics['macro_f1']:.3f} / {c_metrics['weighted_f1']:.3f}",
        )
        summary.add_row(
            "Binary Complication (0 vs I-V) P / R / F1",
            f"{c_metrics['binary_p']:.3f} / {c_metrics['binary_r']:.3f} / {c_metrics['binary_f1']:.3f} (acc={c_metrics['binary_acc']:.3f})",
        )
        summary.add_row(
            "Ordinal Grade MAE (0-7)",
            f"{c_metrics['grade_mae']:.3f}",
        )
        summary.add_row(
            "Improvement Accuracy",
            f"{i_metrics['accuracy']:.3f} ({i_metrics['correct']}/{i_metrics['total']})",
        )
        summary.add_row(
            "Improvement Macro / Weighted F1",
            f"{i_metrics['macro_f1']:.3f} / {i_metrics['weighted_f1']:.3f}",
        )
        summary.add_row(
            "Span Exact P / R / F1",
            f"{s_metrics['exact_p']:.3f} / {s_metrics['exact_r']:.3f} / {s_metrics['exact_f1']:.3f} "
            f"(tp={s_metrics['exact_tp']}, pred={s_metrics['n_pred']}, gold={s_metrics['n_gold']})",
        )
        summary.add_row(
            "Span Overlap P / R / F1",
            f"{s_metrics['overlap_p']:.3f} / {s_metrics['overlap_r']:.3f} / {s_metrics['overlap_f1']:.3f} "
            f"(tp={s_metrics['overlap_tp']})",
        )
        summary.add_row(
            f"Gold spans > K={self.model.K} words (excluded)",
            f"{n_gold_skipped} (exact R incl. them: {s_metrics['exact_r_all']:.3f})",
        )
        summary.add_row(
            "Best Span Threshold (exact F1)",
            f"{best_thr:.2f} -> {best_s['exact_f1']:.3f}",
        )
        self.console.print(summary)

        if len(span_sweep) > 1:
            sweep_table = Table(title="Span Threshold Sweep", show_lines=False)
            sweep_table.add_column("Thr", justify="right")
            for col in ("Exact P", "Exact R", "Exact F1", "Overlap F1", "Pred"):
                sweep_table.add_column(col, justify="right")
            for t in sorted(span_sweep):
                m = span_sweep[t]
                style = "bold green" if t == best_thr else ""
                sweep_table.add_row(
                    f"{t:.2f}",
                    f"{m['exact_p']:.3f}",
                    f"{m['exact_r']:.3f}",
                    f"{m['exact_f1']:.3f}",
                    f"{m['overlap_f1']:.3f}",
                    str(m["n_pred"]),
                    style=style,
                )
            self.console.print(sweep_table)

        # 2. Per-class classification metrics table
        cls_table = Table(title="Per-Class Clavien-Dindo Metrics", show_lines=False)
        cls_table.add_column("Class", style="bold")
        cls_table.add_column("Support", justify="right")
        cls_table.add_column("Pred", justify="right")
        cls_table.add_column("Precision", justify="right")
        cls_table.add_column("Recall", justify="right")
        cls_table.add_column("F1", justify="right")
        for c in range(len(CLASSES)):
            m = c_metrics["per_class"][c]
            cls_table.add_row(
                f"{c}: {m['name']}",
                str(m["support"]),
                str(m["pred"]),
                f"{m['precision']:.3f}",
                f"{m['recall']:.3f}",
                f"{m['f1']:.3f}",
            )
        self.console.print(cls_table)

        # 3. Confusion matrix (Gold rows x Pred cols)
        cm_table = Table(title="Confusion Matrix (rows=Gold, cols=Pred)", show_lines=False)
        cm_table.add_column("Gold \\ Pred", style="bold")
        for c in range(len(CLASSES)):
            cm_table.add_column(ID2CLASS[c], justify="right")
        cm = c_metrics["confusion_matrix"]
        for r in range(len(CLASSES)):
            cells = [ID2CLASS[r]]
            for c in range(len(CLASSES)):
                val = cm[r][c]
                if val == 0:
                    cells.append("[dim]0[/dim]")
                elif r == c:
                    cells.append(f"[bold green]{val}[/bold green]")
                else:
                    cells.append(f"[bold red]{val}[/bold red]")
            cm_table.add_row(*cells)
        self.console.print(cm_table)

        # 3b. Improvement per-class metrics + confusion matrix
        imp_table = Table(title="Improvement (latest visible day) Metrics", show_lines=False)
        imp_table.add_column("Class", style="bold")
        for col in ("Support", "Pred", "Precision", "Recall", "F1"):
            imp_table.add_column(col, justify="right")
        imp_cm = i_metrics["confusion_matrix"]
        for c in range(len(IMPROVEMENT)):
            imp_table.add_column(f"→{ID2IMPROVEMENT[c]}", justify="right")
        for c in range(len(IMPROVEMENT)):
            m = i_metrics["per_class"][c]
            cm_cells = []
            for p in range(len(IMPROVEMENT)):
                v = imp_cm[c][p]
                if v == 0:
                    cm_cells.append("[dim]0[/dim]")
                elif p == c:
                    cm_cells.append(f"[bold green]{v}[/bold green]")
                else:
                    cm_cells.append(f"[bold red]{v}[/bold red]")
            imp_table.add_row(
                f"{c}: {m['name']}",
                str(m["support"]),
                str(m["pred"]),
                f"{m['precision']:.3f}",
                f"{m['recall']:.3f}",
                f"{m['f1']:.3f}",
                *cm_cells,
            )
        self.console.print(imp_table)

        # 4. Sample patient predictions
        if preview_n > 0:
            sample_table = Table(title=f"Sample Validation Predictions (first {min(preview_n, len(eval_ds.data))})", show_lines=False)
            sample_table.add_column("Patient", style="bold")
            sample_table.add_column("Gold Class")
            sample_table.add_column("Pred Class")
            sample_table.add_column("Conf", justify="right")
            sample_table.add_column("Improvement (gold → pred)")
            sample_table.add_column("Spans (pred/gold)", justify="right")
            sample_table.add_column("Top Predicted Spans")

            for doc_i in range(min(preview_n, len(eval_ds.data))):
                row = eval_ds.data.iloc[doc_i]
                text = str(row["text"])
                g_cls = int(gold_classes[doc_i])
                p_cls = int(pred_classes[doc_i])
                conf = float(pred_confs[doc_i])
                p_spans = pred_spans[doc_i]
                g_ents = gold_entities[doc_i]

                g_name = ID2CLASS.get(g_cls, "IGNORE")
                p_name = ID2CLASS.get(p_cls, str(p_cls))
                p_style = "bold green" if g_cls == p_cls else "bold red"
                g_imp = int(gold_imps[doc_i])
                p_imp = int(pred_imps[doc_i])
                imp_style = "bold green" if g_imp == p_imp else "bold red"
                imp_cell = (
                    f"{ID2IMPROVEMENT.get(g_imp, 'IGNORE')} → "
                    f"[{imp_style}]{ID2IMPROVEMENT.get(p_imp, str(p_imp))}[/{imp_style}] "
                    f"({float(outputs['imp_confs'][doc_i]):.2f})"
                )

                top_snippets = ", ".join(
                    f"{text[s:e]!r} ({score:.2f})"
                    for s, e, _, score in sorted(p_spans, key=lambda x: -x[3])[:3]
                ) or "[dim]none[/dim]"

                sample_table.add_row(
                    str(row["doc_id"]),
                    g_name,
                    f"[{p_style}]{p_name}[/{p_style}]",
                    f"{conf:.2f}",
                    imp_cell,
                    f"{len(p_spans)} / {len(g_ents)}",
                    top_snippets,
                )

                if render_text:
                    highlighted = Text(text)
                    for s, e, label, _ in p_spans:
                        highlighted.stylize(LABEL_STYLES.get(label, "reverse"), s, e)
                    self.console.print(
                        Panel(
                            highlighted,
                            border_style="cyan",
                            title=f"{row['doc_id']} | gold={g_name} pred={p_name} ({conf:.2f}) | {len(p_spans)} pred / {len(g_ents)} gold spans",
                        )
                    )
            self.console.print(sample_table)

        return {
            "val_loss": outputs["val_loss"],
            "val_span_loss": outputs["val_span_loss"],
            "val_cls_loss": outputs["val_cls_loss"],
            "spans": s_metrics,
            "span_sweep": span_sweep,
            "best_threshold": best_thr,
            "best_span_exact_f1": best_s["exact_f1"],
            "classification": c_metrics,
            "val_imp_loss": outputs["val_imp_loss"],
            "improvement": i_metrics,
        }


def _parse_cli_args(argv: list[str] | None = None) -> TrainingConfig:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description="Train and evaluate SpanNER + Clavien-Dindo classifier.")
    parser.add_argument("--model-path", type=str, default=defaults.model_path)
    parser.add_argument("--data-paths", nargs="+", default=defaults.data_paths)
    parser.add_argument("--val-paths", nargs="+", default=defaults.val_paths)
    parser.add_argument("--val-ratio", type=float, default=defaults.val_ratio)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--postop-only", action="store_true", default=defaults.postop_only)
    parser.add_argument("--no-augment", action="store_true", help="Disable train-time document-removal augmentation.")
    parser.add_argument("--final-report-drop-prob", type=float, default=defaults.final_report_drop_prob)
    parser.add_argument("--max-drop-newest-frac", type=float, default=defaults.max_drop_newest_frac)
    parser.add_argument("--max-width", type=int, default=defaults.max_width)
    parser.add_argument("--max-length", type=int, default=defaults.max_length)
    parser.add_argument("--stride", type=int, default=defaults.stride)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--grad-accum-steps", type=int, default=defaults.grad_accum_steps)
    parser.add_argument("--head-lr", type=float, default=defaults.head_lr)
    parser.add_argument("--encoder-lr", type=float, default=defaults.encoder_lr)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--lr-schedule", choices=["cosine", "linear", "constant"], default=defaults.lr_schedule)
    parser.add_argument("--warmup-ratio", type=float, default=defaults.warmup_ratio)
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    parser.add_argument("--min-lr-ratio", type=float, default=defaults.min_lr_ratio)
    parser.add_argument("--span-loss-weight", type=float, default=defaults.span_loss_weight)
    parser.add_argument("--cls-loss-weight", type=float, default=defaults.cls_loss_weight)
    parser.add_argument(
        "--imp-loss-weight",
        type=float,
        default=defaults.imp_loss_weight,
        help="Weight of the improvement (no improvement/better/worse) CE loss; 0 disables it.",
    )
    parser.add_argument("--use-class-weights", action="store_true", default=defaults.use_class_weights)
    parser.add_argument("--freeze-encoder", action="store_true", default=defaults.freeze_encoder)
    parser.add_argument("--attn-implementation", type=str, default=defaults.attn_implementation)
    parser.add_argument("--no-grad-checkpointing", action="store_true")
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--dtype", type=str, default=defaults.dtype)
    parser.add_argument("--threshold", type=float, default=defaults.threshold)
    parser.add_argument("--threshold-sweep", type=float, nargs="+", default=defaults.threshold_sweep)
    parser.add_argument("--eval-show-docs", type=int, default=defaults.eval_show_docs)
    parser.add_argument("--eval-show-text", action="store_true", default=defaults.eval_show_text)
    parser.add_argument("--save-path", type=str, default=defaults.save_path)
    args = parser.parse_args(argv)

    return TrainingConfig(
        model_path=args.model_path,
        data_paths=args.data_paths,
        val_paths=args.val_paths,
        val_ratio=args.val_ratio,
        seed=args.seed,
        postop_only=args.postop_only,
        augment=not args.no_augment,
        final_report_drop_prob=args.final_report_drop_prob,
        max_drop_newest_frac=args.max_drop_newest_frac,
        max_width=args.max_width,
        max_length=args.max_length,
        stride=args.stride,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        head_lr=args.head_lr,
        encoder_lr=args.encoder_lr,
        epochs=args.epochs,
        lr_schedule=args.lr_schedule,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        span_loss_weight=args.span_loss_weight,
        cls_loss_weight=args.cls_loss_weight,
        imp_loss_weight=args.imp_loss_weight,
        use_class_weights=args.use_class_weights,
        freeze_encoder=args.freeze_encoder,
        attn_implementation=args.attn_implementation,
        gradient_checkpointing=not args.no_grad_checkpointing,
        device=args.device,
        dtype=args.dtype,
        threshold=args.threshold,
        threshold_sweep=args.threshold_sweep,
        eval_show_docs=args.eval_show_docs,
        eval_show_text=args.eval_show_text,
        save_path=args.save_path,
    )


if __name__ == "__main__":
    cfg = _parse_cli_args()
    trainer = SpanNERTrainer(cfg)
    trainer.train(cfg.epochs)
