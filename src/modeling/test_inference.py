"""Standalone inference test script for `SpanNER` (`detector_gemma2.py`) — config-driven, no argparse.

Edit `CONFIG` below and run:
    uv run python src/modeling/test_inference.py
    # or:
    uv run python -m src.modeling.test_inference
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoTokenizer

# Allow running directly as `python src/modeling/test_inference.py` from repo root or anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.datasets.dataset import CLASSES, Dataset, LABELS, SpanCollator
from src.modeling.detector_gemma2 import get_embedding_gemma2_spanner


# =============================================================================
# Inference Configuration (edit values here)
# =============================================================================
@dataclass
class InferenceConfig:
    model_path: str = "google/embeddinggemma-2"
    checkpoint_path: str | None = None  # e.g. "models/gemma2_spanner.pth"
    parquet_paths: list[str] = field(default_factory=lambda: ["data/parquet/SYN-0001.parquet"])

    # Dataset / windowing
    postop_only: bool = False
    max_width: int = 18
    span_hidden: int = 256
    max_length: int = 12288  # all 500 cases fit in 1 window (max=11,477 tokens; EmbeddingGemma-2 supports 262k)
    stride: int = 128
    batch_size: int = 1

    # Decoding & display
    threshold: float = 0.3
    top_k_preview: int = 10  # also display top-K candidate spans even if below threshold
    show_gold: bool = True

    # Runtime
    attn_implementation: str = "eager"  # "eager", "sdpa", or "flash_attention_2"
    device: str = "auto"  # "auto", "cuda", "mps", or "cpu"
    dtype: str = "bfloat16"  # "bfloat16", "float16", or "float32"


CONFIG = InferenceConfig()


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


def decode_batch(
    logits: torch.Tensor,
    valid: torch.Tensor,
    max_width: int,
    threshold: float,
) -> list[list[tuple[int, int, str, float]]]:
    """Greedy 1D NMS per window: highest-scoring spans above `threshold` first, rejecting overlaps."""
    probs = logits.sigmoid() * valid[..., None]
    out: list[list[tuple[int, int, str, float]]] = []
    for pb in probs:
        score, label = pb.max(-1)
        idx = (score > threshold).nonzero().squeeze(-1)
        idx = idx[score[idx].argsort(descending=True)]
        taken: set[int] = set()
        spans: list[tuple[int, int, str, float]] = []
        for n in idx.tolist():
            s, e = n // max_width, n // max_width + n % max_width
            if taken.isdisjoint(range(s, e + 1)):
                taken.update(range(s, e + 1))
                spans.append((s, e, LABELS[label[n]], float(score[n].item())))
        out.append(sorted(spans))
    return out


def top_k_candidates(
    logits: torch.Tensor,
    valid: torch.Tensor,
    max_width: int,
    k: int,
) -> list[list[tuple[int, int, str, float]]]:
    """Return top-K highest-scoring non-overlapping spans regardless of threshold."""
    if k <= 0:
        return [[] for _ in range(logits.size(0))]
    probs = logits.sigmoid() * valid[..., None]
    out: list[list[tuple[int, int, str, float]]] = []
    for pb in probs:
        score, label = pb.max(-1)
        valid_scores = score.masked_fill(~valid[len(out)], -1.0)
        order = valid_scores.argsort(descending=True)
        taken: set[int] = set()
        spans: list[tuple[int, int, str, float]] = []
        for n in order.tolist():
            sc = float(valid_scores[n].item())
            if sc < 0.0:
                break
            s, e = n // max_width, n // max_width + n % max_width
            if taken.isdisjoint(range(s, e + 1)):
                taken.update(range(s, e + 1))
                spans.append((s, e, LABELS[label[n]], sc))
                if len(spans) >= k:
                    break
        out.append(spans)
    return out


def dedup_char_spans(
    spans: list[tuple[int, int, str, float]],
) -> list[tuple[int, int, str, float]]:
    """Keep highest-scoring non-overlapping character spans across overlapping windows."""
    kept: list[tuple[int, int, str, float]] = []
    for s, e, label, score in sorted(spans, key=lambda x: -x[3]):
        if all(e <= ks or s >= ke for ks, ke, _, _ in kept):
            kept.append((s, e, label, score))
    return sorted(kept)


def compute_span_f1(
    preds_per_doc: list[list[tuple[int, int, str, float]]],
    gold_entities_per_doc: list[list[dict]],
) -> tuple[float, float, float]:
    """Exact-match (start, end, label) precision/recall/F1 over character spans."""
    tp = n_pred = n_gold = 0
    for pred_spans, gold_ents in zip(preds_per_doc, gold_entities_per_doc):
        gold = {(int(en["start"]), int(en["end"]), str(en["label"])) for en in gold_ents}
        pred = {(s, e, label) for s, e, label, _ in pred_spans}
        tp += len(gold & pred)
        n_pred += len(pred)
        n_gold += len(gold)
    p = tp / max(n_pred, 1)
    r = tp / max(n_gold, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return p, r, f1


def load_checkpoint_if_configured(model: torch.nn.Module, checkpoint_path: str | None) -> None:
    if not checkpoint_path:
        print("Checkpoint: None (using freshly initialized SpanNER head)")
        return
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
    state = torch.load(ckpt_file, map_location="cpu")
    if isinstance(state, dict):
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        elif "state_dict" in state:
            state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {ckpt_file} (missing={len(missing)}, unexpected={len(unexpected)})")


@torch.inference_mode()
def run_inference(cfg: InferenceConfig) -> None:
    device = resolve_device(cfg.device)
    amp_dtype = resolve_dtype(cfg.dtype, device)
    print(f"Device: {device} | autocast dtype: {amp_dtype}")

    t_load = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
    model = get_embedding_gemma2_spanner(
        model_path=cfg.model_path,
        max_width=cfg.max_width,
        span_hidden=cfg.span_hidden,
        attn_implementation=cfg.attn_implementation,
        gradient_checkpointing=False,
    )
    load_checkpoint_if_configured(model, cfg.checkpoint_path)
    model.to(device)
    model.eval()

    text_cfg = getattr(model.enc.config, "text_config", model.enc.config)
    max_pos = getattr(text_cfg, "max_position_embeddings", None)
    hidden_sz = getattr(text_cfg, "hidden_size", None)
    print(
        f"Loaded {cfg.model_path} in {time.monotonic() - t_load:.2f}s | "
        f"hidden={hidden_sz} | max_position_embeddings={max_pos} | max_width={cfg.max_width}"
    )

    ds = Dataset(
        cfg.parquet_paths,
        tokenizer=tokenizer,
        max_width=cfg.max_width,
        max_length=cfg.max_length,
        stride=cfg.stride,
        postop_only=cfg.postop_only,
    )
    collate = SpanCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_width=cfg.max_width,
        num_labels=len(LABELS),
    )
    print(f"Loaded {len(ds.data)} patient(s) -> {len(ds)} token window(s)")

    preds_per_doc: list[list[tuple[int, int, str, float]]] = [[] for _ in range(len(ds.data))]
    topk_per_doc: list[list[tuple[int, int, str, float]]] = [[] for _ in range(len(ds.data))]
    class_logits_per_doc: list[list[torch.Tensor]] = [[] for _ in range(len(ds.data))]

    t_inf = time.monotonic()
    for b0 in range(0, len(ds), cfg.batch_size):
        items = ds.items[b0 : b0 + cfg.batch_size]
        batch = collate(items)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        word_pos = batch["word_pos"].to(device)
        word_mask = batch["word_mask"].to(device)

        if device.type in ("cuda", "mps") and amp_dtype != torch.float32:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                model_out = model(input_ids, attention_mask, word_pos, word_mask)
        else:
            model_out = model(input_ids, attention_mask, word_pos, word_mask)

        if len(model_out) >= 3:
            logits, valid, class_logits = model_out[:3]
            class_logits = class_logits.float().cpu()
        else:
            logits, valid = model_out
            class_logits = None

        logits = logits.float().cpu()
        valid = valid.cpu()

        print(
            f"  Window batch {b0 // cfg.batch_size + 1}: "
            f"input_ids={tuple(input_ids.shape)}, word_pos={tuple(word_pos.shape)}, "
            f"logits={tuple(logits.shape)}, valid_spans={int(valid.sum().item()):,}"
            + (f", class_logits={tuple(class_logits.shape)}" if class_logits is not None else "")
        )

        batch_preds = decode_batch(logits, valid, cfg.max_width, cfg.threshold)
        batch_topk = top_k_candidates(logits, valid, cfg.max_width, cfg.top_k_preview)

        for j, (pred_spans, top_spans) in enumerate(zip(batch_preds, batch_topk)):
            doc_i = ds.doc_index[b0 + j]
            chars = items[j]["word_chars"]
            if class_logits is not None:
                class_logits_per_doc[doc_i].append(class_logits[j])
            for s, e, label, score in pred_spans:
                preds_per_doc[doc_i].append((int(chars[s, 0]), int(chars[e, 1]), label, score))
            for s, e, label, score in top_spans:
                topk_per_doc[doc_i].append((int(chars[s, 0]), int(chars[e, 1]), label, score))

    elapsed = time.monotonic() - t_inf
    print(f"Inference finished in {elapsed:.2f}s")

    preds_per_doc = [dedup_char_spans(sp) for sp in preds_per_doc]
    topk_per_doc = [
        sorted(dedup_char_spans(sp), key=lambda x: -x[3])[: cfg.top_k_preview]
        for sp in topk_per_doc
    ]

    for doc_i, row in ds.data.iterrows():
        text: str = row["text"]
        gold_ents: list[dict] = row["entities"]
        preds = preds_per_doc[doc_i]
        topk = topk_per_doc[doc_i]

        cls_summary = ""
        if class_logits_per_doc[doc_i]:
            mean_logits = torch.stack(class_logits_per_doc[doc_i]).mean(dim=0)
            cls_probs = mean_logits.softmax(dim=-1)
            pred_cls_id = int(cls_probs.argmax().item())
            pred_cls_name = CLASSES[pred_cls_id] if pred_cls_id < len(CLASSES) else str(pred_cls_id)
            cls_summary = f" | pred_class={pred_cls_name} ({cls_probs[pred_cls_id]:.3f})"

        print(
            f"\n=== {row['doc_id']} | grade={row.get('grade', '')} (dc={row.get('dindo_clavien')}){cls_summary} | "
            f"preds(thr>{cfg.threshold})={len(preds)} | gold={len(gold_ents)} ==="
        )

        if preds:
            print(f"Predicted spans (score > {cfg.threshold}):")
            for s, e, label, score in preds:
                print(f"  [{label}] score={score:.4f} chars=[{s}:{e}] {text[s:e]!r}")
        else:
            print(f"No predicted spans above threshold={cfg.threshold}.")

        if cfg.top_k_preview > 0 and topk:
            print(f"Top-{len(topk)} highest-scoring spans:")
            for s, e, label, score in topk:
                print(f"  [{label}] score={score:.4f} chars=[{s}:{e}] {text[s:e]!r}")

        if cfg.show_gold and gold_ents:
            print(f"Gold spans ({len(gold_ents)}):")
            for en in gold_ents:
                s, e = int(en["start"]), int(en["end"])
                print(f"  [{en['label']}] chars=[{s}:{e}] {text[s:e]!r}")

    if cfg.show_gold and any(len(ents) > 0 for ents in ds.data["entities"]):
        p, r, f1 = compute_span_f1(preds_per_doc, ds.data["entities"].tolist())
        print(f"\nOverall exact-match span metrics (thr={cfg.threshold}): P={p:.3f} | R={r:.3f} | F1={f1:.3f}")


if __name__ == "__main__":
    run_inference(CONFIG)
