"""Backend-facing inference for the SpanNER + Clavien-Dindo model.

Load once at startup and reuse across requests:

    from src.inference.inferencer_modified import Inferencer

    inferencer = Inferencer.from_checkpoint("models/gemma2_spanner.pth")
    result = inferencer.predict("...patient text...")
    result.to_dict()
    # {"spans": [{"start": 120, "end": 151, "text": "...", "label": "IMPORTANT", "score": 0.91}, ...],
    #  "class_probs": {"NO ISSUE": 0.12, "I": 0.63, ...},
    #  "predicted_class": "I", "confidence": 0.63, "n_windows": 1,
    #  "predicted_improvement": "better"}

Span offsets are character offsets into the input text (`text[start:end]`).

Quick CLI check:
    uv run python -m src.inference.inferencer_modified --checkpoint models/gemma2_spanner.pth --text "..."
    uv run python -m src.inference.inferencer_modified --file note.txt
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import threading
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.datasets.dataset import (
    CLASSES, ID2CLASS, ID2IMPROVEMENT, IMPROVEMENT, LABELS, SpanCollator, _build_windows_for_patient,
)
from src.modeling.detector_gemma2 import get_embedding_gemma2_spanner, load_spanner_state_dict
from src.training.trainer import decode, dedup_char_spans, resolve_device, resolve_dtype


@dataclasses.dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str
    label: str
    score: float


@dataclasses.dataclass(frozen=True)
class InferenceResult:
    spans: list[Span]
    class_probs: dict[str, float]
    predicted_class: str | None
    confidence: float
    n_windows: int
    predicted_improvement: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class Inferencer:
    """Thread-safe, load-once wrapper around a trained `SpanNER` checkpoint.

    Long texts are split into the same overlapping word-aligned windows used in training; spans are
    merged across windows (preferring spans not cut by a window edge) and class logits are averaged.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        *,
        device: torch.device,
        amp_dtype: torch.dtype = torch.float32,
        max_length: int = 8192,
        stride: int = 128,
        threshold: float = 0.3,
        batch_size: int = 1,
        improvement_enabled: bool = True,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.amp_dtype = amp_dtype
        self.use_amp = device.type in ("cuda", "mps") and amp_dtype != torch.float32
        self.K = int(model.K)
        self.max_length = max_length
        self.stride = stride
        self.threshold = threshold
        self.batch_size = max(1, batch_size)
        self.improvement_enabled = improvement_enabled
        self.collate = SpanCollator(pad_token_id=tokenizer.pad_token_id, max_width=self.K, num_labels=len(LABELS))
        self._lock = threading.Lock()  # one forward at a time on the shared model / GPU

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str = "auto",
        dtype: str | None = None,
        model_path: str | None = None,
        threshold: float | None = None,
        batch_size: int = 1,
    ) -> "Inferencer":
        """Rebuild the model from the config stored in a trainer checkpoint.

        `model_path` overrides the location of the encoder configuration and tokenizer;
        `threshold` defaults to the checkpoint's best swept threshold, then its configured one.
        """
        from transformers import AutoTokenizer

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        cfg = ckpt["config"]
        if list(ckpt.get("labels", LABELS)) != list(LABELS):
            raise ValueError(f"Checkpoint labels {ckpt.get('labels')} do not match LABELS {LABELS}.")
        if dict(ckpt.get("classes", CLASSES)) != dict(CLASSES):
            raise ValueError(f"Checkpoint classes {ckpt.get('classes')} do not match CLASSES.")
        if dict(ckpt.get("improvement", IMPROVEMENT)) != IMPROVEMENT:
            raise ValueError(f"Checkpoint improvement classes {ckpt.get('improvement')} do not match IMPROVEMENT.")

        base = model_path or cfg["model_path"]
        model = get_embedding_gemma2_spanner(
            model_path=base,
            num_labels=len(LABELS),
            num_classes=len(CLASSES),
            max_width=cfg["max_width"],
            span_hidden=cfg["span_hidden"],
            dropout=0.0,
            gradient_checkpointing=False,
            pretrained=False,
        )
        missing_optional_keys = load_spanner_state_dict(model, ckpt["model_state_dict"])
        tokenizer = AutoTokenizer.from_pretrained(base)

        dev = resolve_device(device)
        if threshold is None:
            threshold = (ckpt.get("metrics") or {}).get("best_threshold") or cfg.get("threshold", 0.3)
        return cls(
            model,
            tokenizer,
            device=dev,
            amp_dtype=resolve_dtype(dtype or cfg.get("dtype", "bfloat16"), dev),
            max_length=cfg["max_length"],
            stride=cfg["stride"],
            threshold=float(threshold),
            batch_size=batch_size,
            improvement_enabled=not missing_optional_keys and cfg.get("imp_loss_weight", 1.0) > 0,
        )

    def predict(self, text: str, *, threshold: float | None = None) -> InferenceResult:
        """Predict spans, Clavien-Dindo class probabilities, and the latest report's change in condition."""
        return self.predict_batch([text], threshold=threshold)[0]

    @torch.inference_mode()
    def predict_batch(self, texts: Sequence[str], *, threshold: float | None = None) -> list[InferenceResult]:
        """Predict for several texts; windows from all texts are batched together."""
        thr = self.threshold if threshold is None else float(threshold)

        windows: list[tuple[int, bool, bool, dict[str, Any]]] = []  # (text_idx, first, last, item)
        for t_idx, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"texts[{t_idx}] must be str, got {type(text).__name__}")
            items = _build_windows_for_patient(
                t_idx,
                {"doc_id": str(t_idx), "text": text, "entities": [], "class_label": -100},
                self.tokenizer,
                max_length=self.max_length,
                stride=self.stride,
                max_width=self.K,
            )
            for w_i, item in enumerate(items):
                windows.append((t_idx, w_i == 0, w_i == len(items) - 1, item))

        raw_spans: list[list[tuple[int, int, str, float, bool]]] = [[] for _ in texts]
        class_logits: list[list[torch.Tensor]] = [[] for _ in texts]
        improvement_logits: list[list[torch.Tensor]] = [[] for _ in texts]

        for b0 in range(0, len(windows), self.batch_size):
            chunk = windows[b0 : b0 + self.batch_size]
            batch = self.collate([w[3] for w in chunk])
            inputs = [batch[k].to(self.device) for k in ("input_ids", "attention_mask", "word_pos", "word_mask")]
            with self._lock, torch.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                span_logits, valid, cls_logits, imp_logits = self.model(*inputs)
            span_logits, valid, cls_logits = span_logits.float().cpu(), valid.cpu(), cls_logits.float().cpu()
            if self.improvement_enabled:
                imp_logits = imp_logits.float().cpu()

            for j, spans in enumerate(decode(span_logits, valid, self.K, thr)):
                t_idx, first, last, item = chunk[j]
                chars = item["word_chars"]
                n_words = int(chars.shape[0])
                for s, e, label, score in spans:
                    clipped = (not first and s == 0) or (not last and e == n_words - 1)
                    raw_spans[t_idx].append((int(chars[s, 0]), int(chars[e, 1]), label, score, clipped))
                class_logits[t_idx].append(cls_logits[j])
                if self.improvement_enabled:
                    improvement_logits[t_idx].append(imp_logits[j])

        results: list[InferenceResult] = []
        for t_idx, text in enumerate(texts):
            spans = [
                Span(start=s, end=e, text=text[s:e], label=label, score=round(score, 4))
                for s, e, label, score in dedup_char_spans(raw_spans[t_idx])
            ]
            if class_logits[t_idx]:
                probs = F.softmax(torch.stack(class_logits[t_idx]).mean(0), dim=-1).tolist()
                best = max(range(len(probs)), key=probs.__getitem__)
                predicted_improvement = None
                if improvement_logits[t_idx]:
                    improvement_id = torch.stack(improvement_logits[t_idx]).mean(0).argmax().item()
                    predicted_improvement = ID2IMPROVEMENT[improvement_id]
                results.append(
                    InferenceResult(
                        spans=spans,
                        class_probs={ID2CLASS[i]: round(p, 4) for i, p in enumerate(probs)},
                        predicted_class=ID2CLASS[best],
                        confidence=round(probs[best], 4),
                        n_windows=len(class_logits[t_idx]),
                        predicted_improvement=predicted_improvement,
                    )
                )
            else:  # empty / whitespace-only text: nothing to classify
                results.append(
                    InferenceResult(spans=[], class_probs={}, predicted_class=None, confidence=0.0, n_windows=0)
                )
        return results


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run SpanNER inference on raw text.")
    parser.add_argument("--checkpoint", default="models/gemma2_spanner.pth")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float, default=None)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--file")
    args = parser.parse_args()

    text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")
    inf = Inferencer.from_checkpoint(args.checkpoint, device=args.device, threshold=args.threshold)
    print(json.dumps(inf.predict(text).to_dict(), ensure_ascii=False, indent=2))
