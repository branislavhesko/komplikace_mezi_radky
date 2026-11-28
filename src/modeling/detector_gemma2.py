from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from src.datasets.dataset import CLASSES, LABELS, IMPROVEMENT


class SpanNER(nn.Module):
    """Factored span detector and sequence classifier compatible with long (up to 6K-8K token) EmbeddingGemma-2 inputs.

    Projects start, end, and width representations into `span_hidden` *before* expanding to
    all `N * K` candidate spans, avoiding the `[B, N * K, 2.25 * D]` concatenation bottleneck
    while staying mathematically equivalent to a linear layer over `[start_i, end_j, width_k]`.
    Also predicts document-level Clavien-Dindo classification logits and improvement
    (`IMPROVEMENT`: no improvement / better / worse at the latest visible day) logits via
    masked mean pooling over token states.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden: int,
        num_labels: int = len(LABELS),
        num_classes: int = len(CLASSES),
        max_width: int = 18,
        span_hidden: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.enc = encoder
        self.K = max_width
        self.num_labels = num_labels
        self.num_classes = num_classes

        def make_endpoint_mlp() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, span_hidden, bias=False),
            )
        self.start = make_endpoint_mlp()
        self.end = make_endpoint_mlp()
        self.width = nn.Embedding(max_width, span_hidden)
        self.span_bias = nn.Parameter(torch.zeros(span_hidden))
        self.span_drop = nn.Dropout(dropout)
        self.out = nn.Linear(span_hidden, num_labels)
        self.classification = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self.improvement_classification = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(IMPROVEMENT)),
        )
        nn.init.constant_(self.out.bias, -4.6)  # prior p≈0.01, as in RetinaNet
        # self._freeze_encoder()

    def _freeze_encoder(self) -> None:
        for param in self.enc.parameters():
            param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_pos: torch.Tensor,
        word_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # word_pos: [B, N] index of first subword of each word; word_mask: [B, N] bool
        token_h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # [B, L, D]

        # Masked mean pooling over non-padding tokens for sequence-level classification
        token_mask = attention_mask.unsqueeze(-1).to(token_h.dtype)  # [B, L, 1]
        pooled = (token_h * token_mask).sum(dim=1, dtype=torch.float32) / token_mask.sum(
            dim=1, dtype=torch.float32
        ).clamp(min=1.0)
        head_dtype = self.out.weight.dtype
        class_logits = self.classification(pooled.to(head_dtype))  # [B, num_classes]
        # Improvement describes the latest day only, so use the last non-padding token (EOS when present)
        # instead of mean pooling, which dilutes the final day across the whole patient text.
        positions = torch.arange(token_h.size(1), device=token_h.device)  # [L]
        last_idx = (attention_mask.long() * positions).max(dim=1).values  # [B]; works for any padding side
        last_h = token_h[torch.arange(token_h.size(0), device=token_h.device), last_idx]  # [B, D]
        improvement_logits = self.improvement_classification(last_h.to(head_dtype))  # [B, len(IMPROVEMENT)]

        h = token_h.gather(1, word_pos[..., None].expand(-1, -1, token_h.size(-1))).to(head_dtype)  # [B, N, D]

        B, N, _ = h.shape
        K = self.K
        device = h.device

        # Project at word level [B, N, H] before expanding to [B, N * K, H]
        hs = self.start(h)  # [B, N, H]
        he = self.end(h)  # [B, N, H]
        hw = self.width.weight  # [K, H]

        i = torch.arange(N, device=device).repeat_interleave(K)  # [N * K] starts
        k = torch.arange(K, device=device).repeat(N)  # [N * K] widths - 1
        j = i + k  # [N * K] ends
        n_words = word_mask.sum(1, keepdim=True)  # [B, 1]
        valid = j[None] < n_words  # [B, N * K]
        jc = j.clamp(max=N - 1)

        s = F.gelu(hs[:, i] + he[:, jc] + hw[k][None] + self.span_bias)  # [B, N * K, H]
        logits = self.out(self.span_drop(s))  # [B, N * K, C]
        return logits, valid, class_logits, improvement_logits


# Heads added after some checkpoints were trained; allowed to be missing (left randomly initialised) on load.
OPTIONAL_HEAD_PREFIXES = ("improvement_classification.",)


def load_spanner_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Load a `SpanNER` checkpoint, tolerating only missing optional heads (e.g. pre-improvement checkpoints).

    Returns the list of missing optional keys; raises on any other missing or unexpected key.
    """
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    hard_missing = [k for k in missing if not k.startswith(OPTIONAL_HEAD_PREFIXES)]
    if hard_missing or unexpected:
        raise RuntimeError(
            f"Error loading SpanNER state_dict: missing={hard_missing}, unexpected={list(unexpected)}"
        )
    return [k for k in missing if k.startswith(OPTIONAL_HEAD_PREFIXES)]


def get_embedding_gemma2_spanner(
    model_path: str = "google/embeddinggemma-2",
    hidden: int | None = None,
    num_labels: int = len(LABELS),
    num_classes: int = len(CLASSES),
    max_width: int = 18,
    span_hidden: int = 256,
    dropout: float = 0.1,
    gradient_checkpointing: bool = True,
    freeze_encoder: bool = False,
    pretrained: bool = True,
) -> SpanNER:
    """Load EmbeddingGemma-2 text encoder wrapped in the low-memory `SpanNER` head."""
    enc = (
        AutoModel.from_pretrained(model_path)
        if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(model_path))
    )
    text_cfg = getattr(enc.config, "text_config", enc.config)
    if gradient_checkpointing and hasattr(enc, "gradient_checkpointing_enable"):
        for cfg in (enc.config, text_cfg):
            if hasattr(cfg, "use_cache"):
                cfg.use_cache = False
        enc.gradient_checkpointing_enable()

    resolved_hidden = (
        hidden
        if hidden is not None
        else int(getattr(text_cfg, "embedding_dim", getattr(text_cfg, "hidden_size", 768)))
    )
    model = SpanNER(
        enc,
        hidden=resolved_hidden,
        num_labels=num_labels,
        num_classes=num_classes,
        max_width=max_width,
        span_hidden=span_hidden,
        dropout=dropout,
    )
    if freeze_encoder:
        model._freeze_encoder()
    return model


if __name__ == "__main__":
    from src.datasets.dataset import get_dataloader

    model = get_embedding_gemma2_spanner()
    text_cfg = getattr(model.enc.config, "text_config", model.enc.config)
    max_pos = getattr(text_cfg, "max_position_embeddings", None)
    hidden_sz = getattr(text_cfg, "hidden_size", None)
    print(f"Loaded {model.enc.config._name_or_path} | hidden={hidden_sz} | max_position_embeddings={max_pos}")
    print(model)
