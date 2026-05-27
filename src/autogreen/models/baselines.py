from __future__ import annotations

import torch
from torch import nn


class TextCNN(nn.Module):
    """Simple TextCNN baseline for sentence classification.

    This module is included for baseline comparison. It expects token ids as
    input and uses a randomly initialized embedding layer.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        num_labels: int = 3,
        kernel_sizes: tuple[int, ...] = (2, 3, 4),
        num_filters: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(kernel_sizes), num_labels)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids).transpose(1, 2)
        features = [torch.relu(conv(x)).max(dim=-1).values for conv in self.convs]
        return self.classifier(self.dropout(torch.cat(features, dim=1)))


class BiLSTMAttention(nn.Module):
    """BiLSTM + attention baseline for sentence classification."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        hidden_size: int = 128,
        num_labels: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.embedding(input_ids)
        out, _ = self.lstm(emb)

        scores = self.attention(out).squeeze(-1)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(out * weights.unsqueeze(-1), dim=1)
        return self.classifier(self.dropout(pooled))
