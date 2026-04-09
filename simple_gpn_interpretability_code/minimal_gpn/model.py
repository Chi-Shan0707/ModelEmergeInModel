from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SharedLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, transpose: bool = False) -> torch.Tensor:
        if transpose:
            return torch.matmul(x, self.linear.weight.T)
        return self.linear(x)


class MinimalGPN(nn.Module):
    def __init__(
        self,
        tokens_size: int,
        directions_size: int,
        embedding_size: int,
        hidden_size: int,
        dropout: float,
        n_layers: int,
        output_size: int,
        layer_norm: bool = False,
    ) -> None:
        super().__init__()
        if embedding_size % 2 != 0:
            raise ValueError("embedding_size must be even so token/coord projections can be split equally.")

        self.token_proj = SharedLinear(tokens_size, embedding_size // 2)
        self.coord_proj = SharedLinear(directions_size, embedding_size // 2)

        self.embedding = nn.Sequential(
            nn.Linear(embedding_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.rnn = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.rnn_norm = nn.LayerNorm(hidden_size) if layer_norm else nn.Identity()
        self.fc_proj = SharedLinear(hidden_size, hidden_size)
        self.readout = SharedLinear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _as_batch_seq(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            return x.unsqueeze(0)
        return x

    def forward(
        self,
        tokens: torch.Tensor,
        directions: torch.Tensor,
        hidden_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self._as_batch_seq(tokens)
        directions = self._as_batch_seq(directions)

        token_emb = self.token_proj(tokens)
        direction_emb = self.coord_proj(directions)

        proj = torch.cat((token_emb, direction_emb), dim=-1)
        proj = self.dropout(proj)
        emb = self.embedding(proj)

        rnn_out, _ = self.rnn(emb, hidden_state)
        rnn_out = self.rnn_norm(rnn_out)

        features = F.relu(self.fc_proj(rnn_out))
        logits = self.readout(features, transpose=True)
        return logits
