"""Modello neurale per la predizione di distance maps proteiche."""

from __future__ import annotations

import torch
import torch.nn as nn


class ProteinDistanceModel(nn.Module):
    """Embedding + BiLSTM + Fully Connected pairwise predictor.

    Input:  (batch_size, max_len)
    Output: (batch_size, max_len, max_len)
    """

    def __init__(
        self,
        vocab_size: int = 21,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        max_len: int = 256,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()

        self.max_len = int(max_len)
        self.hidden_dim = int(hidden_dim)

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0,
        )

        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        # La BiLSTM è bidirezionale, quindi produce hidden_dim * 2 feature.
        feature_dim = hidden_dim * 2

        # Per ogni coppia (i, j) usiamo:
        # h_i, h_j, |h_i - h_j|, h_i * h_j
        pair_features = feature_dim * 4

        self.regressor = nn.Sequential(
            nn.Linear(pair_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(x)
        contextual_features, _ = self.bilstm(embeddings)

        batch_size, seq_len, feature_dim = contextual_features.shape

        features_i = contextual_features.unsqueeze(2).expand(
            batch_size, seq_len, seq_len, feature_dim
        )
        features_j = contextual_features.unsqueeze(1).expand(
            batch_size, seq_len, seq_len, feature_dim
        )

        diff_features = torch.abs(features_i - features_j)
        prod_features = features_i * features_j

        pair_features = torch.cat(
            [features_i, features_j, diff_features, prod_features],
            dim=-1,
        )

        distances = self.regressor(pair_features).squeeze(-1)

        # Le distanze euclidee non possono essere negative.
        distances = torch.relu(distances)

        # Simmetrizzazione della matrice predetta.
        distances = 0.5 * (distances + distances.transpose(1, 2))

        # La diagonale principale deve rappresentare distanza nulla.
        eye = torch.eye(seq_len, device=distances.device).unsqueeze(0)
        distances = distances * (1.0 - eye)

        return distances