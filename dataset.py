"""Dataset PyTorch per sequenze proteiche e distance maps.

La sequenza viene codificata con un vocabolario fisso:
PAD=0, A=1, C=2, D=3, ..., Y=20.
Ogni campione restituisce:
- sequence_tensor: vettore LongTensor di dimensione (max_len,)
- distance_map_tensor: FloatTensor di dimensione (max_len, max_len)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


AMINO_ACID_VOCAB: Dict[str, int] = {
    "A": 1, "C": 2, "D": 3, "E": 4, "F": 5,
    "G": 6, "H": 7, "I": 8, "K": 9, "L": 10,
    "M": 11, "N": 12, "P": 13, "Q": 14, "R": 15,
    "S": 16, "T": 17, "V": 18, "W": 19, "Y": 20,
}


class ProteinDistanceDataset(Dataset):
    """Dataset per predire distance maps a partire da sequenze amminoacidiche."""

    def __init__(self, csv_file: str | Path, max_len: int = 256) -> None:
        self.csv_file = Path(csv_file)
        self.max_len = int(max_len)

        if not self.csv_file.exists():
            raise FileNotFoundError(f"File CSV non trovato: {self.csv_file}")

        self.data = pd.read_csv(self.csv_file)
        required_columns = {"pdb_id", "sequence", "distance_map_file"}
        missing = required_columns.difference(self.data.columns)
        if missing:
            raise ValueError(f"Colonne mancanti nel CSV: {sorted(missing)}")

        if len(self.data) == 0:
            raise ValueError("Il dataset è vuoto.")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.data.iloc[idx]
        sequence = str(row["sequence"]).strip().upper()
        distance_map_path = Path(str(row["distance_map_file"]))

        if not distance_map_path.exists():
            raise FileNotFoundError(
                f"Distance map non trovata per {row['pdb_id']}: {distance_map_path}"
            )

        encoded_sequence = self._encode_sequence(sequence)
        distance_map = np.load(distance_map_path).astype(np.float32)

        sequence_tensor = self._pad_or_truncate_sequence(encoded_sequence)
        distance_map_tensor = self._pad_or_truncate_distance_map(distance_map)

        return sequence_tensor, distance_map_tensor

    @staticmethod
    def _encode_sequence(sequence: str) -> np.ndarray:
        """Converte una sequenza amminoacidica in identificativi interi."""
        return np.array(
            [AMINO_ACID_VOCAB.get(amino_acid, 0) for amino_acid in sequence],
            dtype=np.int64,
        )

    def _pad_or_truncate_sequence(self, encoded_sequence: np.ndarray) -> torch.Tensor:
        output = np.zeros(self.max_len, dtype=np.int64)
        length = min(len(encoded_sequence), self.max_len)
        output[:length] = encoded_sequence[:length]
        return torch.from_numpy(output)

    def _pad_or_truncate_distance_map(self, distance_map: np.ndarray) -> torch.Tensor:
        if distance_map.ndim != 2 or distance_map.shape[0] != distance_map.shape[1]:
            raise ValueError(
                "La distance map deve essere una matrice quadrata, "
                f"ma ha shape {distance_map.shape}."
            )

        output = np.zeros((self.max_len, self.max_len), dtype=np.float32)
        length = min(distance_map.shape[0], self.max_len)
        output[:length, :length] = distance_map[:length, :length]
        return torch.from_numpy(output)
