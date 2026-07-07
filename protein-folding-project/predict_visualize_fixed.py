"""Visualizzazione qualitativa delle distance maps su una proteina del test set."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import matplotlib.pyplot as plt

from dataset import ProteinDistanceDataset
from model import ProteinDistanceModel


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(args: argparse.Namespace) -> None:
    device = get_device()
    print(f"Device utilizzato: {device}")

    if not Path(args.csv_file).exists():
        raise FileNotFoundError(f"CSV non trovato: {args.csv_file}")
    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"Modello non trovato: {args.model_path}")

    dataset = ProteinDistanceDataset(csv_file=args.csv_file, max_len=args.max_len)
    df = pd.read_csv(args.csv_file)

    if args.index < 0 or args.index >= len(dataset):
        raise IndexError(
            f"Indice non valido: {args.index}. "
            f"Il file {args.csv_file} contiene {len(dataset)} proteine."
        )

    real_length = int(df.iloc[args.index]["length"])
    pdb_id = df.iloc[args.index]["pdb_id"]

    print(f"CSV utilizzato: {args.csv_file}")
    print(f"Proteina selezionata: {pdb_id}")
    print(f"Lunghezza reale sequenza: {real_length}")

    sequence, real_map = dataset[args.index]

    model = ProteinDistanceModel(
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)

    checkpoint = torch.load(args.model_path, map_location=device)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    with torch.no_grad():
        sequence = sequence.unsqueeze(0).to(device)
        predicted_map = model(sequence)

    predicted_map = predicted_map.squeeze(0).cpu()
    real_map = real_map.cpu()

    # Rimozione del padding: visualizzo solo la parte reale della proteina.
    real_map = real_map[:real_length, :real_length]
    predicted_map = predicted_map[:real_length, :real_length]

    error_map = torch.abs(real_map - predicted_map)

    output_path = args.output_path or f"confronto_distance_maps_{pdb_id}.png"

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(real_map, cmap="viridis")
    plt.title("Distance map reale")
    plt.xlabel("Indice residuo")
    plt.ylabel("Indice residuo")
    plt.colorbar(label="Å")

    plt.subplot(1, 3, 2)
    plt.imshow(predicted_map, cmap="viridis")
    plt.title("Distance map predetta")
    plt.xlabel("Indice residuo")
    plt.ylabel("Indice residuo")
    plt.colorbar(label="Å")

    plt.subplot(1, 3, 3)
    plt.imshow(error_map, cmap="magma")
    plt.title("Errore assoluto")
    plt.xlabel("Indice residuo")
    plt.ylabel("Indice residuo")
    plt.colorbar(label="|errore| Å")

    plt.suptitle(f"Confronto distance maps - {pdb_id} ({args.csv_file})", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.show()

    print(f"Figura salvata in {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualizzazione distance maps predette e reali.")
    parser.add_argument("--csv-file", default="test_index.csv")
    parser.add_argument("--model-path", default="protein_distance_model.pth")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--vocab-size", type=int, default=21)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
