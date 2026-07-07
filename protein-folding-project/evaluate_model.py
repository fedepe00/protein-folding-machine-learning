"""Valutazione quantitativa del modello su uno split specifico, di default il test set."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from dataset import ProteinDistanceDataset
from model import ProteinDistanceModel
from train import compute_mae, get_device


def main(args: argparse.Namespace) -> None:
    device = get_device()

    dataset = ProteinDistanceDataset(csv_file=args.csv_file, max_len=args.max_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = ProteinDistanceModel(
        vocab_size=21,
        embedding_dim=64,
        hidden_dim=128,
        max_len=args.max_len,
    ).to(device)

    checkpoint = torch.load(args.model_path, map_location=device)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    criterion = torch.nn.MSELoss()
    model.eval()

    total_mse = 0.0
    total_mae = 0.0

    with torch.no_grad():
        for sequences, distance_maps in dataloader:
            sequences = sequences.to(device)
            distance_maps = distance_maps.to(device)
            outputs = model(sequences)
            total_mse += criterion(outputs, distance_maps).item()
            total_mae += compute_mae(outputs, distance_maps).item()

    mse = total_mse / len(dataloader)
    mae = total_mae / len(dataloader)

    print(f"CSV valutato: {args.csv_file}")
    print(f"MSE medio: {mse:.4f}")
    print(f"MAE medio: {mae:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Valutazione quantitativa modello.")
    parser.add_argument("--csv-file", default="test_index.csv")
    parser.add_argument("--model-path", default="protein_distance_model.pth")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
