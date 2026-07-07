"""Training del modello ProteinDistanceModel su train set e validation set separati."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import ProteinDistanceDataset
from model import ProteinDistanceModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_mae(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(outputs - targets))


def run_epoch(model, dataloader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_mse = 0.0
    total_mae = 0.0

    for sequences, distance_maps in dataloader:
        sequences = sequences.to(device)
        distance_maps = distance_maps.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            outputs = model(sequences)
            loss = criterion(outputs, distance_maps)
            mae = compute_mae(outputs, distance_maps)

            if is_training:
                loss.backward()
                optimizer.step()

        total_mse += loss.item()
        total_mae += mae.item()

    return total_mse / len(dataloader), total_mae / len(dataloader)


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device()
    print(f"Device utilizzato: {device}")

    if not Path(args.train_csv).exists():
        raise FileNotFoundError(f"File train non trovato: {args.train_csv}")
    if not Path(args.val_csv).exists():
        raise FileNotFoundError(f"File validation non trovato: {args.val_csv}")

    train_dataset = ProteinDistanceDataset(csv_file=args.train_csv, max_len=args.max_len)
    val_dataset = ProteinDistanceDataset(csv_file=args.val_csv, max_len=args.max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"Training set: {len(train_dataset)} proteine")
    print(f"Validation set: {len(val_dataset)} proteine")

    model = ProteinDistanceModel(
        vocab_size=args.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        max_len=args.max_len,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    history = []
    best_val_mse = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_mse, train_mae = run_epoch(model, train_loader, criterion, device, optimizer)
        val_mse, val_mae = run_epoch(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_mse": train_mse,
                "train_mae": train_mae,
                "val_mse": val_mse,
                "val_mae": val_mae,
            }
        )

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Train MSE: {train_mse:.4f} | Train MAE: {train_mae:.4f} "
            f"| Val MSE: {val_mse:.4f} | Val MAE: {val_mae:.4f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "config": vars(args),
                "best_val_mse": best_val_mse,
            }
            torch.save(checkpoint, args.model_path)

    pd.DataFrame(history).to_csv(args.history_csv, index=False)
    print("Training completato.")
    print(f"Miglior validation MSE: {best_val_mse:.4f}")
    print(f"Modello salvato in: {args.model_path}")
    print(f"Storico metriche salvato in: {args.history_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training modello distance maps.")
    parser.add_argument("--train-csv", default="train_index.csv")
    parser.add_argument("--val-csv", default="val_index.csv")
    parser.add_argument("--model-path", default="protein_distance_model.pth")
    parser.add_argument("--history-csv", default="training_history.csv")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--vocab-size", type=int, default=21)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
