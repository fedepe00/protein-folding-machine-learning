"""Test rapido del Dataset e del DataLoader su uno split specifico."""

from __future__ import annotations

import argparse

from torch.utils.data import DataLoader

from dataset import ProteinDistanceDataset


def main(args: argparse.Namespace) -> None:
    dataset = ProteinDistanceDataset(csv_file=args.csv_file, max_len=args.max_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=args.shuffle)

    print(f"CSV utilizzato: {args.csv_file}")
    print(f"Numero campioni nel dataset: {len(dataset)}")

    for sequences, distance_maps in dataloader:
        print("Shape sequenze:", sequences.shape)
        print("Shape distance maps:", distance_maps.shape)
        print("Tipo sequenze:", sequences.dtype)
        print("Tipo distance maps:", distance_maps.dtype)
        break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test Dataset/DataLoader.")
    parser.add_argument("--csv-file", default="train_index.csv")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--shuffle", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
