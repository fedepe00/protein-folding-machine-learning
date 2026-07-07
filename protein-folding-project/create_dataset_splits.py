"""Crea i CSV train/validation/test a partire da dataset_index.csv e dai file *_ids.txt."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def read_ids(path: str | Path) -> set[str]:
    text = Path(path).read_text(encoding="utf-8")
    raw_ids = text.replace("\n", ",").split(",")
    return {pdb_id.strip().upper() for pdb_id in raw_ids if pdb_id.strip()}


def save_split(df: pd.DataFrame, ids_file: str, output_csv: str) -> None:
    ids = read_ids(ids_file)
    split_df = df[df["pdb_id"].str.upper().isin(ids)].copy()
    split_df.to_csv(output_csv, index=False)
    print(f"{output_csv}: {len(split_df)} campioni")

    missing = sorted(ids - set(split_df["pdb_id"].str.upper()))
    if missing:
        print(f"[ATTENZIONE] {len(missing)} ID di {ids_file} non presenti in dataset_index.csv")


def main(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.dataset_csv)
    df["pdb_id"] = df["pdb_id"].astype(str).str.upper()

    save_split(df, args.train_ids, args.train_csv)
    save_split(df, args.val_ids, args.val_csv)
    save_split(df, args.test_ids, args.test_csv)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Creazione CSV separati per train/val/test.")
    parser.add_argument("--dataset-csv", default="dataset_index.csv")
    parser.add_argument("--train-ids", default="train_ids.txt")
    parser.add_argument("--val-ids", default="val_ids.txt")
    parser.add_argument("--test-ids", default="test_ids.txt")
    parser.add_argument("--train-csv", default="train_index.csv")
    parser.add_argument("--val-csv", default="val_index.csv")
    parser.add_argument("--test-csv", default="test_index.csv")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
