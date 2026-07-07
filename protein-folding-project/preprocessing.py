"""Preprocessing per costruire il dataset delle proteine.

Per ogni PDB ID:
1. scarica il file mmCIF dal Protein Data Bank;
2. estrae una singola catena proteica coerente, scegliendo quella con più C-alpha;
3. ricava la sequenza amminoacidica della catena scelta;
4. calcola la distance map euclidea tra gli atomi C-alpha;
5. salva la matrice in formato .npy e aggiorna dataset_index.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import requests
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import MMCIFParser, is_aa
from scipy.spatial.distance import pdist, squareform


PDB_DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.cif"


def read_pdb_ids(path: str | Path) -> List[str]:
    text = Path(path).read_text(encoding="utf-8")
    raw_ids = text.replace("\n", ",").split(",")
    return [pdb_id.strip().upper() for pdb_id in raw_ids if pdb_id.strip()]


def download_cif(pdb_id: str, output_path: Path, overwrite: bool = False) -> bool:
    if output_path.exists() and not overwrite:
        return True

    url = PDB_DOWNLOAD_URL.format(pdb_id=pdb_id)
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"[ERRORE] Download fallito per {pdb_id}: {exc}")
        return False

    output_path.write_text(response.text, encoding="utf-8")
    return True


def residue_to_one_letter(residue) -> str | None:
    resname = residue.get_resname().title()
    return protein_letters_3to1.get(resname)


def extract_best_chain(cif_path: Path, pdb_id: str) -> Tuple[str, np.ndarray, str]:
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(pdb_id, str(cif_path))
    model = next(structure.get_models())

    candidates = []
    for chain in model:
        sequence_chars = []
        ca_coords = []

        for residue in chain:
            if not is_aa(residue, standard=True):
                continue
            if "CA" not in residue:
                continue

            aa = residue_to_one_letter(residue)
            if aa is None:
                continue

            sequence_chars.append(aa)
            ca_coords.append(residue["CA"].coord.astype(np.float32))

        if sequence_chars:
            sequence = "".join(sequence_chars)
            coords = np.asarray(ca_coords, dtype=np.float32)
            candidates.append((sequence, coords, chain.id))

    if not candidates:
        raise ValueError("nessuna catena proteica valida con atomi C-alpha")

    return max(candidates, key=lambda item: len(item[0]))


def build_dataset(args: argparse.Namespace) -> pd.DataFrame:
    pdb_ids = read_pdb_ids(args.pdb_ids)
    print(f"Proteine da elaborare: {pdb_ids}")

    cif_dir = Path(args.cif_dir)
    maps_dir = Path(args.maps_dir)
    cif_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for pdb_id in pdb_ids:
        print(f"\nProcessing {pdb_id}...")
        cif_path = cif_dir / f"{pdb_id}.cif"
        npy_path = maps_dir / f"{pdb_id}.npy"

        if not download_cif(pdb_id, cif_path, overwrite=args.overwrite):
            continue

        try:
            sequence, ca_coords, chain_id = extract_best_chain(cif_path, pdb_id)
        except Exception as exc:
            print(f"[ERRORE] Parsing fallito per {pdb_id}: {exc}")
            continue

        if len(sequence) < args.min_len:
            print(f"[SKIP] {pdb_id}: sequenza troppo corta ({len(sequence)} residui).")
            continue

        distance_map = squareform(pdist(ca_coords, metric="euclidean")).astype(np.float32)
        np.save(npy_path, distance_map)

        rows.append(
            {
                "pdb_id": pdb_id,
                "chain_id": chain_id,
                "sequence": sequence,
                "length": len(sequence),
                "cif_file": str(cif_path),
                "distance_map_file": str(npy_path),
            }
        )
        print(f"[OK] {pdb_id} catena {chain_id}: {len(sequence)} residui")

    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    print(f"\nDataset creato: {args.output_csv}")
    print(df)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Costruzione dataset distance maps.")
    parser.add_argument("--pdb-ids", default="pdb_ids_400.txt", help="File con PDB ID separati da virgola o newline.")
    parser.add_argument("--cif-dir", default="cif_files", help="Cartella di output dei file mmCIF.")
    parser.add_argument("--maps-dir", default="distance_maps", help="Cartella di output delle distance maps .npy.")
    parser.add_argument("--output-csv", default="dataset_index.csv", help="CSV indice del dataset.")
    parser.add_argument("--min-len", type=int, default=2, help="Lunghezza minima della catena da mantenere.")
    parser.add_argument("--overwrite", action="store_true", help="Riscarica i file mmCIF anche se già presenti.")
    return parser.parse_args()


if __name__ == "__main__":
    build_dataset(parse_args())
