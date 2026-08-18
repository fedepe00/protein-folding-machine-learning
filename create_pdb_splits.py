"""Ricerca PDB e suddivisione degli ID in train/validation/test.

Genera:
- pdb_ids_400.txt
- train_ids.txt
- val_ids.txt
- test_ids.txt
"""

from __future__ import annotations

import random
from pathlib import Path

import requests


N_PROTEINS = 400
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"


query = {
    "query": {
        "type": "group",
        "logical_operator": "and",
        "nodes": [
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "exptl.method",
                    "operator": "exact_match",
                    "value": "X-RAY DIFFRACTION",
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                    "operator": "equals",
                    "value": 1,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal",
                    "value": 2.5,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.deposited_polymer_entity_instance_count",
                    "operator": "equals",
                    "value": 1,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "entity_poly.rcsb_sample_sequence_length",
                    "operator": "greater_or_equal",
                    "value": 30,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "entity_poly.rcsb_sample_sequence_length",
                    "operator": "less_or_equal",
                    "value": 150,
                },
            },
        ],
    },
    "return_type": "entry",
    "request_options": {
        "return_all_hits": True,
        "results_content_type": ["experimental"],
        "sort": [{"sort_by": "score", "direction": "desc"}],
    },
}


def write_ids(filename: str, ids: list[str]) -> None:
    Path(filename).write_text("\n".join(ids), encoding="utf-8")


def main() -> None:
    if abs((TRAIN_RATIO + VAL_RATIO + TEST_RATIO) - 1.0) > 1e-9:
        raise ValueError("Le percentuali di split devono sommare a 1.")

    response = requests.post(SEARCH_URL, json=query, timeout=60)
    response.raise_for_status()

    data = response.json()
    results = data.get("result_set", [])
    pdb_ids = sorted({item["identifier"] for item in results})

    print(f"ID trovati: {len(pdb_ids)}")

    if len(pdb_ids) < N_PROTEINS:
        raise ValueError(
            f"Sono stati trovati solo {len(pdb_ids)} ID, meno dei {N_PROTEINS} richiesti."
        )

    random.seed(SEED)
    selected_ids = random.sample(pdb_ids, N_PROTEINS)

    n_train = int(N_PROTEINS * TRAIN_RATIO)
    n_val = int(N_PROTEINS * VAL_RATIO)

    train_ids = selected_ids[:n_train]
    val_ids = selected_ids[n_train : n_train + n_val]
    test_ids = selected_ids[n_train + n_val :]

    write_ids("pdb_ids_400.txt", selected_ids)
    write_ids("train_ids.txt", train_ids)
    write_ids("val_ids.txt", val_ids)
    write_ids("test_ids.txt", test_ids)

    print("File creati:")
    print(f"- pdb_ids_400.txt: {len(selected_ids)} ID")
    print(f"- train_ids.txt: {len(train_ids)} ID")
    print(f"- val_ids.txt: {len(val_ids)} ID")
    print(f"- test_ids.txt: {len(test_ids)} ID")


if __name__ == "__main__":
    main()
