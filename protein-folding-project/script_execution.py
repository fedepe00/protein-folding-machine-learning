import subprocess
import time
import sys
import csv
from pathlib import Path

BASE_DIR = Path("/Users/federicoperrone/Desktop/Università/TesiFinale")

scripts = [
    "create_pdb_splits.py",
    "preprocessing.py",
    "create_dataset_splits.py",
    "test_dataset.py",
    "test_model.py",
    "train_fixed.py",
    "evaluate_model.py",
    "predict_visualize_fixed.py",
]

csv_file = BASE_DIR / "metriche_esecuzione.csv"
metriche = []

inizio_totale = time.perf_counter()

for script in scripts:
    print(f"\nEsecuzione di {script}...")

    inizio = time.perf_counter()

    result = subprocess.run(
        [sys.executable, str(BASE_DIR / script)],
        cwd=BASE_DIR
    )

    fine = time.perf_counter()
    tempo = fine - inizio

    metriche.append({
        "script": script,
        "tempo_sec": round(tempo, 3),
        "esito": "OK" if result.returncode == 0 else f"ERRORE ({result.returncode})"
    })

    if result.returncode == 0:
        print(f"{script} completato in {tempo:.3f} s")
    else:
        print(f"{script} terminato con errore codice {result.returncode} in {tempo:.3f} s")

fine_totale = time.perf_counter()
tempo_totale = fine_totale - inizio_totale

with open(csv_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Script", "Tempo (s)", "Esito"])

    for m in metriche:
        writer.writerow([m["script"], m["tempo_sec"], m["esito"]])

    writer.writerow([])
    writer.writerow(["TOTALE", round(tempo_totale, 3), ""])

print(f"\nMetriche salvate in '{csv_file}'")