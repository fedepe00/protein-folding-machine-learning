
import subprocess
import time
import sys
import csv
import threading
from pathlib import Path
from datetime import datetime

try:
    import psutil
except ImportError:
    raise SystemExit("Installa psutil con: pip install psutil")

BASE_DIR = Path(__file__).resolve().parent

scripts = [
    "create_pdb_splits.py",
    "preprocessing.py",
    "create_dataset_splits.py",
    "test_dataset.py",
    "test_model.py",
    "train.py",
    "evaluate_model.py",
    "predict_visualize.py",
]

csv_file = BASE_DIR / "metriche_esecuzione.csv"
system_file = BASE_DIR / "system_metrics.csv"

metriche = []
current_script = "IDLE"
stop_monitor = threading.Event()


def monitor_system():
    with open(system_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp", "Script", "CPU (%)", "RAM (%)",
            "RAM usata (GB)", "RAM disponibile (GB)",
            "Swap usata (MB)", "Thread", "Load1", "Load5", "Load15"
        ])

        psutil.cpu_percent(interval=None)

        while not stop_monitor.is_set():
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            cpu = psutil.cpu_percent(interval=1)

            mem = psutil.virtual_memory()
            swap = psutil.swap_memory()

            try:
                load1, load5, load15 = psutil.getloadavg()
            except Exception:
                load1 = load5 = load15 = 0

            writer.writerow([
                ts,
                current_script,
                cpu,
                mem.percent,
                round(mem.used / 1024**3, 2),
                round(mem.available / 1024**3, 2),
                round(swap.used / 1024**2, 2),
                threading.active_count(),
                round(load1, 2),
                round(load5, 2),
                round(load15, 2)
            ])
            f.flush()


monitor = threading.Thread(target=monitor_system, daemon=True)
monitor.start()

inizio_totale = time.perf_counter()

try:
    for script in scripts:
        current_script = script

        print("=" * 70)
        print(f"Esecuzione di {script}")
        print("=" * 70)

        start = time.perf_counter()

        result = subprocess.run(
            [sys.executable, str(BASE_DIR / script)],
            cwd=BASE_DIR
        )

        elapsed = time.perf_counter() - start

        metriche.append({
            "script": script,
            "tempo_sec": round(elapsed, 3),
            "esito": "OK" if result.returncode == 0 else f"ERRORE ({result.returncode})"
        })

        if result.returncode == 0:
            print(f"✓ {script} completato in {elapsed:.3f}s")
        else:
            print(f"✗ {script} terminato con errore {result.returncode}")

    totale = time.perf_counter() - inizio_totale

finally:
    current_script = "IDLE"
    stop_monitor.set()
    monitor.join()

with open(csv_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Script", "Tempo (s)", "Esito"])

    for m in metriche:
        writer.writerow([m["script"], m["tempo_sec"], m["esito"]])

    writer.writerow([])
    writer.writerow(["TOTALE", round(totale, 3), ""])

print("\nBenchmark completato.")
print(f"Tempi: {csv_file}")
print(f"Metriche sistema: {system_file}")