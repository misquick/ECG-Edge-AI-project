"""Download the four PhysioNet datasets used in the ECG compression project.

Usage (from your project folder, with the venv active):
    pip install wfdb
    python download_data.py

Creates:
    data/raw/mitdb/    MIT-BIH Arrhythmia Database (training + DS2 test)
    data/raw/incartdb/ St. Petersburg INCART 12-lead Arrhythmia DB (external test)
    data/raw/svdb/     MIT-BIH Supraventricular Arrhythmia DB (external test)
    data/raw/nstdb/    MIT-BIH Noise Stress Test DB (noise injection)

Safe to re-run: wfdb skips files that already exist. Sizes are approximate
(MIT-BIH ~100 MB, INCART several hundred MB, SVDB ~100 MB, NSTDB ~tens of MB).
"""
import sys
import time
from pathlib import Path

import requests
import wfdb

ROOT = Path("data/raw")
DATASETS = ["mitdb", "incartdb", "svdb", "nstdb"]

# Records to expect, used for a basic integrity check after download.
EXPECTED_MIN_RECORDS = {"mitdb": 48, "incartdb": 75, "svdb": 78, "nstdb": 15}

MAX_TRIES = 8     # PhysioNet often drops connections mid-download; wfdb resumes partial files


def download_with_retry(name: str, target: Path) -> None:
    for attempt in range(1, MAX_TRIES + 1):
        try:
            wfdb.dl_database(name, dl_dir=str(target))
            return
        except (requests.exceptions.RequestException, OSError) as e:
            if attempt == MAX_TRIES:
                raise
            wait = min(60, 5 * attempt)
            print(f"  connection error ({type(e).__name__}); retry {attempt}/{MAX_TRIES - 1} in {wait}s")
            time.sleep(wait)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    incomplete = []
    for name in DATASETS:
        target = ROOT / name
        print(f"\n=== {name} -> {target} ===")
        download_with_retry(name, target)
        n_hea = len(list(target.glob("*.hea")))
        need = EXPECTED_MIN_RECORDS[name]
        ok = n_hea >= need
        if not ok:
            incomplete.append(name)
        print(f"{name}: {n_hea} header files (expected >= {need}) -> {'OK' if ok else 'INCOMPLETE - re-run the script'}")
    if incomplete:
        sys.exit(f"Incomplete: {incomplete}")


if __name__ == "__main__":
    main()
