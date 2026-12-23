#!/usr/bin/env python3
"""Convert the original SWaT (Dec 2015, v0) Excel files into the cleaned CSVs used by the loaders.

    python scripts/preprocess_swat.py --normal SWaT_Dataset_Normal_v0.xlsx \
        --attack SWaT_Dataset_Attack_v0.xlsx --out data/swat

Steps: fix the header row, map the label to 0 (Normal) / 1 (Attack, including the "A ttack"
typo), convert variables to numeric, parse timestamps and drop malformed rows.
Normalisation and windowing are done later, inside the experiment pipeline.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLUMNS = (
    "Timestamp FIT101 LIT101 MV101 P101 P102 AIT201 AIT202 AIT203 FIT201 MV201 P201 P202 P203 P204 P205 P206 "
    "DPIT301 FIT301 LIT301 MV301 MV302 MV303 MV304 P301 P302 AIT401 AIT402 FIT401 LIT401 P401 P402 P403 P404 "
    "UV401 AIT501 AIT502 AIT503 AIT504 FIT501 FIT502 FIT503 FIT504 P501 P502 PIT501 PIT502 PIT503 FIT601 P601 "
    "P602 P603 Normal/Attack"
).split()


def clean(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, engine="openpyxl")
    df.columns = COLUMNS
    df["Normal/Attack"] = (df["Normal/Attack"].astype(str).str.strip() != "Normal").astype(int)
    for col in COLUMNS[1:-1]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"].astype(str).str.strip(), format="%d/%m/%Y %I:%M:%S %p", errors="coerce"
    )
    return df.dropna(subset=["Timestamp"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--attack", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/swat"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for src, name in ((args.normal, "data_normal_clean.csv"), (args.attack, "data_attack_clean.csv")):
        df = clean(src)
        df.to_csv(args.out / name, index=False)
        print(f"{name}: {len(df)} rows, attack ratio {df['Normal/Attack'].mean():.4f}")


if __name__ == "__main__":
    main()
