"""Henter timedata fra Energi Data Service og gemmer dem uændret i data/raw.

Kør:  python src/fetch_data.py
      python src/fetch_data.py --start 2022-01-01 --end 2026-01-01

Datasæt: Production and Consumption - Settlement (timeopløsning, DK1 og DK2).
Start og slut tolkes af API'et som dansk tid, så standardværdierne giver hele
danske kalenderår 2022-2025. API'et tillader cirka ét kald pr. minut pr. datasæt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

DATASET = "ProductionConsumptionSettlement"
COLUMNS = [
    "HourUTC", "HourDK", "PriceArea",
    "OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh",
    "OnshoreWindLt50kW_MWh", "OnshoreWindGe50kW_MWh",
    "SolarPowerLt10kW_MWh", "SolarPowerGe10Lt40kW_MWh", "SolarPowerGe40kW_MWh",
    "SolarPowerSelfConMWh",
    "GrossConsumptionMWh",
    "ExchangeNO_MWh", "ExchangeSE_MWh", "ExchangeGE_MWh", "ExchangeNL_MWh",
    "ExchangeGB_MWh", "ExchangeGreatBelt_MWh",
]


def fetch(start: str, end: str, out: Path) -> Path:
    url = f"https://api.energidataservice.dk/dataset/{DATASET}"
    params = {
        "start": start,
        "end": end,
        "filter": json.dumps({"PriceArea": ["DK1", "DK2"]}),
        "columns": ",".join(COLUMNS),
        "sort": "HourUTC",
        "limit": 0,
    }
    print(f"Henter {DATASET} {start} til {end} ...")
    r = requests.get(url, params=params, timeout=300)
    if r.status_code == 429:
        sys.exit("API'et svarede 429 (for mange kald). Vent et minut, og prøv igen.")
    r.raise_for_status()
    records = r.json()["records"]
    if not records:
        sys.exit("API'et returnerede ingen rækker. Tjek datoerne.")

    import pandas as pd
    df = pd.DataFrame.from_records(records)[COLUMNS]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    meta = {
        "dataset": DATASET,
        "start": start,
        "end": end,
        "rows": len(df),
        "downloaded": dt.datetime.now().isoformat(timespec="seconds"),
        "source": "Energinet, Energi Data Service (CC BY 4.0)",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Gemte {len(df):,} rækker i {out.relative_to(ROOT)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default="2026-01-01")
    ap.add_argument("--out", default=str(RAW / "production_consumption_settlement.csv"))
    a = ap.parse_args()
    fetch(a.start, a.end, Path(a.out))


if __name__ == "__main__":
    main()
