"""Renser timedata og beregner VE og residualforbrug.

Kør:  python src/prepare.py
      python src/prepare.py --input data/raw/min_fil.csv

Input: CSV fra fetch_data.py ELLER en CSV hentet i browseren fra Energi Data
Service (semikolon og decimalkomma håndteres automatisk).

Output:
  data/processed/hourly_hist.parquet  én række pr. time og prisområde
  data/processed/datacheck.txt        rapport over datakvaliteten
  data/processed/meta.json            hvilken fil, hvornår, syntetisk eller ej

Definitioner (skal også stå i artiklen):
  VE             = havvind + landvind + sol (inkl. solens egetforbrug)
  residualforbrug = bruttoforbrug - VE   (positiv = underskud, negativ = overskud)
  Biomasse kan ikke skilles fra fossile brændsler i datasættet, så VE er kun vind og sol.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

OFFSHORE = ["OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh"]
ONSHORE = ["OnshoreWindLt50kW_MWh", "OnshoreWindGe50kW_MWh"]
SOLAR = ["SolarPowerLt10kW_MWh", "SolarPowerGe10Lt40kW_MWh", "SolarPowerGe40kW_MWh", "SolarPowerSelfConMWh"]
EXCHANGE = ["ExchangeNO_MWh", "ExchangeSE_MWh", "ExchangeGE_MWh", "ExchangeNL_MWh", "ExchangeGB_MWh", "ExchangeGreatBelt_MWh"]
CONSUMPTION = "GrossConsumptionMWh"
NUMERIC = OFFSHORE + ONSHORE + SOLAR + EXCHANGE + [CONSUMPTION]


def read_raw(path: Path) -> pd.DataFrame:
    """Læser CSV med komma eller semikolon og punktum eller decimalkomma."""
    head = path.read_text(encoding="utf-8-sig", errors="replace")[:2000]
    sep = ";" if head.count(";") > head.count(",") else ","
    df = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in ["HourUTC", "PriceArea", CONSUMPTION] if c not in df.columns]
    if missing:
        raise SystemExit(f"Mangler kolonner i {path.name}: {missing}")
    for c in NUMERIC:
        if c in df.columns:
            s = df[c].str.strip()
            if s.str.contains(",", regex=False).any():  # dansk format: 1.234,5 -> 1234.5
                s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
            df[c] = pd.to_numeric(s, errors="coerce")
        else:
            df[c] = np.nan
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    report: list[str] = []
    df = df.copy()
    df["time_utc"] = pd.to_datetime(df["HourUTC"], utc=True)
    df["time_dk"] = df["time_utc"].dt.tz_convert("Europe/Copenhagen")
    df["omraade"] = df["PriceArea"].str.strip()
    df = df[df["omraade"].isin(["DK1", "DK2"])]

    # Dubletter
    dup = df.duplicated(["time_utc", "omraade"]).sum()
    report.append(f"Dubletter (time og område): {dup}")
    df = df.drop_duplicates(["time_utc", "omraade"], keep="last")

    # Manglende værdier: produktionskolonner kan være tomme for små kategorier
    for c in NUMERIC:
        n = int(df[c].isna().sum())
        if n:
            report.append(f"Manglende værdier i {c}: {n:,} (sat til 0)")
    if df[CONSUMPTION].isna().any():
        report.append("ADVARSEL: manglende forbrugsværdier. De timer udelades.")
        df = df[df[CONSUMPTION].notna()]
    df[NUMERIC] = df[NUMERIC].fillna(0.0)

    # Huller i tidsserien pr. område
    for area, g in df.groupby("omraade"):
        full = pd.date_range(g["time_utc"].min(), g["time_utc"].max(), freq="h")
        gaps = len(full.difference(pd.DatetimeIndex(g["time_utc"])))
        report.append(f"{area}: {len(g):,} timer fra {g['time_utc'].min():%Y-%m-%d %H:%M} UTC, huller: {gaps}")

    # Afledte kolonner
    out = pd.DataFrame({
        "time_utc": df["time_utc"],
        "time_dk": df["time_dk"],
        "omraade": df["omraade"],
        "vejraar": df["time_dk"].dt.year.astype(int),
        "dato": df["time_dk"].dt.tz_localize(None).dt.normalize(),
        "time_paa_doegn": df["time_dk"].dt.hour.astype(int),
        "havvind": df[OFFSHORE].sum(axis=1),
        "landvind": df[ONSHORE].sum(axis=1),
        "sol": df[SOLAR].sum(axis=1),
        "forbrug": df[CONSUMPTION],
        "nettoimport": df[EXCHANGE].sum(axis=1),
    })
    out["ve"] = out["havvind"] + out["landvind"] + out["sol"]
    out["residual"] = out["forbrug"] - out["ve"]
    out = out.sort_values(["omraade", "time_utc"]).reset_index(drop=True)

    # Timer pr. dansk kalenderår
    counts = out.groupby(["omraade", "vejraar"]).size().unstack(0)
    report.append("Timer pr. år og område (8.760, eller 8.784 i skudår):")
    report.extend("  " + line for line in counts.to_string().splitlines())
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=None, help="CSV-fil i data/raw (standard: den nyeste)")
    a = ap.parse_args()

    if a.input:
        path = Path(a.input)
    else:
        files = sorted(RAW.glob("*.csv"), key=lambda p: p.stat().st_mtime)
        if not files:
            raise SystemExit("Ingen CSV i data/raw. Kør først src/fetch_data.py eller læg filen der.")
        path = files[-1]

    print(f"Læser {path}")
    df, report = clean(read_raw(path))
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROC / "hourly_hist.parquet", index=False)

    yearly = (df.groupby(["omraade", "vejraar"])[["havvind", "landvind", "sol", "ve", "forbrug"]].sum() / 1e6).round(2)
    report.append("Årlige summer (TWh):")
    report.extend("  " + line for line in yearly.to_string().splitlines())
    deficit = df.assign(u=df["residual"] > 0).groupby(["omraade", "vejraar"])["u"].sum().unstack(0)
    report.append("Historiske underskudstimer (residualforbrug > 0):")
    report.extend("  " + line for line in deficit.to_string().splitlines())

    text = "\n".join(report)
    (PROC / "datacheck.txt").write_text(text, encoding="utf-8")
    meta = {
        "input": path.name,
        "syntetisk": "syntetisk" in path.name.lower(),
        "behandlet": dt.datetime.now().isoformat(timespec="seconds"),
        "rows": len(df),
    }
    (PROC / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(text)
    print(f"\nGemte {len(df):,} rækker i data/processed/hourly_hist.parquet")


if __name__ == "__main__":
    main()
