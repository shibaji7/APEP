"""
Read the solar radio flux table and print values for eclipse dates.

The source table is expected at data/fluxtable.txt with columns such as:
fluxdate, fluxtime, fluxjulian, fluxcarrington, fluxobsflux, fluxadjflux,
and fluxursi.
"""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FLUXTABLE = PROJECT_ROOT / "data" / "fluxtable.txt"

ECLIPSE_DATES = {
    "21 Aug 2017": "2017-08-21",
    "14 Oct 2023": "2023-10-14",
    "8 April 2024": "2024-04-08",
}


def load_fluxtable(path=FLUXTABLE):
    """Load fluxtable.txt into a cleaned pandas DataFrame."""
    df = pd.read_csv(path, sep=r"\s+", skiprows=[1], dtype={"fluxdate": str, "fluxtime": str})

    df["fluxdate"] = df["fluxdate"].str.zfill(8)
    df["fluxtime"] = df["fluxtime"].str.zfill(6)
    df["datetime_utc"] = pd.to_datetime(
        df["fluxdate"] + df["fluxtime"],
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )
    df["date"] = df["datetime_utc"].dt.date

    numeric_cols = [
        "fluxjulian",
        "fluxcarrington",
        "fluxobsflux",
        "fluxadjflux",
        "fluxursi",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def print_eclipse_flux_rows(df):
    """Print table rows matching the requested eclipse dates."""
    display_cols = [
        "datetime_utc",
        "fluxdate",
        "fluxtime",
        "fluxobsflux",
        "fluxadjflux",
        "fluxursi",
        "fluxjulian",
        "fluxcarrington",
    ]
    display_cols = [col for col in display_cols if col in df.columns]

    for label, date_text in ECLIPSE_DATES.items():
        target_date = pd.Timestamp(date_text).date()
        rows = df.loc[df["date"] == target_date, display_cols].copy()
        print(f"\n{label} ({date_text})")
        if rows.empty:
            print("  No rows found.")
            continue
        print(rows.to_string(index=False))


def main():
    df = load_fluxtable()
    print(f"Loaded {len(df)} rows from {FLUXTABLE}")
    print_eclipse_flux_rows(df)


if __name__ == "__main__":
    main()
