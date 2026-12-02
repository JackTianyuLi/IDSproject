from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PERCENTILES_PATH = ROOT / "outputs" / "preliminary_percentiles.csv"
WEATHER_PATH = ROOT / "outputs" / "weather_cleaned.csv"  # was weather.csv


@st.cache_data
def load_weather_data() -> pd.DataFrame:
    # 1. Load preliminary percentiles dataset
    df = pd.read_csv(PERCENTILES_PATH, parse_dates=["date"])

    # 2. Attach station coordinates (percentiles file has none)
    if not WEATHER_PATH.exists():
        st.error(f"Metadata file not found at: {WEATHER_PATH}")
        st.stop()

    coords = (
        pd.read_csv(WEATHER_PATH, usecols=["station", "state", "latitude", "longitude"])
        .dropna(subset=["latitude", "longitude"])
        .drop_duplicates(subset=["station", "state"])  # a few stations report >1 coordinate; keep first
    )
    # Merge on station + state so same-named stations in different states don't collide
    df = df.merge(coords, on=["station", "state"], how="left", validate="many_to_one")

    # 3. Regional means and temperature deviations
    df["region_tmax_mean"] = df.groupby(["climate_region", "date"])["TMAX"].transform("mean")
    df["tmax_deviation"] = df["TMAX"] - df["region_tmax_mean"]
    df["tmax_abs_deviation"] = df["tmax_deviation"].abs()

    # 4. Baseline percentile gap
    df["percentile_diff"] = (df["station_percentile"] - df["region_percentile"]).abs()

    # 5. Marker size (meters) for st.map
    df["case_size"] = df["tmax_abs_deviation"] * 5 + 10

    return df