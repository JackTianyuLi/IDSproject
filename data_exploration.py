from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

weather = pd.read_csv(DATASET / "weather.csv")
regions = pd.read_csv(DATASET / "state_climate_region.csv")

weather["date"] = pd.to_datetime(
    weather["date"].astype(str),
    format="%Y%m%d",
    errors="coerce"
)

print("\n=== Dataset Overview ===")
print("Total observations:", len(weather))
print("Total columns:", len(weather.columns))
print("Unique stations:", weather[["station", "state"]].drop_duplicates().shape[0])
print("Date range:", weather["date"].min(), "to", weather["date"].max())

print("\n=== Missing Values ===")
missing = pd.DataFrame({
    "Missing Count": weather.isna().sum(),
    "Missing Percentage": weather.isna().mean() * 100
})
print(missing.round(2))

print("\n=== Weather Statistics ===")
print(weather[["TMIN", "TMAX", "PRCP", "SNOW", "AWND"]].describe())

print("\n=== Climate Region Mapping ===")
weather = weather.merge(
    regions,
    on="state",
    how="left",
    validate="many_to_one"
)

print("Mapped observations:", weather["climate_region"].notna().sum())
print("Unmapped observations:", weather["climate_region"].isna().sum())

print("\n=== Observations by Climate Region ===")
print(weather["climate_region"].value_counts(dropna=False))

print("\n=== Duplicate Station-Date Records ===")
duplicates = weather.duplicated(
    subset=["station", "state", "date"]
).sum()
print("Duplicate records:", duplicates)

print("\nData exploration completed.")





# ============================================================
# Step 2: Data Cleaning and Visualization
# ============================================================

FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"

FIGURES.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

# 1. Save missing value statistics
missing.round(2).to_csv(OUTPUTS / "missing_values.csv")

plt.figure(figsize=(10, 5))
missing["Missing Percentage"].sort_values(ascending=False).plot(
    kind="bar", color="steelblue"
)
plt.title("Missing Values by Variable")
plt.xlabel("Variable")
plt.ylabel("Missing Percentage (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(FIGURES / "missing_values.png", dpi=300)
plt.close()


# 2. Data quality checks
weather["invalid_temperature"] = (
    (weather["TMIN"] < -100) |
    (weather["TMAX"] < -100) |
    (weather["TMIN"] > 140) |
    (weather["TMAX"] > 140) |
    (weather["TMIN"] > weather["TMAX"])
)

weather["invalid_precipitation"] = weather["PRCP"] < 0

quality_summary = pd.DataFrame({
    "Check": [
        "Invalid temperature",
        "Invalid precipitation",
        "Unmapped climate region",
        "Missing TMIN",
        "Missing TMAX",
        "Missing PRCP"
    ],
    "Count": [
        weather["invalid_temperature"].sum(),
        weather["invalid_precipitation"].sum(),
        weather["climate_region"].isna().sum(),
        weather["TMIN"].isna().sum(),
        weather["TMAX"].isna().sum(),
        weather["PRCP"].isna().sum()
    ]
})

quality_summary.to_csv(
    OUTPUTS / "quality_flags_summary.csv", index=False
)

# Preserve original weather data; clean only the working copy
cleaned = weather.copy()

cleaned.loc[
    cleaned["invalid_temperature"], ["TMIN", "TMAX"]
] = np.nan

cleaned.loc[
    cleaned["invalid_precipitation"], "PRCP"
] = np.nan

cleaned["TMEAN_EST"] = (
    cleaned["TMIN"] + cleaned["TMAX"]
) / 2

cleaned["month"] = cleaned["date"].dt.month

cleaned.to_csv(
    OUTPUTS / "weather_cleaned.csv", index=False
)


# 3. Temperature distribution
plt.figure(figsize=(10, 5))

plt.hist(
    cleaned["TMIN"].dropna(),
    bins=60,
    alpha=0.6,
    label="Minimum Temperature"
)

plt.hist(
    cleaned["TMAX"].dropna(),
    bins=60,
    alpha=0.6,
    label="Maximum Temperature"
)

plt.title("Temperature Distribution (2017)")
plt.xlabel("Temperature (F)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()
plt.savefig(
    FIGURES / "temperature_distribution.png", dpi=300
)
plt.close()


# 4. Precipitation distribution
plt.figure(figsize=(10, 5))

precipitation = cleaned.loc[
    cleaned["PRCP"] > 0, "PRCP"
].dropna()

plt.hist(precipitation, bins=60, color="royalblue")
plt.title("Positive Daily Precipitation Distribution (2017)")
plt.xlabel("Precipitation (inches)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(
    FIGURES / "precipitation_distribution.png", dpi=300
)
plt.close()


# 5. Climate region coverage
region_counts = (
    cleaned["climate_region"]
    .fillna("Unmapped")
    .value_counts()
)

region_counts.to_csv(
    OUTPUTS / "climate_region_coverage.csv",
    header=["observations"]
)

plt.figure(figsize=(11, 6))
region_counts.sort_values().plot(
    kind="barh", color="seagreen"
)
plt.title("Observations by Climate Region")
plt.xlabel("Number of Observations")
plt.ylabel("Climate Region")
plt.tight_layout()
plt.savefig(
    FIGURES / "climate_region_coverage.png", dpi=300
)
plt.close()


# 6. Weather station locations
stations = cleaned[
    ["station", "state", "latitude", "longitude"]
].drop_duplicates()

plt.figure(figsize=(11, 6))
plt.scatter(
    stations["longitude"],
    stations["latitude"],
    s=5,
    alpha=0.5
)
plt.title("Weather Station Locations")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.tight_layout()
plt.savefig(
    FIGURES / "station_locations.png", dpi=300
)
plt.close()


# 7. Daily observation coverage
daily_counts = cleaned.groupby("date").size()

plt.figure(figsize=(12, 5))
daily_counts.plot(color="darkorange")
plt.title("Daily Observation Coverage (2017)")
plt.xlabel("Date")
plt.ylabel("Number of Observations")
plt.tight_layout()
plt.savefig(
    FIGURES / "daily_coverage.png", dpi=300
)
plt.close()


# 8. Preliminary station-level and region-level percentile scores
# Percentiles are calculated within each month to reduce seasonality bias.

analysis = cleaned.dropna(
    subset=["date", "TMAX", "climate_region"]
).copy()

analysis["station_percentile"] = analysis.groupby(
    ["station", "state", "month"]
)["TMAX"].rank(pct=True)

analysis["region_percentile"] = analysis.groupby(
    ["climate_region", "month"]
)["TMAX"].rank(pct=True)

analysis["station_anomaly"] = (
    analysis["station_percentile"] >= 0.95
)

analysis["region_anomaly"] = (
    analysis["region_percentile"] >= 0.95
)

analysis["methods_disagree"] = (
    analysis["station_anomaly"] != analysis["region_anomaly"]
)

analysis[
    [
        "station", "state", "date", "climate_region",
        "TMAX", "station_percentile", "region_percentile",
        "station_anomaly", "region_anomaly", "methods_disagree"
    ]
].to_csv(
    OUTPUTS / "preliminary_percentiles.csv",
    index=False
)

print("\n=== Step 2 Analysis Summary ===")
print("Invalid temperature records:",
      int(weather["invalid_temperature"].sum()))
print("Invalid precipitation records:",
      int(weather["invalid_precipitation"].sum()))
print("Analyzed observations:", len(analysis))
print("Station-level anomalies:",
      int(analysis["station_anomaly"].sum()))
print("Region-level anomalies:",
      int(analysis["region_anomaly"].sum()))
print("Method disagreements:",
      int(analysis["methods_disagree"].sum()))

print("\nAll figures saved to:", FIGURES)
print("All CSV outputs saved to:", OUTPUTS)
print("Step 2 data analysis completed.")

