import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from utils.weatherlens_pages_data import load_data, score_data, classify, show_map

# ---------- Page setup ----------
st.set_page_config(page_title="WeatherLens | Baseline comparison", layout="wide")
st.title("Station versus regional anomaly detection")
st.caption("RQ2: How does the reference group change what gets flagged?")


# ---------- Sidebar filters ----------
variable = st.sidebar.selectbox("Weather variable", ["TMAX", "TMIN", "PRCP"])
region = st.sidebar.selectbox(
    "Climate region",
    ["All mapped regions"] + sorted(set(load_data().climate_region) - {"Unmapped"}),
)
tail = st.sidebar.slider("Tail threshold (%)", 1, 15, 5) / 100
minimum = st.sidebar.slider("Minimum reference observations", 1, 25, 1)


# ---------- Calculate reference percentiles ----------
scored_df = score_data(variable, minimum)
window = st.sidebar.date_input(
    "Display date range",
    value=(scored_df.date.min().date(), scored_df.date.max().date()),
    min_value=scored_df.date.min().date(),
    max_value=scored_df.date.max().date(),
)
if len(window) != 2:
    st.info("Select both a start date and an end date.")
    st.stop()


# ---------- Filter observations for display ----------
start, end = window
filtered_df = scored_df[
    scored_df.date.between(pd.Timestamp(start), pd.Timestamp(end))
    & scored_df.climate_region.ne("Unmapped")
]
if region != "All mapped regions":
    filtered_df = filtered_df[filtered_df.climate_region.eq(region)]
comparison_df = classify(filtered_df, variable, tail)
st.info(
    "Percentiles use the full available station-month or region-month reference, regardless of the display dates. Temperature flags the upper tail, matching the team’s preliminary TMAX method; precipitation flags the upper tail among wet days. These are within-2017 comparisons, not historical climate extremes."
)
st.caption(
    f"{len(comparison_df):,} comparable observations; {len(filtered_df) - len(comparison_df):,} excluded because a measurement or sufficiently large reference group is unavailable. Average-rank percentiles handle tied values. The default minimum of one matches the team script; increase it to inspect small-reference sensitivity. Regional references pool station-days, so station coverage can affect them."
)
if comparison_df.empty:
    st.warning("No comparable observations. Widen the dates or lower the minimum reference size.")
    st.stop()


# ---------- Classification counts and agreement ----------
order = ["Both flagged", "Station only", "Region only", "Neither flagged"]
counts = comparison_df.classification.value_counts().reindex(order, fill_value=0)
for col, label in zip(st.columns(4), order):
    col.metric(label, f"{counts[label]:,}")
union = int((comparison_df.station_anomaly | comparison_df.region_anomaly).sum())
col1, col2 = st.columns(2)
col1.metric("Classification agreement", f"{(~comparison_df.methods_disagree).mean():.1%}")
col2.metric(
    "Flagged-set overlap (Jaccard)",
    f"{counts['Both flagged'] / union:.1%}" if union else "N/A",
)
st.caption(
    "Agreement includes observations neither method flags. Jaccard compares only observations flagged by at least one method."
)


# ---------- Geographic disagreement map ----------
st.subheader("Where the methods disagree")
st.caption(
    "One circle per station across the selected dates. Size shows the fraction of comparable station-days classified differently; orange means station-only flags are more frequent, blue means region-only flags are more frequent."
)
station_summary = comparison_df.assign(
    station_only=comparison_df.classification.eq("Station only"),
    region_only=comparison_df.classification.eq("Region only"),
)
map_df = (
    station_summary.groupby(["station_id", "LAT", "LNG"])
    .agg(
        rate=("methods_disagree", "mean"),
        station_only=("station_only", "sum"),
        region_only=("region_only", "sum"),
        days=("date", "size"),
    )
    .reset_index()
)
map_df = map_df[map_df.rate.gt(0)].copy()
map_df["case_size"] = 20 + 180 * map_df.rate
map_df["map_color"] = np.where(map_df.station_only >= map_df.region_only, "#e76f51", "#277da1")
show_map(map_df, color="map_color")


# ---------- Compare station and region percentiles ----------
st.subheader("Percentile comparison")
sample_df = comparison_df.sample(min(4000, len(comparison_df)), random_state=42)
scatter_chart = (
    alt.Chart(sample_df)
    .mark_circle(size=30, opacity=0.45)
    .encode(
        x=alt.X(
            "station_percentile:Q",
            scale=alt.Scale(domain=[0, 1]),
            title="Station-month percentile",
        ),
        y=alt.Y(
            "region_percentile:Q",
            scale=alt.Scale(domain=[0, 1]),
            title="Region-month percentile",
        ),
        color=alt.Color("classification:N", sort=order),
        tooltip=[
            "station",
            "state",
            "date:T",
            variable + ":Q",
            "classification",
            "station_percentile:Q",
            "region_percentile:Q",
        ],
    )
)
diagonal_line = (
    alt.Chart(pd.DataFrame({"p": [0, 1]}))
    .mark_line(color="gray", strokeDash=[4, 4])
    .encode(x="p:Q", y="p:Q")
)
st.altair_chart(
    (scatter_chart + diagonal_line).properties(height=420).interactive(),
    use_container_width=True,
)
st.caption(
    f"Scatter displays a reproducible sample of {len(sample_df):,} observations. Metrics, maps and downloads use all comparable observations."
)


# ---------- Daily classification proportions ----------
st.subheader("Daily classification counts")
daily_counts = (
    comparison_df.groupby(["date", "classification"]).size().rename("observations").reset_index()
)
st.altair_chart(
    alt.Chart(daily_counts)
    .mark_area()
    .encode(
        x=alt.X("date:T", title="Date"),
        y=alt.Y(
            "observations:Q",
            stack="normalize",
            title="Share of comparable observations",
        ),
        color="classification:N",
        tooltip=["date:T", "classification", "observations:Q"],
    )
    .properties(height=280),
    use_container_width=True,
)


# ---------- Compare results across thresholds ----------
st.subheader("Threshold sensitivity")
sensitivity_results = []
for threshold in [0.01, 0.025, 0.05, 0.1, 0.15]:
    threshold_df = classify(filtered_df, variable, threshold)
    sensitivity_results.append(
        {
            "Tail threshold": threshold,
            "Station flagged": threshold_df.station_anomaly.mean(),
            "Region flagged": threshold_df.region_anomaly.mean(),
            "Disagreement": threshold_df.methods_disagree.mean(),
        }
    )
sensitivity = pd.DataFrame(sensitivity_results).melt(
    "Tail threshold", var_name="Measure", value_name="Share"
)
st.altair_chart(
    alt.Chart(sensitivity)
    .mark_line(point=True)
    .encode(
        x=alt.X("Tail threshold:Q", axis=alt.Axis(format=".0%")),
        y=alt.Y("Share:Q", axis=alt.Axis(format=".0%")),
        color="Measure:N",
        tooltip=[
            "Measure",
            alt.Tooltip("Tail threshold:Q", format=".1%"),
            alt.Tooltip("Share:Q", format=".1%"),
        ],
    )
    .properties(height=280),
    use_container_width=True,
)


# ---------- Data explorer and download ----------
with st.expander("Observations with the largest percentile differences"):
    st.dataframe(
        comparison_df.nlargest(100, "percentile_diff")[
            [
                "station",
                "state",
                "date",
                variable,
                "station_percentile",
                "region_percentile",
                "classification",
            ]
        ],
        hide_index=True,
    )
st.download_button(
    "Download all comparison results",
    comparison_df.to_csv(index=False),
    "baseline_comparison.csv",
    "text/csv",
)
