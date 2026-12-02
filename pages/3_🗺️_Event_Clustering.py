import altair as alt
import pandas as pd
import streamlit as st

from utils.data_loader import load_weather_data

st.set_page_config(page_title="RQ3: Event Clustering", layout="wide")
df = load_weather_data()

st.title("🗺️ RQ3: Anomaly Clusters & Major 2017 Events")
st.caption("Mapping spatial patterns of anomalies against historical major weather events.")

EVENTS = {
    "Custom Date Selection": None,
    "Pacific Northwest Heatwave (Aug 2017)": ("2017-08-01", "2017-08-05"),
    "Hurricane Harvey Period (Late Aug 2017)": ("2017-08-25", "2017-08-29"),
}

# ---------- Sidebar ----------
selected_preset = st.sidebar.selectbox("Preset 2017 Major Weather Events", list(EVENTS))
dates = sorted(df["date"].dt.date.unique())

if EVENTS[selected_preset] is None:
    selected_date = st.sidebar.select_slider(
        "Observation Date", options=dates, value=dates[len(dates) // 2]
    )
    filtered_df = df[df["date"].dt.date == selected_date]
else:
    start_str, end_str = EVENTS[selected_preset]
    filtered_df = df[df["date"].between(pd.Timestamp(start_str), pd.Timestamp(end_str))]
    st.info(f"Displaying event window: {start_str} to {end_str}")

METHODS = {
    "Station Anomalies": "station_anomaly",
    "Region Anomalies": "region_anomaly",
    "Disagreements Only": "methods_disagree",
}
detection_method = st.sidebar.radio("Map Filter Method", list(METHODS))
map_df = filtered_df[filtered_df[METHODS[detection_method]]].copy()

# ---------- Map ----------
st.subheader(f"Spatial Anomaly Map ({len(map_df):,} Flagged Points)")

map_df = map_df.dropna(subset=["latitude", "longitude"])  # st.map errors on NaN coordinates
map_df["case_size"] = 35  # fixed size; remove this line to size by temperature deviation

if map_df.empty:
    st.warning("No flagged points with valid coordinates for this selection.")
else:
    st.map(map_df, latitude="latitude", longitude="longitude", size="case_size")

# ---------- Regional breakdown ----------
st.subheader("Regional Breakout (Altair Bar Chart)")

if map_df.empty:
    st.info("Nothing to chart for this selection.")
else:
    counts = (
        map_df.groupby("climate_region", as_index=False)
        .size()
        .rename(columns={"size": "flagged_count"})
    )
    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X("climate_region:N", sort="-y", title="Climate Region"),
            y=alt.Y("flagged_count:Q", title="Flagged Anomaly Count"),
            color=alt.Color("climate_region:N", legend=None),
            tooltip=[
                alt.Tooltip("climate_region:N", title="Region"),
                alt.Tooltip("flagged_count:Q", title="Flagged"),
            ],
        )
        .properties(height=350)
    )
    st.altair_chart(chart, use_container_width=True)