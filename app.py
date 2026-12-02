import streamlit as st
from utils.data_loader import load_weather_data

st.set_page_config(
    page_title="WeatherLens",
    page_icon="🌦️",
    layout="wide"
)

df = load_weather_data()

st.title("🌦️ WeatherLens")
st.caption("Context-Aware Detection and Exploration of Unusual U.S. Weather")

st.markdown("""
Welcome to **WeatherLens**. This platform analyzes 2017 U.S. weather anomalies by evaluating 
differences between station-level and region-level reference baselines. Use the sidebar menu to navigate across research modules.
""")

st.subheader("Dataset Overview (2017)")
c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Stations", len(df["station"].unique()))
c2.metric("Climate Regions", len(df["climate_region"].dropna().unique()))
c3.metric("Station Anomalies", int(df["station_anomaly"].sum()))
c4.metric("Region Anomalies", int(df["region_anomaly"].sum()))

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🌡️ RQ1: Intra-Region Variance")
    st.write("Examine temperature heterogeneity within U.S. climate regions using Altair and native maps.")
    st.info("Navigate to Page 1 in the sidebar")

with col2:
    st.markdown("### ⚖️ RQ2: Baseline Comparison")
    st.write("Compare station-level vs. region-level percentile distributions and classification agreement.")
    st.info("Navigate to Page 2 in the sidebar")

with col3:
    st.markdown("### 🗺️ RQ3: Event Clustering")
    st.write("Identify spatiotemporal clusters of anomalies and align them with major 2017 weather events.")
    st.info("Navigate to Page 3 in the sidebar")
