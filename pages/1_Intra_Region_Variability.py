import altair as alt
import pandas as pd
import streamlit as st
from utils.weatherlens_pages_data import load_data, show_map

# ---------- Page setup ----------
st.set_page_config(page_title="WeatherLens | Regional variability", layout="wide")
st.title("Weather variability within climate regions")
st.caption("RQ1: How different can stations in the same climate region be?")


# ---------- Load weather observations ----------
weather_df = load_data()


# ---------- Sidebar filters ----------
region = st.sidebar.selectbox(
    "Climate region", sorted(set(weather_df.climate_region) - {"Unmapped"})
)
variable = st.sidebar.selectbox("Weather variable", ["TMAX", "TMIN", "PRCP"])
unit = "inches" if variable == "PRCP" else "°F"


# ---------- Filter the selected region and day ----------
region_df = weather_df[weather_df.climate_region.eq(region)].copy()
dates = sorted(region_df.date.dt.date.unique())
date = st.sidebar.select_slider("Observation date", options=dates, value=dates[len(dates) // 2])
daily_df = region_df[region_df.date.dt.date.eq(date)].dropna(subset=[variable]).copy()
st.info(
    f"Coverage: {weather_df.date.min():%b %d}–{weather_df.date.max():%b %d, %Y}. These observations describe part of 2017, not long-term climate normals."
)
if daily_df.empty:
    st.warning("No valid measurements on this date. Choose another date.")
    st.stop()


# ---------- Calculate daily summaries and map markers ----------
regional_mean = daily_df[variable].mean()
daily_df["deviation"] = daily_df[variable] - regional_mean
daily_df["case_size"] = 30 + 170 * daily_df.deviation.abs() / max(
    daily_df.deviation.abs().max(), 0.001
)
daily_df["map_color"] = daily_df.deviation.ge(0).map({True: "#e76f51", False: "#277da1"})


# ---------- Summary metrics ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Reporting stations", daily_df.station_id.nunique())
col2.metric(f"Mean ({unit})", f"{regional_mean:.2f}")
col3.metric(f"Range ({unit})", f"{daily_df[variable].max() - daily_df[variable].min():.2f}")
col4.metric(f"Standard deviation ({unit})", f"{daily_df[variable].std():.2f}")


# ---------- Station map ----------
st.subheader(f"Station map · {region} · {date}")
st.caption(
    "Orange: at or above the daily regional mean. Blue: below. Larger circles indicate greater absolute deviation; size is scaled within this view."
)
show_map(daily_df, color="map_color")


# ---------- Monthly station distributions ----------
st.subheader("Monthly distribution of station means")
st.caption(
    "Each point is one station’s monthly mean. This gives each reporting station equal weight; a station must have at least 15 valid days in the month. September is partial."
)
monthly_df = (
    region_df.groupby(["station_id", "station", "state", "month"])[variable]
    .agg(value="mean", days="count")
    .reset_index()
)
monthly_df = monthly_df[monthly_df.days.ge(15)]
box_chart = (
    alt.Chart(monthly_df)
    .mark_boxplot(extent=1.5)
    .encode(
        x=alt.X("month:O", title="Month (2017)"),
        y=alt.Y(
            "value:Q",
            title=f"Monthly mean {variable} ({unit})",
            scale=alt.Scale(zero=False),
        ),
    )
)
st.altair_chart(box_chart.properties(height=320), use_container_width=True)


# ---------- Compare station deviations ----------
st.subheader("Largest station deviations on the selected day")
limit = st.slider("Number of stations to show", 5, 50, 20)
station_deviations = daily_df.loc[daily_df.deviation.abs().nlargest(limit).index].copy()
station_deviations["label"] = (
    station_deviations.station
    + " ("
    + station_deviations.state
    + ") · "
    + station_deviations.latitude.round(3).astype(str)
)
deviation_chart = (
    alt.Chart(station_deviations)
    .mark_bar()
    .encode(
        y=alt.Y("label:N", sort="-x", title="Station"),
        x=alt.X("deviation:Q", title=f"Difference from daily regional mean ({unit})"),
        color=alt.Color(
            "deviation:Q", scale=alt.Scale(scheme="redblue", reverse=True, domainMid=0)
        ),
        tooltip=[
            "station",
            "state",
            alt.Tooltip(variable + ":Q", format=".2f"),
            alt.Tooltip("deviation:Q", format=".2f"),
        ],
    )
)
st.altair_chart(
    deviation_chart.properties(height=max(250, len(station_deviations) * 19)),
    use_container_width=True,
)


# ---------- Data explorer and download ----------
with st.expander("Measurements and interpretation"):
    st.write(
        "Daily means use one valid observation per station. Geographic variation, elevation and local conditions can contribute to differences; these charts do not establish their causes. Missing measurements are excluded, not replaced with zero. Unmapped locations are excluded from regional comparisons."
    )
    st.dataframe(
        daily_df[["station", "state", "date", variable, "deviation", "latitude", "longitude"]],
        hide_index=True,
    )
st.download_button(
    "Download selected daily observations",
    daily_df.to_csv(index=False),
    "regional_observations.csv",
    "text/csv",
)
