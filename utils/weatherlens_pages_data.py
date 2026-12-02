from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
KEY = ['state', 'station', 'latitude', 'longitude']

@st.cache_data
def load_data():
    candidates = [base / d / 'weather.csv' for base in [ROOT.parent, ROOT] for d in ['dataset', 'data', 'datasets']]
    candidates += [ROOT / 'weather.csv']
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError('Place weather.csv in dataset/ or data/.')
    df = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'].astype(str), format='mixed', errors='coerce')
    df = df.dropna(subset=['date'])
    for col in ['TMAX', 'TMIN', 'PRCP', 'latitude', 'longitude']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    invalid = (df.TMIN.lt(-100) | df.TMAX.lt(-100) | df.TMIN.gt(140) | df.TMAX.gt(140) | df.TMIN.gt(df.TMAX))
    df.loc[invalid, ['TMIN', 'TMAX']] = np.nan
    df.loc[df.PRCP < 0, 'PRCP'] = np.nan
    df['state'] = df.state.str.strip().str.upper()
    paths = [base / d / 'state_climate_region.csv' for base in [ROOT.parent, ROOT] for d in ['dataset', 'data', 'datasets']]
    paths += [ROOT / 'state_climate_region.csv']
    lookup = next((p for p in paths if p.exists()), None)
    if lookup is None:
        raise FileNotFoundError('Place state_climate_region.csv alongside weather.csv.')
    mapping = pd.read_csv(lookup)
    if mapping.state.duplicated().any():
        raise ValueError('State mapping must contain one row per state.')
    df = df.drop(columns=['climate_region'], errors='ignore').merge(mapping, on='state', how='left', validate='many_to_one')
    df['climate_region'] = df.climate_region.fillna('Unmapped')
    df['station_id'] = df[KEY].astype(str).agg('|'.join, axis=1)
    df = df.drop_duplicates(['station_id', 'date'])
    df['month'] = df.date.dt.month
    df['LAT'], df['LNG'] = df.latitude, df.longitude
    return df

@st.cache_data
def score_data(variable, minimum=1):
    df = load_data().copy()
    # Wet-day distribution answers how unusual a positive daily rainfall amount is.
    valid = df[variable].notna()
    if variable == 'PRCP':
        valid &= df[variable] > 0
    ref = df[valid].copy()
    for label, keys in [('station', ['station', 'state', 'month']), ('region', ['climate_region', 'month'])]:
        group = ref.groupby(keys)[variable]
        n = group.transform('count')
        # Calculate percentile ranks within each reference group.
        df[label + '_percentile'] = group.rank(method='average', pct=True).where(n >= minimum)
        df[label + '_reference_n'] = n
    df.loc[df.climate_region == 'Unmapped', 'region_percentile'] = np.nan
    return df

def classify(df, variable, tail):
    df = df.copy()
    df = df.dropna(subset=['station_percentile', 'region_percentile'])
    for label in ['station', 'region']:
        p = df[label + '_percentile']
        df[label + '_anomaly'] = p.ge(1-tail)
    s, r = df.station_anomaly, df.region_anomaly
    df['classification'] = np.select([s & r, s & ~r, ~s & r], ['Both flagged', 'Station only', 'Region only'], default='Neither flagged')
    df['methods_disagree'] = s ^ r
    df['percentile_diff'] = (df.station_percentile - df.region_percentile).abs()
    return df

def show_map(df, size='case_size', color=None):
    mapped = df[df.LAT.between(-90,90) & df.LNG.between(-180,180)].dropna(subset=[size])
    if mapped.empty:
        st.info('No observations with valid coordinates for these filters.')
        return
    kwargs = dict(latitude='LAT', longitude='LNG', size=size)
    if color:
        kwargs['color'] = color
    st.map(mapped, **kwargs)
