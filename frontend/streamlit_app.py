import streamlit as st
import requests
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os

# Base URL of the FastAPI service (a trailing /predict from older configs is tolerated)
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/").removesuffix("/predict")
PRESENT = "present"
# Fixed so that months and periods are comparable and small changes look small
DIFF_LIMIT = 0.4
# Months where clf_final's test AUC was below the model without ocean variables
LOW_CONFIDENCE_MONTHS = (4, 5, 6, 9, 10)
EXTENT = [-20, 13, 40, 65]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

st.set_page_config(page_title="Northern Gannet Habitat Suitability", layout="wide")
st.title("🐦 Northern Gannet Habitat Suitability")


@st.cache_data(ttl=300)
def fetch_periods():
    resp = requests.get(f"{API_URL}/health", timeout=10)
    resp.raise_for_status()
    return resp.json()["periods"]


@st.cache_data
def fetch_predictions(period: str, month: int):
    resp = requests.get(f"{API_URL}/predict", params={"period": period, "month": month}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def to_grid(data):
    """Pivot per-cell predictions onto the regular 0.25 deg lat/lon grid (NaN = land)."""
    lat = np.asarray(data["lat"])
    lon = np.asarray(data["lon"])
    lat_axis, lat_idx = np.unique(lat, return_inverse=True)
    lon_axis, lon_idx = np.unique(lon, return_inverse=True)
    grid = np.full((len(lat_axis), len(lon_axis)), np.nan)
    grid[lat_idx, lon_idx] = data["probability"]
    return lat_axis, lon_axis, grid


def plot_on_ax(ax, lat_axis, lon_axis, grid, title, cmap="YlOrRd",
               vmin=0, vmax=1, label="Habitat suitability (probability)", extend="neither"):
    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="aliceblue", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, linestyle=":", zorder=2)
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())

    mesh = ax.pcolormesh(
        lon_axis, lat_axis, np.ma.masked_invalid(grid),
        cmap=cmap,
        alpha=0.8,
        vmin=vmin, vmax=vmax,
        transform=ccrs.PlateCarree(),
        zorder=1,
        shading="auto",
    )
    plt.colorbar(mesh, ax=ax, label=label, shrink=0.7, extend=extend)
    ax.set_title(title)


try:
    periods = fetch_periods()
except requests.exceptions.RequestException:
    st.error(f"Cannot reach API at `{API_URL}`. Is FastAPI running?")
    st.stop()

future_periods = [p for p in periods if p != PRESENT]

col1, col2 = st.columns([1, 4])

with col1:
    month = st.slider("Month", min_value=1, max_value=12, value=7)
    st.caption(f"Month: {MONTH_NAMES[month-1]}")

    # Period selector and compare mode only exist once a future period is in the cube
    compare_mode = False
    period = PRESENT
    if future_periods:
        compare_mode = st.toggle("Compare present vs. future")
        if compare_mode:
            period = st.selectbox("Future period", future_periods)
        else:
            period = st.selectbox("Period", periods, index=periods.index(PRESENT))
    else:
        st.caption("Present-day climate. Future periods appear once CMIP6 projections are added.")

    if period != PRESENT and month in LOW_CONFIDENCE_MONTHS:
        st.warning("In this month, ocean conditions did not improve predictions in testing, "
                   "so the projected change is low confidence.")

with col2:
    try:
        if compare_mode:
            lat_axis, lon_axis, present = to_grid(fetch_predictions(PRESENT, month))
            _, _, future = to_grid(fetch_predictions(period, month))
            diff = future - present

            fig, axes = plt.subplots(
                1, 3, figsize=(21, 6),
                subplot_kw={"projection": ccrs.PlateCarree()}
            )
            plot_on_ax(axes[0], lat_axis, lon_axis, present, f"Present — {MONTH_NAMES[month-1]}")
            plot_on_ax(axes[1], lat_axis, lon_axis, future, f"{period} — {MONTH_NAMES[month-1]}")
            plot_on_ax(axes[2], lat_axis, lon_axis, diff, f"{period} minus present",
                       cmap="RdBu_r", vmin=-DIFF_LIMIT, vmax=DIFF_LIMIT, label="Change in suitability",
                       extend="both")

        else:
            lat_axis, lon_axis, grid = to_grid(fetch_predictions(period, month))

            fig, ax = plt.subplots(
                figsize=(12, 9),
                subplot_kw={"projection": ccrs.PlateCarree()}
            )
            plot_on_ax(ax, lat_axis, lon_axis, grid, f"{period.capitalize()} — {MONTH_NAMES[month-1]}")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if compare_mode:
            st.caption(f"Average change {np.nanmean(diff):+.3f}; largest gain {np.nanmax(diff):+.2f}, "
                       f"largest loss {np.nanmin(diff):+.2f}.")
        if period != PRESENT:
            st.caption(
                "Future climate: SSP5-8.5 (high emissions) from one climate model, UKESM1-0-LL, "
                "added as a change to observed present-day conditions. Depth and distance to coast "
                "are held fixed, so differences come only from temperature, salinity, sea level "
                "and mixed layer depth. The model has moderate skill, so treat changes as "
                "indicative.")

    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")
