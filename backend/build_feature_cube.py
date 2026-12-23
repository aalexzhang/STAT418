"""Build the precomputed feature cube served by the API.

Run offline from backend/:  python build_feature_cube.py [--report out.csv]

Output: artifacts/feature_cube.zarr with dims (period, month, cell), one
variable per model feature in data/feature_order.json order, on a 0.25 deg
ocean-only grid made by averaging 3x3 blocks of the 0.083 deg inputs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from features import build_coast_tree, dist_to_coast_km, ocean_filter, sst_anomaly

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"

PRESENT_FILE = ARTIFACTS / "cmems_present_monthly.nc"
STATIC_FILE = ARTIFACTS / "gannet_data_3.nc"
OUT_FILE = ARTIFACTS / "feature_cube.zarr"

# period name -> monthly file with sst, sal, ssh, mld on the CMEMS 0.083 deg grid.
# Future files come from build_cmip6_monthly.py; periods without a file are skipped.
FUTURE = {
    "2041-2060": ARTIFACTS / "cmip6_ssp585_2041_2060_monthly.nc",
    "2081-2100": ARTIFACTS / "cmip6_ssp585_2081_2100_monthly.nc",
}
PERIODS = {"present": PRESENT_FILE} | {k: v for k, v in FUTURE.items() if v.exists()}
PRESENT = "present"

COARSEN = 3          # 3 x 0.0833 deg = 0.25 deg
YEAR_CENTERED = 25   # 2018 - 1993, last training year; same for every period
ENV_VARS = ["sst", "sal", "ssh", "mld"]


def coarsen(da):
    """Average 3x3 blocks; land is NaN in the inputs, so only ocean cells count."""
    return da.coarsen(latitude=COARSEN, longitude=COARSEN, boundary="trim").mean(skipna=True)


def coarse_grid(ds_3):
    template = coarsen(ds_3["deptho"])
    lat = np.round(template.latitude.values.astype("float64"), 4)
    lon = np.round(template.longitude.values.astype("float64"), 4)
    lon_mesh, lat_mesh = np.meshgrid(lon, lat)
    return lat, lon, lat_mesh.ravel(), lon_mesh.ravel()


def check_ranges(cube, feature_ranges, strict):
    """Print every feature value outside the training min/max.

    Returns a DataFrame of the offending cells (empty if none).
    """
    rows = []
    for name in cube.attrs["feature_order"]:
        lo, hi = feature_ranges[name]["min"], feature_ranges[name]["max"]
        da = cube[name]
        bad = (da < lo) | (da > hi)
        if not bool(bad.any()):
            continue
        p_idx, m_idx, c_idx = np.nonzero(bad.values)
        vals = da.values[p_idx, m_idx, c_idx]
        print(f"  {name}: {len(vals)} values outside [{lo:.4g}, {hi:.4g}] "
              f"(observed {vals.min():.4g} .. {vals.max():.4g}, "
              f"{len(np.unique(c_idx))} distinct cells)")
        rows.append(pd.DataFrame({
            "feature": name,
            "period": cube.period.values[p_idx],
            "month": cube.month.values[m_idx],
            "cell": c_idx,
            "lat": cube.lat.values[c_idx],
            "lon": cube.lon.values[c_idx],
            "value": vals,
            "train_min": lo,
            "train_max": hi,
        }))
    report = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if report.empty:
        print("  all features within training ranges")
    elif not strict:
        print("  (report only for future periods)")
    return report


def build():
    feature_order = json.loads((DATA / "feature_order.json").read_text())

    ds_3 = xr.open_dataset(STATIC_FILE).squeeze("depth")
    _, _, all_lats, all_lons = coarse_grid(ds_3)
    ocean_idx = ocean_filter(ds_3, all_lats, all_lons)
    lats, lons = all_lats[ocean_idx], all_lons[ocean_idx]
    n_cells = len(lats)
    print(f"0.25 deg grid: {len(all_lats)} cells, {n_cells} ocean")

    bath = coarsen(ds_3["deptho"]).values.ravel()[ocean_idx]
    tree = build_coast_tree(ds_3)
    dist = dist_to_coast_km(tree, pd.DataFrame({"decimalLatitude": lats, "decimalLongitude": lons}))

    climatology = coarsen(xr.open_dataset(PRESENT_FILE)["sst"])
    climatology = climatology.assign_coords(
        latitude=np.round(climatology.latitude.values.astype("float64"), 4),
        longitude=np.round(climatology.longitude.values.astype("float64"), 4),
    )

    months = np.arange(1, 13)
    periods = list(PERIODS)
    shape = (len(periods), len(months), n_cells)
    # dtypes follow the training frame (see data/parity_sample.parquet)
    dtypes = {
        "decimalLatitude": "float64", "decimalLongitude": "float64",
        "month_sin": "float64", "month_cos": "float64", "year_centered": "int64",
        "sst": "float32", "mld": "float32", "bath": "float32", "sal": "float32",
        "ssh": "float32", "dist_to_coast_km": "float64", "sst_anomaly": "float32",
    }
    unknown = set(feature_order) - set(dtypes)
    if unknown:
        raise SystemExit(f"feature_order.json has features this script cannot build: {unknown}")
    arrays = {name: np.empty(shape, dtype=dtypes[name]) for name in feature_order}

    for p, period in enumerate(periods):
        with xr.open_dataset(PERIODS[period]) as src:
            fields = {v: coarsen(src[v]).values.reshape(len(months), -1)[:, ocean_idx] for v in ENV_VARS}
        for m, month in enumerate(months):
            values = {
                "decimalLatitude": lats,
                "decimalLongitude": lons,
                "month_sin": np.sin(2 * np.pi * month / 12),
                "month_cos": np.cos(2 * np.pi * month / 12),
                "year_centered": YEAR_CENTERED,
                "bath": bath,
                "dist_to_coast_km": dist,
                **{v: fields[v][m] for v in ENV_VARS},
            }
            if "sst_anomaly" in arrays:
                values["sst_anomaly"] = sst_anomaly(
                    fields["sst"][m], climatology, [month] * n_cells, lats, lons)
            for name in feature_order:  # only what the model was trained on
                arrays[name][p, m] = values[name]

    for name, arr in arrays.items():
        if np.issubdtype(arr.dtype, np.floating) and np.isnan(arr).any():
            raise SystemExit(f"{name} has NaNs on ocean cells")

    cube = xr.Dataset(
        {name: (("period", "month", "cell"), arrays[name]) for name in feature_order},
        coords={"period": periods, "month": months,
                "lat": ("cell", lats), "lon": ("cell", lons)},
        attrs={
            "feature_order": feature_order,
            "grid_step_deg": 0.25,
            "year_centered": YEAR_CENTERED,
            "sources": json.dumps({k: v.name for k, v in PERIODS.items()} | {"static": STATIC_FILE.name}),
        },
    )
    return cube


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write out-of-range cells to this CSV")
    args = parser.parse_args()

    cube = build()
    feature_ranges = json.loads((DATA / "feature_ranges.json").read_text())

    reports, failed = [], False
    for period in cube.period.values:
        strict = period == PRESENT
        print(f"Range check, period={period}:")
        report = check_ranges(cube.sel(period=[period]), feature_ranges, strict)
        reports.append(report)
        failed |= strict and not report.empty

    if args.report:
        pd.concat(reports, ignore_index=True).to_csv(args.report, index=False)
        print(f"Wrote out-of-range report to {args.report}")

    if failed:
        print("FAILED: present-period features fall outside the training ranges; cube not written.")
        sys.exit(1)

    cube.to_zarr(OUT_FILE, mode="w", consolidated=True, zarr_format=2)
    print(f"Wrote {OUT_FILE} ({len(cube.cell)} cells x {len(cube.month)} months x {len(cube.period)} periods)")


if __name__ == "__main__":
    main()
