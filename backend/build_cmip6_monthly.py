"""Download CMIP6 and write the bias-corrected monthly files the feature cube needs.

Run offline from backend/, before build_feature_cube.py:

    python build_cmip6_monthly.py --baseline 1993 2018

--baseline must be the years averaged in artifacts/cmems_present_monthly.nc.
The change is measured from those same years, so a mismatch shifts every map.

Method, per variable, calendar month and grid cell:
    sst, sal, ssh:  future = CMEMS present + (CMIP6 future mean - CMIP6 baseline mean)
    mld:            future = CMEMS present * (CMIP6 future mean / CMIP6 baseline mean)
Mixed layer depth is a ratio because CMIP6 winter mixed layers can be far deeper
than CMEMS ones, so subtracting metres would give impossible (negative) depths.

Input : artifacts/cmems_present_monthly.nc (sst, sal, ssh, mld; 0.083 deg)
Output: artifacts/cmip6_ssp585_<period>_monthly.nc, one per period, same layout
Cache : artifacts/cmip6_ukesm_means_<baseline>.nc, so reruns skip the download

CMIP6 'historical' ends in 2014; later baseline years come from ssp585.
"""
import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
PRESENT_FILE = ARTIFACTS / "cmems_present_monthly.nc"

BUCKET = "gs://cmip6/CMIP6"
ACTIVITY = {"historical": "CMIP", "ssp585": "ScenarioMIP"}
MODEL = "MOHC/UKESM1-0-LL/{exp}/r1i1p1f2/Omon/{var}/gn"
VARS = {"tos": "sst", "sos": "sal", "zos": "ssh", "mlotst": "mld"}
PERIODS = {"2041-2060": (2041, 2060), "2081-2100": (2081, 2100)}
LAST_HISTORICAL_YEAR = 2014
MLD_RATIO_MAX = 3.0  # cap on mixed layer deepening, where the CMIP6 baseline is near zero
PAD = 5.0  # degrees of CMIP6 kept around the domain, so no target cell sits on an edge


def open_store(root, exp, var):
    """Open the newest published version of one CMIP6 variable."""
    import fsspec

    opts = {"token": "anon"} if root.startswith("gs://") else {}
    fs, path = fsspec.core.url_to_fs(
        f"{root}/{ACTIVITY[exp]}/{MODEL.format(exp=exp, var=var)}", **opts)
    versions = sorted(p.rstrip("/") for p in fs.ls(path, detail=False))
    versions = [v for v in versions if v.rsplit("/", 1)[-1].startswith("v")]
    if not versions:
        raise SystemExit(f"no CMIP6 store found under {path}")
    return xr.open_zarr(fs.get_mapper(versions[-1]), consolidated=True, chunks=None)


def select_years(ds, var, start, end):
    """Load one variable for whole years start..end; fail if any month is missing."""
    years = ds.time.dt.year.values
    idx = np.nonzero((years >= start) & (years <= end))[0]
    expected = 12 * (end - start + 1)
    if len(idx) != expected:
        raise SystemExit(f"{var} {start}-{end}: {len(idx)} months found, expected {expected}")
    return ds[var].isel(time=slice(idx[0], idx[-1] + 1)).load()


def monthly_mean(parts):
    """Mean field per calendar month over all the given pieces, as (month, points)."""
    vals = np.concatenate([p.values for p in parts]).astype("float64")
    months = np.concatenate([p.time.dt.month.values for p in parts])
    return np.stack([vals[months == m].mean(axis=0).ravel() for m in range(1, 13)])


def coord(ds, *names):
    return next(ds[n].values for n in names if n in ds.variables)


def fetch_means(root, baseline, domain):
    """CMIP6 monthly means near the domain, on the model's own (curvilinear) grid."""
    lat0, lat1, lon0, lon1 = domain
    out = {}
    for var in VARS:
        print(f"{var}: downloading", flush=True)
        ssp = open_store(root, "ssp585", var)
        parts = []
        if baseline[0] <= LAST_HISTORICAL_YEAR:
            hist = open_store(root, "historical", var)
            parts.append(select_years(hist, var, baseline[0], min(baseline[1], LAST_HISTORICAL_YEAR)))
        if baseline[1] > LAST_HISTORICAL_YEAR:
            parts.append(select_years(ssp, var, max(baseline[0], LAST_HISTORICAL_YEAR + 1), baseline[1]))
        windows = {"baseline": monthly_mean(parts)}
        for name, (start, end) in PERIODS.items():
            windows[name] = monthly_mean([select_years(ssp, var, start, end)])

        lat = coord(ssp, "latitude", "lat", "nav_lat").ravel()
        lon = (coord(ssp, "longitude", "lon", "nav_lon").ravel() + 180) % 360 - 180
        keep = ((lat > lat0 - PAD) & (lat < lat1 + PAD) & (lon > lon0 - PAD) & (lon < lon1 + PAD)
                & np.isfinite(windows["baseline"][0]))
        out[var] = xr.DataArray(
            np.stack([w[:, keep] for w in windows.values()]),
            dims=("window", "month", f"point_{var}"),
            coords={"window": list(windows), "month": np.arange(1, 13),
                    f"lat_{var}": (f"point_{var}", lat[keep]),
                    f"lon_{var}": (f"point_{var}", lon[keep])},
        )
    return xr.Dataset(out, attrs={"source": f"{MODEL.format(exp='historical+ssp585', var='*')}"})


def regrid(points, values, lat, lon):
    """Interpolate (n_points, 12) onto the regular grid -> (12, lat, lon)."""
    lon_mesh, lat_mesh = np.meshgrid(lon, lat)
    target = np.column_stack([lat_mesh.ravel(), lon_mesh.ravel()])
    res = LinearNDInterpolator(points, values)(target)
    gaps = np.isnan(res[:, 0])
    if gaps.any():
        res[gaps] = NearestNDInterpolator(points, values)(target[gaps])
        print(f"    {gaps.mean():.1%} of grid filled from the nearest CMIP6 cell")
    return res.T.reshape(12, len(lat), len(lon))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=int, nargs=2, required=True, metavar=("START", "END"),
                        help="years averaged in cmems_present_monthly.nc")
    parser.add_argument("--root", default=BUCKET, help="CMIP6 archive root (tests use a local copy)")
    args = parser.parse_args()
    if args.baseline[0] > args.baseline[1]:
        parser.error("--baseline START must not be after END")

    with xr.open_dataset(PRESENT_FILE) as src:
        present = src[list(VARS.values())].transpose("month", "latitude", "longitude").load()
    lat, lon = present.latitude.values.astype("float64"), present.longitude.values.astype("float64")

    cache = ARTIFACTS / f"cmip6_ukesm_means_{args.baseline[0]}_{args.baseline[1]}.nc"
    if cache.exists():
        print(f"Using cached CMIP6 means: {cache.name}")
        means = xr.open_dataset(cache).load()
    else:
        means = fetch_means(args.root, args.baseline, (lat.min(), lat.max(), lon.min(), lon.max()))
        means.to_netcdf(cache)

    for period in PERIODS:
        print(f"\n{period} minus {args.baseline[0]}-{args.baseline[1]}")
        out = present.copy(deep=True)
        for var, name in VARS.items():
            da = means[var]
            points = np.column_stack([da[f"lat_{var}"].values, da[f"lon_{var}"].values])
            base = regrid(points, da.sel(window="baseline").values.T, lat, lon)
            later = regrid(points, da.sel(window=period).values.T, lat, lon)
            now = present[name].values
            ocean = np.isfinite(now)
            if name == "mld":
                ratio = later / np.maximum(base, 1.0)
                capped = (ratio > MLD_RATIO_MAX)[ocean].mean()
                floor = float(np.nanmin(now))
                future = now * np.minimum(ratio, MLD_RATIO_MAX)
                low = ocean & (future < floor)
                future[low] = floor
                print(f"  mld: median ratio {np.median(ratio[ocean]):.2f}; {capped:.1%} capped at "
                      f"x{MLD_RATIO_MAX:g}; {low.sum() / ocean.sum():.1%} raised to {floor:.1f} m")
            else:
                future = now + (later - base)
            change = future - now
            print(f"  {name}: mean change {change[ocean].mean():+.3f} "
                  f"(range {change[ocean].min():+.3f} .. {change[ocean].max():+.3f})")
            for label, idx in (("Jan", 0), ("Jun", 5)):
                o = ocean[idx]
                print(f"      {label}: CMEMS present {now[idx][o].mean():8.2f} | CMIP6 baseline "
                      f"{base[idx][o].mean():8.2f} | applied change {change[idx][o].mean():+.2f}")
            out[name] = (present[name].dims, future.astype("float32"))
        out.attrs = {
            "scenario": "ssp585", "model": "UKESM1-0-LL r1i1p1f2", "period": period,
            "baseline": f"{args.baseline[0]}-{args.baseline[1]}",
            "method": "per calendar month; additive CMIP6 change for sst, sal, ssh; ratio for mld",
        }
        path = ARTIFACTS / f"cmip6_ssp585_{period.replace('-', '_')}_monthly.nc"
        out.to_netcdf(path)
        print(f"  wrote {path.name}")


if __name__ == "__main__":
    main()