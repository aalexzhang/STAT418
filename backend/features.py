"""Feature code extracted from notebooks/classification_model.ipynb.

Each function body is the notebook cell code, unchanged except that the
notebook's globals (ds_3, df_model, climatology, ...) became parameters.
Do not edit the logic here without re-validating against the training data.
"""
import numpy as np
import xarray as xr
from sklearn.neighbors import BallTree


def ocean_filter(ds_3, grid_lats, grid_lons):
    """Notebook cell 31, STEP 1: boolean index of ocean-only grid points.

    ds_3 must already be squeezed on "depth" (notebook cell 11).
    """
    grid_lat_da = xr.DataArray(grid_lats, dims="obs")
    grid_lon_da = xr.DataArray(grid_lons, dims="obs")
    grid_mask_vals = ds_3["mask"].sel(latitude=grid_lat_da, longitude=grid_lon_da, method="nearest").values

    ocean_idx = (~np.isnan(grid_mask_vals)) & (grid_mask_vals == 1)
    return ocean_idx


def build_coast_tree(ds_3):
    """Notebook cell 20, steps 1-2: BallTree over land cells of the mask."""
    # 1. Extract coastline points from your mask (land/ocean boundary)
    mask_2d = ds_3["mask"]
    lat_vals = mask_2d.latitude.values
    lon_vals = mask_2d.longitude.values

    # find ocean cells adjacent to land (i.e. coastline ocean cells)
    # simplest approximation: use all land cells as "coast" reference points
    lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
    land_mask = (mask_2d.values == 0)  # land cells

    coast_lats = lat_grid[land_mask]
    coast_lons = lon_grid[land_mask]

    # 2. Build BallTree with haversine metric (requires radians)
    coast_coords_rad = np.radians(np.column_stack([coast_lats, coast_lons]))
    tree = BallTree(coast_coords_rad, metric='haversine')
    return tree


def dist_to_coast_km(tree, df_model):
    """Notebook cell 20, step 3: km to the nearest land cell.

    df_model needs decimalLatitude and decimalLongitude columns.
    """
    # 3. Query nearest coast point for each occurrence
    occ_coords_rad = np.radians(df_model[['decimalLatitude', 'decimalLongitude']].values)
    dist_rad, _ = tree.query(occ_coords_rad, k=1)

    # convert radians to km (Earth radius ~6371 km)
    return dist_rad.flatten() * 6371.0


def monthly_climatology(thetao):
    """Notebook cell 21: mean SST per grid cell per month, across all years."""
    # climatology: mean SST per grid cell per month, across all years
    climatology = thetao.groupby('time.month').mean('time')  # adjust var/dim names to your dataset
    return climatology


def sst_anomaly(sst, climatology, months, lats, lons):
    """Notebook cell 21: SST minus the climatological mean at lat/lon/month."""
    occ_month = xr.DataArray(
        months,
        dims="obs"
    )

    occ_lat = xr.DataArray(
        lats,
        dims="obs"
    )

    occ_lon = xr.DataArray(
        lons,
        dims="obs"
    )

    # for each occurrence, get the climatological mean for its lat/lon/month, then compute anomaly
    clim_at_point = climatology.sel(month=occ_month, latitude=occ_lat, longitude=occ_lon, method='nearest')
    return sst - clim_at_point.values
