# Backend — FastAPI Model API

Serves Northern Gannet habitat-suitability probabilities from an XGBoost
presence/background classifier (`artifacts/classification_model.json`), using
features precomputed into `artifacts/feature_cube.zarr`. Nothing is fetched
from CMEMS or CMIP6 at runtime.

## Endpoints
- `GET /health` — status, UTC time, available `periods` and `months`.
- `GET /ready` — 200 once the model and cube are loaded, 503 otherwise.
- `GET /predict?period=present&month=7` — one entry per 0.25° ocean cell:

```json
{ "period": "present", "month": 7, "lat": [...], "lon": [...], "probability": [...] }
```

`month` must be 1–12 and `period` one of those listed by `/health` (422 otherwise).
Results are cached per (period, month).

## Feature cube
Built offline from the fixed inputs in `artifacts/` (not shipped in the image):

```bash
pip install -r requirements-dev.txt
python build_feature_cube.py [--report out_of_range.csv]
```

- Dims `(period, month, cell)`, one variable per feature in `data/feature_order.json` order.
- 0.25° grid from 3×3 block means of the 0.083° CMEMS fields (ocean cells only).
- Feature code (ocean filter, dist_to_coast_km, sst_anomaly) lives in `features.py`,
  copied unchanged from `notebooks/classification_model.ipynb`.
- `year_centered` = 25 (2018, last training year) for every period.
- The present period must lie within `data/feature_ranges.json` or the build fails
  without writing the cube; future periods are only reported.
- To add a future period, register its bias-corrected monthly file in `PERIODS`
  in `build_feature_cube.py` and rebuild. The frontend shows the period selector and
  compare mode automatically.

## Tests
```bash
python -m pytest
```

## Run Locally
```bash
uvicorn main:app --reload --port 8000
```

## Container
```bash
podman build -t gannet-api:0.2.0 .
podman run -p 8000:8000 --cpus 1 --memory 1g gannet-api:0.2.0
```
Only `main.py`, the model JSON and the feature cube go into the image
(see `.containerignore`). The server listens on `$PORT` (Cloud Run), default 8000.
