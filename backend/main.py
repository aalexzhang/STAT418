import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE / "artifacts" / "classification_model.json"))
CUBE_PATH = Path(os.getenv("CUBE_PATH", BASE / "artifacts" / "feature_cube.zarr"))

state = {}


def load_model(path=MODEL_PATH):
    clf = xgb.XGBClassifier()
    clf.load_model(path)
    return clf


def load_cube(path=CUBE_PATH):
    # chunks=None reads plain numpy arrays (no dask); the cube is small
    return xr.open_zarr(path, chunks=None, consolidated=True).load()


def predict_proba(clf, X: pd.DataFrame) -> np.ndarray:
    """Presence probability, with columns in the model's training order."""
    return clf.predict_proba(X[clf.get_booster().feature_names])[:, 1]


@asynccontextmanager
async def lifespan(app: FastAPI):
    clf = load_model()
    cube = load_cube()
    if list(cube.attrs["feature_order"]) != list(clf.get_booster().feature_names):
        raise RuntimeError("feature cube order does not match the model's feature names")
    state.update(
        clf=clf,
        cube=cube,
        periods=[str(p) for p in cube.period.values],
        lat=cube.lat.values.tolist(),
        lon=cube.lon.values.tolist(),
        cache={},
    )
    yield
    state.clear()


app = FastAPI(title="Northern Gannet habitat suitability", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)


@app.get("/health", summary="Liveness probe")
def health() -> dict:
    """Returns service status, current UTC time and the available periods."""
    return {
        "status": "ok",
        "time": datetime.now(timezone.utc).isoformat(),
        "periods": state.get("periods", []),
        "months": list(range(1, 13)),
    }


@app.get("/ready", summary="Readiness probe")
def ready() -> dict[str, bool]:
    """Returns 200 when the model and feature cube are loaded; 503 otherwise."""
    if "clf" not in state or "cube" not in state:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"ready": True}


@app.get("/predict", summary="Habitat suitability per ocean grid cell")
def predict(
    period: str = Query("present", description="Climate period, see /health"),
    month: int = Query(..., ge=1, le=12, description="Month, 1-12"),
) -> dict:
    """Returns lat, lon and presence probability for every 0.25 deg ocean cell."""
    if period not in state["periods"]:
        raise HTTPException(
            status_code=422,
            detail=f"unknown period {period!r}; available: {state['periods']}",
        )

    key = (period, month)
    cache = state["cache"]
    if key not in cache:
        cube = state["cube"]
        sel = cube.sel(period=period, month=month)
        X = pd.DataFrame({name: sel[name].values for name in cube.attrs["feature_order"]})
        cache[key] = predict_proba(state["clf"], X).tolist()

    return {
        "period": period,
        "month": month,
        "lat": state["lat"],
        "lon": state["lon"],
        "probability": cache[key],
    }
