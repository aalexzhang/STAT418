import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from main import load_cube, load_model, predict_proba

BASE = Path(__file__).resolve().parents[1]
FEATURE_ORDER = json.loads((BASE / "data" / "feature_order.json").read_text())
PARITY = pd.read_parquet(BASE / "data" / "parity_sample.parquet")
STATIC_FILE = BASE / "artifacts" / "gannet_data_3.nc"


@pytest.fixture(scope="module")
def clf():
    return load_model()


@pytest.fixture(scope="module")
def cube():
    return load_cube()


def test_cube_feature_order_matches_model(clf, cube):
    model_names = list(clf.get_booster().feature_names)
    assert list(cube.attrs["feature_order"]) == model_names
    assert model_names == FEATURE_ORDER
    assert set(cube.data_vars) == set(model_names)
    for name in model_names:
        assert cube[name].dims == ("period", "month", "cell")


def test_parity_with_training_pipeline(clf):
    assert len(PARITY) == 100
    got = predict_proba(clf, PARITY.drop(columns="expected_prob"))
    np.testing.assert_allclose(got, PARITY["expected_prob"].to_numpy(), rtol=0, atol=1e-6)


@pytest.mark.skipif(
    not STATIC_FILE.exists(),
    reason="needs artifacts/gannet_data_3.nc (raw CMEMS land/ocean mask), which is gitignored",
)
def test_dist_to_coast_matches_training(clf):
    from features import build_coast_tree, dist_to_coast_km

    ds_3 = xr.open_dataset(STATIC_FILE).squeeze("depth")
    got = dist_to_coast_km(build_coast_tree(ds_3), PARITY)
    np.testing.assert_allclose(got, PARITY["dist_to_coast_km"].to_numpy(), rtol=0, atol=1e-6)
