"""indicators：只验证 dispatch 走库，不自研公式。"""

from __future__ import annotations

import math

import pandas as pd
import pandas_ta_classic as ta
import pytest
from fastapi.testclient import TestClient

from indicators.catalog import DENYLIST, get_indicator, list_indicators
from indicators.dispatch import IndicatorError, compute_indicator
from main import app

client = TestClient(app)


def _bars(n: int = 40) -> list[dict]:
    from datetime import date, timedelta

    out = []
    price = 100.0
    start = date(2024, 1, 1)
    for i in range(n):
        price += math.sin(i / 3) * 1.5 + 0.2
        out.append({"date": (start + timedelta(days=i)).isoformat(), "close": round(price, 4)})
    return out


def test_catalog_excludes_denylist_and_has_core():
    names = {e["name"] for e in list_indicators()}
    assert "rsi" in names
    assert "linregslope" in names
    assert "drawdown" in names
    for denied in DENYLIST:
        assert denied not in names
    rsi = get_indicator("rsi")
    assert rsi is not None
    assert rsi["library"] == "pandas-ta-classic"
    assert rsi["aka"]["talib"] == "RSI"
    assert any(p["name"] == "length" for p in rsi["params"])


def test_get_unknown_404():
    r = client.get("/api/indicators/not_a_fn")
    assert r.status_code == 404


def test_post_rsi_matches_library():
    bars = _bars()
    r = client.post("/api/indicators/rsi", json={"bars": bars, "params": {"length": 14}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["name"] == "rsi"
    assert body["library"] == "pandas-ta-classic"
    col = next(iter(body["columns"].values()))
    df = pd.DataFrame({"close": [b["close"] for b in bars]})
    expected = df.ta.rsi(length=14)
    for a, b in zip(col, expected.tolist()):
        if a is None:
            assert b is None or (isinstance(b, float) and math.isnan(b))
        else:
            assert b == pytest.approx(a, rel=1e-9, abs=1e-9)


def test_post_unknown_param_400():
    r = client.post(
        "/api/indicators/rsi",
        json={"bars": _bars(20), "params": {"time_period": 14}},
    )
    assert r.status_code == 400


def test_batch_mixed():
    bars = _bars(30)
    r = client.post(
        "/api/indicators",
        json={
            "bars": bars,
            "requests": [
                {"id": "rsi14", "name": "rsi", "params": {"length": 14}},
                {"id": "bad", "name": "not_a_fn", "params": {}},
            ],
        },
    )
    assert r.status_code == 200
    results = r.json()["results"]
    assert results[0]["id"] == "rsi14"
    assert "columns" in results[0]
    assert results[1]["error"]["status"] == 404


def test_compute_indicator_direct_slope():
    bars = _bars(25)
    out = compute_indicator("slope", bars, {"length": 5})
    assert "columns" in out
    with pytest.raises(IndicatorError) as ei:
        compute_indicator("tos_stdevall", bars, {})
    assert ei.value.status == 404
