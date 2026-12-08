"""只调 pandas-ta-classic：bars → DataFrame → df.ta.<name>(**params)。"""

from __future__ import annotations

import inspect
import logging
import math
from typing import Any

import pandas as pd

from .catalog import LIBRARY, allowed_param_names, get_indicator, is_valid_name

logger = logging.getLogger(__name__)


class IndicatorError(Exception):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(detail)


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:
            pass
    return value


def bars_to_dataframe(bars: list[dict[str, Any]]) -> pd.DataFrame:
    if not bars:
        raise IndicatorError(400, "bars 不能为空")
    rows: list[dict[str, Any]] = []
    for i, bar in enumerate(bars):
        if not isinstance(bar, dict):
            raise IndicatorError(400, f"bars[{i}] 必须是对象")
        close = bar.get("close")
        if close is None or not isinstance(close, (int, float)) or not math.isfinite(float(close)):
            raise IndicatorError(400, f"bars[{i}].close 无效")
        c = float(close)
        high = bar.get("high")
        low = bar.get("low")
        open_ = bar.get("open")
        volume = bar.get("volume")
        row: dict[str, Any] = {
            "date": str(bar.get("date", "")),
            "close": c,
            "high": float(high) if high is not None else c,
            "low": float(low) if low is not None else c,
            "open": float(open_) if open_ is not None else c,
        }
        if volume is not None:
            row["volume"] = float(volume)
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def _needs_volume(name: str) -> bool:
    import pandas_ta_classic as ta

    fn = getattr(ta, name, None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "volume" in sig.parameters


def _series_or_frame_to_columns(result: Any) -> dict[str, list[Any]]:
    if result is None:
        raise IndicatorError(400, "库返回空结果（检查 bars 长度与 params）")
    if isinstance(result, pd.Series):
        col = result.name or "value"
        return {str(col): [_jsonable(v) for v in result.tolist()]}
    if isinstance(result, pd.DataFrame):
        out: dict[str, list[Any]] = {}
        for col in result.columns:
            out[str(col)] = [_jsonable(v) for v in result[col].tolist()]
        return out
    raise IndicatorError(500, f"库返回未知类型: {type(result).__name__}")


def _validate_params(name: str, params: dict[str, Any] | None) -> dict[str, Any]:
    allowed = allowed_param_names(name)
    if allowed is None:
        raise IndicatorError(404, f"unknown indicator: {name}")
    raw = params or {}
    if not isinstance(raw, dict):
        raise IndicatorError(400, "params 必须是对象")
    unknown = sorted(set(raw.keys()) - allowed)
    if unknown:
        raise IndicatorError(400, f"非法 params: {', '.join(unknown)}")
    return dict(raw)


def compute_indicator(
    name: str,
    bars: list[dict[str, Any]],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not is_valid_name(name) or get_indicator(name) is None:
        raise IndicatorError(404, f"unknown indicator: {name}")
    clean_params = _validate_params(name, params)
    df = bars_to_dataframe(bars)
    if _needs_volume(name) and "volume" not in df.columns:
        raise IndicatorError(400, f"{name} 需要 bars[].volume")

    logger.info("indicator=%s library=%s bars=%s", name, LIBRARY, len(df))
    method = getattr(df.ta, name, None)
    if method is None or not callable(method):
        raise IndicatorError(404, f"unknown indicator: {name}")
    try:
        result = method(**clean_params)
    except TypeError as e:
        raise IndicatorError(400, f"params 错误: {e}") from e
    except Exception as e:
        raise IndicatorError(400, f"库计算失败: {e}") from e

    columns = _series_or_frame_to_columns(result)
    return {
        "name": name,
        "library": LIBRARY,
        "dates": df["date"].astype(str).tolist(),
        "columns": columns,
    }


def compute_indicators_batch(
    bars: list[dict[str, Any]],
    requests: list[dict[str, Any]],
) -> dict[str, Any]:
    if not isinstance(requests, list) or not requests:
        raise IndicatorError(400, "requests 不能为空")
    results: list[dict[str, Any]] = []
    for i, req in enumerate(requests):
        if not isinstance(req, dict):
            raise IndicatorError(400, f"requests[{i}] 必须是对象")
        name = req.get("name")
        if not isinstance(name, str):
            raise IndicatorError(400, f"requests[{i}].name 必填")
        req_id = req.get("id")
        try:
            one = compute_indicator(name, bars, req.get("params"))
            if req_id is not None:
                one = {**one, "id": req_id}
            results.append(one)
        except IndicatorError as e:
            results.append(
                {
                    "id": req_id,
                    "name": name,
                    "error": {"status": e.status, "detail": e.detail},
                }
            )
    return {"results": results}
