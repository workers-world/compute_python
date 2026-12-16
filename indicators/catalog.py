"""从 pandas-ta-classic 生成可检索 catalog（name = 库函数 token）。"""

from __future__ import annotations

import inspect
import logging
import re
from functools import lru_cache
from typing import Any

import pandas as pd
import pandas_ta_classic as ta

logger = logging.getLogger(__name__)

LIBRARY = "pandas-ta-classic"
NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

# Lookahead / 非因果：不进 catalog（不是自研替代）
DENYLIST: frozenset[str] = frozenset({"tos_stdevall"})

# 兼容矩阵里 native+talib=yes 的常见对照（仅 aka，不进 URL）
TALIB_AKA: dict[str, str] = {
    "adx": "ADX",
    "adxr": "ADXR",
    "apo": "APO",
    "aroon": "AROON",
    "atr": "ATR",
    "avgprice": "AVGPRICE",
    "bbands": "BBANDS",
    "bop": "BOP",
    "cci": "CCI",
    "cmo": "CMO",
    "dema": "DEMA",
    "dx": "DX",
    "ema": "EMA",
    "kama": "KAMA",
    "linreg": "LINEARREG",
    "linregangle": "LINEARREG_ANGLE",
    "linregintercept": "LINEARREG_INTERCEPT",
    "linregslope": "LINEARREG_SLOPE",
    "macd": "MACD",
    "medprice": "MEDPRICE",
    "mfi": "MFI",
    "minus_dm": "MINUS_DM",
    "mom": "MOM",
    "natr": "NATR",
    "obv": "OBV",
    "plus_dm": "PLUS_DM",
    "ppo": "PPO",
    "roc": "ROC",
    "rocp": "ROCP",
    "rocr": "ROCR",
    "rsi": "RSI",
    "sma": "SMA",
    "stoch": "STOCH",
    "stochf": "STOCHF",
    "stochrsi": "STOCHRSI",
    "t3": "T3",
    "tema": "TEMA",
    "trima": "TRIMA",
    "trix": "TRIX",
    "true_range": "TRANGE",
    "tsf": "TSF",
    "typprice": "TYPPRICE",
    "ultosc": "ULTOSC",
    "willr": "WILLR",
    "wma": "WMA",
    "psar": "SAR",
}

_SKIP_PARAMS = frozenset(
    {
        "open_",
        "high",
        "low",
        "close",
        "volume",
        "offset",
        "kwargs",
        "append",
        "talib",
        "mamode",
        "self",
    }
)

_DOC_DEFAULTS_RE = re.compile(r"Default Inputs:\s*\n\s*([^\n]+)", re.IGNORECASE)


def is_valid_name(name: str) -> bool:
    return bool(NAME_RE.match(name))


def _category_for(name: str) -> str:
    for cat, names in ta.Category.items():
        if name in names:
            return cat
    return "unknown"


def _parse_doc_defaults(doc: str | None) -> dict[str, Any]:
    if not doc:
        return {}
    m = _DOC_DEFAULTS_RE.search(doc)
    if not m:
        return {}
    out: dict[str, Any] = {}
    for part in m.group(1).split(","):
        part = part.strip()
        if "=" not in part:
            continue
        key, raw = part.split("=", 1)
        key = key.strip()
        raw = raw.strip()
        if raw.lower() in ("true", "false"):
            out[key] = raw.lower() == "true"
            continue
        try:
            out[key] = float(raw) if "." in raw else int(raw)
        except ValueError:
            out[key] = raw
    return out


def _kind_from_annotation(annotation: Any) -> str:
    text = str(annotation)
    if "bool" in text:
        return "bool"
    if "float" in text:
        return "float"
    if "int" in text:
        return "int"
    if "str" in text:
        return "str"
    return "any"


def _params_for(fn: Any) -> list[dict[str, Any]]:
    doc_defaults = _parse_doc_defaults(getattr(fn, "__doc__", None))
    params: list[dict[str, Any]] = []
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return params
    for pname, p in sig.parameters.items():
        if pname in _SKIP_PARAMS or pname.startswith("_"):
            continue
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        entry: dict[str, Any] = {
            "name": pname,
            "kind": _kind_from_annotation(p.annotation),
        }
        if pname in doc_defaults:
            entry["default"] = doc_defaults[pname]
        elif p.default is not inspect.Parameter.empty and p.default is not None:
            entry["default"] = p.default
        else:
            entry["default"] = None
        params.append(entry)
    return params


def _library_fn(name: str) -> Any | None:
    return getattr(ta, name, None)


@lru_cache(maxsize=1)
def _build_catalog() -> dict[str, dict[str, Any]]:
    probe = pd.DataFrame({"close": [1.0, 2.0, 3.0]})
    names = probe.ta.indicators(as_list=True) or []
    catalog: dict[str, dict[str, Any]] = {}
    for name in names:
        if not isinstance(name, str) or not is_valid_name(name):
            continue
        if name in DENYLIST:
            continue
        fn = _library_fn(name)
        if fn is None or not callable(fn):
            continue
        entry: dict[str, Any] = {
            "name": name,
            "category": _category_for(name),
            "library": LIBRARY,
            "params": _params_for(fn),
        }
        if name in TALIB_AKA:
            entry["aka"] = {"talib": TALIB_AKA[name]}
        catalog[name] = entry
    logger.info(
        "indicators catalog built library=%s count=%s",
        LIBRARY,
        len(catalog),
    )
    return catalog


def list_indicators() -> list[dict[str, Any]]:
    return sorted(_build_catalog().values(), key=lambda x: x["name"])


def get_indicator(name: str) -> dict[str, Any] | None:
    if not is_valid_name(name):
        return None
    return _build_catalog().get(name)


def allowed_param_names(name: str) -> set[str] | None:
    entry = get_indicator(name)
    if entry is None:
        return None
    return {p["name"] for p in entry["params"]}
