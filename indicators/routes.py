"""FastAPI 路由：挂载于 /api/indicators（name = 库 token）。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .catalog import get_indicator, is_valid_name, list_indicators
from .dispatch import IndicatorError, compute_indicator, compute_indicators_batch

router = APIRouter(prefix="/indicators", tags=["indicators"])


class BarIn(BaseModel):
    date: Optional[str] = None
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: float
    volume: Optional[float] = None


class ComputeOneRequest(BaseModel):
    bars: List[BarIn]
    params: Dict[str, Any] = Field(default_factory=dict)


class BatchRequestItem(BaseModel):
    id: Optional[str] = None
    name: str
    params: Dict[str, Any] = Field(default_factory=dict)


class ComputeBatchRequest(BaseModel):
    bars: List[BarIn]
    requests: List[BatchRequestItem]


def _bars_dicts(bars: List[BarIn]) -> list[dict[str, Any]]:
    return [b.model_dump(exclude_none=True) for b in bars]


def _raise(err: IndicatorError) -> None:
    raise HTTPException(status_code=err.status, detail=err.detail) from err


@router.get("")
async def indicators_list():
    """集合 = catalog。operationId: indicators.list"""
    return {"library": "pandas-ta-classic", "indicators": list_indicators()}


@router.get("/{name}")
async def indicators_get(name: str):
    """单指标 schema。operationId: indicators.get"""
    if not is_valid_name(name):
        raise HTTPException(404, f"unknown indicator: {name}")
    entry = get_indicator(name)
    if entry is None:
        raise HTTPException(404, f"unknown indicator: {name}")
    return entry


@router.post("/{name}")
async def indicators_compute(name: str, body: ComputeOneRequest):
    """单次计算。operationId: indicators.compute"""
    try:
        return compute_indicator(name, _bars_dicts(body.bars), body.params)
    except IndicatorError as e:
        _raise(e)


@router.post("")
async def indicators_compute_batch(body: ComputeBatchRequest):
    """同 bars 批量。operationId: indicators.computeBatch"""
    try:
        reqs = [r.model_dump(exclude_none=True) for r in body.requests]
        return compute_indicators_batch(_bars_dicts(body.bars), reqs)
    except IndicatorError as e:
        _raise(e)
