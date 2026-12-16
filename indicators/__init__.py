"""pandas-ta-classic 薄封装：catalog + dispatch。禁止自研公式。"""

from .catalog import get_indicator, list_indicators
from .dispatch import compute_indicator, compute_indicators_batch

__all__ = [
    "list_indicators",
    "get_indicator",
    "compute_indicator",
    "compute_indicators_batch",
]
