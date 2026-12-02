# wfo.py

- _avg_metric · function · L8-L12 — def _avg_metric(values: list) -> float | None
- walk_forward · function · L15-L167 — def walk_forward( simulate_fn, closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, dates: list, param_d: ParamRange, param_r: ParamRange, param_s: ParamRange | None, sell_ratio: float, initial_shares: float, commission_rate: float, bid_ask_spread: float, slippage_bps: float, objective: Objective, n_windows: int = 4, n_trials: int = 100, parallel: bool = False, min_cycles: int = 0, ) -> WfoReport
