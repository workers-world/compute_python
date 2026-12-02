# optimizer.py

- _build_grid · function · L19-L25 — def _build_grid(param: ParamRange) -> list
- _objective_value · function · L28-L47 — def _objective_value(metrics: dict, objective: Objective, min_cycles: int = 0) -> float
- _run_simulation · function · L50-L78 — def _run_simulation( simulate_fn: Callable, closes: np.ndarray, highs: np.ndarray, d: float, r: float, s: float, initial_shares: float, commission_rate: float, slippage_bps: float, min_cycles: int, )
- grid_search · function · L81-L149 — def grid_search( simulate_fn: Callable, closes: np.ndarray, highs: np.ndarray, param_d: ParamRange, param_r: ParamRange, param_s: ParamRange | None, sell_ratio: float, initial_shares: float, commission_rate: float, slippage_bps: float, objective: Objective, parallel: bool = False, min_cycles: int = 0, ) -> tuple[dict, dict, list, list, list]
- _eval_one · function · L110-L124 — def _eval_one(di, ri, si)
- tpe_search · function · L152-L242 — def tpe_search( simulate_fn: Callable, closes: np.ndarray, highs: np.ndarray, param_d: ParamRange, param_r: ParamRange, param_s: ParamRange | None, sell_ratio: float, initial_shares: float, commission_rate: float, slippage_bps: float, objective: Objective, n_trials: int = 200, parallel: bool = False, min_cycles: int = 0, ) -> tuple[dict, dict, list, list, list]
- _objective · function · L171-L191 — def _objective(trial)
- optimize · function · L245-L320 — def optimize( simulate_fn, closes, highs, param_d, param_r, param_s, sell_ratio, initial_shares, commission_rate, slippage_bps, objective, optimizer_type, n_trials=200, parallel=False, min_cycles=0, )
