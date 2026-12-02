# engine.py

- _slippage_ratio · function · L13-L14 — def _slippage_ratio(slippage_bps: float) -> float
- execution_sell_price · function · L17-L24 — def execution_sell_price( ref: float, commission_rate: float, bid_ask_spread: float, slippage_bps: float, ) -> float
- execution_buy_price · function · L27-L34 — def execution_buy_price( ref: float, commission_rate: float, bid_ask_spread: float, slippage_bps: float, ) -> float
- make_simulate_adapter · function · L37-L66 — def make_simulate_adapter( lows: np.ndarray, dates: Optional[List], bid_ask_spread: float, )
- adapter · function · L42-L64 — def adapter( closes: np.ndarray, highs: np.ndarray, d: float, r: float, s: float, initial_shares: float = 1000.0, commission_rate: float = 0.0001, slippage_bps: float = 0.0, )
- simulate · function · L69-L228 — def simulate( closes: np.ndarray, highs: np.ndarray, lows: np.ndarray, d: float, r: float, s: float, initial_shares: float = 1000.0, commission_rate: float = 0.0001, bid_ask_spread: float = 0.004, slippage_bps: float = 0.0, dates: Optional[List] = None, ) -> Tuple[float, float, List[float], List[CycleDetail], dict, List[dict], List[dict]]
- compute_benchmark_curve · function · L231-L256 — def compute_benchmark_curve( closes: np.ndarray, dates: Optional[List], initial_shares: float, commission_rate: float = 0.0, bid_ask_spread: float = 0.0, slippage_bps: float = 0.0, ) -> List[dict]
- _build_instruction · function · L259-L315 — def _build_instruction( state, current_price, highest, entry_price, sell_price, shares, cash, total_value, d, r, )
- _idx_to_date · function · L318-L321 — def _idx_to_date(dates: Optional[List], idx: int) -> Optional[str]
- compute_scenario_table · function · L324-L399 — def compute_scenario_table( current_price: float, current_shares: float, avg_cost: float, highest_since: float, d_values: list, r_values: list, sell_ratio: float = 0.2, sell_direction: str = "drop", max_sell_price: float | None = None, min_buy_price: float | None = None, commission_rate: float = 0.0001, bid_ask_spread: float = 0.004, slippage_bps: float = 0.0, ) -> list
- compute_metrics · function · L402-L482 — def compute_metrics( final_shares: float, cash: float, final_price: float, initial_shares: float, initial_price: float, daily_returns: List[float], cycles: List[CycleDetail], min_cycles: int = 0, ) -> dict
