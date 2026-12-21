"""Базовая стратегия: пересечение EMA по тренду + фильтр RSI + стопы от ATR.

Стратегия только лонговая (спот): покупаем, когда быстрая EMA пересекает
медленную снизу вверх и рынок не перегрет. Выход — по стопу, тейку или
обратному пересечению.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import StrategyConfig
from .indicators import add_indicators


@dataclass
class Signal:
    side: str            # "buy" или "sell" (закрыть лонг)
    price: float
    stop: float | None
    take: float | None
    reason: str


class EmaRsiStrategy:
    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg

    @property
    def warmup(self) -> int:
        return max(self.cfg.ema_slow, self.cfg.rsi_period, self.cfg.atr_period) + 2

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        return add_indicators(df, c.ema_fast, c.ema_slow, c.rsi_period, c.atr_period)

    def signal_at(self, df: pd.DataFrame, i: int, in_position: bool) -> Signal | None:
        """Сигнал по закрытой свече i. Смотрит только на данные до i включительно."""
        if i < self.warmup:
            return None
        row, prev = df.iloc[i], df.iloc[i - 1]
        crossed_up = prev["ema_fast"] <= prev["ema_slow"] and row["ema_fast"] > row["ema_slow"]
        crossed_down = prev["ema_fast"] >= prev["ema_slow"] and row["ema_fast"] < row["ema_slow"]
        price = float(row["close"])

        if not in_position and crossed_up and row["rsi"] < self.cfg.rsi_long_max:
            a = float(row["atr"])
            return Signal(
                side="buy",
                price=price,
                stop=price - self.cfg.stop_atr * a,
                take=price + self.cfg.take_atr * a,
                reason=f"EMA{self.cfg.ema_fast} пересекла EMA{self.cfg.ema_slow} вверх, RSI={row['rsi']:.1f}",
            )
        if in_position and crossed_down:
            return Signal(side="sell", price=price, stop=None, take=None,
                          reason="EMA пересеклись вниз — тренд сломался")
        return None
