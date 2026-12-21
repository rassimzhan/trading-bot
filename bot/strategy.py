"""Торговые стратегии.

Две гипотезы:
- trend   — следование за трендом: вход по пересечению EMA, по направлению старшего тренда.
- meanrev — торговля отскоков: вход при сильном отклонении цены от среднего
            (выход за полосу Боллинджера + экстремальный RSI), выход при возврате к среднему.

Обе стратегии могут работать в обе стороны (allow_short). Шорт имеет смысл только
на фьючерсах; спотовая бумажная торговля исполняет лишь лонги.

Сигналы: buy (открыть лонг), sell (закрыть лонг), short (открыть шорт), cover (закрыть шорт).
Позиция передаётся как +1 (лонг), -1 (шорт), 0 (нет позиции).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import StrategyConfig
from .indicators import add_indicators, bollinger


@dataclass
class Signal:
    side: str              # buy / sell / short / cover
    price: float
    stop: float | None
    take: float | None     # None — без фиксированного тейка, выход по сигналу
    reason: str

    @property
    def opens(self) -> bool:
        return self.side in ("buy", "short")

    @property
    def direction(self) -> int:
        return 1 if self.side == "buy" else -1


class BaseStrategy:
    def __init__(self, cfg: StrategyConfig):
        self.cfg = cfg

    @property
    def warmup(self) -> int:
        c = self.cfg
        base = max(c.ema_slow, c.rsi_period, c.atr_period, c.bb_period) + 2
        if c.trend_ema:
            base = max(base, c.trend_ema * c.trend_hours + c.trend_hours)
        return base

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        out = add_indicators(df, c.ema_fast, c.ema_slow, c.rsi_period, c.atr_period, c.trend_ema, c.trend_hours)
        out["bb_mid"], out["bb_upper"], out["bb_lower"] = bollinger(out["close"], c.bb_period, c.bb_std)
        return out

    def trend_dir(self, row) -> int:
        """+1 — старший тренд вверх, -1 — вниз, 0 — неясно. Без фильтра всегда разрешаем обе стороны."""
        if not self.cfg.trend_ema:
            return 0
        if row["close"] > row["trend"] and row["trend"] > row["trend_prev"]:
            return 1
        if row["close"] < row["trend"] and row["trend"] < row["trend_prev"]:
            return -1
        return 0

    def signal_at(self, df: pd.DataFrame, i: int, position: int) -> Signal | None:
        raise NotImplementedError


class TrendStrategy(BaseStrategy):
    """Пересечение EMA по направлению старшего тренда, стоп и тейк от ATR."""

    def signal_at(self, df, i, position):
        if i < self.warmup:
            return None
        c = self.cfg
        row, prev = df.iloc[i], df.iloc[i - 1]
        up = prev["ema_fast"] <= prev["ema_slow"] and row["ema_fast"] > row["ema_slow"]
        down = prev["ema_fast"] >= prev["ema_slow"] and row["ema_fast"] < row["ema_slow"]
        price, a, trend = float(row["close"]), float(row["atr"]), self.trend_dir(row)
        trend_note = f", старший тренд EMA{c.trend_ema}/{c.trend_hours}ч" if c.trend_ema else ""

        if position == 1 and down:
            return Signal("sell", price, None, None, "EMA пересеклись вниз — выход из лонга")
        if position == -1 and up:
            return Signal("cover", price, None, None, "EMA пересеклись вверх — выход из шорта")
        if position != 0:
            return None

        long_ok = trend == 1 if c.trend_ema else True
        short_ok = c.allow_short and (trend == -1 if c.trend_ema else True)
        if up and long_ok and row["rsi"] < c.rsi_long_max:
            return Signal("buy", price, price - c.stop_atr * a, price + c.take_atr * a,
                          f"EMA{c.ema_fast} пересекла EMA{c.ema_slow} вверх, RSI={row['rsi']:.1f}{trend_note}")
        if down and short_ok and row["rsi"] > 100 - c.rsi_long_max:
            return Signal("short", price, price + c.stop_atr * a, price - c.take_atr * a,
                          f"EMA{c.ema_fast} пересекла EMA{c.ema_slow} вниз, RSI={row['rsi']:.1f}{trend_note}")
        return None


class MeanReversionStrategy(BaseStrategy):
    """Покупка перепроданности у нижней полосы Боллинджера, выход у средней линии.

    Фильтр тренда здесь работает наоборот по смыслу: не ловим «падающий нож» —
    лонг-отскок разрешён, только если старший тренд не направлен вниз.
    """

    def signal_at(self, df, i, position):
        if i < self.warmup:
            return None
        c = self.cfg
        row = df.iloc[i]
        price, a, trend = float(row["close"]), float(row["atr"]), self.trend_dir(row)

        if position == 1 and price >= row["bb_mid"]:
            return Signal("sell", price, None, None, "цена вернулась к средней — фиксируем отскок")
        if position == -1 and price <= row["bb_mid"]:
            return Signal("cover", price, None, None, "цена вернулась к средней — закрываем шорт")
        if position != 0:
            return None

        if price < row["bb_lower"] and row["rsi"] < c.rsi_oversold and trend != -1:
            return Signal("buy", price, price - c.stop_atr * a, None,
                          f"цена ниже нижней полосы Боллинджера, RSI={row['rsi']:.1f} — перепроданность")
        if c.allow_short and price > row["bb_upper"] and row["rsi"] > 100 - c.rsi_oversold and trend != 1:
            return Signal("short", price, price + c.stop_atr * a, None,
                          f"цена выше верхней полосы Боллинджера, RSI={row['rsi']:.1f} — перекупленность")
        return None


STRATEGIES = {"trend": TrendStrategy, "meanrev": MeanReversionStrategy}


def make_strategy(cfg: StrategyConfig) -> BaseStrategy:
    try:
        return STRATEGIES[cfg.kind](cfg)
    except KeyError:
        raise ValueError(f"Неизвестная стратегия {cfg.kind!r}, есть: {', '.join(STRATEGIES)}") from None


# Обратная совместимость со старым именем
EmaRsiStrategy = TrendStrategy
