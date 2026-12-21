"""Бэктест: прогоняет стратегию по истории свеча за свечой, с комиссией и проскальзыванием.

Защита от подглядывания в будущее: сигнал считается по закрытой свече i,
а исполняется по открытию свечи i+1. Стоп и тейк проверяются по high/low
следующих свечей; если в одной свече задеты оба — считаем, что сработал стоп
(пессимистичное допущение).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .risk import make_guard, position_size
from .strategy import make_strategy


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry: float
    qty: float
    stop: float
    take: float | None
    direction: int = 1          # +1 лонг, -1 шорт
    exit_time: pd.Timestamp | None = None
    exit: float | None = None
    pnl: float = 0.0
    fees: float = 0.0
    exit_reason: str = ""
    ai_reason: str = ""

    def unrealized(self, price: float) -> float:
        return self.direction * self.qty * (price - self.entry)


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series
    skipped_by_ai: int = 0
    metrics: dict = field(default_factory=dict)


def compute_metrics(trades: list[Trade], equity: pd.Series, start: float) -> dict:
    pnls = np.array([t.pnl for t in trades])
    wins, losses = pnls[pnls > 0], pnls[pnls <= 0]
    peak = equity.cummax()
    max_dd = float(((equity - peak) / peak).min()) if len(equity) else 0.0
    rets = equity.pct_change().dropna()
    # Годовой Sharpe для часовых баров: sqrt(24*365)
    bars_per_year = 24 * 365
    sharpe = float(rets.mean() / rets.std() * np.sqrt(bars_per_year)) if rets.std() > 0 else 0.0
    return {
        "итоговый_баланс": round(float(equity.iloc[-1]) if len(equity) else start, 2),
        "доходность_%": round((float(equity.iloc[-1]) / start - 1) * 100, 2) if len(equity) else 0.0,
        "макс_просадка_%": round(max_dd * 100, 2),
        "сделок": len(trades),
        "винрейт_%": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if len(losses) and losses.sum() != 0 else None,
        "sharpe": round(sharpe, 2),
        "лонгов/шортов": f"{sum(t.direction == 1 for t in trades)}/{sum(t.direction == -1 for t in trades)}",
    }


def run_backtest(df: pd.DataFrame, cfg: Config, ai_filter=None) -> BacktestResult:
    """Учёт по прибыли: кеш меняется на комиссии и итог сделки, капитал = кеш + нереализованный PnL.
    Для лонга на споте это эквивалентно учёту «купил/продал», а шорт считается как фьючерс без плеча."""
    strat = make_strategy(cfg.strategy)
    data = strat.prepare(df)
    fee, slip = cfg.risk.fee_rate, cfg.risk.slippage
    bar_hours = (data.index[1] - data.index[0]).total_seconds() / 3600 if len(data) > 1 else 1.0
    funding_per_bar = cfg.risk.funding_8h * bar_hours / 8
    guard = make_guard(cfg.risk)

    cash = cfg.starting_balance
    pos: Trade | None = None
    trades: list[Trade] = []
    equity_points: list[float] = []
    pending = None  # (сигнал, причина ИИ) — исполняется на открытии следующей свечи
    skipped = 0

    def close(ts, price, reason):
        nonlocal cash, pos
        exit_fee = pos.qty * price * fee
        pos.fees += exit_fee
        pos.exit_time, pos.exit, pos.exit_reason = ts, price, reason
        gross = pos.unrealized(price)
        cash += gross - exit_fee
        pos.pnl = gross - pos.fees
        trades.append(pos)
        pos = None

    for i in range(len(data)):
        ts, row = data.index[i], data.iloc[i]

        # 1. Исполняем сигнал прошлой свечи по открытию текущей
        if pending is not None:
            sig, ai_reason = pending
            pending = None
            if sig.opens and pos is None:
                d = sig.direction
                entry = row["open"] * (1 + d * slip)      # покупка дороже, продажа дешевле
                stop = entry - (sig.price - sig.stop)      # сохраняем расстояние до стопа
                take = entry - (sig.price - sig.take) if sig.take is not None else None
                qty = position_size(cash, entry, stop, cfg.risk.risk_per_trade, d)
                qty = min(qty, cash / (entry * (1 + fee)))
                if qty > 0:
                    entry_fee = qty * entry * fee
                    cash -= entry_fee
                    pos = Trade(ts, entry, qty, stop, take, d, fees=entry_fee, ai_reason=ai_reason)
            elif not sig.opens and pos is not None:
                close(ts, row["open"] * (1 - pos.direction * slip), "сигнал на выход")

        # 2. Стоп и тейк внутри свечи. Если задеты оба — считаем, что сработал стоп
        if pos is not None:
            d = pos.direction
            hit_stop = row["low"] <= pos.stop if d == 1 else row["high"] >= pos.stop
            hit_take = pos.take is not None and (row["high"] >= pos.take if d == 1 else row["low"] <= pos.take)
            if hit_stop:
                # гэп через стоп — исполнение по худшей цене
                worst = min(pos.stop, row["open"]) if d == 1 else max(pos.stop, row["open"])
                close(ts, worst * (1 - d * slip), "стоп")
            elif hit_take:
                close(ts, pos.take * (1 - d * slip), "тейк")

        # плата за удержание шорта (фьючерсы)
        if pos is not None and pos.direction == -1 and funding_per_bar:
            f = pos.qty * row["close"] * funding_per_bar
            cash -= f
            pos.fees += f

        equity = cash + (pos.unrealized(row["close"]) if pos else 0.0)
        equity_points.append(equity)
        guard.update(ts.date(), equity)

        # 3. Новый сигнал по закрытию свечи
        position = pos.direction if pos else 0
        sig = strat.signal_at(data, i, position)
        if sig is None or i == len(data) - 1:
            continue
        if sig.opens:
            if guard.halted:
                continue
            ai_reason = ""
            if ai_filter is not None:
                decision = ai_filter.evaluate(cfg.symbol, cfg.timeframe, sig, data, i)
                if not decision.approve:
                    skipped += 1
                    continue
                ai_reason = decision.reason
            pending = (sig, ai_reason)
        else:
            pending = (sig, "")

    # Закрываем хвост по последней цене, чтобы метрики были честными
    if pos is not None:
        last = data.iloc[-1]
        close(data.index[-1], last["close"] * (1 - pos.direction * slip), "конец теста")
        equity_points[-1] = cash

    equity_series = pd.Series(equity_points, index=data.index)
    return BacktestResult(trades, equity_series, skipped, compute_metrics(trades, equity_series, cfg.starting_balance))
