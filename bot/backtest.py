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
from .strategy import EmaRsiStrategy


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry: float
    qty: float
    stop: float
    take: float
    exit_time: pd.Timestamp | None = None
    exit: float | None = None
    pnl: float = 0.0
    exit_reason: str = ""
    ai_reason: str = ""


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
    }


def run_backtest(df: pd.DataFrame, cfg: Config, ai_filter=None) -> BacktestResult:
    strat = EmaRsiStrategy(cfg.strategy)
    data = strat.prepare(df)
    fee, slip = cfg.risk.fee_rate, cfg.risk.slippage
    guard = make_guard(cfg.risk)

    cash = cfg.starting_balance
    pos: Trade | None = None
    trades: list[Trade] = []
    equity_points: list[float] = []
    pending = None  # сигнал, ждущий исполнения на открытии следующей свечи
    skipped = 0

    for i in range(len(data)):
        ts, row = data.index[i], data.iloc[i]

        # 1. Исполняем сигнал прошлой свечи по открытию текущей
        if pending is not None:
            kind, sig, ai_reason = pending
            pending = None
            if kind == "buy" and pos is None:
                entry = row["open"] * (1 + slip)
                # стоп/тейк переносим на фактическую цену входа, сохраняя расстояние
                stop = entry - (sig.price - sig.stop)
                take = entry + (sig.take - sig.price)
                qty = position_size(cash, entry, stop, cfg.risk.risk_per_trade)
                qty = min(qty, cash / (entry * (1 + fee)))
                if qty > 0:
                    cash -= qty * entry * (1 + fee)
                    pos = Trade(ts, entry, qty, stop, take, ai_reason=ai_reason)
            elif kind == "sell" and pos is not None:
                cash += _close(pos, ts, row["open"] * (1 - slip), fee, "сигнал на выход")
                trades.append(pos)
                pos = None

        # 2. Проверяем стоп и тейк внутри текущей свечи
        if pos is not None:
            if row["low"] <= pos.stop:
                exit_price = min(pos.stop, row["open"]) * (1 - slip)  # гэп вниз — исполнение хуже стопа
                cash += _close(pos, ts, exit_price, fee, "стоп")
                trades.append(pos)
                pos = None
            elif row["high"] >= pos.take:
                cash += _close(pos, ts, pos.take * (1 - slip), fee, "тейк")
                trades.append(pos)
                pos = None

        equity = cash + (pos.qty * row["close"] if pos else 0.0)
        equity_points.append(equity)
        guard.update(ts.date(), equity)

        # 3. Новый сигнал по закрытию свечи
        sig = strat.signal_at(data, i, in_position=pos is not None)
        if sig is None or i == len(data) - 1:
            continue
        if sig.side == "buy":
            if guard.halted:
                continue
            ai_reason = ""
            if ai_filter is not None:
                decision = ai_filter.evaluate(cfg.symbol, cfg.timeframe, sig, data, i)
                if not decision.approve:
                    skipped += 1
                    continue
                ai_reason = decision.reason
            pending = ("buy", sig, ai_reason)
        else:
            pending = ("sell", sig, "")

    # Закрываем хвост по последней цене, чтобы метрики были честными
    if pos is not None:
        last = data.iloc[-1]
        cash += _close(pos, data.index[-1], last["close"] * (1 - slip), fee, "конец теста")
        trades.append(pos)
        equity_points[-1] = cash

    equity_series = pd.Series(equity_points, index=data.index)
    return BacktestResult(trades, equity_series, skipped, compute_metrics(trades, equity_series, cfg.starting_balance))


def _close(pos: Trade, ts, price: float, fee: float, reason: str) -> float:
    proceeds = pos.qty * price * (1 - fee)
    pos.exit_time, pos.exit, pos.exit_reason = ts, price, reason
    pos.pnl = proceeds - pos.qty * pos.entry * (1 + fee)
    return proceeds
