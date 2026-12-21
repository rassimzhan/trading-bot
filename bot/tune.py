"""Подбор параметров с честной проверкой (out-of-sample).

1. Данные делятся по дате: до split — обучение, после — проверка.
2. Перебираем небольшую сетку параметров ТОЛЬКО на обучающем периоде.
3. Победителя выбираем по худшему profit factor среди всех монет: параметры должны
   работать везде, а не случайно повезти на одной.
4. Победителя один раз прогоняем на проверочном периоде, которого подбор не видел.
   Это и есть оценка, которой можно (осторожно) верить.

Сетка намеренно маленькая: чем больше вариантов перебрать, тем выше шанс найти
случайно удачный и тем сильнее он разочарует вживую.
"""
from __future__ import annotations

import copy
import itertools

import pandas as pd

from .backtest import run_backtest
from .config import Config
from .strategy import EmaRsiStrategy

GRID = {
    "ema": [(10, 30), (20, 50), (30, 100)],
    "stop_atr": [1.5, 2.0, 3.0],
    "reward": [2.0, 3.0],            # тейк = stop_atr * reward
    "trend_ema": [0, 100, 200],
}
MIN_TRADES = 15


def _cfg_for(base: Config, ema_pair, stop_atr, reward, trend_ema) -> Config:
    cfg = copy.deepcopy(base)
    cfg.strategy.ema_fast, cfg.strategy.ema_slow = ema_pair
    cfg.strategy.stop_atr = stop_atr
    cfg.strategy.take_atr = stop_atr * reward
    cfg.strategy.trend_ema = trend_ema
    return cfg


def _slice_with_warmup(df: pd.DataFrame, start: pd.Timestamp, cfg: Config) -> pd.DataFrame:
    """Срез с запасом свечей до start, чтобы индикаторы успели разогреться.
    Сигналов на разогреве нет, поэтому сделки начнутся только после start."""
    warm = EmaRsiStrategy(cfg.strategy).warmup
    i = max(0, df.index.searchsorted(start) - warm)
    return df.iloc[i:]


def tune(datasets: dict[str, pd.DataFrame], split: str, base: Config | None = None):
    base = base or Config()
    split_ts = pd.Timestamp(split, tz="UTC")
    rows = []
    for ema_pair, stop_atr, reward, trend_ema in itertools.product(*GRID.values()):
        cfg = _cfg_for(base, ema_pair, stop_atr, reward, trend_ema)
        pfs, rets, trades = [], [], []
        for df in datasets.values():
            m = run_backtest(df[df.index < split_ts], cfg).metrics
            pfs.append(m["profit_factor"] or 0.0)
            rets.append(m["доходность_%"])
            trades.append(m["сделок"])
        rows.append({
            "ema": f"{ema_pair[0]}/{ema_pair[1]}", "stop_atr": stop_atr, "reward": reward,
            "trend_ema": trend_ema, "worst_pf": min(pfs), "mean_ret_%": round(sum(rets) / len(rets), 2),
            "min_trades": min(trades), "_cfg": cfg,
        })

    table = pd.DataFrame(rows)
    eligible = table[table["min_trades"] >= MIN_TRADES].sort_values("worst_pf", ascending=False)
    if eligible.empty:
        raise RuntimeError("Ни одна комбинация не набрала достаточно сделок на обучении")
    best = eligible.iloc[0]
    best_cfg = best["_cfg"]

    results = {}
    for name, df in datasets.items():
        train = run_backtest(df[df.index < split_ts], best_cfg).metrics
        test_df = _slice_with_warmup(df, split_ts, best_cfg)
        test = run_backtest(test_df, best_cfg).metrics
        real = df[df.index >= split_ts]["close"]
        results[name] = {
            "обучение": train,
            "проверка": test,
            "buy&hold_проверка_%": round((real.iloc[-1] / real.iloc[0] - 1) * 100, 2),
        }
    return best_cfg, eligible.drop(columns="_cfg"), results
