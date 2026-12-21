"""Подбор параметров с честной проверкой (out-of-sample).

1. Данные делятся по дате: до split — обучение, после — проверка.
2. Для каждой гипотезы (стратегия × шорты да/нет) перебираем небольшую сетку
   параметров ТОЛЬКО на обучающем периоде.
3. Победителя выбираем по худшему profit factor среди всех монет: параметры должны
   работать везде, а не случайно повезти на одной.
4. Победителя каждой гипотезы один раз прогоняем на проверочном периоде.

Сетки намеренно маленькие: чем больше вариантов перебрать, тем выше шанс найти
случайно удачный и тем сильнее он разочарует вживую. По той же причине сравнение
четырёх гипотез на проверке — уже лёгкий выбор задним числом: победителю
нужен запас, а не преимущество в доли процента.
"""
from __future__ import annotations

import copy
import itertools

import pandas as pd

from .backtest import run_backtest
from .config import Config
from .strategy import make_strategy

GRIDS = {
    "trend": {
        "ema": [(10, 30), (20, 50), (30, 100)],
        "stop_atr": [1.5, 2.0, 3.0],
        "reward": [2.0, 3.0],            # тейк = stop_atr * reward
        "trend_ema": [0, 200],
    },
    "meanrev": {
        "bb_std": [2.0, 2.5],
        "rsi_oversold": [25.0, 30.0],
        "stop_atr": [1.5, 2.5],
        "trend_ema": [0, 200],
    },
}
MIN_TRADES = 15


def _apply(base: Config, kind: str, allow_short: bool, params: dict) -> Config:
    cfg = copy.deepcopy(base)
    s = cfg.strategy
    s.kind, s.allow_short = kind, allow_short
    for k, v in params.items():
        if k == "ema":
            s.ema_fast, s.ema_slow = v
        elif k == "reward":
            continue
        else:
            setattr(s, k, v)
    if "reward" in params:
        s.take_atr = s.stop_atr * params["reward"]
    return cfg


def describe(cfg: Config) -> str:
    s = cfg.strategy
    side = "лонг+шорт" if s.allow_short else "только лонг"
    trend = f"тренд EMA{s.trend_ema}/{s.trend_hours}ч" if s.trend_ema else "без фильтра тренда"
    if s.kind == "trend":
        return f"тренд EMA {s.ema_fast}/{s.ema_slow}, стоп {s.stop_atr} ATR, тейк {s.take_atr} ATR, {trend}, {side}"
    return (f"отскоки BB {s.bb_period}/{s.bb_std}, RSI {s.rsi_oversold}, стоп {s.stop_atr} ATR, "
            f"выход у средней, {trend}, {side}")


def _slice_with_warmup(df: pd.DataFrame, start: pd.Timestamp, cfg: Config) -> pd.DataFrame:
    """Срез с запасом свечей до start, чтобы индикаторы успели разогреться.
    Сигналов на разогреве нет, поэтому сделки начнутся только после start."""
    warm = make_strategy(cfg.strategy).warmup
    i = max(0, df.index.searchsorted(start) - warm)
    return df.iloc[i:]


def _search(datasets, split_ts, base, kind, allow_short):
    grid = GRIDS[kind]
    rows = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid.keys(), values))
        cfg = _apply(base, kind, allow_short, params)
        pfs, rets, trades = [], [], []
        for df in datasets.values():
            m = run_backtest(df[df.index < split_ts], cfg).metrics
            pfs.append(m["profit_factor"] or 0.0)
            rets.append(m["доходность_%"])
            trades.append(m["сделок"])
        rows.append({"worst_pf": min(pfs), "mean_ret_%": round(sum(rets) / len(rets), 2),
                     "min_trades": min(trades), "_cfg": cfg})
    table = pd.DataFrame(rows)
    eligible = table[table["min_trades"] >= MIN_TRADES].sort_values("worst_pf", ascending=False)
    return None if eligible.empty else eligible.iloc[0]


def evaluate(cfg: Config, datasets, split_ts) -> dict:
    out = {}
    for name, df in datasets.items():
        train = run_backtest(df[df.index < split_ts], cfg).metrics
        test = run_backtest(_slice_with_warmup(df, split_ts, cfg), cfg).metrics
        out[name] = {"обучение": train, "проверка": test}
    return out


def tune(datasets: dict[str, pd.DataFrame], split: str, base: Config | None = None,
         kinds=("trend", "meanrev"), shorts=(False, True)):
    """Возвращает список гипотез: лучший конфиг на обучении и его результаты на обучении/проверке."""
    base = base or Config()
    split_ts = pd.Timestamp(split, tz="UTC")
    report = []
    for kind in kinds:
        for allow_short in shorts:
            best = _search(datasets, split_ts, base, kind, allow_short)
            if best is None:
                report.append({"kind": kind, "short": allow_short, "cfg": None, "results": None})
                continue
            cfg = best["_cfg"]
            report.append({"kind": kind, "short": allow_short, "cfg": cfg,
                           "train_worst_pf": best["worst_pf"], "results": evaluate(cfg, datasets, split_ts)})
    buy_hold = {}
    for name, df in datasets.items():
        real = df[df.index >= split_ts]["close"]
        buy_hold[name] = round((real.iloc[-1] / real.iloc[0] - 1) * 100, 2)
    return report, buy_hold
