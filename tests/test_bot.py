from datetime import date
from types import SimpleNamespace

import anthropic
import httpx2
import pandas as pd
import pytest

from bot.ai_filter import ClaudeFilter
from bot.backtest import run_backtest
from bot.config import AIConfig, Config
from bot.data import synthetic_ohlcv
from bot.indicators import atr, ema, rsi
from bot.risk import DailyLossGuard, position_size
from bot.strategy import EmaRsiStrategy, Signal


# --- индикаторы --------------------------------------------------------------
def test_ema_constant_series():
    s = pd.Series([10.0] * 50)
    assert ema(s, 10).iloc[-1] == pytest.approx(10.0)


def test_rsi_bounds_and_extremes():
    up = pd.Series(range(1, 60), dtype=float)
    assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    down = pd.Series(range(60, 1, -1), dtype=float)
    assert rsi(down, 14).iloc[-1] < 1
    mixed = rsi(synthetic_ohlcv(500)["close"], 14).dropna()
    assert mixed.between(0, 100).all()


def test_atr_positive():
    assert (atr(synthetic_ohlcv(300), 14).iloc[20:] > 0).all()


# --- риск ---------------------------------------------------------------------
def test_position_size_risks_exact_fraction():
    qty = position_size(balance=1000, entry=100, stop=95, risk_per_trade=0.01)
    assert qty * (100 - 95) == pytest.approx(10.0)  # теряем 1% = 10 USDT


def test_position_size_capped_by_balance():
    qty = position_size(balance=1000, entry=100, stop=99.99, risk_per_trade=0.05)
    assert qty * 100 <= 1000 + 1e-9


def test_position_size_invalid_stop():
    assert position_size(1000, 100, 101, 0.01) == 0.0


def test_daily_guard_halts_and_resets():
    g = DailyLossGuard(max_daily_loss=0.03)
    g.update(date(2025, 1, 1), 1000)
    g.update(date(2025, 1, 1), 975)
    assert not g.halted
    g.update(date(2025, 1, 1), 969)
    assert g.halted
    g.update(date(2025, 1, 2), 969)
    assert not g.halted


# --- бэктест ------------------------------------------------------------------
def no_trend_cfg() -> Config:
    """Механику бэктеста проверяем без фильтра тренда, чтобы сделки были на любом рынке."""
    cfg = Config()
    cfg.strategy.trend_ema = 0
    return cfg


def test_backtest_runs_and_is_consistent():
    cfg = no_trend_cfg()
    res = run_backtest(synthetic_ohlcv(3000), cfg)
    assert res.metrics["сделок"] > 0
    final = cfg.starting_balance + sum(t.pnl for t in res.trades)
    assert res.equity.iloc[-1] == pytest.approx(final, rel=1e-9)


@pytest.mark.parametrize("trend_ema,seed,n", [(0, 42, 2000), (200, 9, 4000)])
def test_no_lookahead(trend_ema, seed, n):
    """Изменение будущих свечей не должно менять сделки, закрытые раньше."""
    df = synthetic_ohlcv(n, seed=seed)
    cfg = Config()
    cfg.strategy.trend_ema = trend_ema
    base = run_backtest(df, cfg)
    cut = df.index[int(n * 0.75)]
    altered = df.copy()
    altered.loc[altered.index > cut, ["open", "high", "low", "close"]] *= 1.5
    res = run_backtest(altered, cfg)
    early = [(t.entry_time, round(t.entry, 6)) for t in base.trades if t.exit_time is not None and t.exit_time < cut]
    early2 = [(t.entry_time, round(t.entry, 6)) for t in res.trades if t.exit_time is not None and t.exit_time < cut]
    assert early and early == early2


def test_ai_filter_rejecting_everything_means_no_trades():
    class RejectAll:
        def evaluate(self, *a, **k):
            return SimpleNamespace(approve=False, confidence=0.0, reason="нет")

    res = run_backtest(synthetic_ohlcv(3000), no_trend_cfg(), ai_filter=RejectAll())
    assert res.metrics["сделок"] == 0
    assert res.skipped_by_ai > 0


# --- ИИ-фильтр (API замокан) --------------------------------------------------
def _prepared():
    strat = EmaRsiStrategy(Config().strategy)
    return strat.prepare(synthetic_ohlcv(300))


SIG = Signal("buy", 100.0, 95.0, 110.0, "тест")


def _client(text=None, stop_reason="end_turn", exc=None):
    def create(**kwargs):
        if exc:
            raise exc
        return SimpleNamespace(stop_reason=stop_reason,
                               content=[SimpleNamespace(type="text", text=text)])
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))


def test_ai_approves_with_confidence():
    f = ClaudeFilter(AIConfig(), client=_client('{"approve": true, "confidence": 0.8, "reason": "ок"}'))
    d = f.evaluate("BTC/USDT", "1h", SIG, _prepared(), 250)
    assert d.approve and d.confidence == 0.8


def test_ai_low_confidence_rejected():
    f = ClaudeFilter(AIConfig(min_confidence=0.6),
                     client=_client('{"approve": true, "confidence": 0.4, "reason": "слабо"}'))
    assert not f.evaluate("BTC/USDT", "1h", SIG, _prepared(), 250).approve


def test_ai_refusal_fails_closed():
    f = ClaudeFilter(AIConfig(), client=_client("", stop_reason="refusal"))
    assert not f.evaluate("BTC/USDT", "1h", SIG, _prepared(), 250).approve


def test_ai_connection_error_fails_closed():
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    f = ClaudeFilter(AIConfig(), client=_client(exc=anthropic.APIConnectionError(request=req)))
    assert not f.evaluate("BTC/USDT", "1h", SIG, _prepared(), 250).approve


# --- фильтр старшего тренда ---------------------------------------------------
def test_higher_tf_ema_uses_only_closed_bars():
    """Значение старшей EMA на часовой свече i должно считаться только по данным до i."""
    from bot.indicators import higher_tf_ema
    close = synthetic_ohlcv(400)["close"]
    full = higher_tf_ema(close, 4, 10)
    for i in (50, 51, 52, 53, 150, 299):
        partial = higher_tf_ema(close.iloc[: i + 1], 4, 10)
        a, b = full.iloc[i], partial.iloc[-1]
        assert (pd.isna(a) and pd.isna(b)) or a == pytest.approx(b)


def test_trend_filter_reduces_or_keeps_entries():
    df = synthetic_ohlcv(3000)
    on, off = Config(), Config()
    off.strategy.trend_ema = 0
    assert run_backtest(df, on).metrics["сделок"] <= run_backtest(df, off).metrics["сделок"]
