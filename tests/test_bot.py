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
from bot.strategy import EmaRsiStrategy, MeanReversionStrategy, Signal, make_strategy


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


# --- шорты и отскоки ------------------------------------------------------------
def test_position_size_short():
    qty = position_size(balance=1000, entry=100, stop=105, risk_per_trade=0.01, direction=-1)
    assert qty * 5 == pytest.approx(10.0)
    assert position_size(1000, 100, 95, 0.01, direction=-1) == 0.0


def _bars(closes, spread=0.5):
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="1h", tz="UTC", name="timestamp")
    c = pd.Series(closes, index=idx, dtype=float)
    o = c.shift(1).fillna(c.iloc[0])
    return pd.DataFrame({"open": o, "high": pd.concat([o, c], axis=1).max(axis=1) + spread,
                         "low": pd.concat([o, c], axis=1).min(axis=1) - spread, "close": c, "volume": 1.0})


def test_short_profits_when_price_falls():
    """Шорт на падающем рынке: прибыль = qty * (вход - выход) минус комиссии."""
    cfg = Config()
    cfg.strategy.trend_ema = 0
    cfg.strategy.allow_short = True
    cfg.strategy.ema_fast, cfg.strategy.ema_slow = 3, 8
    cfg.strategy.take_atr = 100  # чтобы выход был по сигналу или концу теста
    closes = [100 + i * 0.5 for i in range(60)] + [130 - i * 1.0 for i in range(80)]
    res = run_backtest(_bars(closes), cfg)
    shorts = [t for t in res.trades if t.direction == -1]
    assert shorts, "ожидался хотя бы один шорт"
    t = shorts[0]
    assert t.pnl == pytest.approx(t.qty * (t.entry - t.exit) - t.fees)
    assert t.pnl > 0


def test_equity_matches_trades_with_shorts():
    cfg = no_trend_cfg()
    cfg.strategy.allow_short = True
    res = run_backtest(synthetic_ohlcv(3000), cfg)
    assert any(t.direction == -1 for t in res.trades)
    assert res.equity.iloc[-1] == pytest.approx(cfg.starting_balance + sum(t.pnl for t in res.trades), rel=1e-9)


def test_meanrev_buys_oversold_and_exits_at_mean():
    cfg = Config()
    cfg.strategy.kind = "meanrev"
    cfg.strategy.trend_ema = 0
    cfg.strategy.stop_atr = 30  # на почти плоском рынке ATR крошечный — даём стопу место
    closes = [100.0 + (i % 2) * 0.2 for i in range(60)] + [97, 94, 91, 89] + [95, 99, 101, 101, 101]
    res = run_backtest(_bars(closes, spread=0.1), cfg)
    assert res.trades and res.trades[0].direction == 1
    assert res.trades[0].exit_reason in ("сигнал на выход", "конец теста")
    assert res.trades[0].pnl > 0


@pytest.mark.parametrize("kind,short", [("meanrev", False), ("meanrev", True), ("trend", True)])
def test_no_lookahead_all_strategies(kind, short):
    df = synthetic_ohlcv(3000, seed=11)
    cfg = no_trend_cfg()
    cfg.strategy.kind, cfg.strategy.allow_short = kind, short
    base = run_backtest(df, cfg)
    cut = df.index[2200]
    altered = df.copy()
    altered.loc[altered.index > cut, ["open", "high", "low", "close"]] *= 0.7
    res = run_backtest(altered, cfg)
    key = lambda r: [(t.entry_time, round(t.entry, 6), t.direction) for t in r.trades if t.exit_time < cut]
    assert key(base) and key(base) == key(res)


def test_unknown_strategy_rejected():
    cfg = Config()
    cfg.strategy.kind = "magic"
    with pytest.raises(ValueError):
        make_strategy(cfg.strategy)


# --- бумажная торговля и уведомления --------------------------------------------
class FakeMarket:
    """Подменяет биржу: отдаёт свечи из датафрейма, «время» двигается вручную."""
    def __init__(self, df):
        self.df, self.now = df, 0

    def fetch_ohlcv(self, symbol, timeframe, limit=500):
        part = self.df.iloc[max(0, self.now - limit): self.now + 1]  # последняя — «незакрытая»
        return [[int(ts.timestamp() * 1000), r.open, r.high, r.low, r.close, r.volume] for ts, r in part.iterrows()]

    def fetch_ticker(self, symbol):
        return {"last": float(self.df["close"].iloc[self.now])}


class FakeNotifier:
    def __init__(self):
        self.sent = []

    def send(self, text):
        self.sent.append(text)
        return True


def test_paper_sim_trades_and_notifies(tmp_path):
    from bot.paper import PaperTrader
    cfg = no_trend_cfg()
    df = synthetic_ohlcv(900, seed=42)
    note = FakeNotifier()
    trader = PaperTrader(cfg, "sim", state_path=str(tmp_path / "state.json"), notifier=note)
    trader.market = FakeMarket(df)
    for t in range(200, 900):
        trader.market.now = t
        trader.step()
    assert any("ПОКУПКА" in m for m in note.sent)
    assert any(w in m for m in note.sent for w in ("СТОП", "ТЕЙК", "ВЫХОД"))
    # состояние переживает перезапуск
    again = PaperTrader(cfg, "sim", state_path=str(tmp_path / "state.json"), notifier=FakeNotifier())
    assert again.state.cash == pytest.approx(trader.state.cash)


def test_paper_step_is_idempotent_within_candle(tmp_path):
    from bot.paper import PaperTrader
    trader = PaperTrader(no_trend_cfg(), "sim", state_path=str(tmp_path / "s.json"), notifier=FakeNotifier())
    trader.market = FakeMarket(synthetic_ohlcv(400))
    trader.market.now = 300
    trader.step()
    before = (trader.state.cash, trader.state.qty)
    trader.step()  # та же свеча — ничего не должно произойти
    assert (trader.state.cash, trader.state.qty) == before


def test_notifier_disabled_without_token():
    from bot.notify import Notifier
    assert not Notifier(token="", chat_id="").send("x")


def test_notifier_swallows_network_errors():
    import requests
    from bot.notify import Notifier

    class Boom:
        def post(self, *a, **k):
            raise requests.ConnectionError("нет сети")

    assert Notifier(token="t", chat_id="1", session=Boom()).send("x") is False
