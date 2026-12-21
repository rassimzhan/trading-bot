"""Получение свечей с Binance (через ccxt) с кешем в CSV."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def make_exchange(testnet: bool = True, api_key: str | None = None, api_secret: str | None = None):
    import ccxt

    ex = ccxt.binance({
        "apiKey": api_key,
        "secret": api_secret,
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })
    if testnet:
        ex.set_sandbox_mode(True)
    return ex


def fetch_ohlcv(symbol: str, timeframe: str, days: int, exchange=None) -> pd.DataFrame:
    """Скачивает историю свечей за `days` дней. Исторические данные берём с основной биржи
    (в тестнете история короткая и неполная)."""
    ex = exchange or make_exchange(testnet=False)
    ms_per_bar = ex.parse_timeframe(timeframe) * 1000
    since = ex.milliseconds() - days * 24 * 60 * 60 * 1000
    rows: list[list] = []
    while since < ex.milliseconds():
        batch = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not batch:
            break
        rows.extend(batch)
        since = batch[-1][0] + ms_per_bar
        time.sleep(ex.rateLimit / 1000)
    return to_frame(rows)


def to_frame(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").astype(float)


def cache_path(data_dir: str, symbol: str, timeframe: str) -> Path:
    return Path(data_dir) / f"{symbol.replace('/', '')}_{timeframe}.csv"


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
    return df.astype(float)


def synthetic_ohlcv(n: int = 2000, seed: int = 42, start_price: float = 30000.0) -> pd.DataFrame:
    """Случайный рынок с чередованием трендов — для тестов и проверки без сети."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 0.002, n // 200 + 1), 200)[:n]
    returns = drift + rng.normal(0, 0.01, n)
    close = start_price * np.exp(np.cumsum(returns))
    open_ = np.concatenate([[start_price], close[:-1]])
    spread = np.abs(rng.normal(0, 0.006, n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.uniform(100, 1000, n)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC", name="timestamp")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
