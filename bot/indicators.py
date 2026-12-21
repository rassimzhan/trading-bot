"""Технические индикаторы на pandas. Без внешних TA-библиотек — меньше зависимостей."""
from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI по Уайлдеру."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    out = 100 - 100 / (1 + rs)
    return out.fillna(100.0).where(loss != 0, 100.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range — мера волатильности, от неё считаем стопы."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def add_indicators(df: pd.DataFrame, ema_fast: int, ema_slow: int, rsi_period: int, atr_period: int,
                   trend_ema: int = 0, trend_hours: int = 4) -> pd.DataFrame:
    df = df.copy()
    if trend_ema:
        df["trend"] = higher_tf_ema(df["close"], trend_hours, trend_ema)
        # наклон: значение старшей EMA сейчас против значения одну старшую свечу назад
        df["trend_prev"] = df["trend"].shift(trend_hours)
    df["ema_fast"] = ema(df["close"], ema_fast)
    df["ema_slow"] = ema(df["close"], ema_slow)
    df["rsi"] = rsi(df["close"], rsi_period)
    df["atr"] = atr(df, atr_period)
    return df


def higher_tf_ema(close: pd.Series, hours: int, period: int) -> pd.Series:
    """EMA старшего таймфрейма, приведённая к индексу младшего без подглядывания в будущее.

    Свеча старшего ТФ, начавшаяся в момент T, закрывается вместе с последней младшей
    свечой своего блока. Значение EMA становится известным только с этой свечи.
    Индекс младших свечей — время открытия.
    """
    base = close.index[1] - close.index[0]
    rule = f"{hours}h"
    htf_close = close.resample(rule).last().dropna()
    htf_ema = ema(htf_close, period)
    # последний бар блока открывается в T + hours - base
    htf_ema.index = htf_ema.index + pd.Timedelta(hours=hours) - base
    return htf_ema.reindex(close.index, method="ffill")


def bollinger(close: pd.Series, period: int = 20, std: float = 2.0):
    """Полосы Боллинджера: средняя, верхняя, нижняя."""
    mid = close.rolling(period).mean()
    dev = close.rolling(period).std(ddof=0)
    return mid, mid + std * dev, mid - std * dev
