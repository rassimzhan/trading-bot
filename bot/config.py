"""Загрузка настроек из config.yaml и секретов из .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv


@dataclass
class StrategyConfig:
    kind: str = "trend"          # trend — за трендом, meanrev — торговля отскоков
    allow_short: bool = False    # шорты (только для фьючерсов; спот исполняет лишь лонги)
    ema_fast: int = 20
    ema_slow: int = 50
    rsi_period: int = 14
    rsi_long_max: float = 70.0   # не покупаем, если рынок уже перегрет
    atr_period: int = 14
    stop_atr: float = 2.0        # стоп = 2 ATR от входа
    take_atr: float = 4.0        # тейк = 4 ATR (соотношение 1:2)
    # Фильтр старшего тренда: покупаем, только если цена выше EMA на старшем таймфрейме
    # и эта EMA растёт. 0 = фильтр выключен.
    trend_ema: int = 200
    trend_hours: int = 4
    # Торговля отскоков
    bb_period: int = 20
    bb_std: float = 2.0
    rsi_oversold: float = 30.0   # для шорта зеркально: RSI > 100 - rsi_oversold


@dataclass
class RiskConfig:
    risk_per_trade: float = 0.01     # рискуем 1% капитала на сделку
    max_daily_loss: float = 0.03     # при -3% за день бот стоп до завтра
    max_open_positions: int = 1
    fee_rate: float = 0.001          # комиссия Binance спот 0.1%
    slippage: float = 0.0005         # проскальзывание 0.05%
    funding_8h: float = 0.0001       # оценка платы за удержание шорта на фьючерсах, 0.01% за 8 часов


@dataclass
class AIConfig:
    enabled: bool = False
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    min_confidence: float = 0.6      # ниже этого ИИ-фильтр отклоняет сделку
    candles_context: int = 48        # сколько последних свечей показывать модели


@dataclass
class Config:
    symbol: str = "BTC/USDT"
    timeframe: str = "1h"
    starting_balance: float = 1000.0
    testnet: bool = True
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    data_dir: str = "data"

    @property
    def api_key(self) -> str | None:
        return os.getenv("BINANCE_API_KEY")

    @property
    def api_secret(self) -> str | None:
        return os.getenv("BINANCE_API_SECRET")


def load_config(path: str | Path = "config.yaml") -> Config:
    load_dotenv()
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    raw = raw or {}
    return Config(
        symbol=raw.get("symbol", "BTC/USDT"),
        timeframe=raw.get("timeframe", "1h"),
        starting_balance=float(raw.get("starting_balance", 1000.0)),
        testnet=bool(raw.get("testnet", True)),
        strategy=StrategyConfig(**raw.get("strategy", {})),
        risk=RiskConfig(**raw.get("risk", {})),
        ai=AIConfig(**raw.get("ai", {})),
        data_dir=raw.get("data_dir", "data"),
    )
