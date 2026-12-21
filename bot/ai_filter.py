"""ИИ-фильтр: Claude оценивает сигнал стратегии в контексте рынка и решает, брать ли сделку.

Принцип: ИИ не открывает сделки сам — он может только отклонить сигнал стратегии.
При любой ошибке API фильтр отвечает «пропустить» (fail closed): лучше упустить
сделку, чем войти вслепую.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import anthropic
import pandas as pd

from .config import AIConfig
from .strategy import Signal

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты — риск-аналитик криптовалютного торгового бота. Стратегия бота прислала сигнал на вход \
в сделку: buy — лонг (заработать на росте), short — шорт (заработать на падении). \
Твоя задача — оценить, стоит ли брать эту сделку, по данным рынка, которые тебе передали.

Смотри на: силу и устойчивость тренда, положение цены относительно EMA, перегретость по RSI, \
волатильность (ATR) и аномальные свечи, объёмы, соотношение риска к прибыли по стопу и тейку.

Отклоняй сделку, если картина противоречивая или видны признаки ложного пробоя. \
Не придумывай данные, которых нет во входе. confidence — твоя уверенность от 0 до 1, \
что сделка в плюс с учётом стопа и тейка. reason — одно-два предложения по-русски."""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "approve": {"type": "boolean"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["approve", "confidence", "reason"],
    "additionalProperties": False,
}


@dataclass
class Decision:
    approve: bool
    confidence: float
    reason: str


def market_context(df: pd.DataFrame, i: int, candles: int) -> str:
    """Компактная таблица последних свечей с индикаторами — то, что увидит модель."""
    window = df.iloc[max(0, i - candles + 1): i + 1]
    cols = ["open", "high", "low", "close", "volume", "ema_fast", "ema_slow", "rsi", "atr"]
    return window[cols].round(2).to_csv()


class ClaudeFilter:
    def __init__(self, cfg: AIConfig, client: anthropic.Anthropic | None = None):
        self.cfg = cfg
        self.client = client or anthropic.Anthropic()

    def evaluate(self, symbol: str, timeframe: str, signal: Signal, df: pd.DataFrame, i: int) -> Decision:
        prompt = (
            f"Инструмент: {symbol}, таймфрейм {timeframe}.\n"
            f"Сигнал: {signal.side} по {signal.price:.2f}. Стоп {signal.stop:.2f}, "
            f"тейк {f'{signal.take:.2f}' if signal.take is not None else 'по сигналу на выход'}.\n"
            f"Причина сигнала: {signal.reason}\n\n"
            f"Последние {self.cfg.candles_context} свечей (CSV):\n{market_context(df, i, self.cfg.candles_context)}"
        )
        try:
            response = self.client.beta.messages.create(
                model=self.cfg.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                output_config={
                    "effort": self.cfg.effort,
                    "format": {"type": "json_schema", "schema": DECISION_SCHEMA},
                },
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError:
            log.error("ИИ-фильтр: неверный ключ Anthropic API — сделка пропущена")
            return Decision(False, 0.0, "ошибка авторизации API")
        except anthropic.RateLimitError:
            log.warning("ИИ-фильтр: лимит запросов — сделка пропущена")
            return Decision(False, 0.0, "лимит API")
        except anthropic.APIStatusError as e:
            log.warning("ИИ-фильтр: ошибка API %s — сделка пропущена", e.status_code)
            return Decision(False, 0.0, f"ошибка API {e.status_code}")
        except anthropic.APIConnectionError:
            log.warning("ИИ-фильтр: нет связи с API — сделка пропущена")
            return Decision(False, 0.0, "нет связи с API")

        if response.stop_reason == "refusal":
            return Decision(False, 0.0, "модель отказалась отвечать")
        if response.stop_reason == "max_tokens":
            return Decision(False, 0.0, "ответ модели обрезан")

        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return Decision(False, 0.0, "некорректный ответ модели")

        confidence = max(0.0, min(1.0, float(data["confidence"])))
        approve = bool(data["approve"]) and confidence >= self.cfg.min_confidence
        return Decision(approve, confidence, str(data["reason"]))
