"""Риск-менеджмент: размер позиции и дневной стоп. Это главное, что сохраняет депозит."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .config import RiskConfig


def position_size(balance: float, entry: float, stop: float, risk_per_trade: float, direction: int = 1) -> float:
    """Сколько монет взять, чтобы при срабатывании стопа потерять ровно risk_per_trade капитала.

    Работает для лонга (стоп ниже входа) и шорта (стоп выше), направление задаёт direction.
    Позиция не может стоить больше всего баланса (без плеча).
    """
    distance = (entry - stop) * direction
    if entry <= 0 or distance <= 0:
        return 0.0
    risk_amount = balance * risk_per_trade
    qty = risk_amount / distance
    max_qty = balance / entry
    return max(0.0, min(qty, max_qty))


@dataclass
class DailyLossGuard:
    """Останавливает торговлю на день после потери max_daily_loss от баланса на начало дня."""
    max_daily_loss: float
    _day: date | None = None
    _day_start_balance: float = 0.0
    _halted: bool = field(default=False)

    def update(self, today: date, balance: float) -> None:
        if today != self._day:
            self._day = today
            self._day_start_balance = balance
            self._halted = False
        elif balance <= self._day_start_balance * (1 - self.max_daily_loss):
            self._halted = True

    @property
    def halted(self) -> bool:
        return self._halted


def make_guard(cfg: RiskConfig) -> DailyLossGuard:
    return DailyLossGuard(max_daily_loss=cfg.max_daily_loss)
