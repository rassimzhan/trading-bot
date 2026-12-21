"""Живая торговля без реальных денег.

Два режима:
- sim     — бот читает реальные свечи Binance, но сделки ведёт в своём виртуальном балансе;
            ключи биржи не нужны.
- testnet — ордера реально уходят на Binance Spot Testnet (тестовые деньги);
            нужны ключи с testnet.binance.vision.

Бот просыпается после закрытия каждой свечи, проверяет стоп/тейк и ищет новый сигнал.
Состояние хранится в state.json, поэтому перезапуск не теряет открытую позицию.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Config
from .data import make_exchange, make_market_data, to_frame
from .notify import Notifier
from .risk import make_guard, position_size
from .strategy import make_strategy

log = logging.getLogger(__name__)


@dataclass
class State:
    cash: float
    qty: float = 0.0
    entry: float = 0.0
    stop: float = 0.0
    take: float = 0.0
    last_candle: str = ""

    @classmethod
    def load(cls, path: Path, starting_balance: float) -> "State":
        if path.exists():
            return cls(**json.loads(path.read_text()))
        return cls(cash=starting_balance)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))


class PaperTrader:
    def __init__(self, cfg: Config, mode: str = "sim", ai_filter=None, state_path: str = "state.json",
                 notifier: Notifier | None = None):
        if mode not in ("sim", "testnet"):
            raise ValueError("mode должен быть sim или testnet")
        self.cfg, self.mode, self.ai = cfg, mode, ai_filter
        self.strategy = make_strategy(cfg.strategy)
        if cfg.strategy.allow_short:
            log.warning("allow_short включён, но бумажная торговля идёт на споте — шорт-сигналы будут пропускаться")
        self.guard = make_guard(cfg.risk)
        self.state_path = Path(state_path)
        self.state = State.load(self.state_path, cfg.starting_balance)
        # Рыночные данные всегда с основной биржи (публичные, без ключей)
        self.market = make_market_data()
        self.broker = make_exchange(True, cfg.api_key, cfg.api_secret) if mode == "testnet" else None
        self.notifier = notifier or Notifier()
        self._last_error_alert = 0.0

    def _event(self, text: str) -> None:
        """Важное событие: в лог и в Telegram."""
        log.info(text)
        self.notifier.send(f"[{self.cfg.symbol} {self.mode}] {text}")

    # --- исполнение -------------------------------------------------------
    def _buy(self, qty: float, price: float) -> tuple[float, float]:
        if self.broker:
            order = self.broker.create_market_buy_order(self.cfg.symbol, qty)
            price = float(order.get("average") or price)
            qty = float(order.get("filled") or qty)
        cost = qty * price * (1 + self.cfg.risk.fee_rate)
        self.state.cash -= cost
        return price, qty

    def _sell(self, price: float) -> float:
        qty = self.state.qty
        if self.broker:
            order = self.broker.create_market_sell_order(self.cfg.symbol, qty)
            price = float(order.get("average") or price)
        proceeds = qty * price * (1 - self.cfg.risk.fee_rate)
        pnl = proceeds - qty * self.state.entry * (1 + self.cfg.risk.fee_rate)
        self.state.cash += proceeds
        self.state.qty = 0.0
        return pnl

    # --- один шаг ---------------------------------------------------------
    def step(self) -> None:
        rows = self.market.fetch_ohlcv(self.cfg.symbol, self.cfg.timeframe, limit=self.strategy.warmup + 100)
        df = to_frame(rows).iloc[:-1]  # последняя свеча ещё не закрыта — отбрасываем
        candle_id = str(df.index[-1])
        if candle_id == self.state.last_candle:
            return
        self.state.last_candle = candle_id
        data = self.strategy.prepare(df)
        last = data.iloc[-1]
        price = float(self.market.fetch_ticker(self.cfg.symbol)["last"])

        if self.state.qty > 0:
            if last["low"] <= self.state.stop or price <= self.state.stop:
                self._event(f"СТОП: продали по {price:.2f}, PnL {self._sell(price):+.2f} USDT")
            elif self.state.take and (last["high"] >= self.state.take or price >= self.state.take):
                self._event(f"ТЕЙК: продали по {price:.2f}, PnL {self._sell(price):+.2f} USDT")

        equity = self.state.cash + self.state.qty * price
        self.guard.update(data.index[-1].date(), equity)
        sig = self.strategy.signal_at(data, len(data) - 1, 1 if self.state.qty > 0 else 0)

        if sig and sig.side == "sell" and self.state.qty > 0:
            self._event(f"ВЫХОД по сигналу ({sig.reason}): PnL {self._sell(price):+.2f} USDT")
        elif sig and sig.side == "buy" and self.state.qty == 0:
            if self.guard.halted:
                self._event("Дневной лимит убытка достигнут — новые сделки до завтра не открываем")
            else:
                approved, note = True, ""
                if self.ai:
                    d = self.ai.evaluate(self.cfg.symbol, self.cfg.timeframe, sig, data, len(data) - 1)
                    approved, note = d.approve, f"ИИ ({d.confidence:.2f}): {d.reason}"
                if not approved:
                    self._event(f"Сигнал на покупку отклонён. {note}")
                else:
                    stop = price - (sig.price - sig.stop)
                    take = price + (sig.take - sig.price) if sig.take is not None else 0.0
                    qty = position_size(self.state.cash, price, stop, self.cfg.risk.risk_per_trade)
                    if qty > 0:
                        fill, filled = self._buy(qty, price)
                        self.state.qty, self.state.entry = filled, fill
                        self.state.stop, self.state.take = stop, take
                        self._event(f"ПОКУПКА {filled:.6f} по {fill:.2f}, стоп {stop:.2f}, тейк "
                                    f"{f'{take:.2f}' if take else 'по сигналу'}. {sig.reason} {note}".strip())

        self.state.save(self.state_path)
        log.info("Свеча %s | цена %.2f | капитал %.2f", candle_id, price, self.state.cash + self.state.qty * price)

    def run_forever(self, poll_seconds: int = 60) -> None:
        self._event(f"Старт: стратегия {self.cfg.strategy.kind}, таймфрейм {self.cfg.timeframe}, "
                    f"ИИ-фильтр {'вкл' if self.ai else 'выкл'}, капитал {self.state.cash:.2f} USDT")
        while True:
            try:
                self.step()
            except Exception as e:  # сеть/биржа упала — не умираем, пробуем на следующем круге
                log.exception("Ошибка шага, повтор через %s с", poll_seconds)
                if time.time() - self._last_error_alert > 3600:  # не спамим: не чаще раза в час
                    self._last_error_alert = time.time()
                    self.notifier.send(f"[{self.cfg.symbol}] Ошибка: {type(e).__name__}. Бот продолжает работу.")
            time.sleep(poll_seconds)
