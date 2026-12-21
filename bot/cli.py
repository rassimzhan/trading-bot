"""Командная строка: fetch / backtest / paper."""
from __future__ import annotations

import argparse
import logging
import sys

from .backtest import run_backtest
from .config import load_config
from .data import cache_path, fetch_ohlcv, load_csv, save_csv, synthetic_ohlcv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bot", description="ИИ-бот для торговли криптой на Binance")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="скачать историю свечей")
    f.add_argument("--days", type=int, default=365)

    b = sub.add_parser("backtest", help="прогнать стратегию по истории")
    b.add_argument("--synthetic", action="store_true", help="на случайных данных, без сети")
    b.add_argument("--ai", action="store_true", help="включить ИИ-фильтр (платные запросы к API)")
    b.add_argument("--last", type=int, default=0, help="взять только последние N свечей")

    t = sub.add_parser("tune", help="подбор параметров на обучении + проверка на новом периоде")
    t.add_argument("--symbols", default="BTC/USDT,ETH/USDT")
    t.add_argument("--split", default="2025-12-21", help="дата раздела обучение/проверка")

    pp = sub.add_parser("paper", help="торговля без реальных денег")
    pp.add_argument("--mode", choices=["sim", "testnet"], default="sim")
    pp.add_argument("--ai", action="store_true")
    pp.add_argument("--once", action="store_true", help="один шаг и выход (для cron)")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)

    if args.cmd == "fetch":
        df = fetch_ohlcv(cfg.symbol, cfg.timeframe, args.days)
        path = cache_path(cfg.data_dir, cfg.symbol, cfg.timeframe)
        save_csv(df, path)
        print(f"Сохранено {len(df)} свечей в {path}")
        return 0

    if args.cmd == "tune":
        from .tune import describe, tune
        datasets = {}
        for sym in args.symbols.split(","):
            path = cache_path(cfg.data_dir, sym, cfg.timeframe)
            if not path.exists():
                print(f"Нет данных {path}. Сначала fetch для {sym}", file=sys.stderr)
                return 1
            datasets[sym] = load_csv(path)
        report, buy_hold = tune(datasets, args.split, cfg)
        print(f"\nОбучение: до {args.split}. Проверка: после. Buy&hold на проверке: "
              + ", ".join(f"{k} {v}%" for k, v in buy_hold.items()))
        for h in report:
            title = f"{h['kind']} / {'лонг+шорт' if h['short'] else 'только лонг'}"
            if h["cfg"] is None:
                print(f"\n== {title}: ни одна комбинация не набрала {15} сделок на обучении")
                continue
            print(f"\n== {title}  (худший PF на обучении {h['train_worst_pf']})\n   {describe(h['cfg'])}")
            for sym, r in h["results"].items():
                for part in ("обучение", "проверка"):
                    m = r[part]
                    print(f"   {sym:>9} {part:>9}: доходность {m['доходность_%']:>7}%  просадка {m['макс_просадка_%']:>7}%  "
                          f"сделок {m['сделок']:>3} ({m['лонгов/шортов']})  винрейт {m['винрейт_%']:>5}%  PF {m['profit_factor']}")
        return 0

    ai = None
    if args.ai:
        from .ai_filter import ClaudeFilter
        ai = ClaudeFilter(cfg.ai)

    if args.cmd == "backtest":
        if args.synthetic:
            df = synthetic_ohlcv()
        else:
            path = cache_path(cfg.data_dir, cfg.symbol, cfg.timeframe)
            if not path.exists():
                print(f"Нет данных {path}. Сначала: python -m bot fetch", file=sys.stderr)
                return 1
            df = load_csv(path)
        if args.last:
            df = df.iloc[-args.last:]
        res = run_backtest(df, cfg, ai_filter=ai)
        print(f"\nБэктест {cfg.symbol} {cfg.timeframe}: {df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}")
        for k, v in res.metrics.items():
            print(f"  {k:>16}: {v}")
        if ai:
            print(f"  {'отклонено ИИ':>16}: {res.skipped_by_ai}")
        buy_hold = (df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100
        print(f"  {'buy&hold_%':>16}: {buy_hold:.2f}  ← для сравнения: просто купить и держать")
        return 0

    from .paper import PaperTrader
    from pathlib import Path
    Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)
    trader = PaperTrader(cfg, mode=args.mode, ai_filter=ai, state_path=str(Path(cfg.data_dir) / f"state_{args.mode}.json"))
    if args.once:
        trader.step()
    else:
        trader.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
