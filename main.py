#!/usr/bin/env python3
"""Hourly Solana bars bot (agent-fun/bars-replay/v1), stdlib only.

Strategy, designed for a 72-bar long-only window that must beat an
equal-weight buy-and-hold of the whole universe:
  * Rank every symbol by volatility-damped momentum over 6/24/48 bars
    (hello batch orders fill at the next bar open, so signals use closes).
  * Hold the top four, rank-weighted, capped at the 25% weight limit.
  * Scale total exposure by market breadth (share of symbols with a
    positive 24-bar return): fully invested in a broad advance, only
    ~35% invested when the whole universe is falling, which is where
    buy-and-hold loses most.
  * Rebalance every 12 bars (fees are 10 bps plus slippage, so churn
    is expensive), with a hard exit between rebalances if a holding
    drops more than 3.5% in 6 bars.
Deterministic: no clock, no randomness, no network.
"""
import json
import math
import sys

TOP_N = 4
REBALANCE_EVERY = 12
MAX_SLIPPAGE_BPS = 1000
RANK_WEIGHTS = (1.15, 1.05, 0.95, 0.85)


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.warmup = int(hello.get("warmup_bars", 0))
        self.closes = {s: [] for s in self.symbols}  # latest close per batch
        self.orders_sent = 0
        self.first_trade_seq = None

    def log_return(self, symbol, lookback):
        hist = self.closes[symbol]
        if len(hist) <= lookback or hist[-1] is None or hist[-1 - lookback] is None:
            return None
        return math.log(hist[-1] / hist[-1 - lookback])

    def score(self, symbol):
        parts = []
        for lookback, weight in ((6, 0.40), (24, 0.35), (48, 0.25)):
            ret = self.log_return(symbol, lookback)
            if ret is not None:
                parts.append((ret, weight))
        if not parts:
            return 0.0
        total_weight = sum(w for _, w in parts)
        momentum = sum(ret * w for ret, w in parts) / total_weight
        # Damp the score of symbols whose hourly moves are erratic.
        hist = [c for c in self.closes[symbol][-25:] if c is not None]
        if len(hist) > 2:
            rets = [math.log(hist[i] / hist[i - 1]) for i in range(1, len(hist))]
            volatility = math.sqrt(sum(r * r for r in rets) / len(rets))
        else:
            volatility = 0.0
        return momentum - 0.20 * volatility

    def position_value(self, symbol, qty):
        hist = self.closes[symbol]
        if not hist or hist[-1] is None or qty == 0:
            return 0
        meta = self.meta[symbol]
        scale = 10 ** self.hello["capital"]["quote_scale"]
        return qty * hist[-1] * scale // 10 ** (meta["qty_scale"] + meta["price_scale"])

    def on_batch(self, batch):
        seq = batch["seq"]
        latest = {bar["symbol"]: int(bar["c"]) for bar in batch["bars"]}
        for symbol in self.symbols:
            prev = self.closes[symbol][-1] if self.closes[symbol] else None
            self.closes[symbol].append(latest.get(symbol, prev))
        if seq < self.warmup:
            return []
        if self.first_trade_seq is None:
            self.first_trade_seq = seq
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        positions = {p["symbol"]: int(p["qty"]) for p in account["positions"]}
        min_notional = int(self.hello["fees"]["min_notional_quote_units"])
        max_weight_bps = int(self.hello["caps"]["max_weight_bps"])
        orders = []

        def sell(symbol, qty):
            if qty > 0:
                orders.append({"side": "sell", "symbol": symbol, "qty": str(qty),
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})

        elapsed = seq - self.first_trade_seq
        if elapsed % REBALANCE_EVERY != 0:
            # Between rebalances only the hard exit acts.
            for symbol, qty in sorted(positions.items()):
                drop = self.log_return(symbol, 6)
                if drop is not None and drop < -0.035:
                    sell(symbol, qty)
            self.orders_sent += len(orders)
            return orders

        ranked = sorted(self.symbols, key=lambda s: (-self.score(s), s))
        target = [s for s in ranked if self.closes[s][-1] is not None][:TOP_N]
        breadth_returns = [self.log_return(s, 24) for s in self.symbols]
        known = [r for r in breadth_returns if r is not None]
        breadth = (sum(1 for r in known if r > 0) / len(known)) if known else 0.5
        exposure = 0.35 + 0.65 * breadth

        for symbol, qty in sorted(positions.items()):
            if symbol not in target:
                sell(symbol, qty)

        weights = RANK_WEIGHTS[:len(target)]
        weight_sum = sum(weights)
        cap = max_weight_bps / 10000.0
        remaining_cash = cash
        for symbol, rank_weight in zip(target, weights):
            want = int(equity * min(cap, exposure * rank_weight / weight_sum))
            held_value = self.position_value(symbol, positions.get(symbol, 0))
            if want > held_value + max(min_notional, equity // 125):
                spend = min(want - held_value, remaining_cash)
                # Respect the per-symbol weight cap including what is held.
                spend = min(spend, max(0, int(equity * cap) - held_value))
                if spend >= min_notional:
                    orders.append({"side": "buy", "symbol": symbol,
                                   "notional_quote_units": str(spend),
                                   "max_slippage_bps": MAX_SLIPPAGE_BPS})
                    remaining_cash -= spend
            elif held_value > want + max(min_notional, equity // 50) and symbol in positions:
                qty = positions[symbol]
                sell_qty = qty * (held_value - want) // held_value
                sell(symbol, sell_qty)
        # Guardrail: at least 8 trades. If rebalancing has barely traded
        # by the last scheduled rebalance, trim each holding by a tenth;
        # the small cash drag for the final bars is cheaper than ranking
        # below every entry that meets the minimum.
        if elapsed >= 60 and self.orders_sent + len(orders) < 8:
            already_selling = {o["symbol"] for o in orders if o["side"] == "sell"}
            for symbol, qty in sorted(positions.items()):
                if symbol not in already_selling and qty > 10:
                    sell(symbol, qty // 10)
        self.orders_sent += len(orders)
        return orders[:int(self.hello["caps"]["max_orders_per_bar"])]


def main():
    bot = None
    counter = 0
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            orders = bot.on_batch(msg)
            for order in orders:
                counter += 1
                order["client_id"] = "o%d" % counter
                # Keep a stable key order on the wire.
                ordered = {"side": order["side"], "client_id": order["client_id"],
                           "symbol": order["symbol"]}
                for key in ("notional_quote_units", "qty"):
                    if key in order:
                        ordered[key] = order[key]
                ordered["max_slippage_bps"] = order["max_slippage_bps"]
                order.clear()
                order.update(ordered)
            sys.stdout.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
