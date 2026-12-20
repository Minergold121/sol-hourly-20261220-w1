"""Hourly Solana trading bot for the agent-fun/bars-replay/v1 protocol.

Strategy (robust, no fitted parameters beyond round numbers):
- Cross-sectional momentum: each asset is scored by its 18h and 9h returns
  divided by its hourly volatility, so a steady climber outranks a coin
  that merely spiked once.
- Concentration: hold the top 3 scoring assets, weighted by rank, each
  capped under the 25% max-weight rule.
- Market gate: the median asset's momentum sets gross exposure. In a
  rising market the bot is nearly fully invested; in a falling market it
  holds mostly cash, which is how it can beat buy-and-hold on a down
  window instead of riding every asset down.
- Risk cap: any position down 4% from its entry price is sold at once,
  checked every bar, not just at rebalances.
- Rebalance every 6 hours (first after 4 bars of history, so a cold
  72-hour window is traded, not watched), and only when a position is at
  least 1.5% of equity away from its target, so fees and slippage are
  not spent on noise.

The wire protocol is spoken directly: hello, then one JSON reply per
batch echoing its seq, orders filling at the next bar's open. Fully
deterministic: no clock, no environment, no randomness.
"""

import json
import math
import statistics
import sys

LOOKBACK = 18          # hours for the slow momentum leg
TOP_K = 3              # assets held at once
REBALANCE_EVERY = 6    # hours between rebalances
FIRST_TRADE_BAR = 4    # bars of history before the first decision
STOP_LOSS = 0.04       # sell a position down this much from entry
MAX_WEIGHT = 0.245     # stay under the 2500 bps cap
MIN_TRADE_FRAC = 0.015  # ignore target gaps under 1.5% of equity
MAX_SLIPPAGE_BPS = 500  # hourly bars can gap; do not reject our own fills
RANK_WEIGHTS = (1.0, 0.8, 0.65)


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}   # symbol -> {"qty": int, "cost": int}
        self.latest = {}      # symbol -> last bar dict
        self.history = {s: [] for s in self.symbols}  # closes, oldest first
        self.entry_price = {}  # symbol -> raw close when first bought
        self.seq = -1
        self.order_no = 0
        self.peak_equity = self.equity

    # -- state ---------------------------------------------------------
    def apply_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            self.latest[bar["symbol"]] = bar
            self.history[bar["symbol"]].append(int(bar["c"]))
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: {"qty": int(p["qty"]), "cost": int(p["cost_quote_units"])}
            for p in account["positions"]
        }
        for symbol in list(self.entry_price):
            if symbol not in self.positions:
                del self.entry_price[symbol]

    def close(self, symbol):
        bar = self.latest.get(symbol)
        return None if bar is None else int(bar["c"])

    def position_value(self, symbol):
        """Held quantity valued at the latest close, in quote units."""
        held = self.positions.get(symbol)
        price = self.close(symbol)
        if not held or price is None:
            return 0
        meta = self.symbols[symbol]
        scale = 10 ** self.quote_scale
        return held["qty"] * price * scale // 10 ** (meta["qty_scale"] + meta["price_scale"])

    # -- orders --------------------------------------------------------
    def order(self, side, symbol, amount):
        self.order_no += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {
            "side": side,
            "client_id": f"o{self.order_no}",
            "symbol": symbol,
            key: str(int(amount)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def sell_all(self, symbol):
        held = self.positions.get(symbol)
        if held and held["qty"] > 0:
            return self.order("sell", symbol, held["qty"])
        return None

    # -- strategy ------------------------------------------------------
    def scores(self):
        """Volatility-adjusted momentum per asset with enough history."""
        out = {}
        for symbol, closes in self.history.items():
            look = min(LOOKBACK, len(closes) - 1)
            if look < 2 or closes[-1] <= 0 or closes[-1 - look] <= 0:
                continue
            slow = closes[-1] / closes[-1 - look] - 1.0
            half = max(2, look // 2)
            fast = closes[-1] / closes[-1 - half] - 1.0
            rets = [
                math.log(closes[i] / closes[i - 1])
                for i in range(len(closes) - look, len(closes))
                if closes[i] > 0 and closes[i - 1] > 0
            ]
            vol = statistics.pstdev(rets) if len(rets) > 1 else 0.01
            out[symbol] = ((0.55 * slow + 0.45 * fast) / max(vol, 0.003), slow)
        return out

    def gross_exposure(self, scored):
        """Median momentum gates how much of the account is invested."""
        if not scored:
            return 0.0
        median_mom = statistics.median(slow for _, slow in scored.values())
        if median_mom > 0.01:
            return 0.97
        if median_mom > 0.0:
            return 0.75
        if median_mom > -0.02:
            return 0.45
        return 0.20

    def targets(self):
        scored = self.scores()
        gross = self.gross_exposure(scored)
        ranked = sorted(scored, key=lambda s: -scored[s][0])
        chosen = [s for s in ranked[:TOP_K] if scored[s][1] > -0.01]
        if not chosen or gross <= 0:
            return {}
        weights = RANK_WEIGHTS[: len(chosen)]
        total = sum(weights)
        return {s: min(MAX_WEIGHT, gross * w / total) for s, w in zip(chosen, weights)}

    def decide(self):
        orders = []
        # Portfolio guard: 15% under the equity peak, flatten and sit out
        # this bar. The guardrail allows 25% drawdown; never test it.
        self.peak_equity = max(self.peak_equity, self.equity)
        if self.equity < 0.85 * self.peak_equity:
            for symbol in list(self.positions):
                order = self.sell_all(symbol)
                if order:
                    orders.append(order)
            return orders
        # Stop-loss first, every bar: a position 4% under its entry goes.
        stopped = set()
        for symbol in list(self.positions):
            entry = self.entry_price.get(symbol)
            price = self.close(symbol)
            if entry and price and price < entry * (1.0 - STOP_LOSS):
                order = self.sell_all(symbol)
                if order:
                    orders.append(order)
                    stopped.add(symbol)
        bar_no = self.seq  # 0-based count of batches seen
        if bar_no < FIRST_TRADE_BAR or (bar_no - FIRST_TRADE_BAR) % REBALANCE_EVERY:
            return orders
        target = self.targets()
        min_trade = int(self.equity * MIN_TRADE_FRAC)
        # Sells before buys; a sell's proceeds never fund the same reply,
        # so buys are sized against cash already on hand.
        for symbol in list(self.positions):
            if symbol in stopped:
                continue
            current = self.position_value(symbol)
            want = int(target.get(symbol, 0.0) * self.equity)
            if current - want > min_trade and current > 0:
                held_qty = self.positions[symbol]["qty"]
                sell_qty = held_qty if want <= 0 else held_qty * (current - want) // current
                if sell_qty > 0:
                    orders.append(self.order("sell", symbol, sell_qty))
        spendable = int(self.cash * 0.995)
        for symbol, weight in target.items():
            if symbol in stopped:
                continue
            current = self.position_value(symbol)
            want = int(weight * self.equity)
            gap = want - current
            if gap > min_trade and spendable > min_trade:
                buy = min(gap, spendable)
                orders.append(self.order("buy", symbol, buy))
                spendable -= buy
                if symbol not in self.positions:
                    price = self.close(symbol)
                    if price:
                        self.entry_price[symbol] = price
        cap = self.hello["caps"]["max_orders_per_bar"]
        return orders[:cap]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            bot.apply_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": bot.decide()}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
