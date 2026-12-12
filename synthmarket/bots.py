"""synthmarket bots, registered into ``uwtc.bots.registry.BOT_TYPES`` at import.

* ``flow_market_maker`` (:class:`FlowMarketMaker`): learns its reference price only from
  the public trade tape (price, qty, aggressor side) and its own inventory.
* ``target_trader`` (:class:`TargetTrader`): informed trader that sees the target schedule.
* ``resting_drift_trader`` (:class:`RestingDriftTrader`): posts never-cancelled resting limits
  around the target schedule; on its own it forms the simplest drift world.
"""

from __future__ import annotations

import math

from uwtc.bots.base import Bot, BotContext
from uwtc.bots.behaviors import resolve_symbols
from uwtc.bots.registry import BOT_TYPES
from uwtc.exchange.types import Side


class FlowMarketMaker(Bot):
    """Ladder quoted around a reference learned from public order flow.

    For every new public trade (price ``p``, size ``q``, aggressor sign ``s``)::

        ref <- ref + ewma_alpha * (p - ref)                       # follow prints
        ref <- ref * (1 + s * min(kyle_bps_per_unit * q, kyle_max_bps) / 1e4)   # Kyle impact

    Quotes are centred on ``ref * (1 - skew_bps_per_unit * inventory / 1e4)``. There is no
    off-book hedging and the bot never reads the target schedule.

    Combining ``ewma_alpha > 0`` with inventory skew makes ``ref`` ratchet towards its own
    skewed quotes (drift proportional to inventory, which noise flow does not revert), so
    prices become trending even with no information in the market. Default is pure Kyle.
    """

    default_params = {
        "symbols": "equities",
        "interval_ms": 200,
        "ewma_alpha": 0.0,
        "kyle_bps_per_unit": 0.3,
        "kyle_max_bps": 30.0,
        "half_spread_bps": 5.0,
        "levels": 3,
        "level_spacing_bps": 4.0,
        "size": 20,
        "skew_bps_per_unit": 0.02,
        "max_skew_bps": 50.0,
        "max_inventory": 1_000_000,
        "requote_ticks": 1,
    }

    def on_round_start(self, ctx: BotContext) -> None:
        self.symbols = resolve_symbols(ctx, self.p["symbols"])
        self.ref = {s: float(ctx.engine.public_mark(s)) for s in self.symbols}
        self._cursor = 0

    def _learn(self, ctx: BotContext) -> None:
        p = self.p
        log = ctx.engine.trade_log
        n = len(log)
        if self._cursor >= n:
            return
        a, k, kmax = p["ewma_alpha"], p["kyle_bps_per_unit"], p["kyle_max_bps"]
        for i in range(self._cursor, n):
            tr = log[i]
            r = self.ref.get(tr["symbol"])
            if r is None:
                continue
            r += a * (tr["price"] - r)
            imp = min(k * tr["qty"], kmax) / 1e4
            r *= 1 + imp if tr["aggressor"] == "buy" else 1 - imp
            self.ref[tr["symbol"]] = r
        self._cursor = n

    def _desired(self, ctx: BotContext, sym: str) -> list[tuple[Side, int, int]]:
        p = self.p
        inv = ctx.position(sym)
        skew = max(-p["max_skew_bps"], min(p["max_skew_bps"], p["skew_bps_per_unit"] * inv))
        center = self.ref[sym] * (1 - skew / 1e4)
        t = ctx.tick
        out = []
        for i in range(p["levels"]):
            off = (p["half_spread_bps"] + i * p["level_spacing_bps"]) / 1e4
            bid = int(math.floor(center * (1 - off) / t)) * t
            ask = int(math.ceil(center * (1 + off) / t)) * t
            if ask <= bid:
                ask = bid + t
            if inv < p["max_inventory"] and bid > 0:
                out.append((Side.BUY, bid, p["size"]))
            if inv > -p["max_inventory"]:
                out.append((Side.SELL, ask, p["size"]))
        return out

    def on_tick(self, ctx: BotContext) -> None:
        self._learn(ctx)
        tol = self.p["requote_ticks"] * ctx.tick
        for sym in self.symbols:
            if not ctx.tradable(sym):
                continue
            desired = self._desired(ctx, sym)
            current = ctx.open_orders(sym)
            if len(current) == len(desired):
                cur = sorted((o.side.value, o.price) for o in current)
                des = sorted((s.value, px) for s, px, _ in desired)
                if all(a[0] == b[0] and abs(a[1] - b[1]) < tol for a, b in zip(cur, des)) and \
                        all(o.remaining * 2 >= self.p["size"] for o in current):
                    continue
            ctx.cancel_all(sym)
            book = ctx.book(sym)
            best_bid, best_ask = book.best_bid(), book.best_ask()
            placed: set[tuple[Side, int]] = set()
            for side, px, qty in desired:
                # Post-only: never cross other participants' resting quotes.
                if side is Side.BUY and best_ask is not None and px >= best_ask:
                    px = best_ask - ctx.tick
                elif side is Side.SELL and best_bid is not None and px <= best_bid:
                    px = best_bid + ctx.tick
                if px <= 0 or (side, px) in placed:
                    continue
                placed.add((side, px))
                ctx.submit(sym, side, qty, px, "limit")


class TargetTrader(Bot):
    """Informed trader: arrives with probability ``arrivals_per_bar * interval_ms / bar_ms``
    per tick and per symbol, observes ``F[bar - lag_steps] * exp(N(0, target_noise_bps))``
    and sends an IOC limit capped at ``F * (1 -/+ edge)`` when the book is through it."""

    default_params = {
        "symbols": "equities",
        "interval_ms": 100,
        "arrivals_per_bar": 0.3,
        "size_min": 10,
        "size_max": 30,
        "edge_bps": 5.0,
        "lag_steps": 1,
        "target_noise_bps": 0.0,
        "side": "both",
    }

    def on_round_start(self, ctx: BotContext) -> None:
        if self.p["side"] not in ("both", "buy", "sell"):
            raise ValueError(f"TargetTrader {self.name}: side must be both/buy/sell")
        self.symbols = resolve_symbols(ctx, self.p["symbols"])
        self.view = ctx.engine.target_view(self)
        self.prob = self.p["arrivals_per_bar"] * self.interval_ms / ctx.engine.bar_ms

    def on_tick(self, ctx: BotContext) -> None:
        p = self.p
        rng = ctx.rng
        eng = ctx.engine
        for sym in self.symbols:
            if not ctx.tradable(sym) or rng.random() >= self.prob:
                continue
            f = self.view.value(sym, eng.current_bar() - p["lag_steps"]) * 100.0
            if p["target_noise_bps"] > 0:
                f *= math.exp(rng.gauss(0.0, p["target_noise_bps"]) / 1e4)
            qty = rng.randint(p["size_min"], p["size_max"])
            e = p["edge_bps"] / 1e4
            t = ctx.tick
            book = ctx.book(sym)
            ask, bid = book.best_ask(), book.best_bid()
            if p["side"] != "sell" and ask is not None and ask < f * (1 - e):
                ctx.submit(sym, Side.BUY, qty, int(math.floor(f * (1 - e) / t)) * t, "ioc")
            elif p["side"] != "buy" and bid is not None and bid > f * (1 + e):
                ctx.submit(sym, Side.SELL, qty, int(math.ceil(f * (1 + e) / t)) * t, "ioc")


class RestingDriftTrader(TargetTrader):
    """Simplest price former: posts resting limit orders around its internal target.

    Arrives with probability ``arrivals_per_bar * interval_ms / bar_ms`` per tick and per symbol,
    picks a side, and posts a limit at ``F * (1 + u)`` (buy) or ``F * (1 - u)`` (sell) with
    ``u ~ U(-depth_bps, cross_bps) / 1e4``: most orders rest behind F, some reach through it and
    trade against older resting orders. With a drifting F this is the whole price process.

    Optional (both off by default, which never cancels and sees F exactly):

    * ``target_noise_bps``: each order is centred on ``F * exp(N(0, target_noise_bps) / 1e4)``.
    * ``cancel_checks_per_bar`` / ``cancel_bps``: with probability ``cancel_checks_per_bar * interval_ms / bar_ms``
      per tick and per symbol, cancel this bot's resting orders priced more than ``cancel_bps`` from the current F.
    """

    default_params = {
        "symbols": "equities",
        "interval_ms": 100,
        "arrivals_per_bar": 0.5,
        "size_min": 1,
        "size_max": 10,
        "depth_bps": 20.0,
        "cross_bps": 10.0,
        "lag_steps": 0,
        "side": "both",
        "target_noise_bps": 0.0,
        "cancel_checks_per_bar": 0.0,
        "cancel_bps": 50.0,
    }

    def on_round_start(self, ctx: BotContext) -> None:
        super().on_round_start(ctx)
        self.cancel_prob = self.p["cancel_checks_per_bar"] * self.interval_ms / ctx.engine.bar_ms

    def _cancel_stale(self, ctx: BotContext, sym: str, f: float) -> None:
        lim = self.p["cancel_bps"] / 1e4
        for o in ctx.open_orders(sym):
            if abs(o.price / f - 1.0) > lim:
                ctx.cancel(o.order_id)

    def on_tick(self, ctx: BotContext) -> None:
        p = self.p
        rng = ctx.rng
        eng = ctx.engine
        t = ctx.tick
        for sym in self.symbols:
            if not ctx.tradable(sym):
                continue
            if self.cancel_prob > 0 and rng.random() < self.cancel_prob:
                self._cancel_stale(ctx, sym, self.view.value(sym, eng.current_bar() - p["lag_steps"]) * 100.0)
            if rng.random() >= self.prob:
                continue
            f = self.view.value(sym, eng.current_bar() - p["lag_steps"]) * 100.0
            if p["target_noise_bps"] > 0:
                f *= math.exp(rng.gauss(0.0, p["target_noise_bps"]) / 1e4)
            u = rng.uniform(-p["depth_bps"], p["cross_bps"]) / 1e4
            buy = p["side"] == "buy" or (p["side"] == "both" and rng.random() < 0.5)
            qty = rng.randint(p["size_min"], p["size_max"])
            if buy:
                ctx.submit(sym, Side.BUY, qty, max(t, int(math.floor(f * (1 + u) / t)) * t), "limit")
            else:
                ctx.submit(sym, Side.SELL, qty, max(t, int(math.ceil(f * (1 - u) / t)) * t), "limit")


class BookBurstTrader(TargetTrader):
    """Flood one side of the book while upcoming-jump pressure is active.

    Reads ``pressure_view`` for the planted sign (F is flat pre-jump, so
    ``sign(F[b+1]-F[b])`` is zero). Modes:

    * ``steady`` (default): block-open ``burst_orders`` + per-bar ``topup_orders``.
    * ``impulse``: one huge dump at block open, then silence (spike flow).
    * ``ramp``: per-bar count ``ramp_start + ramp_step * phase`` grows through the block.
    """

    default_params = {
        "symbols": "equities",
        "interval_ms": 100,
        "persist_bars": 30,
        "mode": "steady",
        "burst_orders": 40,
        "topup_orders": 8,
        "ramp_start": 1,
        "ramp_step": 2,
        # Skip posts for phase < warmup_bars so 5-min bars that straddle a jump
        # have ~zero book-burst flow (dropped from direction_acc) → near-ceiling detectability.
        "warmup_bars": 0,
        "size_min": 5,
        "size_max": 15,
        "depth_bps": 8.0,
        "lag_steps": 0,
    }

    def on_round_start(self, ctx: BotContext) -> None:
        from .engine import EndogenousRoundEngine
        eng = ctx.engine
        if not isinstance(eng, EndogenousRoundEngine):
            raise TypeError(f"{type(self).__name__} requires EndogenousRoundEngine, got {type(eng).__name__}")
        self.view = eng.target_view(self)
        self.pressure = eng.pressure_view(self)
        self.symbols = resolve_symbols(ctx, self.p["symbols"])
        self._last_block = -1
        self._last_bar = -1
        self._buy_side = True

    def _pressure_buy(self, ctx: BotContext, sym: str) -> bool:
        eng = ctx.engine
        return self.pressure.value(sym, eng.current_bar() - self.p["lag_steps"]) >= 0.0

    def _post(self, ctx: BotContext, sym: str, buy: bool, n: int) -> None:
        t = ctx.tick
        f = self.view.value(sym, ctx.engine.current_bar() - self.p["lag_steps"]) * 100.0
        for _ in range(max(0, n)):
            u = ctx.rng.uniform(0.0, self.p["depth_bps"]) / 1e4
            qty = ctx.rng.randint(self.p["size_min"], self.p["size_max"])
            if buy:
                px = max(t, int(math.floor(f * (1.0 - u) / t)) * t)
                ctx.submit(sym, Side.BUY, qty, px, "limit")
            else:
                px = max(t, int(math.ceil(f * (1.0 + u) / t)) * t)
                ctx.submit(sym, Side.SELL, qty, px, "limit")

    def _orders_this_bar(self, phase: int, *, block_open: bool) -> int:
        warmup = max(0, int(self.p.get("warmup_bars", 0)))
        if int(phase) < warmup:
            return 0
        mode = str(self.p.get("mode", "steady")).lower()
        if mode == "impulse":
            # Fire once on the first postable bar of the block (phase == warmup).
            return int(self.p["burst_orders"]) if int(phase) == warmup else 0
        if mode == "ramp":
            # Count from postable phase so the ramp still reaches a large imbalance.
            adj = int(phase) - warmup
            return max(0, int(self.p["ramp_start"]) + int(self.p["ramp_step"]) * adj)
        if block_open or int(phase) == warmup:
            return int(self.p["burst_orders"])
        return int(self.p["topup_orders"])

    def on_tick(self, ctx: BotContext) -> None:
        eng = ctx.engine
        bar = eng.current_bar()
        H = max(1, int(self.p["persist_bars"]))
        block = bar // H  # one upcoming-jump block per H bars
        phase = bar % H
        for sym in self.symbols:
            if not ctx.tradable(sym):
                continue
            buy = self._pressure_buy(ctx, sym)
            if block != self._last_block:
                ctx.cancel_all(sym)
                self._buy_side = buy
                self._post(ctx, sym, self._buy_side, self._orders_this_bar(phase, block_open=True))
            elif bar != self._last_bar:
                if buy != self._buy_side:
                    ctx.cancel_all(sym)
                    self._buy_side = buy
                    self._post(ctx, sym, self._buy_side, self._orders_this_bar(phase, block_open=True))
                else:
                    n = self._orders_this_bar(phase, block_open=False)
                    if n > 0:
                        self._post(ctx, sym, self._buy_side, n)
        self._last_block = block
        self._last_bar = bar


class PhaseVolumeTrader(TargetTrader):
    """Dump extra resting size in the last fraction of each H-bar plateau.

    Makes DSL ``vwap(W)`` lag the current plateau (heavy volume still sits on the
    previous level), so ``neg(close - vwap)`` is a stronger upcoming-flip signal than
    equal-weight mean reversion.
    """

    default_params = {
        "symbols": "equities",
        "interval_ms": 100,
        "persist_bars": 30,
        "active_frac": 0.5,
        "arrivals_per_bar": 8.0,
        "size_min": 8,
        "size_max": 20,
        "depth_bps": 4.0,
        "lag_steps": 0,
    }

    def on_round_start(self, ctx: BotContext) -> None:
        from .engine import EndogenousRoundEngine
        eng = ctx.engine
        if not isinstance(eng, EndogenousRoundEngine):
            raise TypeError(f"{type(self).__name__} requires EndogenousRoundEngine, got {type(eng).__name__}")
        self.view = eng.target_view(self)
        self.symbols = resolve_symbols(ctx, self.p["symbols"])
        self._last_bar = -1

    def on_tick(self, ctx: BotContext) -> None:
        eng = ctx.engine
        bar = eng.current_bar()
        if bar == self._last_bar:
            return
        self._last_bar = bar
        H = max(1, int(self.p["persist_bars"]))
        phase = (bar % H) / H
        if phase < 1.0 - float(self.p["active_frac"]):
            return
        # Poisson-ish count of extra prints this bar.
        n = max(1, int(round(float(self.p["arrivals_per_bar"]))))
        t = ctx.tick
        for sym in self.symbols:
            if not ctx.tradable(sym):
                continue
            f = self.view.value(sym, bar - self.p["lag_steps"]) * 100.0
            for _ in range(n):
                u = ctx.rng.uniform(0.0, self.p["depth_bps"]) / 1e4
                qty = ctx.rng.randint(self.p["size_min"], self.p["size_max"])
                if ctx.rng.random() < 0.5:
                    px = max(t, int(math.floor(f * (1.0 - u) / t)) * t)
                    ctx.submit(sym, Side.BUY, qty, px, "limit")
                else:
                    px = max(t, int(math.ceil(f * (1.0 + u) / t)) * t)
                    ctx.submit(sym, Side.SELL, qty, px, "limit")


BOT_TYPES.setdefault("flow_market_maker", FlowMarketMaker)
BOT_TYPES.setdefault("target_trader", TargetTrader)
BOT_TYPES.setdefault("resting_drift_trader", RestingDriftTrader)
BOT_TYPES.setdefault("book_burst_trader", BookBurstTrader)
BOT_TYPES.setdefault("phase_volume_trader", PhaseVolumeTrader)
