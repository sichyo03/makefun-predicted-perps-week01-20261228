"""Pure strategy logic for the Predicted Perps Week 01 entry.

No network access lives here. The live runner feeds this module a market
snapshot of the form::

    {name: {"ret24": float, "funding": float, "vol": float}}

where ``ret24`` is the 24h return (mark / prevDay - 1), ``funding`` is the
hourly funding rate as a fraction (0.0005 == 0.05%/hour) and ``vol`` is the
24h notional volume in USD. It returns a target book of signed USD notionals.

Book shape (short-biased, mirroring the provisional leaderboard pattern):
  * fade-short    : 4 highest 24h returns, -45% of capital basis each
  * weakness-short: 2 lowest 24h returns,  -30% of capital basis each
  * bounce-long   : 3 lowest 24h returns still above -6%, +35% each

Gross target is about 345% of basis and net about -135% of basis when all
nine names pass. The capital basis is capped at the $100,000 starting paper
equity, so take-profit proceeds are never recycled into larger buys.

The universe is exactly the nine perps registered on predicted.gg
(``/v1/instruments``); anything else (e.g. ADA-PERP) is rejected with
HTTP 422 ``unknown_symbol``, so it must never enter the book. When a name is
filtered out (volume, funding, cooldown, or the bounce return floor), the
next ranked name that passes fills its leg; if fewer than nine names pass,
the book is simply smaller than nine names.

After a position exits on its stop-loss or take-profit, that symbol sits out
a 6-hour cooldown: it is excluded from the target book (the next ranked name
fills its leg) and cannot be reopened or added to until the cooldown expires.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

# Exactly the nine perps registered on predicted.gg (/v1/instruments),
# each traded as <BASE>-PERP.HYPERLIQUID. No other base may be ordered:
# unregistered symbols are rejected with HTTP 422 unknown_symbol.
UNIVERSE = (
    "BTC", "DOGE", "ETH", "HYPE", "NEAR", "SOL", "UNI", "XRP", "ZEC",
)

STARTING_EQUITY = 100_000.0

FADE_COUNT = 4
FADE_WEIGHT = -0.45
WEAKNESS_COUNT = 2
WEAKNESS_WEIGHT = -0.30
BOUNCE_COUNT = 3
BOUNCE_WEIGHT = 0.35
BOUNCE_MIN_RET24 = -0.06  # only long names that fell less than 6% in 24h

MIN_VOLUME_24H = 3_000_000.0
FUNDING_LIMIT = 0.0005  # 0.05%/hour; paying more than this is not worth it

DAY_LOCK_PCT = 0.045    # +4.5% on the UTC day -> flatten and lock the day
DAY_STOP_PCT = -0.03    # -3% on the UTC day -> flatten for the rest of the day
WEEK_LOCK_EQUITY = 112_000.0
FINAL_FLATTEN_AT = datetime(2027, 1, 2, 22, 30, tzinfo=timezone.utc)

STOP_ADVERSE_PCT = 0.05   # close a position 5% adverse from recorded entry
TAKE_PROFIT_PCT = 0.07    # close a position 7% favourable from recorded entry

COOLDOWN_HOURS = 6
COOLDOWN_DURATION = timedelta(hours=COOLDOWN_HOURS)


def should_start_cooldown(exit_reason: str | None) -> bool:
    """True when an exit reason starts the per-symbol cooldown."""
    return exit_reason in ("stop", "take_profit")


def cooldown_until(now: datetime) -> datetime:
    """Return when a cooldown starting at ``now`` expires (now + 6 hours)."""
    return now + COOLDOWN_DURATION


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_cooldown_until(value) -> datetime | None:
    """Parse a stored cooldown expiry (datetime or ISO string) to UTC."""
    if isinstance(value, datetime):
        return _as_utc(value)
    if isinstance(value, str):
        try:
            return _as_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
        except ValueError:
            return None
    return None


def is_on_cooldown(name: str, cooldowns: dict | None, now: datetime) -> bool:
    """True while ``name``'s cooldown expiry is still in the future.

    ``cooldowns`` maps name -> expiry (datetime or ISO string), as persisted
    by the live runner. At the exact expiry moment the symbol is free again.
    """
    if not cooldowns:
        return False
    until = _parse_cooldown_until(cooldowns.get(name))
    return until is not None and _as_utc(now) < until


def active_cooldown_names(cooldowns: dict | None, now: datetime) -> set:
    """Return the set of names still on cooldown at ``now``."""
    if not cooldowns:
        return set()
    return {name for name in cooldowns if is_on_cooldown(name, cooldowns, now)}


def prune_cooldowns(cooldowns: dict | None, now: datetime) -> dict:
    """Return only the unexpired cooldown entries, values unchanged."""
    if not cooldowns:
        return {}
    active = active_cooldown_names(cooldowns, now)
    return {name: value for name, value in cooldowns.items()
            if name in active}


def capital_basis(equity: float) -> float:
    """Sizing basis: current equity, but never above the starting $100k.

    Capping the basis means profits are banked, not re-bought with.
    """
    if equity <= 0:
        return 0.0
    return min(float(equity), STARTING_EQUITY)


def _eligible(name: str, data: dict) -> bool:
    if name not in UNIVERSE:
        return False
    try:
        vol = float(data.get("vol", 0.0))
        float(data["ret24"])
        float(data.get("funding", 0.0))
    except (TypeError, ValueError, KeyError):
        return False
    return vol >= MIN_VOLUME_24H


def _short_ok(data: dict) -> bool:
    # Shorting into very negative funding means paying shorts' counterparty.
    return float(data.get("funding", 0.0)) >= -FUNDING_LIMIT


def _long_ok(data: dict) -> bool:
    # Longing into very positive funding means paying longs' counterparty.
    return float(data.get("funding", 0.0)) <= FUNDING_LIMIT


def target_weights(market: dict, excluded=None) -> dict:
    """Return {name: signed weight of capital basis} for the target book.

    A name can only appear on one side. Priority when ranks overlap:
    fade-short first, then weakness-short, then bounce-long; each leg fills
    from the next names in its ranking when a candidate is taken or filtered.
    If fewer than nine names pass the volume/funding/return filters, the
    book holds fewer than nine names rather than forcing a filtered name in.

    Names in ``excluded`` (e.g. symbols still on stop/take-profit cooldown)
    never enter the book; the next ranked name fills their leg instead.
    """
    excluded = set(excluded or ())
    names = [name for name, data in market.items()
             if name not in excluded and _eligible(name, data)]
    by_ret_desc = sorted(names, key=lambda n: float(market[n]["ret24"]),
                         reverse=True)
    by_ret_asc = list(reversed(by_ret_desc))
    # The strongest movers are fade candidates, never bounce longs: if one
    # is filtered out of the fade leg by funding, the book shrinks instead
    # of longing the most stretched name in the universe.
    fade_ranked = set(by_ret_desc[:FADE_COUNT])

    weights: dict = {}

    # 1) Fade the strongest 24h movers.
    for name in by_ret_desc:
        if len(weights) >= FADE_COUNT:
            break
        if _short_ok(market[name]):
            weights[name] = FADE_WEIGHT

    # 2) Short the weakest names (continuation).
    added = 0
    for name in by_ret_asc:
        if added >= WEAKNESS_COUNT:
            break
        if name in weights or not _short_ok(market[name]):
            continue
        weights[name] = WEAKNESS_WEIGHT
        added += 1

    # 3) Long oversold-but-not-crashing names for a bounce.
    added = 0
    for name in by_ret_asc:
        if added >= BOUNCE_COUNT:
            break
        if (name in weights or name in fade_ranked
                or not _long_ok(market[name])):
            continue
        if float(market[name]["ret24"]) <= BOUNCE_MIN_RET24:
            continue
        weights[name] = BOUNCE_WEIGHT
        added += 1

    return weights


def target_book(market: dict, equity: float, excluded=None) -> dict:
    """Return {name: signed target notional in USD} for the given equity.

    ``excluded`` names (on cooldown) are left out of the book entirely.
    """
    basis = capital_basis(equity)
    if basis <= 0:
        return {}
    return {name: weight * basis
            for name, weight in target_weights(market, excluded).items()}


def guard_action(now: datetime, equity: float,
                 day_start_equity: float | None) -> str | None:
    """Return the flatten guard that fires now, or None.

    Order matters: the permanent week lock and the final flatten outrank the
    daily guards. ``now`` must be timezone-aware (UTC expected).
    """
    if equity >= WEEK_LOCK_EQUITY:
        return "week_lock"
    if now >= FINAL_FLATTEN_AT:
        return "final_flatten"
    if day_start_equity and day_start_equity > 0:
        day_pnl_pct = equity / day_start_equity - 1.0
        if day_pnl_pct >= DAY_LOCK_PCT - 1e-9:
            return "day_lock"
        if day_pnl_pct <= DAY_STOP_PCT + 1e-9:
            return "day_stop"
    return None


def position_exit_reason(entry_price: float, mark_price: float,
                         qty: float) -> str | None:
    """Return 'stop', 'take_profit' or None for one open position.

    ``qty`` is signed: positive is long, negative is short.
    """
    if entry_price <= 0 or mark_price <= 0 or qty == 0:
        return None
    move = mark_price / entry_price - 1.0
    favourable = move if qty > 0 else -move
    if favourable <= -STOP_ADVERSE_PCT + 1e-9:
        return "stop"
    if favourable >= TAKE_PROFIT_PCT - 1e-9:
        return "take_profit"
    return None
