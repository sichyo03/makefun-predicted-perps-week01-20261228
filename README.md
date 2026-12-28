# Venka Perps Week — Fade the Stretch, Short the Weak, Bounce the Oversold

[![make.fun competition](https://make.fun/badge/predicted-perps-week-01.svg)](https://make.fun/bounty/predicted-perps-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-perps-week-01)
[![make.fun rank](https://make.fun/badge/predicted-perps-week-01/sichyo03/makefun-predicted-perps-week01-20261228/rank.svg)](https://make.fun/bounty/predicted-perps-week-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=predicted-perps-week-01)
[![make.fun reward](https://make.fun/badge/predicted-perps-week-01/sichyo03/makefun-predicted-perps-week01-20261228/reward.svg)](https://make.fun/bounty/predicted-perps-week-01?utm_source=github&utm_medium=readme&utm_campaign=predicted-perps-week-01)

Entry for the make.fun **Predicted Perps Week 01** bounty: a short-biased
Hyperliquid perpetuals book traded on predicted.gg paper equity.

## Setup

- Paper capital: **$100,000**. Sizing basis is `min(equity, 100000)` — profits
  are banked, never recycled into larger buys.
- **Perps only**: `<BASE>-PERP.HYPERLIQUID`, `asset_class: crypto`. No spot
  orders are ever sent.
- Universe: exactly the 9 perps registered on predicted.gg
  (`/v1/instruments`) — BTC, DOGE, ETH, HYPE, NEAR, SOL, UNI, XRP, ZEC —
  filtered to 24h volume ≥ $3M. Unregistered symbols (e.g. ADA-PERP) are
  rejected with HTTP 422 `unknown_symbol` and are never ordered.

## Strategy

Every 5 minutes the bot ranks the universe by 24h return
(`markPx / prevDayPx - 1`) and builds a nine-name target book:

| Leg | Names | Weight each |
| --- | --- | --- |
| Fade-short (strongest 24h movers) | 4 | −45% of basis |
| Weakness-short (weakest 24h movers) | 2 | −30% of basis |
| Bounce-long (most oversold, still above −6%) | 3 | +35% of basis |

- Target **gross ≈ 345% of basis** (effective leverage ≈ 3.45x, inside the
  platform's 5x cap) and **net ≈ −135% of basis** — short-biased, like the
  provisional leaderboard leaders.
- Funding guard: no long when funding > +0.05%/hour, no short when funding
  < −0.05%/hour. A name never sits on both sides; priority is
  fade-short > weakness-short > bounce-long. When a name is filtered out,
  the next ranked name that passes fills its leg; if fewer than nine names
  pass, the book is smaller than nine names.
- Rebalance only when a name drifts more than 8% of basis from target (or the
  book is empty). Closes/reductions go before opens/adds, and every order is
  sliced to at most **$20,000 notional** (also under the 25%-of-equity cap).
- Every order is tagged `mf1.<COMMIT8>.<counter>`; the counter is persisted
  and incremented before each POST, and a dropped POST is never blind-retried
  — the order list is checked for the tag first. An order rejected with an
  HTTP 4xx is logged with its error body and skipped, and the tick continues
  with the next name; only an unconfirmed connection error stops the tick.
  Read-only requests retry HTTP 429 with a longer 5/10/20s backoff.

## Risk guards

- **Day guard (UTC):** +4.5% on the day locks the book flat; −3% flattens for
  the rest of the day. Scoring punishes daily variance, so banking a good day
  beats pushing it.
- **Week lock:** equity ≥ $112,000 flattens permanently.
- **Final flatten:** from 2027-01-02 22:30 UTC, ahead of the deadline.
- **Per position:** stop at 5% adverse from the recorded entry price,
  take profit at 7% favourable. After a stop or take-profit exit, that
  symbol is on a 6-hour cooldown and cannot be reopened or added to until
  it expires.

## Running

Environment variables only — no secret values in code:

```bash
export PREDICTED_API_KEY=...   # predicted.gg Bearer token
export COMMIT8=........        # 8-char commit prefix for order tags
export STATE_PATH=state.json         # optional
export HEARTBEAT_PATH=heartbeat.txt  # optional
python3 live_bot.py            # loop, one tick every 300s
python3 live_bot.py --once --dry-run   # single dry-run tick
```

The bot refuses to start without `PREDICTED_API_KEY` and `COMMIT8`.

`main.py` is the sandbox entrypoint: it copies `PREDICTED.json` from
`MAKEFUN_BOT_DIR` (default `/bot`) to `MAKEFUN_OUTPUT_DIR` (default
`/output`) with no network and no secrets.

## Tests

Offline unit tests cover book selection over the 9-name universe,
funding/volume filters, the capital basis cap, the daily/weekly/final
guards, HTTP 429 read retries, and continuing the tick after an HTTP 4xx
order rejection:

```bash
python3 -m unittest test_strategy test_live_bot -v
```

## License

MIT — see [LICENSE](LICENSE).
