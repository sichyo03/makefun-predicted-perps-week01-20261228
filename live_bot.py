"""Live runner for the Predicted Perps Week 01 entry.

Trades only Hyperliquid perps (``<BASE>-PERP.HYPERLIQUID``, asset_class
``crypto``) on predicted.gg paper equity. Every order carries a
``mf1.<COMMIT8>.<counter>`` client_order_id tag; the counter is persisted in
the state file and incremented *before* each POST, and an order POST is
never blind-retried — if the connection drops, the order list is checked
for the tag before deciding anything. An order the server rejects with an
HTTP 4xx (e.g. 422 ``unknown_symbol`` or 400) is logged with its error body
and skipped — the tick continues with the next name instead of stopping;
only an unconfirmed connection error (or an ambiguous HTTP 5xx) stops the
tick's remaining orders. Sell orders are sized by qty, and the server
rejects a qty that is not a multiple of the symbol's qty increment with
422 ``qty_increment``, so every computed sell qty is floored to that
increment before posting (a full long close instead sends the exact
position qty, which is already increment-aligned); a sell whose floored
qty is zero is skipped with a log line and never posted. Read-only
requests (predicted.gg GETs and the
Hyperliquid ``metaAndAssetCtxs`` info query) are retried up to 4 attempts
with 1/2/4s backoff on connection/timeout/truncated-body errors and HTTP
5xx, and with a longer 5/10/20s backoff on HTTP 429, so a momentary drop
or rate limit does not fail the whole tick. The ``metaAndAssetCtxs``
response (~72KB) repeatedly arrived truncated through urllib
(``IncompleteRead``) while curl fetched it intact, so that query goes
through curl first and falls back to urllib within the same attempt when
curl fails, times out, or returns output that is not valid
``metaAndAssetCtxs`` JSON; the 4-attempt budget covers both transports
together, never 4 attempts each.

Required environment:
  PREDICTED_API_KEY  Bearer token for https://api.predicted.gg
  COMMIT8            8-character commit prefix used in order tags
Optional environment:
  STATE_PATH         state JSON path (default ./state.json)
  HEARTBEAT_PATH     heartbeat file path (default ./heartbeat.txt)

Usage: python3 live_bot.py [--once] [--dry-run]
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import ROUND_FLOOR, Decimal

import strategy

API_BASE = "https://api.predicted.gg"
HYPERLIQUID_INFO = "https://api.hyperliquid.xyz/info"
TICK_SECONDS = 300
MAX_SLICE_NOTIONAL = 20_000.0   # per-order cap; also under the 25% equity cap
DRIFT_BAND = 0.08               # rebalance a name when drift > 8% of basis
HTTP_TIMEOUT = 30
# Read-only requests only: 4 attempts total, sleeping 1s, 2s, then 4s
# between them — or 5s, 10s, then 20s when the failure is HTTP 429.
# Order POSTs never use this (see Bot._send_order).
GET_MAX_ATTEMPTS = 4
GET_RETRY_DELAYS = (1.0, 2.0, 4.0)
GET_RATE_LIMIT_DELAYS = (5.0, 10.0, 20.0)

# Per-symbol sell-qty increments (verified: a sell qty that is not a
# multiple of its symbol's increment is rejected 422 qty_increment).
# Buys are sized by notional, so only sells need flooring to these.
QTY_INCREMENTS = {
    "BTC": Decimal("0.00001"),
    "DOGE": Decimal("1"),
    "ETH": Decimal("0.0001"),
    "HYPE": Decimal("0.01"),
    "NEAR": Decimal("0.1"),
    "SOL": Decimal("0.01"),
    "UNI": Decimal("0.1"),
    "XRP": Decimal("1"),
    "ZEC": Decimal("0.01"),
}

# Order outcomes returned by Bot._send_order / Bot._trade_toward:
#   ORDER_SENT     the order landed (or dry-run); keep trading this name
#   ORDER_REJECTED the server answered HTTP 4xx and refused the order;
#                  skip the rest of this name, continue with the next one
#   ORDER_SKIPPED  nothing was posted: the sell qty floored to zero at
#                  the symbol's increment; skip this name like a
#                  rejection (later slices are no larger, so they would
#                  floor to zero too), continue with the next one
#   ORDER_STOP     unconfirmed connection error or HTTP 5xx; stop the tick
ORDER_SENT = "sent"
ORDER_REJECTED = "rejected"
ORDER_SKIPPED = "skipped"
ORDER_STOP = "stop"


def log(message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{stamp}] {message}", flush=True)


def symbol_for(name: str) -> str:
    return f"{name}-PERP.HYPERLIQUID"


def name_for(symbol: str) -> str:
    return symbol.split("-PERP.")[0]


def floor_sell_qty(name: str, qty: float) -> Decimal:
    """Floor a computed sell qty down to the symbol's qty increment.

    Decimal arithmetic (via ``str(qty)``, the float's shortest repr)
    keeps the result an exact multiple of the increment — no float dust
    like 0.12345000000000001 that would trip the 422 qty_increment
    check again. A qty below one increment floors to zero. Names
    outside the nine-symbol universe have no known increment; their
    qty passes through unfloored and the server's 422 unknown_symbol
    rejection (handled in Bot._send_order) skips them.
    """
    increment = QTY_INCREMENTS.get(name)
    amount = Decimal(str(qty))
    if increment is None:
        return amount
    if amount <= 0:
        return Decimal(0)
    steps = (amount / increment).to_integral_value(rounding=ROUND_FLOOR)
    return steps * increment


def format_qty(qty: Decimal) -> str:
    """Format a qty for the order payload.

    Plain decimal notation, never scientific, and no trailing zeros
    beyond the increment (``123`` for DOGE, ``0.12345`` for BTC, not
    ``123.000000`` / ``0.123450``).
    """
    return format(qty.normalize(), "f")


def is_retryable_error(exc: BaseException) -> bool:
    """True for transient read failures worth retrying a GET for.

    Connection drops (including ``RemoteDisconnected``), timeouts,
    truncated bodies (``http.client.IncompleteRead``), HTTP 5xx and
    HTTP 429 (rate limited; retried with the longer backoff) are
    retryable. Other HTTP 4xx codes are a real answer from the server —
    retrying the identical request would only repeat it — and unrelated
    errors (bad JSON, programming errors) are not retried either.
    """
    # HTTPError is a URLError subclass, so it must be classified first.
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if isinstance(exc, urllib.error.URLError):
        return True
    # IncompleteRead/RemoteDisconnected/BadStatusLine are HTTPExceptions;
    # ConnectionError/TimeoutError/socket and TLS errors are OSErrors.
    return isinstance(exc, (http.client.HTTPException, OSError))


def _retry_delay(exc: BaseException, attempt: int) -> float:
    """Backoff before the next read attempt (``attempt`` is 1-based).

    HTTP 429 waits longer (5/10/20s) than other transient failures
    (1/2/4s): the server has just told us to slow down.
    """
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
        return GET_RATE_LIMIT_DELAYS[attempt - 1]
    return GET_RETRY_DELAYS[attempt - 1]


def _http_error_body(exc: urllib.error.HTTPError, limit: int = 200) -> str:
    """Return a concise one-line excerpt of an HTTP error response body."""
    try:
        raw = exc.read(4096) if exc.fp is not None else b""
    except Exception:  # noqa: BLE001 - a body we cannot read is just omitted
        raw = b""
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw or "")
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit - 3] + "..."
    return text


def _read_json(build_request, *, label: str, retry: bool,
               opener=None, sleeper=None):
    """Run one JSON request, retrying transient failures if ``retry``.

    ``build_request`` is called fresh for every attempt so no half-used
    Request object is replayed. The whole exchange — connect, read and
    decode — sits inside the try, because a dropped connection often
    surfaces only while reading the body (IncompleteRead), not on open.
    ``opener``/``sleeper`` are injectable for offline tests.
    """
    if opener is None:
        opener = urllib.request.urlopen
    if sleeper is None:
        sleeper = time.sleep
    attempts = GET_MAX_ATTEMPTS if retry else 1
    for attempt in range(1, attempts + 1):
        try:
            with opener(build_request(), timeout=HTTP_TIMEOUT) as resp:
                return json.loads(resp.read().decode())
        except Exception as exc:
            if attempt >= attempts or not is_retryable_error(exc):
                raise
            delay = _retry_delay(exc, attempt)
            log(f"{label} attempt {attempt}/{attempts} failed "
                f"({type(exc).__name__}: {exc}); retrying in {delay:g}s")
            sleeper(delay)
    raise AssertionError("unreachable: retry loop always returns or raises")


class PredictedClient:
    def __init__(self, api_key: str, opener=None, sleeper=None) -> None:
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._opener = opener
        self._sleeper = sleeper

    def _request(self, method: str, path: str, payload: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None

        def build_request():
            return urllib.request.Request(
                API_BASE + path, data=data, headers=self._headers,
                method=method)

        # Only GETs retry. A POST here places an order: it gets exactly
        # one attempt, and Bot._send_order resolves a dropped connection
        # by looking the order tag up in the (retried) order list.
        return _read_json(build_request, label=f"{method} {path}",
                          retry=(method == "GET"),
                          opener=self._opener, sleeper=self._sleeper)

    def account(self) -> dict:
        return self._request("GET", "/v1/account")

    def positions(self) -> list:
        return self._request("GET", "/v1/positions").get("items", [])

    def orders(self) -> list:
        return self._request("GET", "/v1/orders").get("items", [])

    def post_order(self, payload: dict) -> dict:
        return self._request("POST", "/v1/orders", payload)


class _CurlFetchError(Exception):
    """curl could not deliver a usable metaAndAssetCtxs payload."""


# Exact curl invocation for the primary metaAndAssetCtxs fetch. curl's
# own -m 30 caps the transfer; the subprocess timeout sits a few seconds
# above it so curl normally reports its own failure first.
CURL_META_COMMAND = [
    "curl", "-sS", "--compressed", "-m", "30",
    "-X", "POST", HYPERLIQUID_INFO,
    "-H", "content-type:application/json",
    "-d", '{"type":"metaAndAssetCtxs"}',
]
CURL_SUBPROCESS_TIMEOUT = HTTP_TIMEOUT + 5


def _validate_meta_ctxs(payload):
    """Return ``(meta, ctxs)`` or raise ValueError on a wrong shape."""
    if (not isinstance(payload, (list, tuple)) or len(payload) != 2
            or not isinstance(payload[0], dict)
            or not isinstance(payload[1], list)):
        raise ValueError(
            f"unexpected metaAndAssetCtxs shape: {type(payload).__name__}")
    return payload[0], payload[1]


def _fetch_meta_ctxs_via_curl(runner):
    """One metaAndAssetCtxs fetch through curl; raise on any failure.

    A non-zero exit, a subprocess timeout/error, empty or non-JSON
    stdout, and JSON of the wrong shape (e.g. an HTTP error body, since
    the command carries no --fail flag) all raise, so the caller can
    fall back to urllib in the same attempt. An HTTP 429 therefore
    surfaces through the fallback's HTTPError and still gets the longer
    rate-limit backoff.
    """
    try:
        result = runner(CURL_META_COMMAND, capture_output=True, text=True,
                        timeout=CURL_SUBPROCESS_TIMEOUT, check=False)
    except Exception as exc:  # timeout, curl missing, spawn failure...
        raise _CurlFetchError(f"{type(exc).__name__}: {exc}") from exc
    if result.returncode != 0:
        stderr = " ".join(str(result.stderr or "").split())[:200]
        raise _CurlFetchError(
            f"curl exited {result.returncode}"
            + (f": {stderr}" if stderr else ""))
    stdout = result.stdout
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    try:
        payload = json.loads(stdout)
    except (TypeError, ValueError) as exc:
        raise _CurlFetchError(f"curl output is not valid JSON ({exc})") \
            from exc
    try:
        return _validate_meta_ctxs(payload)
    except ValueError as exc:
        raise _CurlFetchError(str(exc)) from exc


def _fetch_meta_ctxs_via_urllib(opener):
    """One metaAndAssetCtxs fetch through urllib (no retry of its own).

    Retrying lives in fetch_market's outer loop so the curl primary and
    this fallback share a single 4-attempt budget.
    """
    payload = json.dumps({"type": "metaAndAssetCtxs"}).encode()

    def build_request():
        return urllib.request.Request(
            HYPERLIQUID_INFO, data=payload,
            headers={"Content-Type": "application/json"}, method="POST")

    # The info endpoint is queried over POST, but metaAndAssetCtxs is a
    # read-only query — it places nothing — so it retries like a GET.
    # (This is the call that died on IncompleteRead/RemoteDisconnected.)
    return _validate_meta_ctxs(_read_json(
        build_request, label="Hyperliquid metaAndAssetCtxs",
        retry=False, opener=opener))


def fetch_market(opener=None, sleeper=None, runner=None) -> dict:
    """Return {name: {ret24, funding, vol, mark}} from Hyperliquid info.

    Each attempt tries curl first (``runner`` defaults to
    ``subprocess.run``) and falls back to urllib when curl fails, times
    out, or returns invalid output. The whole fetch is retried up to
    GET_MAX_ATTEMPTS attempts total — curl and fallback together, not
    per transport — with the usual 1/2/4s backoff, or 5/10/20s when the
    fallback surfaces HTTP 429. Injecting ``opener`` without ``runner``
    keeps the offline urllib-only path the unit tests script; the live
    call passes neither and gets curl primary plus urllib fallback.
    """
    if sleeper is None:
        sleeper = time.sleep
    use_curl = runner is not None or opener is None
    if runner is None:
        runner = subprocess.run
    meta = ctxs = None
    for attempt in range(1, GET_MAX_ATTEMPTS + 1):
        try:
            if use_curl:
                try:
                    meta, ctxs = _fetch_meta_ctxs_via_curl(runner)
                    break
                except _CurlFetchError as curl_exc:
                    log(f"Hyperliquid metaAndAssetCtxs via curl failed "
                        f"({curl_exc}); falling back to urllib")
            meta, ctxs = _fetch_meta_ctxs_via_urllib(opener)
            break
        except Exception as exc:
            if attempt >= GET_MAX_ATTEMPTS or not is_retryable_error(exc):
                raise
            delay = _retry_delay(exc, attempt)
            log(f"Hyperliquid metaAndAssetCtxs attempt "
                f"{attempt}/{GET_MAX_ATTEMPTS} failed "
                f"({type(exc).__name__}: {exc}); retrying in {delay:g}s")
            sleeper(delay)

    market = {}
    for asset, ctx in zip(meta.get("universe", []), ctxs):
        name = asset.get("name")
        if name not in strategy.UNIVERSE:
            continue
        try:
            mark = float(ctx["markPx"])
            prev_day = float(ctx["prevDayPx"])
            funding = float(ctx.get("funding", 0.0))
            vol = float(ctx.get("dayNtlVlm", 0.0))
        except (TypeError, ValueError, KeyError):
            continue
        if mark <= 0 or prev_day <= 0:
            continue
        market[name] = {
            "ret24": mark / prev_day - 1.0,
            "funding": funding,
            "vol": vol,
            "mark": mark,
        }
    return market


class Bot:
    def __init__(self, client: PredictedClient, commit8: str,
                 state_path: str, heartbeat_path: str,
                 dry_run: bool = False) -> None:
        self.client = client
        self.commit8 = commit8
        self.state_path = state_path
        self.heartbeat_path = heartbeat_path
        self.dry_run = dry_run
        self.state = self._load_state()

    # -- state -------------------------------------------------------------
    def _load_state(self) -> dict:
        try:
            with open(self.state_path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, ValueError):
            state = {}
        state.setdefault("counter", 0)
        state.setdefault("entries", {})       # name -> {price, side}
        # name -> ISO expiry of the 6h stop/take-profit cooldown
        if not isinstance(state.get("cooldowns"), dict):
            state["cooldowns"] = {}
        state.setdefault("day_key", None)
        state.setdefault("day_start_equity", None)
        state.setdefault("day_guard_key", None)
        state.setdefault("week_locked", False)
        return state

    def _save_state(self) -> None:
        tmp_path = self.state_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(self.state, handle, indent=2, sort_keys=True)
        os.replace(tmp_path, self.state_path)

    def _heartbeat(self, note: str) -> None:
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            with open(self.heartbeat_path, "w", encoding="utf-8") as handle:
                handle.write(f"{stamp} {note}\n")
        except OSError as exc:
            log(f"heartbeat write failed: {exc}")

    # -- orders ------------------------------------------------------------
    def _next_tag(self) -> str:
        """Persist-and-increment the counter before any POST uses the tag."""
        self.state["counter"] = int(self.state["counter"]) + 1
        self._save_state()
        return f"mf1.{self.commit8}.{self.state['counter']}"

    def _send_order(self, name: str, side: str, notional: float,
                    mark: float,
                    exact_qty: Decimal | float | None = None) -> str:
        """Send one sliced market order; return an ORDER_* outcome.

        Buys are sized by notional (open/add long, close short). Sells are
        sized by qty (open/add short, reduce/close long): a computed sell
        qty is floored to the symbol's qty increment before posting, and
        skipped (ORDER_SKIPPED, nothing posted, no tag burned) when that
        floor is zero. A full long close passes ``exact_qty`` — the exact
        remaining position qty, already increment-aligned — which is sent
        as-is, never floored, so the position closes completely.
        """
        sell_qty = None
        if side == "sell":
            if exact_qty is not None:
                sell_qty = Decimal(str(exact_qty))
            else:
                sell_qty = floor_sell_qty(name, notional / mark)
            if sell_qty <= 0:
                log(f"skipping sell {symbol_for(name)} "
                    f"notional=${notional:,.2f}: qty floors to zero at "
                    f"increment {QTY_INCREMENTS.get(name)}; "
                    "continuing tick")
                return ORDER_SKIPPED

        if self.dry_run:
            qty_note = (f" qty={format_qty(sell_qty)}"
                        if sell_qty is not None else "")
            log(f"DRY-RUN {side} {symbol_for(name)} "
                f"notional=${notional:,.2f}{qty_note}")
            return ORDER_SENT

        tag = self._next_tag()
        payload = {
            "symbol": symbol_for(name),
            "asset_class": "crypto",
            "side": side,
            "type": "market",
            "time_in_force": "gtc",
            "client_order_id": tag,
        }
        if side == "buy":
            payload["notional"] = f"{notional:.2f}"
        else:
            payload["qty"] = format_qty(sell_qty)

        try:
            result = self.client.post_order(payload)
        except urllib.error.HTTPError as exc:
            # HTTPError subclasses URLError, so this must come first: a
            # status answer means the server decided, unlike a drop.
            body = _http_error_body(exc)
            body_note = f" body={body}" if body else ""
            if 400 <= exc.code < 500:
                # Confirmed rejection (e.g. 422 unknown_symbol, 400 bad
                # request): this order did not land. Log it and let the
                # tick continue with the next name — one bad symbol must
                # not stop the whole book from trading.
                log(f"POST {tag} {side} {symbol_for(name)} rejected: "
                    f"HTTP {exc.code}{body_note}; skipping this name, "
                    "continuing tick")
                return ORDER_REJECTED
            # HTTP 5xx is ambiguous — the order may or may not have
            # landed — so stop this tick's orders and reconcile from the
            # position list next tick rather than trading on blindly.
            log(f"POST {tag} {side} {symbol_for(name)} failed: "
                f"HTTP {exc.code}{body_note}; stopping tick orders")
            return ORDER_STOP
        except (urllib.error.URLError, http.client.HTTPException,
                OSError) as exc:
            # Never blind-retry: the order may have landed (a truncated
            # response body raises IncompleteRead after the server acted).
            # Look for the tag in the order list, whose GET now retries.
            log(f"POST {tag} connection error ({exc}); checking order list")
            try:
                landed = any(o.get("client_order_id") == tag
                             for o in self.client.orders())
            except Exception as check_exc:  # noqa: BLE001 - report, don't crash
                log(f"order check failed ({check_exc}); stopping tick orders")
                return ORDER_STOP
            log(f"POST {tag} {'landed' if landed else 'not found'}; "
                "not retrying")
            # Landed: the order is in, keep trading. Not found: the
            # connection dropped unconfirmed, so stop this tick's orders.
            return ORDER_SENT if landed else ORDER_STOP

        log(f"order {tag} {side} {symbol_for(name)} "
            f"notional=${notional:,.2f} -> {result.get('status', result)}")
        return ORDER_SENT

    def _trade_toward(self, name: str, current: float, target: float,
                      mark: float, current_qty: float) -> str:
        """Move one name from current signed notional toward target.

        Reduction/close slices go first, then open/add slices. Each slice is
        at most MAX_SLICE_NOTIONAL. Returns an ORDER_* outcome: ORDER_SENT
        when the name reached its target, ORDER_REJECTED when the server
        refused an order for this name and ORDER_SKIPPED when a sell qty
        floored to zero (remaining slices for the name are skipped either
        way, but the tick continues with the next name), ORDER_STOP when
        the tick's remaining orders must stop.
        """
        delta = target - current
        if abs(delta) < 1.0:
            return ORDER_SENT

        # Phase 1: shrink toward zero (close or reduce).
        reduce_amount = 0.0
        if current != 0 and (delta > 0) != (current > 0):
            reduce_amount = min(abs(delta), abs(current))
        # Decimal so the final full-close slice can send the exact
        # remaining qty with no float dust.
        remaining_qty = Decimal(str(abs(current_qty)))
        left = reduce_amount
        while left > 0.01:
            slice_notional = min(left, MAX_SLICE_NOTIONAL)
            is_final_slice = slice_notional >= left - 0.01
            closing_fully = is_final_slice and target == 0
            if current > 0:  # sell to close/reduce a long
                exact = remaining_qty if closing_fully else None
                outcome = self._send_order(name, "sell", slice_notional,
                                           mark, exact_qty=exact)
                if outcome != ORDER_SENT:
                    # Rejected, skipped or unconfirmed: do not send
                    # further slices for this name, and never proceed to
                    # the open phase on top of a position we failed to
                    # reduce.
                    return outcome
                # Subtract the qty actually sent — the increment-floored
                # qty, not slice_notional / mark — so the final
                # full-close slice's exact qty is the true remainder
                # and never overshoots the position.
                remaining_qty -= (exact if exact is not None
                                  else floor_sell_qty(
                                      name, slice_notional / mark))
            else:            # buy to close/reduce a short
                outcome = self._send_order(name, "buy", slice_notional, mark)
                if outcome != ORDER_SENT:
                    return outcome
            left -= slice_notional

        # Phase 2: open or add in the target direction.
        open_amount = abs(delta) - reduce_amount
        if open_amount <= 0.01 or target == 0:
            return ORDER_SENT
        side = "buy" if target > 0 else "sell"
        left = open_amount
        opened_any = False
        while left > 0.01:
            slice_notional = min(left, MAX_SLICE_NOTIONAL)
            outcome = self._send_order(name, side, slice_notional, mark)
            if outcome != ORDER_SENT:
                # Record the entry only if at least one slice actually
                # landed; a fully rejected/skipped open must not leave a
                # phantom entry price for a position that does not exist.
                if opened_any:
                    self._record_entry(name, current, target, mark)
                return outcome
            opened_any = True
            left -= slice_notional
        self._record_entry(name, current, target, mark)
        return ORDER_SENT

    def _record_entry(self, name: str, current: float, target: float,
                      mark: float) -> None:
        entries = self.state["entries"]
        if target == 0:
            entries.pop(name, None)
        elif current == 0 or (current > 0) != (target > 0):
            entries[name] = {"price": mark,
                             "side": "long" if target > 0 else "short"}
        elif name in entries:
            # Adding in the same direction: notional-weighted average entry.
            old_price = float(entries[name]["price"])
            added = abs(target) - abs(current)
            if added > 0 and abs(target) > 0:
                entries[name]["price"] = (
                    (old_price * abs(current) + mark * added) / abs(target))
        else:
            entries[name] = {"price": mark,
                             "side": "long" if target > 0 else "short"}
        self._save_state()

    # -- tick --------------------------------------------------------------
    def tick(self) -> None:
        now = datetime.now(timezone.utc)
        self._heartbeat("tick start")

        account = self.client.account()
        equity = float(account.get("equity", 0.0))
        market = fetch_market()
        positions = {}
        for item in self.client.positions():
            name = name_for(str(item.get("symbol", "")))
            qty = float(item.get("qty", 0.0))
            if qty != 0 and name in market:
                positions[name] = {"qty": qty,
                                   "notional": qty * market[name]["mark"]}

        # Daily bookkeeping (UTC day).
        day_key = now.strftime("%Y-%m-%d")
        if self.state["day_key"] != day_key:
            self.state["day_key"] = day_key
            self.state["day_start_equity"] = equity
            self._save_state()

        guard = strategy.guard_action(
            now, equity, self.state.get("day_start_equity"))
        if guard == "week_lock":
            self.state["week_locked"] = True
            self._save_state()
        if guard in ("day_lock", "day_stop"):
            self.state["day_guard_key"] = day_key
            self._save_state()

        stay_flat = (
            self.state.get("week_locked")
            or guard is not None
            or self.state.get("day_guard_key") == day_key
        )
        basis = strategy.capital_basis(equity)

        # Drop expired cooldowns so the persisted state stays clean.
        pruned = strategy.prune_cooldowns(self.state["cooldowns"], now)
        if pruned != self.state["cooldowns"]:
            self.state["cooldowns"] = pruned
            self._save_state()

        # Per-position stop / take-profit against the recorded entry price.
        # Checked before building the target book (and even on a flat-guard
        # tick) so the 6-hour cooldown is recorded and the exited symbol is
        # excluded from this tick's book, with the next name filling its leg.
        exited = set()
        for name, pos in positions.items():
            entry = self.state["entries"].get(name)
            if not entry:
                continue
            reason = strategy.position_exit_reason(
                float(entry["price"]), market[name]["mark"], pos["qty"])
            if reason:
                log(f"{name} {reason} at mark {market[name]['mark']:.4f} "
                    f"(entry {float(entry['price']):.4f})")
                exited.add(name)
                if strategy.should_start_cooldown(reason):
                    until = strategy.cooldown_until(now)
                    self.state["cooldowns"][name] = until.isoformat()
                    log(f"{name} on cooldown until {until.isoformat()} "
                        f"({strategy.COOLDOWN_HOURS}h, no reopen/add)")
        if exited:
            self._save_state()

        # Symbols still on cooldown never enter the target book: a closed
        # position is not reopened, and any residual position is only
        # closed/reduced below, never added to.
        on_cooldown = strategy.active_cooldown_names(
            self.state["cooldowns"], now)
        log(f"equity=${equity:,.2f} basis=${basis:,.2f} "
            f"positions={len(positions)} guard={guard} flat={stay_flat} "
            f"cooldown={sorted(on_cooldown)}")

        if stay_flat:
            targets = {}
        else:
            targets = strategy.target_book(market, equity,
                                           excluded=on_cooldown)
        for name in exited:
            targets.pop(name, None)

        # Decide which names to trade: anything leaving the book, anything
        # stopped out, and target names drifting beyond the band (or every
        # target name when the book is empty).
        book_empty = not positions
        plan = []  # (phase, name, current_notional, target_notional)
        for name, pos in positions.items():
            target = targets.get(name, 0.0)
            if name in exited or name not in targets:
                # Includes cooldown names with a residual position: close
                # it, never add to it.
                plan.append((0, name, pos["notional"], 0.0))
            elif (name in on_cooldown
                    and abs(target) > abs(pos["notional"])):
                # Defence in depth: cooldown names are excluded from the
                # target book, but if one ever appears there, a residual
                # position must not be added to during the cooldown.
                continue
            elif abs(target - pos["notional"]) > DRIFT_BAND * basis:
                phase = 0 if abs(target) < abs(pos["notional"]) else 1
                plan.append((phase, name, pos["notional"], target))
        for name, target in targets.items():
            if name in on_cooldown:
                continue  # never reopen a symbol still on cooldown
            if name not in positions and (book_empty
                                          or abs(target) > DRIFT_BAND * basis):
                plan.append((1, name, 0.0, target))

        # Closes/reductions first, then opens/adds. A confirmed HTTP 4xx
        # rejection (or a sell qty flooring to zero) skips only that
        # name; the tick continues with the next one. Only an
        # unconfirmed connection error (or HTTP 5xx) stops the tick's
        # remaining orders.
        for _phase, name, current, target in sorted(plan):
            pos = positions.get(name, {"qty": 0.0})
            outcome = self._trade_toward(name, current, target,
                                         market[name]["mark"], pos["qty"])
            if outcome == ORDER_STOP:
                log("stopping tick after unconfirmed order failure")
                break
            if target == 0 and outcome == ORDER_SENT:
                # Only forget the entry price once the close actually
                # landed; a rejected close leaves the position (and its
                # stop/take-profit reference) in place.
                self.state["entries"].pop(name, None)
                self._save_state()

        self._heartbeat(f"equity={equity:.2f} guard={guard}")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true",
                        help="run a single tick and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="log planned orders without posting them")
    args = parser.parse_args(argv)

    api_key = os.environ.get("PREDICTED_API_KEY", "").strip()
    if not api_key:
        print("PREDICTED_API_KEY is required", file=sys.stderr)
        return 2
    commit8 = os.environ.get("COMMIT8", "").strip()
    if len(commit8) != 8 or not commit8.isalnum():
        print("COMMIT8 must be set to the 8-character commit prefix; "
              "refusing to trade without order tags", file=sys.stderr)
        return 2

    bot = Bot(
        client=PredictedClient(api_key),
        commit8=commit8,
        state_path=os.environ.get("STATE_PATH", "state.json"),
        heartbeat_path=os.environ.get("HEARTBEAT_PATH", "heartbeat.txt"),
        dry_run=args.dry_run,
    )

    while True:
        try:
            bot.tick()
        except Exception as exc:  # noqa: BLE001 - a bad tick must not kill us
            log(f"tick error: {type(exc).__name__}: {exc}")
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(TICK_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
