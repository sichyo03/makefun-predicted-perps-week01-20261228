"""Offline unit tests for live_bot.py HTTP retry behaviour.

No network: every request goes through a scripted fake opener and the
backoff sleeper is a list-append, so the suite runs instantly.

Run: python3 -m unittest test_live_bot -v
"""

import contextlib
import http.client
import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from decimal import Decimal
from unittest import mock

import live_bot


class FakeResponse:
    """Context-manager response whose read() returns bytes or raises."""

    def __init__(self, body=None, read_error=None):
        self._body = body
        self._read_error = read_error

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def read(self):
        if self._read_error is not None:
            raise self._read_error
        return self._body


def json_response(payload):
    return FakeResponse(json.dumps(payload).encode())


def http_error(code, body=None):
    fp = io.BytesIO(body.encode()) if body is not None else None
    return urllib.error.HTTPError(
        "https://example.invalid/", code, f"HTTP {code}", hdrs=None, fp=fp)


class ScriptedOpener:
    """Pops one scripted outcome per call: raise it, or return it."""

    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class RetryClassificationTest(unittest.TestCase):
    def test_connection_and_truncation_errors_are_retryable(self):
        for exc in (
            http.client.IncompleteRead(b"partial"),
            http.client.RemoteDisconnected("closed"),
            urllib.error.URLError(ConnectionResetError("reset")),
            ConnectionError("dropped"),
            TimeoutError("timed out"),
            OSError("network unreachable"),
        ):
            self.assertTrue(live_bot.is_retryable_error(exc), repr(exc))

    def test_http_5xx_and_429_are_retryable_but_other_4xx_is_not(self):
        for code in (429, 500, 502, 503, 599):
            self.assertTrue(
                live_bot.is_retryable_error(http_error(code)), code)
        for code in (400, 401, 403, 404, 422):
            self.assertFalse(
                live_bot.is_retryable_error(http_error(code)), code)

    def test_unrelated_errors_are_not_retryable(self):
        self.assertFalse(live_bot.is_retryable_error(ValueError("bad json")))
        self.assertFalse(live_bot.is_retryable_error(KeyError("equity")))

    def test_retry_budget_is_four_attempts_with_1_2_4_backoff(self):
        self.assertEqual(live_bot.GET_MAX_ATTEMPTS, 4)
        self.assertEqual(live_bot.GET_RETRY_DELAYS, (1.0, 2.0, 4.0))
        # HTTP 429 backs off longer: 5s, 10s, then 20s.
        self.assertEqual(live_bot.GET_RATE_LIMIT_DELAYS, (5.0, 10.0, 20.0))


class PredictedGetRetryTest(unittest.TestCase):
    def make_client(self, outcomes):
        opener = ScriptedOpener(outcomes)
        sleeps = []
        client = live_bot.PredictedClient(
            "test-key", opener=opener, sleeper=sleeps.append)
        return client, opener, sleeps

    def test_get_recovers_from_truncated_body_then_drop(self):
        # IncompleteRead surfaces while reading the body, not on open;
        # RemoteDisconnected surfaces on open. Both must be retried.
        client, opener, sleeps = self.make_client([
            FakeResponse(read_error=http.client.IncompleteRead(b"{")),
            http.client.RemoteDisconnected("closed"),
            json_response({"equity": 100_000.0}),
        ])
        self.assertEqual(client.account(), {"equity": 100_000.0})
        self.assertEqual(len(opener.requests), 3)
        self.assertEqual(sleeps, [1.0, 2.0])
        for request in opener.requests:
            self.assertEqual(request.get_method(), "GET")
            self.assertTrue(request.full_url.endswith("/v1/account"))

    def test_get_retries_http_5xx(self):
        client, opener, sleeps = self.make_client([
            http_error(503),
            json_response({"items": [{"symbol": "BTC-PERP.HYPERLIQUID"}]}),
        ])
        self.assertEqual(len(client.positions()), 1)
        self.assertEqual(len(opener.requests), 2)
        self.assertEqual(sleeps, [1.0])

    def test_get_retries_http_429_with_longer_backoff(self):
        client, opener, sleeps = self.make_client([
            http_error(429),
            http_error(429),
            json_response({"equity": 100_000.0}),
        ])
        self.assertEqual(client.account(), {"equity": 100_000.0})
        self.assertEqual(len(opener.requests), 3)
        self.assertEqual(sleeps, [5.0, 10.0])

    def test_get_gives_up_after_four_429_attempts(self):
        client, opener, sleeps = self.make_client([http_error(429)] * 4)
        with self.assertRaises(urllib.error.HTTPError):
            client.account()
        self.assertEqual(len(opener.requests), 4)
        self.assertEqual(sleeps, [5.0, 10.0, 20.0])

    def test_get_gives_up_after_four_attempts(self):
        client, opener, sleeps = self.make_client([
            urllib.error.URLError(TimeoutError("timed out")),
        ] * 4)
        with self.assertRaises(urllib.error.URLError):
            client.orders()
        self.assertEqual(len(opener.requests), 4)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])

    def test_get_does_not_retry_http_4xx(self):
        for code in (404, 422):
            client, opener, sleeps = self.make_client([http_error(code)])
            with self.assertRaises(urllib.error.HTTPError):
                client.account()
            self.assertEqual(len(opener.requests), 1)
            self.assertEqual(sleeps, [])


class OrderPostNeverRetriesTest(unittest.TestCase):
    def make_client(self, outcomes):
        opener = ScriptedOpener(outcomes)
        sleeps = []
        client = live_bot.PredictedClient(
            "test-key", opener=opener, sleeper=sleeps.append)
        return client, opener, sleeps

    def test_post_connection_error_is_single_attempt(self):
        client, opener, sleeps = self.make_client([
            ConnectionError("dropped"),
        ])
        with self.assertRaises(ConnectionError):
            client.post_order({"symbol": "BTC-PERP.HYPERLIQUID"})
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(sleeps, [])

    def test_post_http_5xx_is_single_attempt(self):
        client, opener, sleeps = self.make_client([http_error(503)])
        with self.assertRaises(urllib.error.HTTPError):
            client.post_order({"symbol": "BTC-PERP.HYPERLIQUID"})
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(sleeps, [])

    def test_post_http_422_and_429_are_single_attempt(self):
        # The 429 retry applies to read-only GETs only; an order POST is
        # never replayed, whatever the status code.
        for code in (400, 422, 429):
            client, opener, sleeps = self.make_client([http_error(code)])
            with self.assertRaises(urllib.error.HTTPError):
                client.post_order({"symbol": "BTC-PERP.HYPERLIQUID"})
            self.assertEqual(len(opener.requests), 1)
            self.assertEqual(sleeps, [])


class FetchMarketRetryTest(unittest.TestCase):
    PAYLOAD = [
        {"universe": [{"name": "BTC"}, {"name": "NOTINUNIVERSE"}]},
        [
            {"markPx": "110.0", "prevDayPx": "100.0",
             "funding": "0.0001", "dayNtlVlm": "123456789"},
            {"markPx": "1.0", "prevDayPx": "1.0",
             "funding": "0", "dayNtlVlm": "1"},
        ],
    ]

    def test_meta_and_asset_ctxs_retries_like_a_get(self):
        opener = ScriptedOpener([
            FakeResponse(read_error=http.client.IncompleteRead(b"[")),
            http.client.RemoteDisconnected("closed"),
            json_response(self.PAYLOAD),
        ])
        sleeps = []
        market = live_bot.fetch_market(opener=opener, sleeper=sleeps.append)
        self.assertEqual(set(market), {"BTC"})
        self.assertAlmostEqual(market["BTC"]["ret24"], 0.10)
        self.assertEqual(market["BTC"]["mark"], 110.0)
        self.assertEqual(len(opener.requests), 3)
        self.assertEqual(sleeps, [1.0, 2.0])
        # Read-only info query, even though the transport is POST.
        self.assertEqual(
            json.loads(opener.requests[0].data),
            {"type": "metaAndAssetCtxs"})

    def test_meta_and_asset_ctxs_gives_up_after_four_attempts(self):
        opener = ScriptedOpener([http_error(502)] * 4)
        sleeps = []
        with self.assertRaises(urllib.error.HTTPError):
            live_bot.fetch_market(opener=opener, sleeper=sleeps.append)
        self.assertEqual(len(opener.requests), 4)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])


class FetchMarketCurlTest(unittest.TestCase):
    """metaAndAssetCtxs goes through curl first, urllib as fallback.

    The ~72KB response repeatedly truncated through urllib
    (IncompleteRead) while curl fetched it intact, so curl is primary.
    No network and no real subprocess: the runner is a mock and the
    fallback opener is scripted.
    """

    PAYLOAD = FetchMarketRetryTest.PAYLOAD
    EXPECTED_COMMAND = [
        "curl", "-sS", "--compressed", "-m", "30",
        "-X", "POST", "https://api.hyperliquid.xyz/info",
        "-H", "content-type:application/json",
        "-d", '{"type":"metaAndAssetCtxs"}',
    ]

    def completed(self, returncode=0, stdout="", stderr=""):
        return subprocess.CompletedProcess(
            self.EXPECTED_COMMAND, returncode, stdout=stdout, stderr=stderr)

    def test_curl_success_never_touches_urllib(self):
        runner = mock.Mock(return_value=self.completed(
            stdout=json.dumps(self.PAYLOAD)))
        opener = ScriptedOpener([])  # any urllib call would blow up
        sleeps = []
        market = live_bot.fetch_market(
            opener=opener, sleeper=sleeps.append, runner=runner)
        self.assertEqual(set(market), {"BTC"})
        self.assertAlmostEqual(market["BTC"]["ret24"], 0.10)
        self.assertEqual(market["BTC"]["mark"], 110.0)
        runner.assert_called_once_with(
            self.EXPECTED_COMMAND, capture_output=True, text=True,
            timeout=live_bot.CURL_SUBPROCESS_TIMEOUT, check=False)
        self.assertEqual(opener.requests, [])
        self.assertEqual(sleeps, [])

    def test_default_runner_is_subprocess_run(self):
        # The live call passes no opener/runner: curl must be primary.
        with mock.patch.object(
                live_bot.subprocess, "run",
                return_value=self.completed(
                    stdout=json.dumps(self.PAYLOAD))) as run:
            market = live_bot.fetch_market(sleeper=lambda _s: None)
        self.assertEqual(set(market), {"BTC"})
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], self.EXPECTED_COMMAND)

    def test_curl_failure_falls_back_to_urllib_same_attempt(self):
        failures = {
            "nonzero exit": mock.Mock(return_value=self.completed(
                returncode=28, stderr="curl: (28) Operation timed out")),
            "subprocess timeout": mock.Mock(side_effect=(
                subprocess.TimeoutExpired(self.EXPECTED_COMMAND, 35))),
            "curl missing": mock.Mock(
                side_effect=FileNotFoundError("curl")),
            "invalid json": mock.Mock(return_value=self.completed(
                stdout='[{"universe": [')),
            "empty output": mock.Mock(return_value=self.completed()),
            "wrong shape": mock.Mock(return_value=self.completed(
                stdout=json.dumps({"error": "rate limited"}))),
        }
        for label, runner in failures.items():
            with self.subTest(label=label):
                opener = ScriptedOpener([json_response(self.PAYLOAD)])
                sleeps = []
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    market = live_bot.fetch_market(
                        opener=opener, sleeper=sleeps.append, runner=runner)
                self.assertEqual(set(market), {"BTC"})
                self.assertEqual(runner.call_count, 1)
                self.assertEqual(len(opener.requests), 1)
                # Fallback happens inside the same attempt: no backoff.
                self.assertEqual(sleeps, [])
                self.assertIn("falling back to urllib", out.getvalue())

    def test_fallback_429_keeps_longer_backoff_and_retries_curl(self):
        # curl fails, the urllib fallback surfaces HTTP 429: the retry
        # waits 5s (rate-limit backoff) and tries curl again first.
        runner = mock.Mock(side_effect=[
            self.completed(returncode=7, stderr="curl: (7) connect fail"),
            self.completed(stdout=json.dumps(self.PAYLOAD)),
        ])
        opener = ScriptedOpener([http_error(429)])
        sleeps = []
        market = live_bot.fetch_market(
            opener=opener, sleeper=sleeps.append, runner=runner)
        self.assertEqual(set(market), {"BTC"})
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(sleeps, [5.0])

    def test_retry_budget_is_four_attempts_across_both_transports(self):
        # curl fails every time and the fallback keeps truncating: 4
        # attempts total (4 curl + 4 urllib), never 4 per transport.
        runner = mock.Mock(return_value=self.completed(
            returncode=56, stderr="curl: (56) Recv failure"))
        opener = ScriptedOpener([
            FakeResponse(read_error=http.client.IncompleteRead(b"[")),
        ] * 4)
        sleeps = []
        with self.assertRaises(http.client.IncompleteRead):
            live_bot.fetch_market(
                opener=opener, sleeper=sleeps.append, runner=runner)
        self.assertEqual(runner.call_count, 4)
        self.assertEqual(len(opener.requests), 4)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])

    def test_fallback_429_gives_up_after_four_attempts(self):
        runner = mock.Mock(return_value=self.completed(
            stdout="Too Many Requests"))
        opener = ScriptedOpener([http_error(429)] * 4)
        sleeps = []
        with self.assertRaises(urllib.error.HTTPError):
            live_bot.fetch_market(
                opener=opener, sleeper=sleeps.append, runner=runner)
        self.assertEqual(runner.call_count, 4)
        self.assertEqual(len(opener.requests), 4)
        self.assertEqual(sleeps, [5.0, 10.0, 20.0])


class _StubClient:
    """Order POSTs follow a scripted outcome list; order list is fixed.

    Each outcome is either an exception to raise or a dict to return.
    A single non-list outcome is repeated for every POST.
    """

    def __init__(self, post_outcomes, orders=()):
        if isinstance(post_outcomes, list):
            self._outcomes = list(post_outcomes)
        else:
            self._outcomes = None
            self._repeat = post_outcomes
        self._orders = list(orders)
        self.post_calls = 0
        self.payloads = []

    def post_order(self, payload):
        self.post_calls += 1
        self.payloads.append(payload)
        outcome = (self._outcomes.pop(0) if self._outcomes is not None
                   else self._repeat)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def orders(self):
        return self._orders

    def account(self):
        return {"equity": 100_000.0}

    def positions(self):
        return []


class _BotTestCase(unittest.TestCase):
    def make_bot(self, client, dry_run=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return live_bot.Bot(
            client=client, commit8="abcd1234",
            state_path=os.path.join(tmp.name, "state.json"),
            heartbeat_path=os.path.join(tmp.name, "heartbeat.txt"),
            dry_run=dry_run)


class SendOrderDropTest(_BotTestCase):

    def test_truncated_post_response_checks_tag_without_reposting(self):
        # First tag from a fresh counter is mf1.abcd1234.1 and it landed.
        client = _StubClient(
            http.client.IncompleteRead(b"{"),
            [{"client_order_id": "mf1.abcd1234.1"}])
        bot = self.make_bot(client)
        self.assertEqual(bot._send_order("BTC", "buy", 1_000.0, 100.0),
                         live_bot.ORDER_SENT)
        self.assertEqual(client.post_calls, 1)

    def test_dropped_post_with_no_landed_tag_stops_without_reposting(self):
        client = _StubClient(ConnectionError("dropped"), [])
        bot = self.make_bot(client)
        self.assertEqual(bot._send_order("BTC", "buy", 1_000.0, 100.0),
                         live_bot.ORDER_STOP)
        self.assertEqual(client.post_calls, 1)

    def test_post_http_422_rejection_is_logged_and_tick_continues(self):
        client = _StubClient(
            http_error(422, body='{"error": "unknown_symbol"}'), [])
        bot = self.make_bot(client)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            outcome = bot._send_order("BTC", "sell", 1_000.0, 100.0)
        # Confirmed rejection: not a stop, and never reposted.
        self.assertEqual(outcome, live_bot.ORDER_REJECTED)
        self.assertEqual(client.post_calls, 1)
        logged = out.getvalue()
        self.assertIn("HTTP 422", logged)
        self.assertIn("unknown_symbol", logged)
        self.assertIn("continuing tick", logged)

    def test_post_http_400_rejection_also_continues(self):
        client = _StubClient(http_error(400, body="bad request"), [])
        bot = self.make_bot(client)
        self.assertEqual(bot._send_order("ETH", "buy", 1_000.0, 100.0),
                         live_bot.ORDER_REJECTED)
        self.assertEqual(client.post_calls, 1)

    def test_post_http_5xx_stops_tick_without_reposting(self):
        client = _StubClient(http_error(503, body="upstream error"), [])
        bot = self.make_bot(client)
        self.assertEqual(bot._send_order("BTC", "buy", 1_000.0, 100.0),
                         live_bot.ORDER_STOP)
        self.assertEqual(client.post_calls, 1)


class TradeTowardRejectionTest(_BotTestCase):
    def test_rejected_name_skips_its_slices_next_name_still_trades(self):
        # BTC's first slice is rejected 422; its remaining slices must be
        # skipped (one POST, not three), no phantom entry is recorded,
        # and the next name in the same tick trades normally.
        client = _StubClient(
            [http_error(422, body='{"error": "unknown_symbol"}')]
            + [{"status": "filled"}] * 3)
        bot = self.make_bot(client)
        outcome = bot._trade_toward("BTC", 0.0, -45_000.0, 100.0, 0.0)
        self.assertEqual(outcome, live_bot.ORDER_REJECTED)
        self.assertEqual(client.post_calls, 1)
        self.assertNotIn("BTC", bot.state["entries"])

        outcome = bot._trade_toward("ETH", 0.0, -45_000.0, 100.0, 0.0)
        self.assertEqual(outcome, live_bot.ORDER_SENT)
        self.assertEqual(client.post_calls, 1 + 3)  # ETH in 3 slices
        self.assertIn("ETH", bot.state["entries"])

    def test_rejected_close_keeps_entry_and_skips_open_phase(self):
        # Closing a long is rejected: the entry price must survive (the
        # position is still open) and no flip/open order may follow.
        client = _StubClient(http_error(422, body="unknown_symbol"))
        bot = self.make_bot(client)
        bot.state["entries"]["BTC"] = {"price": 90.0, "side": "long"}
        outcome = bot._trade_toward("BTC", 30_000.0, -30_000.0, 100.0, 300.0)
        self.assertEqual(outcome, live_bot.ORDER_REJECTED)
        self.assertEqual(client.post_calls, 1)
        self.assertEqual(bot.state["entries"]["BTC"]["price"], 90.0)


class TickRejectionTest(_BotTestCase):
    MARKET = {
        name: {"ret24": ret, "funding": 0.0, "vol": 50_000_000.0,
               "mark": 100.0}
        for name, ret in {
            "BTC": 0.20, "ETH": 0.18, "SOL": 0.16, "HYPE": 0.14,
            "XRP": 0.02, "DOGE": -0.01, "NEAR": -0.03,
            "UNI": -0.05, "ZEC": -0.09,
        }.items()
    }

    def run_tick(self, client):
        bot = self.make_bot(client)
        with mock.patch.object(live_bot, "fetch_market",
                               return_value=dict(self.MARKET)), \
                mock.patch.object(live_bot.strategy, "guard_action",
                                  return_value=None):
            bot.tick()
        return bot

    def test_422_on_first_name_continues_with_rest_of_book(self):
        # Plan order is alphabetical within the open phase, so BTC posts
        # first and is rejected; every other name must still trade in
        # this same tick. Full book is 22 slices; BTC contributes 1
        # attempted slice instead of 3, so 20 POSTs in total.
        client = _StubClient(
            [http_error(422, body='{"error": "unknown_symbol"}')]
            + [{"status": "filled"}] * 30)
        bot = self.run_tick(client)
        symbols = [p["symbol"] for p in client.payloads]
        self.assertEqual(client.post_calls, 20)
        self.assertEqual(symbols.count("BTC-PERP.HYPERLIQUID"), 1)
        for name in ("DOGE", "ETH", "HYPE", "NEAR", "SOL", "UNI", "XRP",
                     "ZEC"):
            self.assertIn(f"{name}-PERP.HYPERLIQUID", symbols)
        self.assertNotIn("BTC", bot.state["entries"])
        self.assertIn("ETH", bot.state["entries"])

    def test_unconfirmed_connection_error_stops_tick(self):
        # The one failure that does stop the tick: the POST connection
        # drops and the tag is nowhere in the order list.
        client = _StubClient(
            [ConnectionError("dropped")] + [{"status": "filled"}] * 30,
            orders=[])
        self.run_tick(client)
        self.assertEqual(client.post_calls, 1)


class SellQtyIncrementTest(_BotTestCase):
    """Sell qty floors to the symbol increment (422 qty_increment)."""

    def test_increment_table_covers_universe_exactly(self):
        self.assertEqual(
            live_bot.QTY_INCREMENTS,
            {
                "BTC": Decimal("0.00001"),
                "DOGE": Decimal("1"),
                "ETH": Decimal("0.0001"),
                "HYPE": Decimal("0.01"),
                "NEAR": Decimal("0.1"),
                "SOL": Decimal("0.01"),
                "UNI": Decimal("0.1"),
                "XRP": Decimal("1"),
                "ZEC": Decimal("0.01"),
            })
        self.assertEqual(set(live_bot.QTY_INCREMENTS),
                         set(live_bot.strategy.UNIVERSE))

    def test_floor_qty_per_increment(self):
        cases = [
            # (name, computed qty, floored qty string sent)
            ("BTC", 0.123456789, "0.12345"),
            ("DOGE", 123.9, "123"),
            ("ETH", 1.23456, "1.2345"),
            ("HYPE", 1.239, "1.23"),
            ("NEAR", 1.29, "1.2"),
            ("SOL", 1.239, "1.23"),
            ("UNI", 1.29, "1.2"),
            ("XRP", 45.9, "45"),
            ("ZEC", 1.239, "1.23"),
        ]
        for name, qty, expected in cases:
            floored = live_bot.floor_sell_qty(name, qty)
            self.assertEqual(live_bot.format_qty(floored), expected,
                             (name, qty))
            # The floored qty is an exact multiple of the increment.
            self.assertEqual(floored % live_bot.QTY_INCREMENTS[name], 0,
                             (name, qty))

    def test_format_has_no_scientific_notation_or_excess_zeros(self):
        cases = [
            ("BTC", 0.00001, "0.00001"),   # one increment, not 1E-5
            ("BTC", 1.0, "1"),             # not 1.00000
            ("DOGE", 1000.0, "1000"),      # not 1000.000000
            ("DOGE", 1234567.8, "1234567"),
            ("NEAR", 2.0, "2"),            # not 2.0
            ("ETH", 0.5, "0.5"),           # not 0.5000
        ]
        for name, qty, expected in cases:
            self.assertEqual(
                live_bot.format_qty(live_bot.floor_sell_qty(name, qty)),
                expected, (name, qty))

    def test_qty_below_one_increment_floors_to_zero(self):
        for name, qty in (("BTC", 0.000009), ("DOGE", 0.9),
                          ("ETH", 0.00009), ("NEAR", 0.09),
                          ("XRP", 0.5)):
            self.assertEqual(live_bot.floor_sell_qty(name, qty), 0,
                             (name, qty))

    def test_send_order_posts_floored_sell_qty(self):
        client = _StubClient({"status": "filled"})
        bot = self.make_bot(client)
        # Open short: 1239 / 10 = 123.9 DOGE -> floored to 123.
        self.assertEqual(bot._send_order("DOGE", "sell", 1_239.0, 10.0),
                         live_bot.ORDER_SENT)
        # 12345.6789 / 100000 = 0.123456789 BTC -> floored to 0.12345.
        self.assertEqual(
            bot._send_order("BTC", "sell", 12_345.6789, 100_000.0),
            live_bot.ORDER_SENT)
        self.assertEqual([p["qty"] for p in client.payloads],
                         ["123", "0.12345"])
        for payload in client.payloads:
            self.assertNotIn("notional", payload)

    def test_zero_floored_sell_is_skipped_without_posting(self):
        client = _StubClient({"status": "filled"})
        bot = self.make_bot(client)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            # 0.5 / 100000 = 0.000005 BTC < one 0.00001 increment.
            outcome = bot._send_order("BTC", "sell", 0.5, 100_000.0)
        self.assertEqual(outcome, live_bot.ORDER_SKIPPED)
        self.assertEqual(client.post_calls, 0)
        # No order tag is burned for an order that was never posted.
        self.assertEqual(bot.state["counter"], 0)
        self.assertIn("skipping sell BTC-PERP.HYPERLIQUID", out.getvalue())
        self.assertIn("floors to zero", out.getvalue())

    def test_full_long_close_sends_exact_qty_unfloored(self):
        client = _StubClient({"status": "filled"})
        bot = self.make_bot(client)
        # Exact position qty, formatted without excess zeros.
        bot._send_order("DOGE", "sell", 1_230.0, 10.0, exact_qty=123.0)
        bot._send_order("BTC", "sell", 12_345.0, 100_000.0,
                        exact_qty=0.12345)
        # Exact means exact: never floored down to the increment, so
        # the position really closes instead of leaving a residual.
        bot._send_order("NEAR", "sell", 12.5, 10.0, exact_qty=1.25)
        self.assertEqual([p["qty"] for p in client.payloads],
                         ["123", "0.12345", "1.25"])

    def test_multi_slice_full_close_tracks_floored_remainder(self):
        # Long 100 DOGE at mark 300 ($30k): first slice $20k is
        # 66.66.. DOGE, floored to 66; the final slice must close the
        # true remainder 34, not 100 - 66.66.. = 33.33...
        client = _StubClient({"status": "filled"})
        bot = self.make_bot(client)
        outcome = bot._trade_toward("DOGE", 30_000.0, 0.0, 300.0, 100.0)
        self.assertEqual(outcome, live_bot.ORDER_SENT)
        self.assertEqual([p["qty"] for p in client.payloads],
                         ["66", "34"])

    def test_reduce_and_open_short_sells_are_floored(self):
        client = _StubClient({"status": "filled"})
        bot = self.make_bot(client)
        # Reduce a long: sell $1,239 of DOGE at mark 10 -> 123, and
        # stop there (no flip into a short).
        outcome = bot._trade_toward("DOGE", 5_000.0, 3_761.0, 10.0, 500.0)
        self.assertEqual(outcome, live_bot.ORDER_SENT)
        # Open a short: sell $1,239 of XRP at mark 10 -> 123.
        outcome = bot._trade_toward("XRP", 0.0, -1_239.0, 10.0, 0.0)
        self.assertEqual(outcome, live_bot.ORDER_SENT)
        self.assertEqual([p["qty"] for p in client.payloads],
                         ["123", "123"])
        self.assertEqual(bot.state["entries"]["XRP"]["side"], "short")

    def test_zero_floored_open_short_leaves_no_phantom_entry(self):
        # $5,000 of DOGE at mark 10,000 is 0.5 DOGE: floors to zero,
        # so nothing posts and no entry price is recorded.
        client = _StubClient({"status": "filled"})
        bot = self.make_bot(client)
        outcome = bot._trade_toward("DOGE", 0.0, -5_000.0, 10_000.0, 0.0)
        self.assertEqual(outcome, live_bot.ORDER_SKIPPED)
        self.assertEqual(client.post_calls, 0)
        self.assertNotIn("DOGE", bot.state["entries"])

    def test_dry_run_logs_floored_qty_and_skips_zero(self):
        client = _StubClient({"status": "filled"})
        bot = self.make_bot(client, dry_run=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                bot._send_order("DOGE", "sell", 1_239.0, 10.0),
                live_bot.ORDER_SENT)
            self.assertEqual(
                bot._send_order("BTC", "sell", 0.5, 100_000.0),
                live_bot.ORDER_SKIPPED)
        self.assertEqual(client.post_calls, 0)
        self.assertIn("DRY-RUN sell DOGE-PERP.HYPERLIQUID", out.getvalue())
        self.assertIn("qty=123", out.getvalue())
        self.assertIn("floors to zero", out.getvalue())


if __name__ == "__main__":
    unittest.main()
