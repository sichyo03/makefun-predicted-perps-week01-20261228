"""Offline unit tests for live_bot.py HTTP retry behaviour.

No network: every request goes through a scripted fake opener and the
backoff sleeper is a list-append, so the suite runs instantly.

Run: python3 -m unittest test_live_bot -v
"""

import http.client
import json
import os
import tempfile
import unittest
import urllib.error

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


def http_error(code):
    return urllib.error.HTTPError(
        "https://example.invalid/", code, f"HTTP {code}", hdrs=None, fp=None)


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

    def test_http_5xx_is_retryable_but_4xx_is_not(self):
        for code in (500, 502, 503, 599):
            self.assertTrue(
                live_bot.is_retryable_error(http_error(code)), code)
        for code in (400, 401, 403, 404, 422, 429):
            self.assertFalse(
                live_bot.is_retryable_error(http_error(code)), code)

    def test_unrelated_errors_are_not_retryable(self):
        self.assertFalse(live_bot.is_retryable_error(ValueError("bad json")))
        self.assertFalse(live_bot.is_retryable_error(KeyError("equity")))

    def test_retry_budget_is_four_attempts_with_1_2_4_backoff(self):
        self.assertEqual(live_bot.GET_MAX_ATTEMPTS, 4)
        self.assertEqual(live_bot.GET_RETRY_DELAYS, (1.0, 2.0, 4.0))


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

    def test_get_gives_up_after_four_attempts(self):
        client, opener, sleeps = self.make_client([
            urllib.error.URLError(TimeoutError("timed out")),
        ] * 4)
        with self.assertRaises(urllib.error.URLError):
            client.orders()
        self.assertEqual(len(opener.requests), 4)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])

    def test_get_does_not_retry_http_4xx(self):
        client, opener, sleeps = self.make_client([http_error(404)])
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


class _StubClient:
    """Order POST fails as scripted; the order list is fixed."""

    def __init__(self, post_error, orders):
        self.post_error = post_error
        self._orders = orders
        self.post_calls = 0

    def post_order(self, payload):
        self.post_calls += 1
        raise self.post_error

    def orders(self):
        return self._orders


class SendOrderDropTest(unittest.TestCase):
    def make_bot(self, client):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return live_bot.Bot(
            client=client, commit8="abcd1234",
            state_path=os.path.join(tmp.name, "state.json"),
            heartbeat_path=os.path.join(tmp.name, "heartbeat.txt"))

    def test_truncated_post_response_checks_tag_without_reposting(self):
        # First tag from a fresh counter is mf1.abcd1234.1 and it landed.
        client = _StubClient(
            http.client.IncompleteRead(b"{"),
            [{"client_order_id": "mf1.abcd1234.1"}])
        bot = self.make_bot(client)
        self.assertTrue(bot._send_order("BTC", "buy", 1_000.0, 100.0))
        self.assertEqual(client.post_calls, 1)

    def test_dropped_post_with_no_landed_tag_stops_without_reposting(self):
        client = _StubClient(ConnectionError("dropped"), [])
        bot = self.make_bot(client)
        self.assertFalse(bot._send_order("BTC", "buy", 1_000.0, 100.0))
        self.assertEqual(client.post_calls, 1)

    def test_post_http_rejection_stops_without_reposting(self):
        client = _StubClient(http_error(422), [])
        bot = self.make_bot(client)
        self.assertFalse(bot._send_order("BTC", "buy", 1_000.0, 100.0))
        self.assertEqual(client.post_calls, 1)


if __name__ == "__main__":
    unittest.main()
