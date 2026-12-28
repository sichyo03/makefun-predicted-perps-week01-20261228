"""Offline unit tests for strategy.py. No network required.

Run: python3 -m unittest test_strategy -v
"""

import unittest
from datetime import datetime, timedelta, timezone

import strategy

BIG_VOL = 50_000_000.0


def market_from(rets, funding=None, vols=None):
    funding = funding or {}
    vols = vols or {}
    return {
        name: {
            "ret24": ret,
            "funding": funding.get(name, 0.0),
            "vol": vols.get(name, BIG_VOL),
        }
        for name, ret in rets.items()
    }


# A clean snapshot over exactly the 9 registered perps: four stretched
# names, two weakest names, and three oversold names above -6%.
BASE_RETS = {
    "BTC": 0.20, "ETH": 0.18, "SOL": 0.16, "HYPE": 0.14,
    "XRP": 0.02, "DOGE": -0.01, "NEAR": -0.03,
    "UNI": -0.05, "ZEC": -0.09,
}


class UniverseTest(unittest.TestCase):
    def test_universe_is_exactly_the_nine_registered_perps(self):
        # Verified against predicted.gg /v1/instruments; anything else
        # (ADA-PERP included) is rejected 422 unknown_symbol.
        self.assertEqual(
            set(strategy.UNIVERSE),
            {"BTC", "DOGE", "ETH", "HYPE", "NEAR", "SOL", "UNI", "XRP",
             "ZEC"})
        self.assertEqual(len(strategy.UNIVERSE), 9)


class BookSelectionTest(unittest.TestCase):
    def test_book_shape_and_weights(self):
        weights = strategy.target_weights(market_from(BASE_RETS))
        # Fade the four strongest.
        for name in ("BTC", "ETH", "SOL", "HYPE"):
            self.assertEqual(weights[name], -0.45)
        # Short the two weakest.
        for name in ("ZEC", "UNI"):
            self.assertEqual(weights[name], -0.30)
        # Long the three most oversold names still above -6%.
        for name in ("NEAR", "DOGE", "XRP"):
            self.assertEqual(weights[name], 0.35)
        self.assertEqual(len(weights), 9)
        self.assertEqual(set(weights), set(strategy.UNIVERSE))

    def test_gross_and_net(self):
        weights = strategy.target_weights(market_from(BASE_RETS))
        gross = sum(abs(w) for w in weights.values())
        net = sum(weights.values())
        self.assertAlmostEqual(gross, 3.45)
        self.assertAlmostEqual(net, -1.35)

    def test_no_name_on_both_sides(self):
        # With few names the rankings overlap; priority must keep one side.
        rets = {"BTC": 0.10, "ETH": 0.08, "SOL": 0.06, "HYPE": 0.04,
                "XRP": -0.02, "DOGE": -0.03, "NEAR": -0.04}
        weights = strategy.target_weights(market_from(rets))
        self.assertEqual(len(weights), len(set(weights)))
        # Fade leg wins the top names; weakness takes the bottom two.
        self.assertEqual(weights["NEAR"], -0.30)
        self.assertEqual(weights["DOGE"], -0.30)
        # Only XRP remains for the bounce leg.
        self.assertEqual(weights["XRP"], 0.35)
        self.assertEqual(len(weights), 7)

    def test_bounce_skips_names_down_more_than_six_percent(self):
        rets = dict(BASE_RETS)
        # NEAR is too deep to long; with only 9 names there is no filler
        # behind it, so the bounce leg (and the book) comes up one short.
        rets.update({"NEAR": -0.07, "UNI": -0.08, "ZEC": -0.09})
        weights = strategy.target_weights(market_from(rets))
        self.assertNotIn("NEAR", weights)
        self.assertEqual(weights["DOGE"], 0.35)
        self.assertEqual(weights["XRP"], 0.35)
        self.assertEqual(len(weights), 8)


class FilterTest(unittest.TestCase):
    def test_low_volume_name_is_skipped(self):
        market = market_from(BASE_RETS, vols={"BTC": 1_000_000.0})
        weights = strategy.target_weights(market)
        self.assertNotIn("BTC", weights)
        self.assertEqual(weights["XRP"], -0.45)  # next strongest fills in
        # Only 8 of the 9 names pass, so the book is one name smaller:
        # the bounce leg is left with NEAR and DOGE.
        self.assertEqual(weights["NEAR"], 0.35)
        self.assertEqual(weights["DOGE"], 0.35)
        self.assertEqual(len(weights), 8)

    def test_very_negative_funding_blocks_short(self):
        market = market_from(BASE_RETS, funding={"BTC": -0.001})
        weights = strategy.target_weights(market)
        # BTC is filtered out of the fade leg and must not reappear as a
        # bounce long of the most stretched name; XRP fills the fade
        # slot and the book shrinks to 8 names.
        self.assertNotIn("BTC", weights)
        self.assertEqual(weights["XRP"], -0.45)
        self.assertEqual(len(weights), 8)

    def test_very_positive_funding_blocks_long(self):
        market = market_from(BASE_RETS, funding={"NEAR": 0.001})
        weights = strategy.target_weights(market)
        self.assertNotIn("NEAR", weights)
        self.assertEqual(weights["DOGE"], 0.35)
        self.assertEqual(weights["XRP"], 0.35)
        self.assertEqual(len(weights), 8)

    def test_funding_at_limit_is_allowed(self):
        market = market_from(BASE_RETS,
                             funding={"BTC": -0.0005, "NEAR": 0.0005})
        weights = strategy.target_weights(market)
        self.assertEqual(weights["BTC"], -0.45)
        self.assertEqual(weights["NEAR"], 0.35)
        self.assertEqual(len(weights), 9)

    def test_names_outside_universe_are_ignored(self):
        rets = dict(BASE_RETS)
        # ADA is the symbol that drew the live 422 unknown_symbol.
        rets["ADA"] = 0.50
        rets["PEPE"] = 0.49
        weights = strategy.target_weights(market_from(rets))
        self.assertNotIn("ADA", weights)
        self.assertNotIn("PEPE", weights)
        self.assertEqual(weights["BTC"], -0.45)
        self.assertEqual(len(weights), 9)

    def test_fewer_than_nine_passing_names_smaller_book(self):
        market = market_from(
            BASE_RETS,
            vols={"BTC": 1_000_000.0, "ETH": 1_000_000.0})
        weights = strategy.target_weights(market)
        # Fade fills from the next passing names (SOL, HYPE, XRP, DOGE),
        # weakness keeps ZEC/UNI, and only NEAR is left to bounce-long.
        for name in ("SOL", "HYPE", "XRP", "DOGE"):
            self.assertEqual(weights[name], -0.45)
        for name in ("ZEC", "UNI"):
            self.assertEqual(weights[name], -0.30)
        self.assertEqual(weights["NEAR"], 0.35)
        self.assertEqual(len(weights), 7)


class CapitalBasisTest(unittest.TestCase):
    def test_basis_capped_at_starting_equity(self):
        self.assertEqual(strategy.capital_basis(150_000.0), 100_000.0)
        self.assertEqual(strategy.capital_basis(100_000.0), 100_000.0)

    def test_basis_tracks_equity_below_cap(self):
        self.assertEqual(strategy.capital_basis(80_000.0), 80_000.0)
        self.assertEqual(strategy.capital_basis(0.0), 0.0)
        self.assertEqual(strategy.capital_basis(-5.0), 0.0)

    def test_book_sized_from_capped_basis(self):
        book = strategy.target_book(market_from(BASE_RETS), 200_000.0)
        self.assertEqual(book["BTC"], -45_000.0)
        self.assertEqual(book["UNI"], -30_000.0)
        self.assertEqual(book["NEAR"], 35_000.0)
        book = strategy.target_book(market_from(BASE_RETS), 50_000.0)
        self.assertEqual(book["BTC"], -22_500.0)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.midday = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)

    def test_no_guard_on_quiet_day(self):
        self.assertIsNone(
            strategy.guard_action(self.midday, 101_000.0, 100_000.0))

    def test_day_lock_at_plus_4_5_percent(self):
        self.assertEqual(
            strategy.guard_action(self.midday, 104_500.0, 100_000.0),
            "day_lock")
        self.assertIsNone(
            strategy.guard_action(self.midday, 104_499.0, 100_000.0))

    def test_day_stop_at_minus_3_percent(self):
        self.assertEqual(
            strategy.guard_action(self.midday, 97_000.0, 100_000.0),
            "day_stop")
        self.assertIsNone(
            strategy.guard_action(self.midday, 97_001.0, 100_000.0))

    def test_week_lock_at_112k(self):
        self.assertEqual(
            strategy.guard_action(self.midday, 112_000.0, 100_000.0),
            "week_lock")
        # Week lock outranks the daily guards.
        self.assertEqual(
            strategy.guard_action(self.midday, 112_000.0, 120_000.0),
            "week_lock")

    def test_final_flatten_time(self):
        just_before = strategy.FINAL_FLATTEN_AT - timedelta(seconds=1)
        self.assertIsNone(
            strategy.guard_action(just_before, 100_000.0, 100_000.0))
        self.assertEqual(
            strategy.guard_action(strategy.FINAL_FLATTEN_AT,
                                  100_000.0, 100_000.0),
            "final_flatten")


class PositionExitTest(unittest.TestCase):
    def test_long_stop_and_take_profit(self):
        self.assertEqual(
            strategy.position_exit_reason(100.0, 95.0, 1.0), "stop")
        self.assertEqual(
            strategy.position_exit_reason(100.0, 107.0, 1.0), "take_profit")
        self.assertIsNone(strategy.position_exit_reason(100.0, 102.0, 1.0))

    def test_short_stop_and_take_profit(self):
        self.assertEqual(
            strategy.position_exit_reason(100.0, 105.0, -1.0), "stop")
        self.assertEqual(
            strategy.position_exit_reason(100.0, 93.0, -1.0), "take_profit")
        self.assertIsNone(strategy.position_exit_reason(100.0, 98.0, -1.0))


class CooldownTest(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        self.until = self.now + timedelta(hours=6)

    def test_cooldown_is_six_hours(self):
        self.assertEqual(strategy.COOLDOWN_HOURS, 6)
        self.assertEqual(strategy.COOLDOWN_DURATION, timedelta(hours=6))
        self.assertEqual(strategy.cooldown_until(self.now), self.until)

    def test_stop_and_take_profit_start_cooldown(self):
        self.assertTrue(strategy.should_start_cooldown("stop"))
        self.assertTrue(strategy.should_start_cooldown("take_profit"))
        self.assertFalse(strategy.should_start_cooldown(None))
        self.assertFalse(strategy.should_start_cooldown("day_lock"))

    def test_active_until_expiry_then_free(self):
        cooldowns = {"BTC": self.until}
        self.assertTrue(strategy.is_on_cooldown("BTC", cooldowns, self.now))
        self.assertTrue(strategy.is_on_cooldown(
            "BTC", cooldowns, self.until - timedelta(seconds=1)))
        # At the exact expiry moment the symbol may be opened again.
        self.assertFalse(strategy.is_on_cooldown("BTC", cooldowns, self.until))
        self.assertFalse(strategy.is_on_cooldown(
            "BTC", cooldowns, self.until + timedelta(hours=1)))

    def test_iso_string_expiry_as_persisted_by_live_bot(self):
        cooldowns = {"ETH": self.until.isoformat()}
        self.assertTrue(strategy.is_on_cooldown("ETH", cooldowns, self.now))
        self.assertFalse(
            strategy.is_on_cooldown("ETH", cooldowns, self.until))

    def test_missing_or_malformed_cooldown_is_not_active(self):
        self.assertFalse(strategy.is_on_cooldown("BTC", {}, self.now))
        self.assertFalse(strategy.is_on_cooldown("BTC", None, self.now))
        self.assertFalse(strategy.is_on_cooldown(
            "BTC", {"BTC": "not-a-date"}, self.now))
        self.assertFalse(strategy.is_on_cooldown(
            "SOL", {"BTC": self.until}, self.now))

    def test_active_names_and_prune_drop_expired(self):
        cooldowns = {
            "BTC": self.until.isoformat(),
            "ETH": (self.now - timedelta(minutes=1)).isoformat(),
            "SOL": (self.now + timedelta(hours=1)).isoformat(),
        }
        self.assertEqual(
            strategy.active_cooldown_names(cooldowns, self.now),
            {"BTC", "SOL"})
        pruned = strategy.prune_cooldowns(cooldowns, self.now)
        self.assertEqual(set(pruned), {"BTC", "SOL"})
        # Surviving values are kept exactly as stored.
        self.assertEqual(pruned["BTC"], cooldowns["BTC"])
        self.assertEqual(strategy.prune_cooldowns(None, self.now), {})

    def test_cooldown_name_excluded_and_next_name_fills_leg(self):
        market = market_from(BASE_RETS)
        cooldowns = {"BTC": self.until.isoformat()}
        excluded = strategy.active_cooldown_names(cooldowns, self.now)
        weights = strategy.target_weights(market, excluded=excluded)
        self.assertNotIn("BTC", weights)
        # XRP is the next strongest name and takes the fade-short slot;
        # with no tenth name behind it, the book shrinks to 8 names.
        self.assertEqual(weights["XRP"], -0.45)
        self.assertEqual(len(weights), 8)

    def test_cooldown_excludes_weakness_and_bounce_names(self):
        weights = strategy.target_weights(
            market_from(BASE_RETS), excluded={"ZEC", "NEAR"})
        self.assertNotIn("ZEC", weights)
        self.assertNotIn("NEAR", weights)
        # Weakness fills from the next weakest passing names (UNI, DOGE)
        # and only XRP remains for the bounce leg: a 7-name book.
        self.assertEqual(weights["UNI"], -0.30)
        self.assertEqual(weights["DOGE"], -0.30)
        self.assertEqual(weights["XRP"], 0.35)
        self.assertEqual(len(weights), 7)

    def test_target_book_excludes_cooldown_name(self):
        book = strategy.target_book(
            market_from(BASE_RETS), 100_000.0, excluded={"BTC", "NEAR"})
        self.assertNotIn("BTC", book)
        self.assertNotIn("NEAR", book)
        self.assertEqual(book["XRP"], -45_000.0)

    def test_expired_cooldown_name_can_reenter_book(self):
        cooldowns = {"BTC": (self.now - timedelta(seconds=1)).isoformat()}
        excluded = strategy.active_cooldown_names(cooldowns, self.now)
        weights = strategy.target_weights(
            market_from(BASE_RETS), excluded=excluded)
        self.assertEqual(weights["BTC"], -0.45)


if __name__ == "__main__":
    unittest.main()
