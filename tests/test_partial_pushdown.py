"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

"""Check which part of a filter ArcticDB runs, and that the final rows match Polars."""

import datetime as dt
import random
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import polarctic.polarctic as pc
from tests.utils import observe_reads, override_batch_hint


# Filters that ArcticDB can run
FX_DESK = pl.col("desk") == "fx"
BUYS = pl.col("side") == "buy"
LARGE_ORDERS = pl.col("quantity") >= 5_000
LOSING_TRADES = pl.col("pnl") < 0
MAJOR_PAIRS = pl.col("ticker").is_in(["EURUSD", "GBPUSD"])
PRICE_NEAR_PAR = pl.col("price").is_between(95, 105)
BIG_PNL_MOVE = pl.col("pnl").abs() > 1_000
DOLLAR_TICKERS = pl.col("ticker").str.contains("USD")
NO_COUNTERPARTY = pl.col("counterparty").is_null()

# Filters that only Polars can run: %, the start or end of a text,
# and parts of a timestamp. BANK_COUNTERPARTY is null, not True or False, for a missing counterparty
ROUND_LOTS = pl.col("quantity") % 1_000 == 0
EURO_TICKERS = pl.col("ticker").str.starts_with("EUR")
TEN_YEAR_BONDS = pl.col("ticker").str.ends_with("10Y")
AFTERNOON = pl.col("trade_time").dt.hour() >= 12
ON_4_JAN = pl.col("trade_time").dt.date() == dt.date(2024, 1, 4)
BANK_COUNTERPARTY = pl.col("counterparty").str.starts_with("Bank")

# Filters whose side depends on the Polars version: some versions put a cast around the column,
# and ArcticDB has no cast operation, so Polars runs them. 
# They are only used where the test does not specify who should run the filter
BIG_NOTIONAL = pl.col("price") * pl.col("quantity") > 100_000
SINCE_3_JAN = pl.col("trade_time") >= dt.datetime(2024, 1, 3)


@pytest.fixture
def trades() -> pl.DataFrame:
    """Sixteen trades over four days. Four of them have no counterparty."""
    return pl.DataFrame(
        {
            "trade_id": list(range(1, 17)),
            "trade_time": [
                dt.datetime(2024, 1, 2, 9, 15), dt.datetime(2024, 1, 2, 10, 40),
                dt.datetime(2024, 1, 2, 13, 5), dt.datetime(2024, 1, 2, 15, 30),
                dt.datetime(2024, 1, 3, 9, 5), dt.datetime(2024, 1, 3, 11, 20),
                dt.datetime(2024, 1, 3, 14, 45), dt.datetime(2024, 1, 3, 16, 10),
                dt.datetime(2024, 1, 4, 8, 30), dt.datetime(2024, 1, 4, 10, 0),
                dt.datetime(2024, 1, 4, 12, 30), dt.datetime(2024, 1, 4, 15, 55),
                dt.datetime(2024, 1, 5, 9, 45), dt.datetime(2024, 1, 5, 11, 10),
                dt.datetime(2024, 1, 5, 13, 40), dt.datetime(2024, 1, 5, 16, 25),
            ],
            "desk": [
                "fx", "fx", "rates", "credit", "fx", "rates", "credit", "fx",
                "rates", "fx", "credit", "rates", "fx", "credit", "rates", "fx",
            ],
            "ticker": [
                "EURUSD", "GBPUSD", "US10Y", "CDX.IG", "USDJPY", "DE10Y", "ITRX.EUR", "EURUSD",
                "US10Y", "EURGBP", "CDX.IG", "DE10Y", "GBPUSD", "ITRX.EUR", "US10Y", "USDJPY",
            ],
            "side": [
                "buy", "sell", "buy", "sell", "buy", "sell", "buy", "sell",
                "sell", "buy", "buy", "buy", "buy", "sell", "buy", "sell",
            ],
            "quantity": [
                1_000, 2_500, 5_000, 750, 10_000, 3_000, 400, 7_500,
                12_000, 600, 2_000, 1_500, 20_000, 5_000, 250, 4_000,
            ],
            "price": [
                1.0950, 1.2710, 98.50, 101.25, 148.20, 97.10, 62.40, 1.0975,
                99.75, 0.8610, 100.40, 96.30, 1.2685, 61.90, 98.95, 147.60,
            ],
            "pnl": [
                120.0, -80.5, 1_450.0, -2_300.0, 310.0, -45.0, 15.0, -1_200.0,
                2_750.0, -12.0, 640.0, -310.0, 5_100.0, -975.0, 35.0, -60.0,
            ],
            "counterparty": [
                "Bank A", "Fund B", None, "Bank C", "Bank A", None, "Fund D", "Bank C",
                "Fund B", None, "Bank A", "Fund D", "Fund B", None, "Bank C", "Fund D",
            ],
        },
        # Polars reads Python datetimes as microseconds. ArcticDB stores nanoseconds and
        # refuses to write a microsecond column, so ask for nanoseconds
        schema_overrides={"trade_time": pl.Datetime("ns")}
    )


# Each case is a filter and the part of it that ArcticDB must run.
# pl.lit(True) keeps every row: ArcticDB runs no part of the filter
SPLIT_CASES = [
    # 1. The whole filter
    pytest.param(FX_DESK & BUYS, FX_DESK & BUYS, id="whole"),
    # 2. Exact split: AND gives ArcticDB its sides, Polars the others
    pytest.param(FX_DESK & ROUND_LOTS, FX_DESK, id="and"),
    pytest.param(
        (BUYS & ROUND_LOTS) & (AFTERNOON & LARGE_ORDERS),
        BUYS & LARGE_ORDERS,
        id="nested-and",
    ),
    # The Polars side can be any filter, not only a comparison
    pytest.param(LARGE_ORDERS & EURO_TICKERS, LARGE_ORDERS, id="and-with-polars-function"),
    # 3. Safe prefilter: every side of the OR has a part ArcticDB can run
    pytest.param(
        (FX_DESK & ROUND_LOTS) | (LARGE_ORDERS & AFTERNOON),
        FX_DESK | LARGE_ORDERS,
        id="or",
    ),
    # 2. and 3. together: the shape of the example in the docstring of split
    pytest.param(
        BUYS & ((FX_DESK & ROUND_LOTS) | (LARGE_ORDERS & AFTERNOON)),
        BUYS & (FX_DESK | LARGE_ORDERS),
        id="and-of-or",
    ),
    # 4. Nothing: one side of the OR can match on its own, and only Polars can run it
    pytest.param(FX_DESK | ROUND_LOTS, pl.lit(True), id="or-with-polars-only-side"),
    # NOT is never split by the connector. Polars moves a NOT inwards before it passes the
    # filter on, so the connector receives an AND or an OR, as in the cases above:
    #   NOT (x OR y)   arrives as  (NOT x) AND (NOT y)  -> exact split (case 2)
    #   NOT (x AND y)  arrives as  (NOT x) OR (NOT y)   -> nothing can be split off (case 4)
    # In "not-or", the trade with a profit and no counterparty must not come back
    pytest.param(~(LOSING_TRADES | BANK_COUNTERPARTY), ~LOSING_TRADES, id="not-or"),
    pytest.param(~(FX_DESK & ROUND_LOTS), pl.lit(True), id="not-and"),
    # A NOT that ArcticDB can run as a whole still goes to ArcticDB
    pytest.param(~MAJOR_PAIRS & ROUND_LOTS, ~MAJOR_PAIRS, id="not-of-supported-filter"),
]

@pytest.mark.parametrize(("predicate", "arctic_part"), SPLIT_CASES)
def test_arcticdb_runs_the_expected_part(lmdb_tiny_segment_source, trades, predicate, arctic_part):
    """Check which part of each filter ArcticDB runs, and the final result."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", trades)

    # Calculate the expected result directly in Polars
    expected = trades.filter(predicate)

    # Ensure this dataset contains both matching and nonmatching rows
    if not 0 < expected.height < trades.height:
        raise RuntimeError(
            "The test data must contain matching and nonmatching rows"
        )

    # Partial pushdown is used for single reads only for now, so disable batching
    with override_batch_hint(None):
        # Record the backend requests and data returned by ArcticDB
        with observe_reads() as reads:
            actual = (
                pc.scan_arcticdb(lib, "data", as_of=0)
                .filter(predicate)
                .collect()
            )

    # Batching is disabled, so expect one executing read
    assert len(reads) == 1
    read = reads[0]

    # The rows ArcticDB returned show which part of the filter it ran
    assert_frame_equal(read.data, trades.filter(arctic_part))

    # Whatever the split, the final rows are the ones Polars keeps
    assert_frame_equal(actual, expected)


# The filters that the random test below combines
RANDOM_FILTER_PARTS = [
    FX_DESK, BUYS, LARGE_ORDERS, LOSING_TRADES, MAJOR_PAIRS, PRICE_NEAR_PAR, BIG_PNL_MOVE,
    DOLLAR_TICKERS, NO_COUNTERPARTY, ROUND_LOTS, EURO_TICKERS, TEN_YEAR_BONDS, AFTERNOON,
    ON_4_JAN, BANK_COUNTERPARTY, BIG_NOTIONAL, SINCE_3_JAN,
]

# Several seeds, so the random test does not depend on one lucky set of filters
RANDOM_SEEDS = [1, 2, 67]


def random_filter(rng, depth):
    """Build a random filter by joining the filters above with AND, OR and NOT."""
    # A filter is a tree. This one has three levels of AND, OR and NOT above the base filters:
    #
    #     depth 3                AND
    #                           /   \
    #     depth 2             NOT    OR
    #                          |    /  \
    #     depth 1             OR  BUYS  AFTERNOON
    #                        /  \
    #     depth 0     FX_DESK    ROUND_LOTS
    #
    # which is the filter   ~(FX_DESK | ROUND_LOTS) & (BUYS | AFTERNOON)
    #
    # depth is how many more levels of AND, OR and NOT this call may still add. The test asks
    # for depth=3. Every level below asks for one less, so the tree cannot grow forever.
    #
    # NOT is one of the choices because users write it. The connector never splits a NOT:
    # Polars moves it inwards itself first (see SPLIT_CASES).
    #
    # Every call makes one of four choices:
    #   1. stop: return one trader filter, e.g. FX_DESK
    #   2. NOT around a smaller random filter:           ~(...)
    #   3. AND between two smaller random filters:       (...) & (...)
    #   4. OR between two smaller random filters:        (...) | (...)

    # 1. Always taken when no levels are left (depth 0). Otherwise taken one time in four,
    # so that some branches are short and some are long
    if depth == 0 or rng.random() < 0.25:
        return rng.choice(RANDOM_FILTER_PARTS)

    # Use rng.random() to pick one of the other choices:
    # below 0.2 is NOT (20%), from 0.2 to 0.6 is AND (40%), above 0.6 is OR (40%)
    kind = rng.random()

    # 2. Build one smaller filter and put NOT around it
    if kind < 0.2:
        return ~random_filter(rng, depth - 1)

    # 3 and 4: Build two smaller filters and join them
    left, right = random_filter(rng, depth - 1), random_filter(rng, depth - 1)
    return left & right if kind < 0.6 else left | right


@pytest.mark.parametrize("seed", RANDOM_SEEDS)
def test_random_filters_match_polars(lmdb_tiny_segment_source, trades, seed):
    """Check 200 random filters through scan_arcticdb, the way a user would run them."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", trades)

    rng = random.Random(seed)
    partly_pushed = 0

    for _ in range(200):
        # depth=3 allows up to three levels of AND, OR and NOT (see random_filter)
        predicate = random_filter(rng, depth=3)

        # Calculate the expected result directly in Polars
        expected = trades.filter(predicate)

        # Partial pushdown is used for single reads only for now, so disable batching
        with override_batch_hint(None):
            # Record the data returned by ArcticDB
            with observe_reads() as reads:
                actual = (
                    pc.scan_arcticdb(lib, "data", as_of=0)
                    .filter(predicate)
                    .collect()
                )

        # Batching is disabled, so expect one executing read
        assert len(reads) == 1
        read = reads[0]

        # Polarctic must return the same rows as plain Polars, however the filter was split
        assert_frame_equal(actual, expected)

        # ArcticDB must never drop a trade that the whole filter keeps
        dropped = expected.join(read.data, on="trade_id", how="anti")
        assert dropped.is_empty(), str(predicate)

        # Count the filters where ArcticDB removed some rows and Polars removed more
        partly_pushed += expected.height < read.data.height < trades.height

    # Check that the loop really exercised partial pushdown
    if partly_pushed < 20:
        raise RuntimeError("Too few of the random filters were partly run by ArcticDB")
