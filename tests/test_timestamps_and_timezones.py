"""
Tests for filters that compare a timestamp column with a timestamp value.

ArcticDB stores every timestamp as UTC, with nanoseconds, and returns timestamp columns without
a time zone. The tests cover two kinds of value:

1. A value WITH a time zone. polarctic follows ArcticDB: 13:00+03:00 means the same moment as
   10:00 in the column, whether ArcticDB or Polars applies the filter.
2. A value WITHOUT a time zone. Polars 1.x compares it by rounding the column down to
   microseconds, and polarctic must keep the same rows while ArcticDB applies the filter.

Each test filters through scan_arcticdb and compares the rows with a result calculated
without polarctic. It also checks what ArcticDB itself returned, to determine whether ArcticDB 
or Polars applied the filter.
"""

import datetime as dt
import operator
import zoneinfo

import pandas as pd
import polars as pl
import pytest
from arcticdb import QueryBuilder

import polarctic.polarctic as pc
from polarctic.tree_translator import PolarsTreeToArcticDBTranslator
from tests.utils import backend_frame, observe_reads

# ---------------------------------------------------------------------------
# Helpers used by both groups of tests
# ---------------------------------------------------------------------------


def scan(lib, expr):
    """Filter through scan_arcticdb. Return the final row numbers and the ones ArcticDB returned."""
    # Record what ArcticDB returns before Polars applies any filters
    with observe_reads() as reads:
        result = pc.scan_arcticdb(lib, "sym").filter(expr).collect()
    return result["i"].to_list(), backend_frame(reads)["i"].to_list()


# ---------------------------------------------------------------------------
# A value WITH a time zone
# ---------------------------------------------------------------------------

# Time zones used in the tests
UTC = dt.timezone.utc
PLUS_3 = dt.timezone(dt.timedelta(hours=3))
LONDON = zoneinfo.ZoneInfo("Europe/London")

# Moments stored in ArcticDB (all UTC)
STAMPS = [
    "2020-01-01 09:00",
    "2020-01-01 10:00",
    "2020-01-01 11:00",
    "2020-01-01 12:00",
    "2020-07-01 09:00",
    "2020-07-01 10:00",
    "2020-07-01 11:00",
    "2020-07-01 12:00",
    "2020-12-31 23:00",
]

# Polars 1.x raises InvalidOperationError for is_between with zone-aware bounds while planning,
# before it calls polarctic. Fixed in Polars 2.0
POLARS_1X = int(pl.__version__.split(".")[0]) < 2


@pytest.fixture
def symbol(library_factory):
    """Write the stored moments into a temporary ArcticDB library and return that library."""
    lib = library_factory().library

    # Column "i" is the row number, column "ts" holds the moments
    frame = pd.DataFrame(
        {"i": range(len(STAMPS)), "ts": pd.to_datetime(STAMPS)},
        index=pd.date_range("2021-01-01", periods=len(STAMPS), name="timestamp"),
    )
    lib.write("sym", frame)
    return lib


def expected_rows(when: dt.datetime, build):
    """Return the row numbers a correct filter keeps, calculated independently of polarctic."""
    # Label the stored moments as UTC so Polars knows they are real moments in time
    truth = pl.DataFrame({"i": range(len(STAMPS)), "ts": pd.to_datetime(STAMPS)}).with_columns(
        pl.col("ts").cast(pl.Datetime("ns")).dt.replace_time_zone("UTC")
    )

    # Turn the value into UTC with plain Python, then let Polars compare UTC with UTC
    return truth.filter(build(when.astimezone(UTC)))["i"].to_list()


# Each case is: the filter (built from a time), the time, and whether ArcticDB should apply it
CASES = [
    # 13:00+03:00 is 10:00 UTC
    pytest.param(
        lambda t: pl.col("ts") > t,
        dt.datetime(2020, 1, 1, 13, tzinfo=PLUS_3),
        True,
        id="fixed-offset",
    ),
    pytest.param(
        lambda t: t < pl.col("ts"),
        dt.datetime(2020, 1, 1, 13, tzinfo=PLUS_3),
        True,
        id="value-on-the-left",
    ),
    
    # A named zone with daylight saving; rows exist exactly at both ends of the range
    pytest.param(
        lambda t: (pl.col("ts") >= t) & (pl.col("ts") < t + dt.timedelta(hours=3)),
        dt.datetime(2020, 7, 1, 10, tzinfo=LONDON),
        True,
        id="named-zone-range",
    ),
    pytest.param(
        lambda t: pl.col("ts").is_between(t, t + dt.timedelta(hours=3)),
        dt.datetime(2020, 7, 1, 10, tzinfo=LONDON),
        True,
        id="is-between",
        marks=pytest.mark.skipif(POLARS_1X, reason="Polars 1.x rejects this filter itself"),
    ),

    # == and != on a moment that exists in the data: 15:00+03:00 is 12:00 UTC
    pytest.param(
        lambda t: pl.col("ts") == t,
        dt.datetime(2020, 1, 1, 15, tzinfo=PLUS_3),
        True,
        id="equals",
    ),
    pytest.param(
        lambda t: pl.col("ts") != t,
        dt.datetime(2020, 1, 1, 15, tzinfo=PLUS_3),
        True,
        id="not-equals",
    ),

    # Both parts are pushed: the timestamp and "i < 8" which removes the last row
    pytest.param(
        lambda t: (pl.col("ts") > t) & (pl.col("i") < 8),
        dt.datetime(2020, 1, 1, 13, tzinfo=PLUS_3),
        True,
        id="and-another-filter",
    ),

    # i % 2 cannot be pushed down so Polars should filter these rows itself
    pytest.param(
        lambda t: (pl.col("ts") > t) & (pl.col("i") % 2 == 0),
        dt.datetime(2020, 7, 1, 10, tzinfo=LONDON),
        False,
        id="fallback-named-zone",
    ),
    pytest.param(
        lambda t: (pl.col("ts") > t) & (pl.col("i") % 2 == 0),
        dt.datetime(2020, 1, 1, 13, tzinfo=PLUS_3),
        False,
        id="fallback-fixed-offset",
    ),
]


@pytest.mark.parametrize(("build", "when", "pushed"), CASES)
def test_value_with_time_zone_is_compared_as_utc(symbol, build, when, pushed):
    """A value with a time zone selects the rows of the same moment in UTC."""
    expected = expected_rows(when, build)
    result, returned = scan(symbol, build(when))

    assert result == expected

    # A pushed filter returns only the matching rows, otherwise ArcticDB returns every row
    assert returned == (expected if pushed else list(range(len(STAMPS))))


@pytest.mark.parametrize(
    ("column", "schema"),
    [
        pytest.param("ts", None, id="no-schema"),
        pytest.param("i", pl.Schema({"i": pl.Int64}), id="number-column"),
    ],
)
def test_value_with_time_zone_is_refused_unless_column_is_a_timestamp(column, schema):
    """Without a timestamp column in the schema, the filter is left to Polars."""
    expr = pl.col(column) > dt.datetime(2020, 1, 1, 13, tzinfo=PLUS_3)

    with pytest.raises(NotImplementedError):
        PolarsTreeToArcticDBTranslator().translate(expr, QueryBuilder(), schema)
