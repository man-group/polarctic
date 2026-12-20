"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

# Compare ArcticDB filter results with Polars on numerical edge cases.

import polars as pl
import pytest
from arcticdb import OutputFormat, QueryBuilder
from polars.testing import assert_frame_equal


def known_difference(reason):
    # Only result mismatches are expected; backend errors will still fail
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


def two_columns(dtype_a, values_a, dtype_b, values_b):
    return pl.DataFrame(
        {
            "a": pl.Series(values_a, dtype=dtype_a),
            "b": pl.Series(values_b, dtype=dtype_b),
        }
    )


CASES = [
    # Int64 can hold these answers without overflowing, so this test case passes
    pytest.param(
        two_columns(pl.Int64, [127, -128, 1], pl.Int64, [127, -1, 2]),
        lambda f: f["a"] + f["b"] > 0,
        id="int64-addition-control",
    ),
    # The column keeps Float64 precision, but ArcticDB reduces the query's
    # Python 0.1 to Float32 precision, so the two values no longer match
    pytest.param(
        pl.DataFrame({"f": pl.Series([0.1, 0.5, 1.0], dtype=pl.Float64)}),
        lambda f: f["f"] == 0.1,
        marks=known_difference("Python float literal loses precision in ArcticDB"),
        id="float64-equality-with-python-float",
    ),
    # 0.5 is exactly representable in both Float32 and Float64 types so literal
    # precision does not affect this comparison, and this test case passes
    pytest.param(
        pl.DataFrame({"f": pl.Series([0.1, 0.5, 1.0], dtype=pl.Float32)}),
        lambda f: f["f"] == 0.5,
        id="float32-exact-value-control",
    ),
    # The Float32 column and ArcticDB's converted Python 0.1 have the
    # same rounded value so both ArcticDB and Polars match the row, and this case passes
    pytest.param(
        pl.DataFrame({"f": pl.Series([0.1, 0.5, 1.0], dtype=pl.Float32)}),
        lambda f: f["f"] == 0.1,
        id="float32-equality-with-python-float",
    ),
    # Polars wraps 127 + 127 to -2; ArcticDB widens the type and produces 254
    pytest.param(
        two_columns(pl.Int8, [127, 1], pl.Int8, [127, 2]),
        lambda f: f["a"] + f["b"] > 0,
        marks=known_difference("Int8 addition wraps in Polars but widens in ArcticDB"),
        id="int8-addition-overflow",
    ),
    # Polars wraps -128 - 1 to 127; ArcticDB widens the type and produces -129
    pytest.param(
        two_columns(pl.Int8, [-128, 5], pl.Int8, [1, 2]),
        lambda f: f["a"] - f["b"] > 0,
        marks=known_difference("Int8 subtraction wraps in Polars but widens in ArcticDB"),
        id="int8-subtraction-overflow",
    ),
    # Polars wraps 100 * 2 to -56; ArcticDB widens the type and produces 200
    pytest.param(
        two_columns(pl.Int8, [100, 2], pl.Int8, [2, 3]),
        lambda f: f["a"] * f["b"] > 0,
        marks=known_difference("Int8 multiplication wraps in Polars but widens in ArcticDB"),
        id="int8-multiplication-overflow",
    ),
    # Polars treats NaN as greater than any finite value, ArcticDB does not
    pytest.param(
        pl.DataFrame({"f": pl.Series([float("nan"), 0.0, 2.0], dtype=pl.Float64)}),
        lambda f: f["f"] > 1,
        marks=known_difference("NaN ordering differs"),
        id="nan-greater-than-finite",
    ),
    # Polars considers NaN equal to itself, ArcticDB does not
    pytest.param(
        pl.DataFrame({"f": pl.Series([float("nan"), 0.0, 2.0], dtype=pl.Float64)}),
        lambda f: f["f"] == f["f"],
        marks=known_difference("NaN equality differs"),
        id="nan-equals-itself",
    ),
    # ArcticDB keeps the null row for != "a", Polars drops it
    pytest.param(
        pl.DataFrame({"text": pl.Series([None, "a", "b"], dtype=pl.String)}),
        lambda f: f["text"] != "a",
        marks=known_difference("String inequality includes null in ArcticDB"),
        id="string-inequality-with-null",
    ),
    # ArcticDB truncates float bases before applying the exponent
    pytest.param(
        pl.DataFrame({"f": pl.Series([2.5, -1.5, 0.5], dtype=pl.Float64)}),
        lambda f: f["f"] ** 2 > 2,
        marks=known_difference("Float base truncated with Python-int exponent"),
        id="float-power-with-python-int-exponent",
    ),
    # Polars wraps 255 + 1 to 0, ArcticDB widens the type and produces 256
    pytest.param(
        two_columns(pl.UInt8, [255, 1], pl.UInt8, [1, 2]),
        lambda f: f["a"] + f["b"] > 0,
        marks=known_difference("UInt8 addition wraps in Polars but widens in ArcticDB"),
        id="uint8-addition-overflow",
    ),
    # Polars wraps 0 - 1 to 255, ArcticDB widens the type and produces -1
    pytest.param(
        two_columns(pl.UInt8, [0, 5], pl.UInt8, [1, 2]),
        lambda f: f["a"] - f["b"] > 10,
        marks=known_difference("UInt8 subtraction wraps in Polars but produces -1 in ArcticDB"),
        id="uint8-subtraction-underflow",
    ),
    # Polars wraps 128 * 2 to 0, ArcticDB widens the type and produces 256
    pytest.param(
        two_columns(pl.UInt8, [128, 2], pl.UInt8, [2, 3]),
        lambda f: f["a"] * f["b"] > 0,
        marks=known_difference("UInt8 multiplication wraps in Polars but widens in ArcticDB"),
        id="uint8-multiplication-overflow",
    ),
    # Small unsigned values added to negative Int64 values give the same matches
    pytest.param(
        two_columns(pl.UInt8, [0, 5, 10], pl.Int64, [-1, -2, 3]),
        lambda f: f["a"] + f["b"] > 0,
        id="uint8-plus-int64-small",
    ),
    # Both ArcticDB and Polars wrap the UInt64 maximum plus 1 to 0
    pytest.param(
        two_columns(pl.UInt64, [2**64 - 1, 1], pl.UInt64, [1, 2]),
        lambda f: f["a"] + f["b"] > 0,
        id="uint64-addition-overflow",
    ),
    # Polars wraps 0 - 1 to the UInt64 maximum, ArcticDB widens the type and produces -1
    pytest.param(
        two_columns(pl.UInt64, [0, 5], pl.UInt64, [1, 2]),
        lambda f: f["a"] - f["b"] > 10,
        marks=known_difference("UInt64 subtraction wraps in Polars but produces -1 in ArcticDB"),
        id="uint64-subtraction-underflow",
    ),
    # Polars 1.35.2 rounds these large mixed-type integers before subtracting,
    # producing 0 instead of 1. With Polars 2.2.0, the filter results agree
    pytest.param(
        two_columns(pl.UInt64, [2**53 + 1, 5], pl.Int64, [2**53, 3]),
        lambda f: f["a"] - f["b"] > 0,
        marks=pytest.mark.xfail(
            condition=pl.__version__ == "1.35.2",
            strict=True,
            raises=AssertionError,
            reason="Polars 1.35.2 loses a unit in mixed UInt64/Int64 subtraction",
        ),
        id="uint64-minus-int64-above-float-exact-range",
    ),
]


@pytest.mark.parametrize(("data", "condition"), CASES)
def test_backend_filter_matches_polars(library_factory, data, condition):
    """Check which rows ArcticDB and Polars keeps independently of Polarctic."""
    lib = library_factory().library

    data = data.with_columns(pl.Series("row_id", range(data.height), dtype=pl.Int64))
    lib.write("data", data)

    # Calculate the expected matches using Polars
    expected = data.filter(condition(data)).select("row_id")

    # Execute the same condition directly in ArcticDB, without fallback
    query = QueryBuilder()
    query = query[condition(query)]
    backend = lib.read(
        "data",
        query_builder=query,
        output_format=OutputFormat.POLARS,
    ).data
    actual = backend.select("row_id")

    # Compare matching rows without depending on their output order
    assert_frame_equal(
        actual.sort("row_id"),
        expected.sort("row_id"),
    )
