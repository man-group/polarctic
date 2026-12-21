"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

# Check that supported filters produce the expected ArcticDB queries.
# Unsupported filters must raise NotImplementedError for Polars fallback.

import datetime as dt
import operator
from collections import Counter
from typing import Any

import numpy as np
import polars as pl
import pytest
from arcticdb import QueryBuilder
from arcticdb.version_store.processing import ExpressionNode
from polars.testing import assert_frame_equal
from polars_io_tools.io_sources.enum import OperatorType

from polarctic.polarctic import PolarsTreeToArcticDBTranslator
from polarctic.tree_translator import Converted

NUMERIC_SCHEMA = pl.Schema(
    {
        "a": pl.Int64(),
        "b": pl.Int64(),
        "col1": pl.Int64(),
        "col2": pl.Int64(),
    }
)


def make_query_builder() -> Any:
    return QueryBuilder()


# ---------- # Comparisons ----------


@pytest.mark.parametrize(
    "compare",
    [
        pytest.param(operator.eq, id="eq"),
        pytest.param(operator.ne, id="ne"),
        pytest.param(operator.gt, id="gt"),
        pytest.param(operator.ge, id="ge"),
        pytest.param(operator.lt, id="lt"),
        pytest.param(operator.le, id="le"),
    ],
)
@pytest.mark.parametrize("rhs_kind", ["scalar", "column"])
def test_comparison_translation(translator, compare, rhs_kind):
    """Check comparison translation against a scalar or another column."""
    query = QueryBuilder()
    expected = QueryBuilder()

    if rhs_kind == "scalar":
        # Compare column a with the number 2
        polars_rhs = 2
        arctic_rhs = np.int64(2)
    else:
        # Compare column a with column b
        polars_rhs = pl.col("b")
        arctic_rhs = expected["b"]

    # Apply the same comparison operator in both query languages
    expression = compare(pl.col("a"), polars_rhs)
    actual = translator.translate(expression, query, NUMERIC_SCHEMA)
    expected = expected[compare(expected["a"], arctic_rhs)]

    # Check just the constructed query, not stored-data execution
    assert actual == expected


# ---------- # Arithmetic ----------


def test_add(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of addition inside a Boolean filter, not creation of an output column."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") + pl.col("col2")) > 20, q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[(qe["col1"] + qe["col2"]) > np.int64(20)]
    assert q == qe


def test_subtract(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of subtraction inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") - pl.col("col2")) > 0, q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[(qe["col1"] - qe["col2"]) > 0]
    assert q == qe


def test_multiply(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of multiplication inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") * pl.col("col2")) > 20, q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[(qe["col1"] * qe["col2"]) > np.int64(20)]
    assert q == qe


def test_divide(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of division inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") / pl.col("col2")) > 2, q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[(qe["col1"] / qe["col2"]) > np.float64(2)]
    assert q == qe


def test_negation(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of numeric negation inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate(-pl.col("col1") < 0, q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[-qe["col1"] < 0]
    assert q == qe


def test_abs(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of absolute value inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").abs() > 2, q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[abs(qe["col1"]) > np.int64(2)]
    assert q == qe


def test_modulo(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that the current translator explicitly rejects remainder arithmetic."""
    q = make_query_builder()
    with pytest.raises(NotImplementedError):
        q = translator.translate(pl.col("col1") % pl.col("col2"), q, NUMERIC_SCHEMA)


# ---------- # Boolean operations ----------


def test_and(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that both Boolean AND spellings produce the same query."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") > 2) & (pl.col("col2") < 3), q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[(qe["col1"] > np.int64(2)) & (qe["col2"] < np.int64(3))]
    assert q == qe

    q2 = make_query_builder()
    q2 = translator.translate((pl.col("col1") > 2).and_(pl.col("col2") < 3), q2, NUMERIC_SCHEMA)
    assert q2 == qe


def test_or(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that both Boolean OR spellings produce the same query."""
    q = QueryBuilder()
    q = translator.translate((pl.col("col1") > 2) | (pl.col("col2") < 3), q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[(qe["col1"] > np.int64(2)) | (qe["col2"] < np.int64(3))]
    assert q == qe

    q2 = make_query_builder()
    q2 = translator.translate((pl.col("col1") > 2).or_(pl.col("col2") < 3), q2, NUMERIC_SCHEMA)
    assert q2 == qe


def test_not(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check construction of the ArcticDB equivalent of Polars Boolean negation."""
    q = QueryBuilder()
    q = translator.translate(~pl.col("col1"), q, pl.Schema({"col1": pl.Boolean()}))
    qe = make_query_builder()
    qe = qe[~qe["col1"]]
    assert q == qe


def test_bitwise_and_integer_is_refused(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Integer bitwise operations are refused, so that Polars filters them."""
    with pytest.raises(NotImplementedError):
        translator.translate((pl.col("col1") & 1) == 0, QueryBuilder(), NUMERIC_SCHEMA)


def test_bitwise_or_integer_is_refused(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Integer bitwise operations are refused, so that Polars filters them."""
    with pytest.raises(NotImplementedError):
        translator.translate((pl.col("col1") | 1) == 3, QueryBuilder(), NUMERIC_SCHEMA)


def test_bitwise_xor_integer_is_refused(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Integer bitwise operations are refused, so that Polars filters them."""
    with pytest.raises(NotImplementedError):
        translator.translate((pl.col("col1") ^ 1) == 3, QueryBuilder(), NUMERIC_SCHEMA)


# ---------- # Null checks ----------


def test_is_null(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check construction of a null check."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").is_null(), q, pl.Schema({"col1": pl.Int64}))
    qe = make_query_builder()
    qe = qe[qe["col1"].isnull()]
    assert q == qe


def test_is_not_null(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check construction of a negated null check."""
    q = make_query_builder()
    q = translator.translate(~pl.col("col1").is_null(), q, pl.Schema({"col1": pl.Int64}))
    qe = make_query_builder()
    qe = qe[~qe["col1"].isnull()]
    assert q == qe


# ---------- # Strings and membership ----------


def test_regex_match(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that a Polars string regex condition maps to ArcticDB regex matching."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").str.contains("e+"), q, pl.Schema({"col1": pl.String()}))
    qe = make_query_builder()
    qe = qe[qe["col1"].regex_match("e+")]
    assert q == qe


def test_isin(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check construction of an ArcticDB membership query."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").is_in([24, 42]), q, NUMERIC_SCHEMA)
    qe = make_query_builder()
    qe = qe[qe["col1"].isin(24, 42)]
    assert q == qe


# ---------- # Unsupported pushdown: ask Polars to do the work instead ----------


@pytest.mark.parametrize(
    ("expression", "schema", "reason"),
    [
        pytest.param(
            (pl.col("a") // 2) > 0, {"a": pl.Int64}, "Unsupported operator", id="floor-division"
        ),
        pytest.param(
            pl.col("a").is_null(), {"a": pl.Float64}, "Null checks on", id="float-null-check"
        ),
        pytest.param(
            pl.col("a").is_null(), {"a": pl.String}, "Null checks on", id="string-null-check"
        ),
        pytest.param(
            (pl.col("a") + 1).is_null(), {"a": pl.Int64}, "plain column", id="calculated-null-check"
        ),
        pytest.param(
            pl.col("a") != "x", {"a": pl.String}, "String inequality", id="string-not-equal"
        ),
        pytest.param(
            pl.col("a") ** 0.5 > 2, {"a": pl.Int64}, "integer power", id="fractional-power"
        ),
    ],
)
def test_unsafe_filters_raise_not_implemented(translator, expression, schema, reason):
    """Unsafe filters explicitly request fallback instead of building a wrong query."""
    # A correct final dataframe alone would not tell us whether translation was refused
    with pytest.raises(NotImplementedError, match=reason):
        translator.translate(expression, QueryBuilder(), pl.Schema(schema))


# ---------- # Integer powers and membership lists ----------


def test_integer_power_builds_expected_query(translator):
    """A fixed integer power is translated to ArcticDB rather than falling back."""
    query = QueryBuilder()
    expected = QueryBuilder()
    expected = expected[expected["a"] ** 2 > np.int64(3)]

    actual = translator.translate(pl.col("a") ** 2 > 3, query, pl.Schema({"a": pl.Int64}))

    assert actual == expected


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        pytest.param([], pl.Float64(), id="empty"),
        pytest.param([1.0, 2.5], pl.Float64(), id="floats"),
        pytest.param(['a"b', "x"], pl.String(), id="quoted-text"),
    ],
)
def test_membership_passes_list_to_querybuilder(translator, values, dtype):
    """Supported lists produce the same query as a direct QueryBuilder call."""
    expected = QueryBuilder()
    expected = expected[expected["a"].isin(values)]

    actual = translator.translate(
        pl.col("a").is_in(values),
        QueryBuilder(),
        pl.Schema({"a": dtype}),
    )

    assert actual == expected


def test_float32_membership_requests_polars_fallback(translator):
    """Float32 membership lists remain in Polars."""
    with pytest.raises(NotImplementedError, match="Float32 membership"):
        translator.translate(
            pl.col("f").is_in([0.1, 0.2]),
            QueryBuilder(),
            pl.Schema({"f": pl.Float32()}),
        )


# ---------- # Constant filters and errors ----------


def test_true_filter_keeps_existing_query(translator):
    """A constant True keeps the source query unchanged, including its existing filter."""
    query = QueryBuilder()
    query = query[query["a"] > 1]

    assert translator.translate(pl.lit(True), query, NUMERIC_SCHEMA) is query


def test_false_filter_requests_polars_fallback(translator):
    """A constant False must not accidentally return every source row."""
    with pytest.raises(NotImplementedError, match="Constant False"):
        translator.translate(pl.lit(False), QueryBuilder(), pl.Schema())


# ---------- # Type-carrying tree walk ----------


def test_boolean_expression_visits_each_node_once(translator, monkeypatch):
    """A long chain of ANDs does not repeatedly convert the same children."""
    visits = Counter()
    original_convert = translator._convert

    def record_visit(node):
        visits[id(node)] += 1
        return original_convert(node)

    monkeypatch.setattr(translator, "_convert", record_visit)

    # Consider a one-sided tree
    expression = pl.col("a") > 0
    for boundary in range(1, 30):
        expression = expression & (pl.col("a") > boundary)

    actual = translator.translate(expression, QueryBuilder(), pl.Schema({"a": pl.Int64}))

    assert actual != QueryBuilder()
    assert max(visits.values()) == 1


@pytest.mark.parametrize(
    ("dtype", "literal", "operation", "expected_dtype"),
    [
        pytest.param(
            pl.Int8(),
            pl.lit(1),
            OperatorType.PLUS,
            pl.Int8(),
            id="int8-plus-untyped-integer",
        ),
        pytest.param(
            pl.Float32(),
            pl.lit(0.5),
            OperatorType.MULTIPLY,
            pl.Float32(),
            id="float32-times-untyped-float",
        ),
        pytest.param(
            pl.Float32(),
            pl.lit(0.5, dtype=pl.Float64),
            OperatorType.MULTIPLY,
            pl.Float64(),
            id="float32-times-explicit-float64",
        ),
    ],
)
def test_result_dtype_preserves_literal_expression(
    translator,
    dtype,
    literal,
    operation,
    expected_dtype,
):
    """Keep Polars' distinction between untyped and explicitly typed literals."""
    column = Converted(ExpressionNode.column_ref("a"), dtype)
    series = pl.select(literal).to_series()
    scalar = Converted(
        series.item(),
        series.dtype,
        literal_expr=literal,
    )

    assert translator._result_dtype(operation, [column, scalar]) == expected_dtype


# ---------- # Timestamps and durations ----------


def test_aware_timestamp_is_passed_to_arcticdb(translator):
    """A timestamp with an offset becomes the same query as passing it directly to ArcticDB."""
    cutoff = dt.datetime(2020, 1, 2, 3, tzinfo=dt.timezone(dt.timedelta(hours=3)))
    expected = QueryBuilder()
    expected = expected[expected["ts"] > cutoff]

    actual = translator.translate(
        pl.col("ts") > cutoff, QueryBuilder(), pl.Schema({"ts": pl.Datetime("ns", "UTC")})
    )

    assert actual == expected


def test_duration_comparison_translates_and_executes(translator, lmdb_tiny_segment_source):
    """The translator passes a one-hour duration comparison to ArcticDB correctly."""
    lib = lmdb_tiny_segment_source.library
    start = dt.datetime(2020, 1, 1)
    data = pl.DataFrame(
        {
            "start": pl.Series([start] * 3, dtype=pl.Datetime("ns")),
            "end": pl.Series(
                [start + dt.timedelta(hours=hours) for hours in [0, 2, 4]], dtype=pl.Datetime("ns")
            ),
        }
    )
    lib.write("durations", data)
    expression = (pl.col("end") - pl.col("start")) > dt.timedelta(hours=1)
    expected = QueryBuilder()
    expected = expected[(expected["end"] - expected["start"]) > dt.timedelta(hours=1)]

    # Translate directly: a full Polars scan may introduce a separate unsupported cast
    actual_query = translator.translate(expression, QueryBuilder(), data.schema)
    assert actual_query == expected

    # Also check that ArcticDB can execute the constructed query
    actual = lib.read("durations", query_builder=actual_query).data
    assert_frame_equal(actual, data.filter(expression))
