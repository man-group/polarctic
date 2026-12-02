"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

"""Check translation of Polars filter expressions into ArcticDB queries and handling of unsupported expressions."""

from typing import Any

import polars as pl
import pytest
from arcticdb import QueryBuilder

from polarctic.polarctic import PolarsTreeToArcticDBTranslator
import operator


def make_query_builder() -> Any:
    return QueryBuilder()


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
        arctic_rhs = 2
    else:
        # Compare column a with column b
        polars_rhs = pl.col("b")
        arctic_rhs = expected["b"]

    # Apply the same comparison operator in both query languages
    expression = compare(pl.col("a"), polars_rhs)
    actual = translator.translate(expression, query)
    expected = expected[compare(expected["a"], arctic_rhs)]

    # Check just the constructed query, not stored-data execution
    assert actual == expected


def test_add(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of addition inside a Boolean filter, not creation of an output column."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") + pl.col("col2")) > 20, q)
    qe = make_query_builder()
    qe = qe[(qe["col1"] + qe["col2"]) > 20]
    assert q == qe


def test_subtract(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of subtraction inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") - pl.col("col2")) > 0, q)
    qe = make_query_builder()
    qe = qe[(qe["col1"] - qe["col2"]) > 0]
    assert q == qe


def test_multiply(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of multiplication inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") * pl.col("col2")) > 20, q)
    qe = make_query_builder()
    qe = qe[(qe["col1"] * qe["col2"]) > 20]
    assert q == qe


def test_divide(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of division inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") / pl.col("col2")) > 2, q)
    qe = make_query_builder()
    qe = qe[(qe["col1"] / qe["col2"]) > 2]
    assert q == qe


def test_modulo(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that the current translator explicitly rejects remainder arithmetic."""
    q = make_query_builder()
    with pytest.raises(NotImplementedError):
        q = translator.translate(pl.col("col1") % pl.col("col2"), q)


def test_negation(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of numeric negation inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate(-pl.col("col1") < 0, q)
    qe = make_query_builder()
    qe = qe[-qe["col1"] < 0]
    assert q == qe


def test_and(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that operator and method spellings of Boolean AND construct the same ArcticDB filter."""
    q = make_query_builder()
    q = translator.translate((pl.col("col1") > 2) & (pl.col("col2") < 3), q)
    qe = make_query_builder()
    qe = qe[(qe["col1"] > 2) & (qe["col2"] < 3)]
    assert q == qe

    q2 = make_query_builder()
    q2 = translator.translate((pl.col("col1") > 2).and_(pl.col("col2") < 3), q2)
    assert q2 == qe


def test_bitwise_and_integer_is_refused(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Integer bitwise operations are refused, so that Polars filters them."""
    with pytest.raises(NotImplementedError):
        translator.translate((pl.col("col1") & 1) == 0, QueryBuilder())


def test_or(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that operator and method spellings of Boolean OR construct the same ArcticDB filter."""
    q = QueryBuilder()
    q = translator.translate((pl.col("col1") > 2) | (pl.col("col2") < 3), q)
    qe = make_query_builder()
    qe = qe[(qe["col1"] > 2) | (qe["col2"] < 3)]
    assert q == qe

    q2 = make_query_builder()
    q2 = translator.translate((pl.col("col1") > 2).or_(pl.col("col2") < 3), q2)
    assert q2 == qe


def test_bitwise_or_integer_is_refused(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Integer bitwise operations are refused, so that Polars filters them."""
    with pytest.raises(NotImplementedError):
        translator.translate((pl.col("col1") | 1) == 3, QueryBuilder())


def test_bitwise_xor_integer_is_refused(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Integer bitwise operations are refused, so that Polars filters them."""
    with pytest.raises(NotImplementedError):
        translator.translate((pl.col("col1") ^ 1) == 3, QueryBuilder())


def test_not(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check construction of the ArcticDB equivalent of Polars Boolean negation."""
    q = QueryBuilder()
    q = translator.translate(~pl.col("col1"), q)
    qe = make_query_builder()
    qe = qe[~qe["col1"]]
    assert q == qe


def test_abs(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check translation of absolute value inside a Boolean filter."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").abs() > 2, q)
    qe = make_query_builder()
    qe = qe[abs(qe["col1"]) > 2]
    assert q == qe


def test_is_null(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that a Polars null check constructs the equivalent ArcticDB null-check expression."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").is_null(), q)
    qe = make_query_builder()
    qe = qe[qe["col1"].isnull()]
    assert q == qe


def test_is_not_null(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check construction of a negated null check; actual missing-value behaviour is tested separately."""
    q = make_query_builder()
    q = translator.translate(~pl.col("col1").is_null(), q)
    qe = make_query_builder()
    qe = qe[~qe["col1"].isnull()]
    assert q == qe


def test_regex_match(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that a Polars string regex condition maps to ArcticDB regex matching."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").str.contains("e+"), q)
    qe = make_query_builder()
    qe = qe[qe["col1"].regex_match("e+")]
    assert q == qe


def test_isin(translator: PolarsTreeToArcticDBTranslator) -> None:
    """Check that a Polars membership condition constructs the expected ArcticDB membership query."""
    q = make_query_builder()
    q = translator.translate(pl.col("col1").is_in([24, 42]), q)
    qe = make_query_builder()
    qe = qe[qe["col1"].isin(24, 42)]
    assert q == qe
    