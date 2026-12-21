"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

# Compare backend numerical semantics between ArcticDB and Polars

import operator
import os

import numpy as np
import polars as pl
import pytest
from arcticdb import Arctic, OutputFormat, QueryBuilder
from hypothesis import assume, given, note, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

# Each type pair is a separate test so one failure cannot stop other pairs
NUMERIC_TYPES = [
    ("int8", pl.Int8),
    ("uint8", pl.UInt8),
    ("int16", pl.Int16),
    ("uint16", pl.UInt16),
    ("int32", pl.Int32),
    ("uint32", pl.UInt32),
    ("int64", pl.Int64),
    ("uint64", pl.UInt64),
    ("float32", pl.Float32),
    ("float64", pl.Float64),
]
TYPE_PAIRS = [(left, right) for left in NUMERIC_TYPES for right in NUMERIC_TYPES]
NARROW_TYPES = NUMERIC_TYPES[:6]
FLOAT_TYPES = NUMERIC_TYPES[-2:]

BINARY = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}
COMPARE = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}

# Discovery includes known mismatches and unsupported backend operations.
# Keep it opt-in rather than marking every possible failure as expected.
DISCOVERY = pytest.mark.skipif(
    os.environ.get("POLARCTIC_DISCOVER_NUMERIC_DIFFERENCES") != "1",
    reason="Set POLARCTIC_DISCOVER_NUMERIC_DIFFERENCES=1 to explore backend differences",
)


def numeric_values(dtype_name):
    """Include full-range values and make numerical boundaries frequent."""
    dtype = np.dtype(dtype_name)
    if dtype.kind in ("i", "u"):
        limits = np.iinfo(dtype)
        minimum, maximum = int(limits.min), int(limits.max)
        boundaries = {minimum, minimum + 1, maximum - 1, maximum, -1, 0, 1}
        # Values around 2**53 expose precision loss when integers become Float64
        boundaries.update([2**53 - 1, 2**53, 2**53 + 1])
        boundaries = sorted(value for value in boundaries if minimum <= value <= maximum)
        return st.one_of(st.sampled_from(boundaries), st.integers(minimum, maximum))

    width = dtype.itemsize * 8
    limits = np.finfo(dtype)
    boundaries = [
        -float("inf"),
        -float(limits.max),
        -1.0,
        -0.1,
        -0.0,
        0.0,
        0.1,
        0.2,
        0.5,
        1.0,
        float(limits.tiny),
        float(limits.max),
        float("inf"),
        float("nan"),
    ]
    return st.one_of(
        st.sampled_from(boundaries),
        st.floats(width=width, allow_nan=True, allow_infinity=True),
    )


@st.composite
def numeric_frame(draw, left_type, right_type, controls=False):
    """Preserve numeric types, NaN and null independently of generated values."""
    left_name, left_dtype = left_type
    right_name, right_dtype = right_type
    if controls:
        # These bounds fit one add/subtract/multiply operation in every tested dtype.
        # Unsigned subtraction is excluded separately because it can underflow
        left_values = st.integers(0 if left_name.startswith("uint") else -5, 5)
        right_values = st.integers(0 if right_name.startswith("uint") else -5, 5)
    else:
        left_values = st.one_of(st.none(), numeric_values(left_name))
        right_values = st.one_of(st.none(), numeric_values(right_name))

    rows = draw(st.lists(st.tuples(left_values, right_values), min_size=1, max_size=8))
    # Direct Polars construction preserves NaN instead of converting it to null
    return pl.DataFrame(
        {
            "row_id": pl.Series(range(len(rows)), dtype=pl.Int64),
            "a": pl.Series([row[0] for row in rows], dtype=left_dtype),
            "b": pl.Series([row[1] for row in rows], dtype=right_dtype),
        }
    )


def build_expression(tree, frame):
    """Build one shared expression description in either engine."""
    if isinstance(tree, str):
        return frame[tree]
    kind = tree[0]
    if kind == "literal":
        return tree[1]
    operand = build_expression(tree[1], frame)
    if kind == "negate":
        return -operand
    if kind == "abs":
        return abs(operand)
    if kind == "power":
        return operand ** tree[2]
    return BINARY[kind](operand, build_expression(tree[2], frame))


def expression_trees():
    """Generate nested calculations, keeping every subtree column-dependent."""
    # Literals appear only beside a column-dependent expression. Pure Python
    # arithmetic would otherwise run before ArcticDB or Polars see the expression
    literals = st.one_of(
        st.integers(-(2**63), 2**63 - 1),
        st.floats(width=64, allow_nan=True, allow_infinity=True),
    ).map(lambda value: ("literal", value))
    return st.recursive(
        st.sampled_from(["a", "b"]),
        lambda children: st.one_of(
            st.tuples(st.sampled_from(list(BINARY)), children, children),
            st.tuples(st.sampled_from(list(BINARY)), children, literals),
            st.tuples(st.sampled_from(["negate", "abs"]), children),
            st.tuples(st.just("power"), children, st.integers(0, 3)),
        ),
        max_leaves=5,
    )


def check_backend_filter(data, condition, discovery=False):
    """Compare selected rows and check that storage did not change the input."""
    note(f"Input schema: {data.schema}")
    note(f"Input data: {data.to_dict(as_series=False)}")
    try:
        expected = data.filter(condition(data)).select("row_id")
    except (
        pl.exceptions.InvalidOperationError,
        pl.exceptions.ComputeError,
        OverflowError,
        ZeroDivisionError,
    ):
        if not discovery:
            raise

        # Without a Polars result, there is nothing to compare against
        assume(False)

    ac = Arctic("mem://")
    lib = ac.create_library("numeric_properties")
    try:
        lib.write("data", data)
        round_trip = lib.read("data", output_format=OutputFormat.POLARS).data
        assert_frame_equal(round_trip, data)

        query = QueryBuilder()
        query = query[condition(query)]
        actual = lib.read(
            "data", query_builder=query, output_format=OutputFormat.POLARS
        ).data.select("row_id")
        assert_frame_equal(actual.sort("row_id"), expected.sort("row_id"))
    finally:
        ac.delete_library("numeric_properties")


# 1. Controls: ordinary arithmetic must agree without known overflow cases
@pytest.mark.parametrize("numeric_type", NUMERIC_TYPES, ids=[name for name, _ in NUMERIC_TYPES])
@settings(max_examples=50, deadline=None)
@given(generated=st.data())
def test_bounded_numeric_filter_matches_polars(numeric_type, generated):
    data = generated.draw(numeric_frame(numeric_type, numeric_type, controls=True))
    operations = (
        ["add", "multiply"]
        if numeric_type[0].startswith("uint")
        else ["add", "subtract", "multiply"]
    )
    operation = generated.draw(st.sampled_from(operations), label="operation")
    comparison = generated.draw(st.sampled_from(list(COMPARE)), label="comparison")
    check_backend_filter(
        data,
        lambda frame: COMPARE[comparison](BINARY[operation](frame["a"], frame["b"]), frame["a"]),
    )


# 2. Known difference: each narrow dtype gets its own expected-failure test
@pytest.mark.parametrize("numeric_type", NARROW_TYPES, ids=[name for name, _ in NARROW_TYPES])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Narrow integer addition wraps in Polars but widens in ArcticDB",
)
@settings(max_examples=30, deadline=None)
@given(generated=st.data())
def test_narrow_addition_overflow_matches_polars(numeric_type, generated):
    name, dtype = numeric_type
    maximum = int(np.iinfo(name).max)
    a = generated.draw(st.integers(1, maximum), label="a")
    # This lower bound guarantees overflow instead of discarding ordinary sums
    b = generated.draw(st.integers(maximum - a + 1, maximum), label="b")
    data = pl.DataFrame(
        {"row_id": [0], "a": pl.Series([a], dtype=dtype), "b": pl.Series([b], dtype=dtype)}
    )
    check_backend_filter(data, lambda frame: frame["a"] + frame["b"] > maximum)


# 3. Discovery: all ordered type pairs, including signed/unsigned and floats
@DISCOVERY
@pytest.mark.parametrize(
    ("left_type", "right_type"),
    TYPE_PAIRS,
    ids=[f"{left[0]}-{right[0]}" for left, right in TYPE_PAIRS],
)
@pytest.mark.parametrize("operation", list(BINARY))
@settings(max_examples=30, deadline=None)
@given(generated=st.data())
def test_discover_binary_arithmetic(left_type, right_type, operation, generated):
    data = generated.draw(numeric_frame(left_type, right_type), label="dataframe")
    comparison = generated.draw(st.sampled_from(list(COMPARE)), label="comparison")
    check_backend_filter(
        data,
        lambda frame: COMPARE[comparison](BINARY[operation](frame["a"], frame["b"]), frame["a"]),
        discovery=True,
    )


@DISCOVERY
@pytest.mark.parametrize(
    ("left_type", "right_type"),
    TYPE_PAIRS,
    ids=[f"{left[0]}-{right[0]}" for left, right in TYPE_PAIRS],
)
@settings(max_examples=30, deadline=None)
@given(generated=st.data())
def test_discover_column_comparisons(left_type, right_type, generated):
    data = generated.draw(numeric_frame(left_type, right_type), label="dataframe")
    comparison = generated.draw(st.sampled_from(list(COMPARE)), label="comparison")
    check_backend_filter(
        data, lambda frame: COMPARE[comparison](frame["a"], frame["b"]), discovery=True
    )


# 4. Discovery: Python and numpy literals use different QueryBuilder paths
@DISCOVERY
@pytest.mark.parametrize("numeric_type", NUMERIC_TYPES, ids=[name for name, _ in NUMERIC_TYPES])
@pytest.mark.parametrize(
    "literal_kind", ["python-int", "python-float", "numpy-float32", "numpy-float64"]
)
@settings(max_examples=30, deadline=None)
@given(generated=st.data())
def test_discover_scalar_comparisons(numeric_type, literal_kind, generated):
    data = generated.draw(numeric_frame(numeric_type, numeric_type), label="dataframe")
    if literal_kind == "python-int":
        value = generated.draw(st.integers(-(2**63), 2**64 - 1), label="literal")
    else:
        width = 32 if literal_kind == "numpy-float32" else 64
        value = generated.draw(
            st.one_of(
                st.sampled_from([0.1, 0.2, 0.5]),
                st.floats(width=width, allow_nan=True, allow_infinity=True),
            ),
            label="literal",
        )
        if literal_kind.startswith("numpy"):
            value = np.float32(value) if width == 32 else np.float64(value)
    comparison = generated.draw(st.sampled_from(list(COMPARE)), label="comparison")
    check_backend_filter(data, lambda frame: COMPARE[comparison](frame["a"], value), discovery=True)


# 5. Discovery: unary operations and powers are separate from binary arithmetic
@DISCOVERY
@pytest.mark.parametrize("numeric_type", NUMERIC_TYPES, ids=[name for name, _ in NUMERIC_TYPES])
@pytest.mark.parametrize("operation", ["negate", "abs", "power"])
@settings(max_examples=30, deadline=None)
@given(generated=st.data())
def test_discover_unary_arithmetic(numeric_type, operation, generated):
    if operation == "negate" and numeric_type[0].startswith("uint"):
        pytest.skip("Polars does not support unsigned negation")
    data = generated.draw(numeric_frame(numeric_type, numeric_type), label="dataframe")
    exponent = generated.draw(st.integers(0, 3), label="exponent")
    tree = (operation, "a", exponent) if operation == "power" else (operation, "a")
    comparison = generated.draw(st.sampled_from(list(COMPARE)), label="comparison")
    check_backend_filter(
        data,
        lambda frame: COMPARE[comparison](build_expression(tree, frame), frame["b"]),
        discovery=True,
    )


# 6. Discovery: NaN, infinity and null can affect predicates without arithmetic
@DISCOVERY
@pytest.mark.parametrize("numeric_type", FLOAT_TYPES, ids=[name for name, _ in FLOAT_TYPES])
@pytest.mark.parametrize("predicate", ["self-equality", "is-null", "is-not-null", "membership"])
@settings(max_examples=30, deadline=None)
@given(generated=st.data())
def test_discover_float_special_values(numeric_type, predicate, generated):
    data = generated.draw(numeric_frame(numeric_type, numeric_type), label="dataframe")

    def condition(frame):
        if predicate == "self-equality":
            return frame["a"] == frame["a"]
        if predicate == "membership":
            return (
                frame["a"].is_in([0.1, float("inf")])
                if isinstance(frame, pl.DataFrame)
                else (frame["a"].isin([0.1, float("inf")]))
            )
        if isinstance(frame, pl.DataFrame):
            return frame["a"].is_null() if predicate == "is-null" else frame["a"].is_not_null()
        return frame["a"].isnull() if predicate == "is-null" else frame["a"].notnull()

    check_backend_filter(data, condition, discovery=True)


# 7. Discovery: nested expressions can expose differences in intermediate types
@DISCOVERY
@pytest.mark.parametrize(
    ("left_type", "right_type"),
    TYPE_PAIRS,
    ids=[f"{left[0]}-{right[0]}" for left, right in TYPE_PAIRS],
)
@settings(max_examples=30, deadline=None)
@given(generated=st.data())
def test_discover_expression_trees(left_type, right_type, generated):
    data = generated.draw(numeric_frame(left_type, right_type), label="dataframe")
    left = generated.draw(expression_trees(), label="left_expression")
    right = generated.draw(expression_trees(), label="right_expression")
    comparison = generated.draw(st.sampled_from(list(COMPARE)), label="comparison")
    check_backend_filter(
        data,
        lambda frame: COMPARE[comparison](
            build_expression(left, frame), build_expression(right, frame)
        ),
        discovery=True,
    )
