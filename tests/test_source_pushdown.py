"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

"""Check how Polars operations combine with an ArcticDB lazy source that already has processing.

What is tested: scan_arcticdb(source), where `source` is an ArcticDB lazy read that already has
its own filter, projection (a new column), row range, aggregation or date range. Polars then asks
the scan to also apply a filter, a column select or a head. Each end-to-end test checks, in order:
  1. what ArcticDB was asked to run (the source's own steps first, then what Polars pushed down),
  2. what ArcticDB returned,
  3. how Polars processed that, and the final result.

How this differs from test_predicate_execution.py: that file scans a plain stored symbol and
checks how a Polars filter is translated and executed. Here the source already has processing,
so the question is order and split: Polars operations must come after the source's own steps,
and each is given to ArcticDB only when that still gives the right rows. Otherwise Polars does it.
"""

import datetime as dt

import pandas as pd
import polars as pl
import pytest
from arcticdb import OutputFormat, QueryBuilder
from arcticdb.version_store.library import ReadRequest
from polars.testing import assert_frame_equal

import polarctic.polarctic as pc
from tests.utils import backend_frame, observe_reads, override_batch_hint

# ---------- # Helpers ----------

def lazy_source(lib, query=None, **read_options):
    """A source for version 0 of "data", which has not read anything yet.

    query is the source's own processing, a QueryBuilder such as filter_and_projection_query().
    read_options are the source's row range or date range.
    """
    return lib.read(
        "data",
        as_of=0,
        lazy=True,
        output_format=OutputFormat.POLARS,
        query_builder=query,
        **read_options,
    )


def scan(source, polars_operation, batch_hint=None):
    """Scan the source, add a Polars operation, and collect the final result.

    Returns the final result, and the list of reads ArcticDB actually executed.
    Each read records what it was asked to run and the table it returned.
    """
    engine = "in-memory" if batch_hint is None else "streaming"

    # observe_reads() records every read sent to ArcticDB while the block runs
    with override_batch_hint(batch_hint), observe_reads() as reads:
        final_result = polars_operation(pc.scan_arcticdb(source)).collect(engine=engine)

    return final_result, reads


def check_one_read(
    final_result,
    reads,
    *,
    query,
    arcticdb_returns,
    polars_result,
    row_range=None,
    date_range=None,
    columns=None,
):
    """Check the work split for a scan where ArcticDB does everything in a single read.

    query, row_range, date_range, columns: what ArcticDB should be asked to run
    arcticdb_returns: the table ArcticDB should return, before Polars filtering
    polars_result: what Polars outputs (the final result)
    """
    # ArcticDB was read exactly once
    assert len(reads) == 1
    read = reads[0]

    # 1. What ArcticDB was asked to run (QueryBuilders compare by their steps, in order)
    assert read.kwargs["query_builder"] == query
    assert read.kwargs["row_range"] == row_range
    assert read.kwargs["date_range"] == date_range
    assert read.kwargs["columns"] == columns

    # 2. What ArcticDB returned
    assert_frame_equal(backend_frame(reads), arcticdb_returns)

    # 3. What the final output is, after Polars processing
    assert_frame_equal(final_result, polars_result)


# ---------- # The sources' own processing ----------
# Each is a fresh QueryBuilder, used both to build the source and to build the expected query

def filter_and_projection_query():
    """Keep the rows where a >= 1 (five rows), then add a column c = a + 1."""
    query = QueryBuilder()
    return query[query["a"] >= 1].apply("c", query["a"] + 1)


def after_filter_and_projection(frame):
    """The same filter and new column, done in Polars."""
    return frame.filter(pl.col("a") >= 1).with_columns(c=pl.col("a") + 1)


def projection_query():
    """Add a column c = a + 1 and keep every row."""
    query = QueryBuilder()
    return query.apply("c", query["a"] + 1)


def after_projection(frame):
    """The same new column, done in Polars."""
    return frame.with_columns(c=pl.col("a") + 1)


def filter_query():
    query = QueryBuilder()
    return query[query["a"] >= 1]


def aggregation_query():
    """One row per desk, with the sum of a."""
    return QueryBuilder().groupby("desk").agg({"a": "sum"})


def row_range_step_query():
    return QueryBuilder().row_range((1, 6))


# ---------- # Decisions: what ArcticDB is asked to run for each pushed Polars operation ----------
# These call the decision function directly, so no library or scan is needed.
# pc._translate_pushdown(read_request, columns, filter, head) takes:
#   read_request: the source's own request (its query, row range, date range, columns)
#   columns, filter, head: what Polars wants selected, filtered and limited (or None)
# It returns what ArcticDB should run, and what is left for Polars to do afterwards.


@pytest.mark.parametrize(
    ("row_range", "n_rows", "expected_row_range"),
    [
        ((1, 5), 3, (1, 4)),  # The first 3 rows of rows 1 to 5 are rows 1 to 4
        ((1, 5), 20, (1, 5)),  # The limit is larger than the range, so keep the whole range
    ],
)
def test_polars_head_shortens_row_range_when_source_projection_keeps_every_row(
    row_range, n_rows, expected_row_range
):
    read_request = ReadRequest(symbol="data", row_range=row_range, query_builder=projection_query())

    pushdown = pc._translate_pushdown(read_request, None, None, n_rows)

    # A projection keeps every row, so the first n rows are simply a shorter row range
    assert pushdown.row_range == expected_row_range

    # No head step is added: the source's projection is the only step
    assert pushdown.query_builder == projection_query()


@pytest.mark.parametrize(
    ("make_query", "row_range", "date_range"),
    [
        # A source filter removes rows, so the first 3 stored rows are not the first 3 results
        pytest.param(filter_query, None, None, id="source-filter"),
        # A negative range depends on the table's length, which is not known here
        pytest.param(QueryBuilder, (-4, None), None, id="source-row-range-from-end"),
        pytest.param(QueryBuilder, (None, -2), None, id="source-row-range-ends-before-end"),
        # ArcticDB rejects a date range together with a row range
        pytest.param(
            QueryBuilder,
            None,
            (pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-05")),
            id="source-date-range",
        ),
    ],
)
def test_polars_head_becomes_last_arcticdb_step_when_source_row_range_cannot_be_shortened(
    make_query, row_range, date_range
):
    read_request = ReadRequest(
        symbol="data", row_range=row_range, date_range=date_range, query_builder=make_query()
    )

    pushdown = pc._translate_pushdown(read_request, None, None, 3)

    # ArcticDB runs the source's own steps, then the head
    assert pushdown.query_builder == make_query().head(3)

    # The source's own row range is left unchanged
    assert pushdown.row_range == row_range


def test_pushed_head_comes_before_pushed_filter_after_source_aggregation():
    """Polars applies a limit before a filter that follows it, so ArcticDB must do the same."""
    read_request = ReadRequest(symbol="data", query_builder=aggregation_query())

    # Polars pushes down both a filter (a > 1) and a head (2 rows)
    pushdown = pc._translate_pushdown(read_request, None, pl.col("a") > 1, 2)

    # ArcticDB runs the source's steps, then head, then filter
    expected_query = aggregation_query().head(2)
    expected_query = expected_query[expected_query["a"] > 1]
    assert pushdown.query_builder == expected_query

    # ArcticDB runs the filter, so nothing is left for Polars
    assert pushdown.fallback_predicate is None


@pytest.mark.parametrize(
    ("make_query", "arcticdb_selects_columns"),
    [
        pytest.param(row_range_step_query, True, id="source-row-range-step"),
        pytest.param(aggregation_query, False, id="source-aggregation"),
    ],
)
def test_polars_column_select_goes_to_arcticdb_except_after_source_aggregation(
    make_query, arcticdb_selects_columns
):
    """ArcticDB rejects a column list after an aggregation, so Polars selects the columns."""
    # The source itself asks for the columns a, b and desk
    read_request = ReadRequest(
        symbol="data", columns=["a", "b", "desk"], query_builder=make_query()
    )

    # Polars wants only column b
    pushdown = pc._translate_pushdown(read_request, ["b"], None, None)

    if arcticdb_selects_columns:
        # ArcticDB returns only column b, and Polars has no selection left to do
        assert pushdown.columns == ["b"]
        assert pushdown.fallback_columns is None
    else:
        # ArcticDB keeps the source's own columns, and Polars selects b afterwards
        assert pushdown.columns == ["a", "b", "desk"]
        assert pushdown.fallback_columns == ["b"]


# ---------- # Source with a filter and a projection (no row range) ----------
# The source's own result has 5 rows (a = 1..5) and a new column c = a + 1.


def test_polars_filter_on_projected_column_runs_in_arcticdb_after_source_steps(
    lmdb_tiny_segment_source, sample_data
):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # c exists only because of the source's projection
    final_result, reads = scan(
        lazy_source(lib, filter_and_projection_query()),
        lambda query: query.filter(pl.col("c") >= 4),
    )

    # ArcticDB runs the source's steps and then the filter. Its table is the final result
    expected_query = filter_and_projection_query()
    expected_query = expected_query[expected_query["c"] >= 4]
    expected = after_filter_and_projection(sample_data).filter(pl.col("c") >= 4)
    check_one_read(
        final_result, reads, query=expected_query, arcticdb_returns=expected, polars_result=expected
    )


def test_polars_column_select_of_projected_column_runs_in_arcticdb_after_source_steps(
    lmdb_tiny_segment_source, sample_data
):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    final_result, reads = scan(
        lazy_source(lib, filter_and_projection_query()), lambda query: query.select("b", "c")
    )

    # ArcticDB runs the source's steps and returns only b and c
    expected = after_filter_and_projection(sample_data).select("b", "c")
    check_one_read(
        final_result,
        reads,
        query=filter_and_projection_query(),
        columns=["b", "c"],
        arcticdb_returns=expected,
        polars_result=expected,
    )


def test_polars_head_runs_in_arcticdb_after_source_filter_and_projection(
    lmdb_tiny_segment_source, sample_data
):
    """The limit counts rows left after the source's filter, not the stored rows."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    final_result, reads = scan(
        lazy_source(lib, filter_and_projection_query()), lambda query: query.head(2)
    )

    # ArcticDB runs the source's steps and then a head step
    expected = after_filter_and_projection(sample_data).head(2)
    check_one_read(
        final_result,
        reads,
        query=filter_and_projection_query().head(2),
        arcticdb_returns=expected,
        polars_result=expected,
    )


def test_arcticdb_runs_head_after_source_steps_then_polars_filters(
    lmdb_tiny_segment_source, sample_data
):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # In Polars, head(4) comes first and the filter only sees those four rows
    final_result, reads = scan(
        lazy_source(lib, filter_and_projection_query()),
        lambda query: query.head(4).filter(pl.col("c") >= 4),
    )

    # ArcticDB returns the first four rows, and Polars filters them afterwards
    first_four_rows = after_filter_and_projection(sample_data).head(4)
    check_one_read(
        final_result,
        reads,
        query=filter_and_projection_query().head(4),
        arcticdb_returns=first_four_rows,
        polars_result=first_four_rows.filter(pl.col("c") >= 4),
    )


def test_filter_arcticdb_cannot_translate_is_run_by_polars_after_source_steps(
    lmdb_tiny_segment_source, sample_data, monkeypatch
):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # Make the translation of a Polars filter into an ArcticDB filter always fail.
    # This forces the "fallback": Polars applies the filter itself
    def refuse_translation(expr, query_builder):
        raise NotImplementedError("forced fallback")

    monkeypatch.setattr(pc._TRANSLATOR, "translate", refuse_translation)

    final_result, reads = scan(
        lazy_source(lib, filter_and_projection_query()),
        lambda query: query.filter(pl.col("c") >= 4),
    )

    # ArcticDB runs only the source's own steps and returns the source's whole result.
    # Polars then applies the filter itself
    source_result = after_filter_and_projection(sample_data)
    check_one_read(
        final_result,
        reads,
        query=filter_and_projection_query(),
        arcticdb_returns=source_result,
        polars_result=source_result.filter(pl.col("c") >= 4),
    )


# ---------- # Source with a projection only (it keeps every row) ----------
# Because every row is kept, a head can be turned into a shorter row range.


def test_polars_head_becomes_row_range_in_arcticdb_after_source_projection(
    lmdb_tiny_segment_source, sample_data
):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    final_result, reads = scan(lazy_source(lib, projection_query()), lambda query: query.head(2))

    # ArcticDB reads only rows 0 to 2 (no head step), and returns exactly two rows
    expected = after_projection(sample_data).head(2)
    check_one_read(
        final_result,
        reads,
        query=projection_query(),
        row_range=(0, 2),
        arcticdb_returns=expected,
        polars_result=expected,
    )


def test_polars_head_shortens_source_row_range_after_source_projection(
    lmdb_tiny_segment_source, sample_data
):
    """The source reads rows 1 to 6, so the first two of them are rows 1 and 2."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    final_result, reads = scan(
        lazy_source(lib, projection_query(), row_range=(1, 7)), lambda query: query.head(2)
    )

    # ArcticDB reads only rows 1 and 2
    expected = after_projection(sample_data).slice(1, 6).head(2)
    check_one_read(
        final_result,
        reads,
        query=projection_query(),
        row_range=(1, 3),
        arcticdb_returns=expected,
        polars_result=expected,
    )


# ---------- # Source with a row range, and no other processing ----------

def test_polars_head_shortens_source_row_range(lmdb_tiny_segment_source, sample_data):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # The source reads rows 1 to 6 (five rows)
    final_result, reads = scan(lazy_source(lib, row_range=(1, 6)), lambda query: query.head(2))

    # The first two rows of that range are rows 1 and 2, so ArcticDB reads only those
    expected = sample_data.slice(1, 5).head(2)
    check_one_read(
        final_result,
        reads,
        query=QueryBuilder(),
        row_range=(1, 3),
        arcticdb_returns=expected,
        polars_result=expected,
    )


def test_polars_head_runs_as_arcticdb_step_when_source_row_range_counts_from_end(
    lmdb_tiny_segment_source, sample_data
):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # The source reads the last five rows. (-5, None) counts from the end of the table
    final_result, reads = scan(lazy_source(lib, row_range=(-5, None)), lambda query: query.head(2))

    # The range cannot be shortened without knowing the table's length,
    # so ArcticDB keeps the source's range and runs head as a query step
    expected = sample_data.tail(5).head(2)
    check_one_read(
        final_result,
        reads,
        query=QueryBuilder().head(2),
        row_range=(-5, None),
        arcticdb_returns=expected,
        polars_result=expected,
    )


# ---------- # Aggregation and date range ----------

def test_polars_filter_runs_in_arcticdb_after_source_aggregation_then_polars_selects(
    lmdb_tiny_segment_source, sample_data
):
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # Polars filters the sums, keeps only column a and sorts it
    final_result, reads = scan(
        lazy_source(lib, aggregation_query()),
        lambda query: query.filter(pl.col("a") > 1).select("a").sort("a"),
    )

    # The sum of a for each desk, above 1
    summed = sample_data.group_by("desk").agg(pl.col("a").sum()).filter(pl.col("a") > 1)

    assert len(reads) == 1

    # ArcticDB runs the aggregation and then the filter.
    # It gets no column list, because it does not accept one after an aggregation
    expected_query = aggregation_query()
    expected_query = expected_query[expected_query["a"] > 1]
    assert reads[0].kwargs["query_builder"] == expected_query
    assert reads[0].kwargs["columns"] is None

    # ArcticDB does not order its groups, so order both tables before comparing
    assert_frame_equal(backend_frame(reads).sort("desk"), summed.sort("desk"))

    # Polars selected a and sorted it
    assert_frame_equal(final_result, summed.select("a").sort("a"))


def test_polars_filter_after_source_date_range_is_one_read_when_streaming(
    lmdb_tiny_segment_source, sample_data
):
    """ArcticDB rejects a date range with a row range, so the source is not split by rows."""
    # This test needs ts as the table's index, so it writes its own table
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data, index_column=True)

    # The source reads the rows dated January 3 to January 6
    start, end = dt.datetime(2020, 1, 3), dt.datetime(2020, 1, 6)

    # batch_hint=2 makes Polars stream the scan. A plain table would be read in several
    # row-range reads. A table with a date range must still be read once
    final_result, reads = scan(
        lazy_source(lib, date_range=(start, end)),
        lambda query: query.filter(pl.col("a") >= 2),
        batch_hint=2,
    )

    expected_query = QueryBuilder()
    expected_query = expected_query[expected_query["a"] >= 2]
    expected = sample_data.filter(pl.col("ts").is_between(start, end)).filter(pl.col("a") >= 2)
    check_one_read(
        final_result,
        reads,
        query=expected_query,
        date_range=(start, end),
        arcticdb_returns=expected,
        polars_result=expected,
    )