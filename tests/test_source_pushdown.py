"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source
License, use of this software will be governed by the Apache License, version 2.0.
"""

"""Check how Polars operations combine with an ArcticDB lazy source that already has processing.

Test scan_arcticdb(source), where `source` is an ArcticDB lazy read that already has its own filter,
projection, row range, aggregation or date range. Polars then requests the scan to also apply a filter,
a column select or a head. Each end-to-end test checks, in order:
  1. what ArcticDB was asked to run (the source's own steps first, then what Polars pushed down),
  2. what ArcticDB returned,
  3. how Polars processed that, and the final result.

This test file differs from test_predicate_execution.py, which scans a plain stored symbol and
checks how a Polars filter is translated and executed. Here the source already has processing,
so the order and split are tested: Polars operations must come after the source's own steps,
and each is given to ArcticDB only when that still gives the right rows. Otherwise Polars applies it.
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest
from arcticdb import OutputFormat, QueryBuilder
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
    """Check the connector's request, the backend result and the final result.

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

    # 2. This boundary result shows which work was done before Polars received the rows.
    # Correct final rows alone would not prove that the connector pushed work down.
    assert_frame_equal(backend_frame(reads), arcticdb_returns)

    # 3. What the final output is, after Polars processing
    assert_frame_equal(final_result, polars_result)


# ---------- # The sources' own processing ----------
# Build expected requests independently of the connector; never call ArcticDB directly to test them.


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


def aggregation_query():
    """One row per desk, with the sum of a."""
    return QueryBuilder().groupby("desk").agg({"a": "sum"})


# ---------- # Source with a filter and a projection (no row range) ----------


def test_polars_filter_on_projected_column_runs_in_arcticdb_after_source_steps(
    lmdb_tiny_segment_source, sample_data
):
    """The connector adds the Polars filter after the source filter and new-column calculation."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # c exists only because of the source's projection
    final_result, reads = scan(
        lazy_source(lib, filter_and_projection_query()),
        lambda query: query.filter(pl.col("c") >= 4),
    )

    # ArcticDB runs the source's steps and then the filter. Its table is the final result
    expected_query = filter_and_projection_query()
    expected_query = expected_query[expected_query["c"] >= np.int64(4)]
    expected = after_filter_and_projection(sample_data).filter(pl.col("c") >= 4)
    check_one_read(
        final_result, reads, query=expected_query, arcticdb_returns=expected, polars_result=expected
    )


def test_polars_column_select_of_projected_column_runs_in_arcticdb_after_source_steps(
    lmdb_tiny_segment_source, sample_data
):
    """The connector asks ArcticDB to return selected columns, including one created by the source."""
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
    """The connector limits the processed source result, not the original stored rows."""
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


def test_connector_preserves_head_before_filter_after_source_processing(
    lmdb_tiny_segment_source, sample_data
):
    """Keep head before filter, regardless of which operations Polars pushes into ArcticDB."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # The source already filters rows and creates column c.
    # We then ask Polars to take the first four source results and filter those four
    final_result, reads = scan(
        lazy_source(lib, filter_and_projection_query()),
        lambda query: query.head(4).filter(pl.col("c") >= 4),
    )

    first_four_rows = after_filter_and_projection(sample_data).head(4)
    expected_final = first_four_rows.filter(pl.col("c") >= 4)

    # Valid split 1: ArcticDB runs the source processing and head.
    # It returns four rows which Polars filters afterwards
    head_query = filter_and_projection_query().head(4)

    # Valid split 2: ArcticDB also runs the filter, but only AFTER head.
    # It returns the final filtered result, leaving nothing for Polars to do
    head_then_filter_query = filter_and_projection_query().head(4)
    head_then_filter_query = head_then_filter_query[
        head_then_filter_query["c"] >= np.int64(4)
    ]

    assert len(reads) == 1
    actual_query = reads[0].kwargs["query_builder"]

    # Different Polars versions choose different valid splits.
    # Both must preserve the source processing and keep head before the filter
    assert actual_query == head_query or actual_query == head_then_filter_query
    expected_backend = first_four_rows if actual_query == head_query else expected_final

    check_one_read(
        final_result,
        reads,
        query=head_query if actual_query == head_query else head_then_filter_query,
        arcticdb_returns=expected_backend,
        polars_result=expected_final,
    )


def test_filter_arcticdb_cannot_translate_is_run_by_polars_after_source_steps(
    lmdb_tiny_segment_source, sample_data, monkeypatch
):
    """When translation fails, ArcticDB runs the source processing and Polars applies the filter."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # Make the translation of a Polars filter into an ArcticDB filter always fail.
    # This forces the "fallback": Polars applies the filter itself
    def refuse_translation(expr, query_builder, schema):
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


def test_polars_head_becomes_row_range_in_arcticdb_after_source_projection(
    lmdb_tiny_segment_source, sample_data
):
    """The connector uses a row range for the Polars limit while keeping the source calculation."""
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
    """The connector shortens the existing source range for the Polars limit and keeps its calculation."""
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


def test_connector_pushes_polars_filter_after_existing_source_projection(
    lmdb_tiny_segment_source, sample_data
):
    """The connector pushes a filter on the new column after the source creates that column."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # The source creates c. Only after that does Polars ask to filter using c
    final_result, reads = scan(
        lazy_source(lib, projection_query()), lambda query: query.filter(pl.col("c") >= 4)
    )

    expected_query = projection_query()
    expected_query = expected_query[expected_query["c"] >= np.int64(4)]
    expected = after_projection(sample_data).filter(pl.col("c") >= 4)
    check_one_read(
        final_result, reads, query=expected_query, arcticdb_returns=expected, polars_result=expected
    )


def test_connector_pushes_polars_selection_of_column_created_by_source_projection(
    lmdb_tiny_segment_source, sample_data
):
    """The connector preserves the source calculation when Polars selects its new column."""
    lib = lmdb_tiny_segment_source.library
    lib.write("data", sample_data)

    # c is not stored: the connector must preserve its source calculation when selecting it
    final_result, reads = scan(
        lazy_source(lib, projection_query()), lambda query: query.select("b", "c")
    )

    expected = after_projection(sample_data).select("b", "c")
    check_one_read(
        final_result,
        reads,
        query=projection_query(),
        columns=["b", "c"],
        arcticdb_returns=expected,
        polars_result=expected,
    )


# ---------- # Source with a row range, and no other processing ----------


def test_polars_head_shortens_source_row_range(lmdb_tiny_segment_source, sample_data):
    """The connector counts the Polars limit from the start of the existing source range."""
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
    """The connector keeps the negative source range and adds the Polars limit after it."""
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


# ---------- # Source with aggregation and date range ----------


def test_polars_filter_runs_in_arcticdb_after_source_aggregation_then_polars_selects(
    lmdb_tiny_segment_source, sample_data
):
    """ArcticDB aggregates and applies the pushed filter; Polars selects and sorts the result."""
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
    expected_query = expected_query[expected_query["a"] > np.int64(1)]
    assert reads[0].kwargs["query_builder"] == expected_query
    assert reads[0].kwargs["columns"] is None

    # ArcticDB does not order its groups, so order both tables before comparing
    assert_frame_equal(backend_frame(reads).sort("desk"), summed.sort("desk"))

    # Polars selected a and sorted it
    assert_frame_equal(final_result, summed.select("a").sort("a"))


def test_polars_filter_after_source_date_range_is_one_read_when_streaming(
    lmdb_tiny_segment_source, sample_data
):
    """The connector pushes the filter within the source date range without adding row-range batches."""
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
    expected_query = expected_query[expected_query["a"] >= np.int64(2)]
    expected = sample_data.filter(pl.col("ts").is_between(start, end)).filter(pl.col("a") >= 2)
    check_one_read(
        final_result,
        reads,
        query=expected_query,
        date_range=(start, end),
        arcticdb_returns=expected,
        polars_result=expected,
    )


@pytest.mark.parametrize("batch_hint", [None, 2], ids=["in-memory", "streaming"])
def test_polars_head_after_source_resample(lmdb_tiny_segment_source, sample_data, batch_hint):
    """Resample first, then limit the resulting time buckets in ArcticDB."""
    lib = lmdb_tiny_segment_source.library
    daily = sample_data.select("ts", "a")

    # Add a second observation 12 hours after each original one so
    # each daily sum is twice the original value
    data = pl.concat(
        [daily, daily.with_columns(pl.col("ts") + pl.duration(hours=12, time_unit="ns"))]
    ).sort("ts")
    lib.write("data", data, index_column=True)

    # Define daily aggregation in ArcticDB, then add head(5) through Polars
    query = QueryBuilder().resample("1D").agg({"a": "sum"})
    final_result, reads = scan(
        lazy_source(lib, query), lambda frame: frame.head(5), batch_hint=batch_hint
    )

    # ArcticDB must calculate the daily sums before taking five result rows
    expected = daily.with_columns(pl.col("a") * 2).head(5)
    check_one_read(
        final_result,
        reads,
        query=QueryBuilder().resample("1D").agg({"a": "sum"}).head(5),
        arcticdb_returns=expected,
        polars_result=expected,
    )


@pytest.mark.parametrize("batch_hint", [None, 2], ids=["in-memory", "streaming"])
def test_polars_head_after_source_groupby(lmdb_tiny_segment_source, batch_hint):
    """Limit aggregated groups, without assuming an order for those groups."""
    lib = lmdb_tiny_segment_source.library

    # Create eight desks with three rows each so head(5) must remove some groups
    data = pl.DataFrame({"desk": [f"desk_{i % 8}" for i in range(24)], "a": list(range(24))})
    lib.write("data", data)

    # Group and sum in ArcticDB then request five result rows through Polars
    final_result, reads = scan(
        lazy_source(lib, aggregation_query()), lambda frame: frame.head(5), batch_hint=batch_hint
    )

    # Send one query with head after aggregation
    assert len(reads) == 1
    assert reads[0].kwargs["query_builder"] == aggregation_query().head(5)
    assert reads[0].kwargs["row_range"] is None
    assert reads[0].kwargs["columns"] is None

    # ArcticDB must already return the five groups so Polars should not trim them
    assert_frame_equal(final_result, backend_frame(reads))
    assert final_result.height == 5
    assert final_result["desk"].n_unique() == 5

    # Group order is unspecified, so any five desks are valid.
    # Check that each returned desk has the sum of all three of its input rows
    all_groups = data.group_by("desk").agg(pl.col("a").sum())
    expected = all_groups.filter(pl.col("desk").is_in(final_result["desk"].to_list()))
    assert_frame_equal(final_result.sort("desk"), expected.sort("desk"))
