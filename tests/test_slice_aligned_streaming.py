import polars as pl
import pytest
import datetime as dt
from arcticdb import LibraryOptions, OutputFormat
from polars.testing import assert_frame_equal

import polarctic.polarctic as pc
from polarctic.streaming import plan_row_reads
from tests.utils import collect_storage_stats, observe_reads, override_batch_hint, query_stats_operation_count


# Expected backend read ranges for four 12-row slices
EXPECTED_RANGES = {
    1: [(0, 12), (12, 24), (24, 36), (36, 48)],
    24: [(0, 24), (24, 48)],
    25: [(0, 36), (36, 48)],
    100: [(0, 48)],
}


@pytest.fixture
def slice_library(library_factory):
    """Create a memory library with 12-row and two-column segments."""
    return library_factory(
        storage="memory",
        library_options=LibraryOptions(
            rows_per_segment=12,
            columns_per_segment=2,
        ),
    ).library


# ---------- Planning: grouping, bounds and validation ----------

@pytest.mark.parametrize(('hint', 'expected'), [
    (25, [(0, 36), (36, 48)]),
    (24, [(0, 24), (24, 48)]),
    (1, [(0, 12), (12, 24), (24, 36), (36, 48)]),
    (100, [(0, 48)]),
])
def test_greedy_groups(hint, expected):
    """Group whole slices until the batch hint is reached."""
    assert list(plan_row_reads([(0, 12), (12, 24), (24, 36), (36, 48)], hint)) == expected


def test_partial_range_and_limit():
    """Clip planned reads to the requested range and row limit."""
    slices = [(0, 12), (12, 24), (24, 36), (36, 48)]
    assert list(plan_row_reads(slices, 25, (5, 40))) == [(5, 36), (36, 40)]
    assert list(plan_row_reads(slices, 25, (5, 40), 10)) == [(5, 15)]
    assert list(plan_row_reads(slices, 25, n_rows=0)) == []
    assert list(plan_row_reads([], 25)) == []


@pytest.mark.parametrize(
    ("row_range", "expected"),
    [
        ((-13, None), [(35, 48)]),
        ((2, -1), [(2, 36), (36, 47)]),
        ((-13, -1), [(35, 47)]),
        ((-100, None), [(0, 36), (36, 48)]),
        ((None, 100), [(0, 36), (36, 48)]),
        ((100, None), []),
        ((None, -100), []),
        ((-1, -5), []),
    ],
)
def test_row_bounds_follow_python_slicing(row_range, expected):
    """Normalize negative and out-of-range bounds before grouping slices."""
    slices = [(0, 12), (12, 24), (24, 36), (36, 48)]
    assert list(plan_row_reads(slices, 25, row_range)) == expected


def test_negative_start_with_source_limit():
    """Count the source-row limit from the normalized start."""
    slices = [(0, 12), (12, 24), (24, 36), (36, 48)]

    # The last 13 rows start at 35; keep only five of them
    assert list(plan_row_reads(slices, 25, (-13, None), 5)) == [
        (35, 40),
    ]


@pytest.mark.parametrize('hint', [0, -1])
def test_invalid_hint(hint):
    """Reject zero or negative batch hints."""
    with pytest.raises(ValueError):
        list(plan_row_reads([(0, 12)], hint))


@pytest.mark.parametrize(
    "slices",
    [
        pytest.param([(0, 0)], id="empty-slice"),
        pytest.param([(-1, 3)], id="negative-start"),
        pytest.param([(0, 12), (10, 24)], id="overlap"),
        pytest.param([(0, 12), (15, 24)], id="gap"),
    ],
)
def test_invalid_stored_slices_are_rejected(slices):
    """Reject layouts that the planner cannot safely interpret."""
    with pytest.raises(ValueError):
        list(plan_row_reads(slices, 25))


# ---------- # Connector: read ranges, fetch counts and perform filtering ----------

@pytest.mark.parametrize('hint', [1, 24, 25, 100])
@pytest.mark.parametrize('projection', [False, True])
def test_each_required_segment_fetched_once(slice_library, hint, projection):
    """Read aligned slices without extra data fetches, with or without column selection."""
    lib = slice_library
    # Four row slices, each containing two column segments
    data = pl.DataFrame({name: list(range(48)) for name in ['a', 'b', 'c', 'd']})

    lib.write('data', data)
    expected = data.select('a') if projection else data

    with override_batch_hint(hint):
        query = pc.scan_arcticdb(lib, 'data', as_of=0)

        if projection:
            query = query.select('a')

        # Keep schema and layout reads outside collection measurement
        query.collect_schema()

        # Record the connector's read requests and actual storage fetches
        with observe_reads() as reads, collect_storage_stats() as stats:
            actual = query.collect(engine='streaming')

    # Check all values, row order, column names and types
    assert_frame_equal(actual, expected)

    # Check that the connector groups whole stored slices as expected
    assert [read.kwargs["row_range"] for read in reads] == EXPECTED_RANGES[hint]

    # Collection should reuse the index loaded during planning
    assert query_stats_operation_count(stats, 'Memory_GetObject', 'TABLE_INDEX') == 0

    # There are four row slices: reading a needs one column segment per slice: four fetches.
    # Reading all four columns needs two per slice: eight fetches
    assert query_stats_operation_count(stats, 'Memory_GetObject', 'TABLE_DATA') == (4 if projection else 8)


def test_unequal_slices_and_limit(slice_library):
    """Group unequal slices and stop at the requested row limit."""
    lib = slice_library
    lib.write('data', pl.DataFrame({'a': list(range(5))}))
    lib.append('data', pl.DataFrame({'a': list(range(5, 22))}))

    # Stored slices: [0,5), [5,17), [17,22)
    with override_batch_hint(10):
        query = pc.scan_arcticdb(lib, 'data', as_of=1).head(19)

        with observe_reads() as reads:
            actual = query.collect(engine='streaming')

    # head(19) must return exactly the first 19 source rows
    assert_frame_equal(actual, pl.DataFrame({'a': list(range(19))}))

    # Check that grouping of the stored slices is according to the batch hint
    assert [read.kwargs['row_range'] for read in reads] == [(0, 17), (17, 19)]


def test_leading_source_range_is_applied_once(slice_library):
    """Plan reads inside the source range, then apply the Polars limit."""
    lib = slice_library
    data = pl.DataFrame({"a": list(range(48))})
    lib.write("data", data)

    source = lib.read("data", lazy=True, output_format=OutputFormat.POLARS)
    source = source.row_range((5, 40))

    with override_batch_hint(25):
        query = pc.scan_arcticdb(source).head(33)
        query.collect_schema()

        with observe_reads() as reads:
            actual = query.collect(engine="streaming")

    assert_frame_equal(actual, data.slice(5, 33))

    # The source starts at 5; head(33) moves its exclusive end to 38
    assert [read.kwargs["row_range"] for read in reads] == [
        (5, 36),
        (36, 38),
    ]


@pytest.mark.parametrize("hint", [1, 3, 4, 25])
@pytest.mark.parametrize("limit", [0, 1, 2, 5, 20])
def test_aligned_reads_do_not_read_past_head(library_factory, hint, limit):
    """Apply a source-row limit before filtering, without reading later rows."""
    lib = library_factory(
        storage="memory",
        library_options=LibraryOptions(rows_per_segment=3),
    ).library

    # Matches start at row 4 but a limit of 0, 1 or 2 should exclude them
    data = pl.DataFrame({"a": list(range(8))})
    lib.write("data", data)
    predicate = pl.col("a") >= 4

    # Calculate the answer directly from the original data
    expected = data.head(limit).filter(predicate)

    with override_batch_hint(hint):
        query = pc.scan_arcticdb(lib, "data").head(limit).filter(predicate)

        # Record the ranges requested by the connector
        with observe_reads() as reads:
            actual = query.collect(engine="streaming")

    # Check values, row order, column names and types
    assert_frame_equal(actual, expected)

    # Every requested range must stay within the source-row limit.
    # For a zero limit, Polars may skip the reader entirely
    for read in reads:
        start, end = read.kwargs["row_range"]
        assert 0 <= start < end <= min(limit, data.height)


@pytest.mark.parametrize('hint', [1, 25])
@pytest.mark.parametrize('pre_applied', [False, True])
def test_filter_continues_after_empty_ranges(slice_library, hint, pre_applied):
    """Continue reading when early ranges contain no matching rows."""
    lib = slice_library

    data = pl.DataFrame({'a': list(range(48)), 'b': list(range(48))})
    lib.write('data', data)

    with override_batch_hint(hint):
        if pre_applied:
            # Apply the lower bound to the ArcticDB source first
            source = lib.read('data', as_of=0, lazy=True, output_format=OutputFormat.POLARS)
            source = source[source['a'] >= 36]

            # The connector must preserve that filter and add the upper bound
            query = pc.scan_arcticdb(source).filter(pl.col('a') < 45)
        else:
            # Give both bounds to the connector through Polars
            query = pc.scan_arcticdb(lib, 'data', as_of=0).filter(
                (pl.col('a') >= 36) & (pl.col('a') < 45)
            )

        query.collect_schema()

        # Record requested ranges and storage fetches during collection
        with observe_reads() as reads, collect_storage_stats() as stats:
            actual = query.collect(engine='streaming')


    expected = data.filter((pl.col('a') >= 36) & (pl.col('a') < 45))

    # Both ways of supplying the filters must return rows 36 through to 44
    assert_frame_equal(actual, expected)

    # Early ranges have no matches, but the connector must still reach the final stored slice
    assert [read.kwargs["row_range"] for read in reads] == EXPECTED_RANGES[hint]

    # Reuse the index already loaded during planning
    assert query_stats_operation_count(stats, 'Memory_GetObject', 'TABLE_INDEX') == 0

    # Fetch each of the four data segments once, including those whose rows are removed by the filter
    assert query_stats_operation_count(stats, 'Memory_GetObject', 'TABLE_DATA') == 4


# ---------- # Preloaded sources: version pinning and planning IO ----------

@pytest.mark.parametrize("timeseries", [False, True], ids=["row-index", "time-index"])
@pytest.mark.parametrize("filtered", [False, True], ids=["plain", "filtered"])
def test_preloaded_index_uses_aligned_reads_without_planning_data_fetches(slice_library, timeseries, filtered):
    """Keep an already-loaded version and plan reads without fetching its data."""
    lib = slice_library

    # The fixture uses 12-row slices, so with 48 rows it should create four stored row slices
    data = pl.DataFrame({"a": list(range(48))})

    if timeseries:
        # Polarctic requests zero rows to get the already-loaded version ID, needed to load
        # the stored row layout. This must not fetch stored data, including timestamps,
        # which is checked by the planning counters below
        timestamps = pl.datetime_range(
            dt.datetime(2020, 1, 1),
            dt.datetime(2020, 2, 17),
            interval="1d",
            time_unit="ns",
            eager=True,
        )
        data = data.with_columns(timestamps.alias("ts")).select("ts", "a")

    lib.write("data", data, index_column=timeseries)

    # Load version 0's index before passing the source to Polarctic
    source = lib.read("data", lazy=True, output_format=OutputFormat.POLARS)
    source._collect_schema()
    original_index = source._preloaded_index

    # Publish different values as version 1.
    # The scan must still use the index already loaded for version 0
    newer_data = data.with_columns(a=pl.col("a") + 100)
    lib.write("data", newer_data, index_column=timeseries)

    expected = data.filter(pl.col("a") >= 36) if filtered else data

    with override_batch_hint(25):
        # Confirm that the empty-row version probe and layout loading do not fetch table-data keys
        with collect_storage_stats() as planning:
            query = pc.scan_arcticdb(source)

            if filtered:
                # The first planned range contains no matching rows but the reader must still reach the final range
                query = query.filter(pl.col("a") >= 36)

            query.collect_schema()

        assert query_stats_operation_count(
            planning, "Memory_GetObject", "TABLE_DATA"
        ) == 0

        # Now measure only the actual data reads
        with observe_reads() as reads, collect_storage_stats() as collection:
            actual = query.collect(engine="streaming")

    # Return version 0's values, not version 1's replacement values
    assert_frame_equal(actual, expected)

    # The hint of 25 groups three 12-row slices, then the final slice
    assert [read.kwargs["row_range"] for read in reads] == [
        (0, 36),
        (36, 48),
    ]

    # Data reads must use the original loaded index
    assert all(
        read.kwargs["as_of"] is original_index
        for read in reads
    )

    # Collection must not fetch the index again
    assert query_stats_operation_count(collection, "Memory_GetObject", "TABLE_INDEX") == 0

    # This table has one column segment per row slice.
    # Both plain and filtered reads should fetch four data segments here
    assert query_stats_operation_count(collection, "Memory_GetObject", "TABLE_DATA") == 4

    # Polarctic must not change the original query's version setting or index
    assert source.read_request.as_of is None
    assert source._preloaded_index is original_index