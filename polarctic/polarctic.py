"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source License, use of
this software will be governed by the Apache License, version 2.0.
"""

import datetime as dt
from collections.abc import Iterator
from typing import NamedTuple, cast, overload

import polars as pl
from arcticdb import Arctic, LazyDataFrame, OutputFormat, QueryBuilder
from arcticdb.version_store.library import Library, ReadRequest

from .tree_translator import PolarsTreeToArcticDBTranslator


def parse_schema(
    lib: Library, symbol: str, as_of: int | str | dt.datetime | None = None
) -> pl.Schema:
    lazy_source = cast(
        LazyDataFrame,
        lib.read(symbol, as_of=as_of, output_format=OutputFormat.POLARS, lazy=True),
    )
    return lazy_source._collect_schema()


_TRANSLATOR = PolarsTreeToArcticDBTranslator()


def _get_library_from_uri(uri: str, lib_name: str) -> Library:
    return Arctic(uri).get_library(lib_name)


class PushdownFilter(NamedTuple):
    """The backend query and the filter Polars still has to apply (None if nothing is left)."""

    query_builder: QueryBuilder | None
    local_predicate: pl.Expr | None


def _translate_predicate(
    predicate: pl.Expr | None,
    query_builder: QueryBuilder | None = None,
    schema: pl.Schema | None = None,
    *,
    allow_partial: bool = True,
) -> PushdownFilter:
    """Send as much of the filter to ArcticDB as possible, leave the rest to Polars."""
    if predicate is None:
        # No filter to apply
        return PushdownFilter(query_builder, local_predicate=None)

    # 1. The whole filter runs in ArcticDB (unchanged)
    try:
        # Turn the Polars filter into an ArcticDB filter
        translated = _TRANSLATOR.translate(predicate, query_builder or QueryBuilder(), schema)
        return PushdownFilter(cast(QueryBuilder, translated), local_predicate=None)
    except (NotImplementedError, ValueError):
        pass

    # 2. and 3. A part of the filter runs in ArcticDB, Polars applies what is left.
    # See PolarsTreeToArcticDBTranslator.split for how the two parts are chosen
    if allow_partial:
        arctic_filter, polars_filter = _TRANSLATOR.split(predicate, schema)
        if arctic_filter is not None:
            partial = (query_builder or QueryBuilder())[arctic_filter]
            return PushdownFilter(cast(QueryBuilder, partial), local_predicate=polars_filter)

    # 4. Keep the existing backend query and apply the whole filter locally
    # TODO: Add optional INFO logging for local filter fallback
    # Monday: https://man312219.monday.com/boards/7852509418/pulses/13639319069
    return PushdownFilter(query_builder, local_predicate=predicate)


# Added to the Polars error when it cannot compare timestamps (see the PR description)
_TIME_ZONE_HINT = (
    "Polars compares timestamps only when both sides have the same time zone, or both have none. "
    "ArcticDB timestamps are UTC and usually come back without a time zone. Use a value without "
    "a time zone, or label the column in the filter, e.g. "
    "pl.col('ts').dt.replace_time_zone('UTC') > value"
)


def _filter_or_explain(frame: pl.DataFrame, predicate: pl.Expr) -> pl.DataFrame:
    """Filter the rows with Polars. If Polars cannot compare timestamps, say how to fix it."""
    try:
        return frame.filter(predicate)
    except pl.exceptions.SchemaError as error:
        # Only timestamp errors get the hint, any other error is raised unchanged
        if "datetime" not in str(error).lower():
            raise
        raise pl.exceptions.SchemaError(f"{error}\n{_TIME_ZONE_HINT}") from error


def _filter_and_yield(
    frame: pl.DataFrame,
    fallback_predicate: pl.Expr | None,
) -> Iterator[pl.DataFrame]:
    """Apply a local filter when needed and yield only nonempty results."""
    if fallback_predicate is not None:
        # ArcticDB did not apply this filter, so apply it using Polars
        frame = _filter_or_explain(frame, fallback_predicate)

    # Only send non-empty results to Polars
    if frame.height > 0:
        yield frame


def _iter_read_request_batches(
    lib: Library,
    read_request: ReadRequest,
    n_rows: int | None,
    batch_size: int | None,
    *,
    fallback_predicate: pl.Expr | None = None,
) -> Iterator[pl.DataFrame]:
    # Fast path: Polars passes batch_size=None for a plain .collect() (no streaming).
    # Execute a single lib.read() round-trip instead of looping with row_range slices.
    if batch_size is None:
        rr = read_request
        if n_rows is not None:
            base_start = 0
            if rr.row_range is not None and rr.row_range[0] is not None:
                base_start = rr.row_range[0]
            end = base_start + n_rows
            if rr.row_range is not None and rr.row_range[1] is not None:
                end = min(end, rr.row_range[1])
            rr = rr._replace(row_range=(base_start, end))
        frame = cast(pl.DataFrame, lib.read(**rr._asdict()).data)

        yield from _filter_and_yield(frame, fallback_predicate)
        return

    # Streaming path: yield fixed-size batches so Polars can process them incrementally.
    # ArcticDB LazyDataFrame.row_range mutates in place, so each batch must use a
    # fresh ReadRequest with an absolute row_range.
    effective_batch_size = batch_size
    base_start = 0
    base_end: int | None = None
    if read_request.row_range is not None:
        start, end = read_request.row_range
        if start is not None:
            base_start = start
        if end is not None:
            base_end = end

    read_offset = 0
    remaining_rows = n_rows

    while remaining_rows is None or remaining_rows > 0:
        current_batch_size = (
            effective_batch_size
            if remaining_rows is None
            else min(effective_batch_size, remaining_rows)
        )

        batch_start = base_start + read_offset
        batch_end = batch_start + current_batch_size
        if base_end is not None:
            batch_end = min(batch_end, base_end)
        if batch_end <= batch_start:
            break

        batch_request = read_request._replace(row_range=(batch_start, batch_end))
        frame = cast(pl.DataFrame, lib.read(**batch_request._asdict()).data)

        # Count rows before local fallback filtering.
        # Native ArcticDB filtering may already have removed rows.
        # TODO: Fix native-filtered empty/short reads in the slice-aligned streaming PR.
        rows_read = frame.height
        if rows_read == 0:
            break

        # Local filtering may remove every row.
        # Skip that output batch, but still advance past the source rows below
        yield from _filter_and_yield(frame, fallback_predicate)

        # Advance past the backend rows, including those filtered out
        read_offset += rows_read
        if remaining_rows is not None:
            remaining_rows -= rows_read

        if rows_read < current_batch_size:
            break


def _register_arctic_source(source: LazyDataFrame) -> pl.LazyFrame:
    """Register a scan using one ArcticDB lazy source and its resolved index."""
    cached_schema: pl.Schema | None = None

    def get_schema() -> pl.Schema:
        nonlocal cached_schema

        if cached_schema is None:
            # Discover the schema and save the resolved index on source
            cached_schema = source._collect_schema()
            assert source._preloaded_index is not None, (
                "Schema discovery did not provide a preloaded index"
            )

        return cached_schema

    def source_generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        # Resolve the schema/index
        schema = get_schema()

        # Build a fresh request containing the source's existing processing
        read_request = source._to_read_request()

        # Match ArcticDB's LazyDataFrame.collect(): reuse the resolved index
        read_request = read_request._replace(
            as_of=source._preloaded_index,
            output_format=OutputFormat.POLARS,
        )

        if with_columns is not None:
            read_request = read_request._replace(columns=with_columns)

        # Add the new filter to the existing backend query.
        # Partial pushdown is used for single reads only. The batched reader below stops too
        # early after a short or empty filtered read, so a filter that is partly run by ArcticDB
        # would lose rows there. TODO: allow it for batches once the slice-aligned reader is merged
        pushdown_filter = _translate_predicate(
            predicate,
            read_request.query_builder,
            schema,
            allow_partial=batch_size is None,
        )

        # Use the returned builder
        read_request = read_request._replace(query_builder=pushdown_filter.query_builder)

        # The part of the filter that ArcticDB does not run is applied by Polars
        fallback_predicate = pushdown_filter.local_predicate

        yield from _iter_read_request_batches(
            source.lib,
            read_request,
            n_rows,
            batch_size,
            fallback_predicate=fallback_predicate,
        )

    return pl.io.plugins.register_io_source(
        io_source=source_generator,
        schema=get_schema,
    )


@overload
def scan_arcticdb(
    source: str,
    lib_name: str,
    symbol: str,
    /,
    *,
    as_of: int | str | dt.datetime | None = None,
) -> pl.LazyFrame: ...


@overload
def scan_arcticdb(
    source: Library,
    symbol: str,
    /,
    *,
    as_of: int | str | dt.datetime | None = None,
) -> pl.LazyFrame: ...


@overload
def scan_arcticdb(
    source: LazyDataFrame,
    /,
) -> pl.LazyFrame: ...


def scan_arcticdb(
    source: str | Library | LazyDataFrame,
    lib_name_or_symbol: str | None = None,
    symbol: str | None = None,
    /,
    *,
    as_of: int | str | dt.datetime | None = None,
) -> pl.LazyFrame:
    """
    Create a Polars LazyFrame backed by an ArcticDB symbol.

    Three calling forms are supported:

    1. URI form (highest overhead — opens an Arctic connection on each call)::
           scan_arcticdb(uri, lib_name, symbol, *, as_of=None)

    2. Library form (preferred for repeated calls against the same library)::
           scan_arcticdb(lib, symbol, *, as_of=None)

    3. LazyDataFrame form (pre-apply ArcticDB operations before Polars sees the data)::
           scan_arcticdb(lazy_df)
    """
    if isinstance(source, str):
        if lib_name_or_symbol is None or symbol is None:
            raise ValueError("lib_name and symbol are required when source is a URI string")
        lib = _get_library_from_uri(source, lib_name_or_symbol)
    elif isinstance(source, Library):
        lib = source
        if lib_name_or_symbol is None:
            raise ValueError("symbol is required when source is a Library")
        symbol = lib_name_or_symbol
    elif isinstance(source, LazyDataFrame):
        return _register_arctic_source(source)
    else:
        raise TypeError(f"Unsupported source type: {type(source).__name__}")

    base_lazy_source = cast(
        LazyDataFrame,
        lib.read(
            symbol,
            as_of=as_of,
            lazy=True,
            output_format=OutputFormat.POLARS,
        ),
    )

    # All entry points use the same schema/index handling
    return _register_arctic_source(base_lazy_source)
