"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source License, use of
this software will be governed by the Apache License, version 2.0.
"""

import datetime as dt
import operator
from collections.abc import Iterator
from typing import NamedTuple, cast, overload

import polars as pl
import polars.selectors as cs
from arcticdb import Arctic, LazyDataFrame, OutputFormat, QueryBuilder
from arcticdb.version_store.library import Library, ReadRequest

from .polars_expr_tree import (
    BaseExprNode,
    BinaryExprNode,
    BooleanFunctionType,
    FunctionNode,
    OperatorType,
    get_parsed_expr,
)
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
    """The backend query and whether local filtering is needed."""

    query_builder: QueryBuilder | None
    fallback_to_polars: bool


def _translate_predicate(
    predicate: pl.Expr | None,
    query_builder: QueryBuilder | None = None,
    schema: pl.Schema | None = None,
) -> PushdownFilter:
    """Translate the filter to ArcticDB or request local Polars filtering."""
    if predicate is None:
        # No filter to apply
        return PushdownFilter(query_builder, fallback_to_polars=False)

    try:
        # Turn the Polars filter into an ArcticDB filter
        translated = _TRANSLATOR.translate(predicate, query_builder or QueryBuilder(), schema)
        return PushdownFilter(cast(QueryBuilder, translated), fallback_to_polars=False)

    except (NotImplementedError, ValueError):
        # TODO: Add optional INFO logging for local filter fallback
        # Monday: https://man312219.monday.com/boards/7852509418/pulses/13639319069
        # Keep the existing backend query and apply this filter locally
        return PushdownFilter(query_builder, fallback_to_polars=True)


def _literal_time_zones(expr: pl.Expr) -> set[str]:
    """Find the time zones of the fixed timestamps in a filter, e.g. {"Europe/London"}."""
    # A part of the filter that uses no column is a fixed value, so look at its type
    if not expr.meta.root_names():
        try:
            dtype = pl.select(expr).to_series().dtype
        except (Exception, pl.exceptions.PanicException):
            return set()
        if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
            return {dtype.time_zone}
        return set()

    # Otherwise look at the parts it is made of
    return set().union(*(_literal_time_zones(part) for part in expr.meta.pop()))



# How to combine the results of the two sides of a filter, e.g. (a > 1) & (b < 2):
# used when a filter has values in different time zones (see _local_mask).
# Polars has two names for "and" and two for "or", so both are listed
_JOIN = {
    OperatorType.AND: operator.and_,
    OperatorType.LOGICAL_AND: operator.and_,
    OperatorType.OR: operator.or_,
    OperatorType.LOGICAL_OR: operator.or_,
    OperatorType.XOR: operator.xor,
}


def _local_mask(frame: pl.DataFrame, node: BaseExprNode) -> pl.Series:
    """Return which rows pass the filter, reading every time zone in it as UTC (like ArcticDB)."""
    zones = _literal_time_zones(node.expr)

    # Polars cannot compare values with different time zones in one expression so we
    # split the filter into its parts and evaluate each part on its own
    if len(zones) > 1:
        # "left & right", "left | right", "left ^ right": evaluate both sides, then combine them
        if isinstance(node, BinaryExprNode) and node.op in _JOIN:
            left = _local_mask(frame, node.left)
            right = _local_mask(frame, node.right)
            combined: pl.Series = _JOIN[node.op](left, right)
            return combined

        # "~inner": evaluate the inner filter, then swap true and false
        if isinstance(node, FunctionNode) and node.function_type == BooleanFunctionType.NOT:
            return ~_local_mask(frame, node.inputs[0])

        # Any other shape (e.g. when/then) is not handled so we report the Polars error
        raise pl.exceptions.SchemaError(f"Cannot compare time zones {sorted(zones)} together")

    # At most one time zone is left, so Polars can evaluate it.
    # Polars will not compare a column WITHOUT a timezone with a value WITH a timezone.
    # ArcticDB stores every timestamp as UTC and gives us columns without a timezone,
    # so we label those columns with the timezone of the value.
    # First "these are UTC", then show them in that timezone. The moments stay the same.
    for zone in zones:
        frame = frame.with_columns(
            cs.datetime(time_zone=None).dt.replace_time_zone("UTC").dt.convert_time_zone(zone)
        )
    return frame.select(node.expr).to_series()


def _filter_locally(frame: pl.DataFrame, predicate: pl.Expr) -> pl.DataFrame:
    """Filter the rows with Polars. A time zone in the filter is read as UTC, like in ArcticDB."""
    try:
        return frame.filter(predicate)
    except pl.exceptions.SchemaError:
        # Polars rejected the filter because of timezones. Work out which rows pass on
        # relabelled copies of the columns, then keep those rows of the original frame
        tree = get_parsed_expr(predicate)
        if tree is None:
            raise
        return frame.filter(_local_mask(frame, tree))


def _filter_and_yield(
    frame: pl.DataFrame,
    fallback_predicate: pl.Expr | None,
) -> Iterator[pl.DataFrame]:
    """Apply a local filter when needed and yield only nonempty results."""
    if fallback_predicate is not None:
        # ArcticDB did not apply this filter, so apply it using Polars
        frame = _filter_locally(frame, fallback_predicate)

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

        # Add the new filter to the existing backend query
        pushdown_filter = _translate_predicate(predicate, read_request.query_builder, schema)

        # Use the returned builder
        read_request = read_request._replace(query_builder=pushdown_filter.query_builder)

        # Apply a local filter only when translation failed
        fallback_predicate = (predicate if pushdown_filter.fallback_to_polars else None)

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
