"""
Copyright 2026 Man Group Operations Limited

Use of this software is governed by the Business Source License 1.1 included in the file LICENSE

As of the Change Date specified in that file, in accordance with the Business Source License, use of
this software will be governed by the Apache License, version 2.0.
"""

import ast
import copy
import datetime as dt
import re
from collections.abc import Iterator
from functools import lru_cache
from typing import Any, NamedTuple, cast, overload
import numpy as np
import polars as pl
from arcticdb import Arctic, LazyDataFrame, OutputFormat, QueryBuilder
from arcticdb.version_store.library import Library, ReadRequest
from arcticdb.version_store.processing import (
    ExpressionNode,
    PythonDateRangeClause,
    PythonFilterClause,
    PythonProjectionClause,
    PythonRowRangeClause,
)
from arcticdb_ext.util import RegexGeneric
from arcticdb_ext.version_store import OperationType, PreloadedIndexQuery
from arcticdb_ext.storage import KeyType

from polarctic.streaming import plan_row_reads


class PolarsToArcticDBTranslator:
    """
    Translates Polars expressions to ArcticDB QueryBuilder operations.

    Usage:
        translator = PolarsToArcticDBTranslator()
        qb = translator.translate(polars_expr, query_builder)
    """

    @staticmethod
    @lru_cache(maxsize=512)
    def _parse_expression(expr: str) -> ast.AST:
        return ast.parse(expr, mode="eval").body

    def translate(self, polars_expr: pl.Expr, query_builder: Any) -> Any:
        """
        Translate a Polars expression string to ArcticDB QueryBuilder operations.

        Args:
            polars_expr: String representation of Polars expression
            query_builder: ArcticDB QueryBuilder instance

        Returns:
            Modified QueryBuilder instance
        """

        # Clean the expression - remove surrounding brackets if present
        expr = str(polars_expr).strip()
        if expr.startswith("[") and expr.endswith("]"):
            expr = expr[1:-1].strip()

        # Turn Polars' ([ ... ]) grouping into normal ( ... ) brackets
        expr = self._replace_square_brackets(expr)

        # Preprocess to handle Polars-specific notation like [dyn int: 2]
        expr = self._preprocess_expression(expr)

        # Parse the expression
        try:
            expr_node = self._process_node(self._parse_expression(expr))
        except SyntaxError as e:
            # Text Python cannot parse (e.g. timestamps) becomes a ValueError
            raise ValueError(f"Invalid Polars expression: {polars_expr}") from e

        return query_builder[expr_node]

    def _replace_square_brackets(self, text: str) -> str:
        while True:
            close = text.rfind("])")
            if close == -1:
                break
            open_ = text.rfind("([", 0, close)
            if open_ == -1:
                break
            # Replace the matched ([...]) with (...)
            text = text[:open_] + "(" + text[open_ + 2 : close] + ")" + text[close + 2 :]
        return text

    def _preprocess_expression(self, expr: str) -> str:
        """
        Preprocess Polars expression to handle special notation.

        Converts patterns like [dyn int: 2] to just the value (2).
        """
        # Pattern to match [dyn type: value] or [lit type: value]
        pattern = r"[\[\(](dyn|lit)\s+\w+:\s*([^\]\)]+)[\]\)]"

        def replace_dynamic(match: re.Match) -> Any:
            return f"({match.group(2).strip()})"

        update = re.sub(pattern, replace_dynamic, expr)
        return re.sub(r"\.not\(\)", r".not_()", update)

    def _process_node(self, node: ast.AST) -> Any:
        """Process an AST node and apply corresponding ArcticDB operation."""

        node_type = type(node)
        match node_type:
            case ast.Call:
                return self._process_call(cast(ast.Call, node))
            case ast.Attribute:
                return self._process_attribute(cast(ast.Attribute, node))
            case ast.Name:
                return cast(ast.Name, node).id
            case ast.Constant:
                return cast(ast.Constant, node).value
            case ast.Compare:
                return self._process_compare(cast(ast.Compare, node))
            case ast.BinOp:
                return self._process_binop(cast(ast.BinOp, node))
            case ast.UnaryOp:
                return self._process_unaryop(cast(ast.UnaryOp, node))
            # case ast.List:
            #    return [self._process_node(elt) for elt in node.elts]
            # case ast.Tuple:
            #    return tuple(self._process_node(elt) for elt in node.elts)
            case _:
                raise NotImplementedError(f"Node type {node_type.__name__} not supported")

    def _process_call(self, node: ast.Call) -> Any:
        """Process function calls (e.g., pl.col(), methods)."""

        func_type = type(node.func)
        match func_type:
            case ast.Attribute:
                func = cast(ast.Attribute, node.func)
                attr = func.attr
                match attr:
                    case "negate":
                        new_node = ast.UnaryOp(ast.USub(), func.value)
                        return self._process_unaryop(new_node)
                    case "not_":
                        new_node = ast.UnaryOp(ast.Invert(), func.value)
                        return self._process_unaryop(new_node)
                    case "abs":
                        operand = self._process_node(func.value)
                        return ExpressionNode.compose(operand, OperationType.ABS, None)
                    case "is_null":
                        operand = self._process_node(func.value)
                        return ExpressionNode.compose(operand, OperationType.ISNULL, None)
                    case "contains":
                        arg = self._process_node(node.args[0])
                        left = self._process_node(func.value)
                        if left[1] == "str":
                            return ExpressionNode.compose(
                                left[0], OperationType.REGEX_MATCH, RegexGeneric(arg)
                            )
                        raise NotImplementedError(f"Method {attr} not supported")
                    case "is_in":
                        arg_list = [self._process_node(arg) for arg in node.args]
                        left = self._process_node(func.value)
                        return ExpressionNode.compose(left, OperationType.ISIN, np.array(arg_list))
                    case _:
                        raise NotImplementedError(f"Method {attr} not supported")
            case ast.Name:
                # Function call like col('x')
                func_name = cast(ast.Name, node.func).id
                args = [self._process_node(arg) for arg in node.args]

                if func_name == "col":
                    return ExpressionNode.column_ref(args[0]) if args else None
            case _:
                return None
        return None

    def _process_attribute(self, node: ast.Attribute) -> Any:
        """Process attribute access like pl.col or obj.attr."""
        # TODO rework this
        obj = self._process_node(node.value)
        attr = node.attr

        if attr in ["str"]:
            return (obj, attr)

        raise NotImplementedError(f"Attribute {attr} not supported for object {obj}")

    def _process_compare(self, node: ast.Compare) -> None | ExpressionNode:
        """Process comparison operations and apply filters."""

        left = self._process_node(node.left)

        # Handle multiple comparisons
        expr_node: Any = None
        for op, comparator in zip(node.ops, node.comparators, strict=False):
            right = self._process_node(comparator)
            op_type = type(op)

            match op_type:
                case ast.Eq:
                    expr_node = ExpressionNode.compose(left, OperationType.EQ, right)
                case ast.NotEq:
                    expr_node = ExpressionNode.compose(left, OperationType.NE, right)
                case ast.Lt:
                    expr_node = ExpressionNode.compose(left, OperationType.LT, right)
                case ast.LtE:
                    expr_node = ExpressionNode.compose(left, OperationType.LE, right)
                case ast.Gt:
                    expr_node = ExpressionNode.compose(left, OperationType.GT, right)
                case ast.GtE:
                    expr_node = ExpressionNode.compose(left, OperationType.GE, right)
                case ast.In:
                    expr_node = ExpressionNode.compose(left, OperationType.ISIN, right)
                case ast.NotIn:
                    expr_node = ExpressionNode.compose(left, OperationType.ISNOTIN, right)
                case _:
                    raise NotImplementedError(f"Operator {op_type} not supported")
            left = expr_node  # type: ignore[assignment]

        assert expr_node is not None
        return expr_node

    def _process_binop(self, node: ast.BinOp) -> Any:
        """Process binary operations."""

        left = self._process_node(node.left)

        right = self._process_node(node.right)
        op_type = type(node.op)

        match op_type:
            case ast.Add:
                return ExpressionNode.compose(left, OperationType.ADD, right)
            case ast.Sub:
                return ExpressionNode.compose(left, OperationType.SUB, right)
            case ast.Mult:
                return ExpressionNode.compose(left, OperationType.MUL, right)
            case ast.Div:
                return ExpressionNode.compose(left, OperationType.DIV, right)
            # Map these operators to ArcticDB expression nodes.
            # Integer bitwise queries can be constructed, but execution is not
            # currently supported, as documented by the execution tests
            case ast.BitOr:
                return ExpressionNode.compose(left, OperationType.OR, right)
            case ast.BitAnd:
                return ExpressionNode.compose(left, OperationType.AND, right)
            case ast.BitXor:
                return ExpressionNode.compose(left, OperationType.XOR, right)
            case _:
                raise NotImplementedError(f"Operator {op_type} not supported")

    def _process_unaryop(self, node: ast.UnaryOp) -> Any:
        """Process unary operations."""

        operand = self._process_node(node.operand)
        op_type = type(node.op)

        match op_type:
            case ast.Invert:
                return ExpressionNode.compose(operand, OperationType.NOT, None)
            case ast.USub:
                return ExpressionNode.compose(operand, OperationType.NEG, None)
            case _:
                raise NotImplementedError(f"Operator {op_type} not supported")

        return None


def parse_schema(
    lib: Library, symbol: str, as_of: int | str | dt.datetime | None = None
) -> pl.Schema:
    lazy_source = cast(
        LazyDataFrame,
        lib.read(symbol, as_of=as_of, output_format=OutputFormat.POLARS, lazy=True),
    )
    # ArcticDB's schema helper is untyped; tell mypy the expected return type
    return cast(pl.Schema, lazy_source._collect_schema())


_TRANSLATOR = PolarsToArcticDBTranslator()


def _get_library_from_uri(uri: str, lib_name: str) -> Library:
    return Arctic(uri).get_library(lib_name)


# Query steps that handle each row independently. No rows are combined or
# reordered, so one scan can be split into several row-range reads
_ROW_WISE_CLAUSES = (PythonFilterClause, PythonProjectionClause)

# Query steps ArcticDB can combine with a column selection.
# It rejects a column selection after grouping or resampling
_COLUMN_SELECTION_CLAUSES = (
    PythonFilterClause,
    PythonProjectionClause,
    PythonRowRangeClause,
    PythonDateRangeClause,
)


class Pushdown(NamedTuple):
    """What ArcticDB runs for one scan, and what Polars applies to the results."""

    # The source's query, plus any row limit or filter pushed down by Polars
    query_builder: QueryBuilder | None

    # The source's row range, shortened by a pushed row limit when that is safe
    row_range: tuple[int | None, int | None] | None

    # Columns for ArcticDB to return
    columns: list[str] | None

    # Filter that ArcticDB could not run
    fallback_predicate: pl.Expr | None

    # Column selection that ArcticDB cannot combine with the source's query
    fallback_columns: list[str] | None


def _is_row_wise(query_builder: QueryBuilder | None) -> bool:
    """Return whether every query step handles each row independently."""
    clauses = [] if query_builder is None else query_builder._python_clauses
    return all(isinstance(clause, _ROW_WISE_CLAUSES) for clause in clauses)


def _translate_pushdown(
    read_request: ReadRequest,
    with_columns: list[str] | None,
    predicate: pl.Expr | None,
    n_rows: int | None,
) -> Pushdown:
    """Decide which pushed Polars operations ArcticDB can run for this source.

    Polars applies the operations it pushes down to the source's output:
    first the row limit, then the filter, then the column selection.
    Each one is given to ArcticDB only where it still runs after the source's
    own processing. Otherwise Polars applies it to the returned rows.
    """
    query_builder = read_request.query_builder
    row_range = read_request.row_range
    columns = read_request.columns

    fallback_predicate: pl.Expr | None = None
    fallback_columns: list[str] | None = None

    # The source's own processing steps, before anything is pushed down
    source_clauses = [] if query_builder is None else query_builder._python_clauses

    if n_rows is not None:
        start, end = row_range or (None, None)

        if (
            # Projections keep every row, so the limit still counts source rows
            all(isinstance(clause, PythonProjectionClause) for clause in source_clauses)
            # ArcticDB rejects date_range and row_range in the same request
            and read_request.date_range is None
            # Negative bounds depend on the table's row count, which is not known here
            and (start is None or start >= 0)
            and (end is None or end >= 0)
        ):
            # Shorten the source's row range so ArcticDB reads only the limited rows
            start = start or 0
            limit_end = start + n_rows
            row_range = (start, limit_end if end is None else min(end, limit_end))

        else:
            # A limit added to the end of the query runs after all source processing
            query_builder = (query_builder or QueryBuilder()).head(n_rows)

    if predicate is not None:
        try:
            # A filter added to the end of the query runs after all source
            # processing, and after any limit added above
            query_builder = cast(
                QueryBuilder,
                _TRANSLATOR.translate(predicate, query_builder or QueryBuilder()),
            )
        except (NotImplementedError, ValueError):
            # TODO: Add optional INFO logging for local filter fallback
            # Monday: https://man312219.monday.com/boards/7852509418/pulses/13639319069
            # Keep the existing backend query and apply this filter locally
            fallback_predicate = predicate

    if with_columns is not None:
        if all(isinstance(clause, _COLUMN_SELECTION_CLAUSES) for clause in source_clauses):
            columns = with_columns
        else:
            # Let ArcticDB finish grouping or resampling, then select the columns locally
            fallback_columns = with_columns

    return Pushdown(
        query_builder=query_builder,
        row_range=row_range,
        columns=columns,
        fallback_predicate=fallback_predicate,
        fallback_columns=fallback_columns,
    )


def _apply_fallbacks(
    frames: Iterator[pl.DataFrame],
    pushdown: Pushdown,
) -> Iterator[pl.DataFrame]:
    """Apply the operations ArcticDB did not run and yield only nonempty results."""
    for frame in frames:
        if pushdown.fallback_predicate is not None:
            # ArcticDB did not apply this filter, so apply it using Polars
            frame = frame.filter(pushdown.fallback_predicate)

        if pushdown.fallback_columns is not None:
            # ArcticDB returned every column of its result, so keep only the requested ones
            frame = frame.select(pushdown.fallback_columns)

        # Only send non-empty results to Polars
        if frame.height > 0:
            yield frame


def _register_arctic_source(source: LazyDataFrame) -> pl.LazyFrame:
    """Register a version-pinned scan and group eligible reads by stored row slices.

    Load ArcticDB's table information, including the selected version and index.
    Build the schema from that loaded index.
    Fetch the stored row ranges separately because they are not exposed directly.
    During collection, reuse the index and read nonoverlapping row ranges.
    """

    # Rebuild the query's native clauses without modifying the caller's source
    source = copy.deepcopy(source)

    cached_schema: pl.Schema | None = None
    cached_slices: list[tuple[int, int]] | None = None
    resolved_version: int | None = None

    # TODO: Simplify schema/version resolution once read_index() can use the
    # preloaded index directly, without resolving its version or rereading it
    # https://man312219.monday.com/boards/7852509418/pulses/13716766694
    def get_schema() -> pl.Schema:
        """Load the selected index and build its schema once."""
        nonlocal cached_schema, resolved_version

        if cached_schema is None:
            if source._preloaded_index is None:
                # Choose the requested version and load its index together
                info = source.lib._nvs._get_info(
                    source.read_request.symbol,
                    source.read_request.as_of,
                    iterate_snapshots_if_tombstoned=False,
                    include_index_segment=True,
                )

                # Determine the selected version from the index key
                resolved_version = info.key.version_id

                # Keep that exact version in our copied read settings
                source.read_request = source.read_request._replace(
                    as_of=resolved_version,
                )

                # Save the index just loaded so schema building and later data reads can reuse it
                source._preloaded_index = PreloadedIndexQuery(
                    info.key,
                    info.index_segment,
                    info.column_stats_segment,
                )

            else:
                # The source already has an index pinned to a stored version.
                # Keep that index; looking up "latest" could select another version.
                #
                # read_index() needs an integer version ID to fetch the same layout,
                # but the preloaded index does not expose that ID to Python.
                #
                # Read zero rows through the loaded index to obtain its version ID.
                # In the tested build, this fetched no additional data or index keys:
                version_probe = source.lib.read(
                    source.read_request.symbol,
                    as_of=source._preloaded_index,
                    row_range=(0, 0),
                    columns=[],
                    output_format=OutputFormat.POLARS,
                )

                resolved_version = version_probe.version

                # Save the version number on the copied wrapper
                source.read_request = source.read_request._replace(
                    as_of=resolved_version,
                )

            assert source._preloaded_index is not None, ("Index resolution did not provide a preloaded index")

            # Both setup paths must identify the version used by the loaded index
            assert resolved_version is not None

            # Keep any processing already attached to the ArcticDB query
            request = source._to_read_request()

            # Get column names/types from the loaded index but do not
            # call _collect_schema() as it would fetch the index again
            cached_schema = source.lib._nvs._modify_schema(
                source._preloaded_index,
                columns=request.columns,
                query_builder=request.query_builder,
                arrow_string_format_default=request.arrow_string_format_default,
                arrow_string_format_per_column=request.arrow_string_format_per_column,
            )

            # Use the same restrictions as the aligned reader below
            if _is_row_wise(request.query_builder) and request.date_range is None:
                # Load the stored row boundaries once and save them in cached_slices.
                # Later, collection can use them without another layout fetch per batch
                get_row_slices()

        return cached_schema

    def get_row_slices() -> list[tuple[int, int]]:
        """Read and cache unique stored row ranges for the selected version."""
        nonlocal cached_slices

        if cached_slices is None:
            assert resolved_version is not None

            # Read the layout once for the exact version selected above,
            # then cache the extracted ranges so we do not repeat this for each batch
            # TODO: Read this layout from the preloaded index instead of
            # fetching the same index again through its version ID
            layout = source.lib._nvs.read_index(
                source.read_request.symbol,
                as_of=resolved_version,
            )

            # Recursive objects do not have the ordinary table-data layout and
            # would return an empty result. Explicitly reject them instead
            if not layout.empty and not (
                layout["key_type"] == int(KeyType.TABLE_DATA)
            ).all():
                raise NotImplementedError(
                    "Slice-aligned reads require a tabular ArcticDB symbol; "
                    "recursively normalized data is not supported"
                )

            # The first data-column group starts at 0 for row-indexed tables
            # but after the index fields for timestamp-indexed tables
            first_column = layout["start_col"].min()
            row_layout = layout[layout["start_col"] == first_column]

            cached_slices = [
                (int(start), int(end))
                for start, end in zip(
                    row_layout["start_row"],
                    row_layout["end_row"],
                    strict=True,
                )
            ]

            assert all(
                start >= 0 and end > start
                for start, end in cached_slices
            ), "Invalid stored row slice"

            assert all(
                previous_end == next_start
                for (_, previous_end), (next_start, _) in zip(
                    cached_slices, cached_slices[1:]
                )
            ), "Stored row slices must be contiguous and ordered"

        return cached_slices

    def source_generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        """Read planned source ranges, or the complete query in one read."""

        # Resolve the schema/index
        get_schema()

        # Build a fresh request containing the source's existing processing
        read_request = source._to_read_request()

        # Decide what ArcticDB runs and what Polars must apply to the results
        pushdown = _translate_pushdown(read_request, with_columns, predicate, n_rows)

        # Match ArcticDB's LazyDataFrame.collect(): reuse the resolved index by explicit as_of assignment
        # TODO: Remove it once minimum ArcticDB version includes https://github.com/man-group/ArcticDB/pull/3619
        read_request = read_request._replace(
            as_of=source._preloaded_index,
            output_format=OutputFormat.POLARS,
            query_builder=pushdown.query_builder,
            row_range=pushdown.row_range,
            columns=pushdown.columns,
        )

        # Several row-range reads give the same rows as one read only when every
        # query step handles each row independently.
        # Grouping and resampling need separate handling:
        # https://man312219.monday.com/boards/7852509418/pulses/13717196704
        aligned = (
            batch_size is not None
            and batch_size > 0
            and _is_row_wise(pushdown.query_builder)

            # TODO: Convert existing date ranges to absolute row ranges.
            # ArcticDB rejects date_range and row_range in the same request:
            # https://man312219.monday.com/boards/7861567295/pulses/13717399876
            and read_request.date_range is None
        )

        def read_frames() -> Iterator[pl.DataFrame]:
            """Read each planned range, or the complete query in one read."""
            if not aligned:
                # Execute the complete ArcticDB query once and preserve its processing order
                yield cast(pl.DataFrame, source.lib.read(**read_request._asdict()).data)
                return

            # Help mypy see that the aligned condition excludes None
            assert batch_size is not None

            # The planner normalizes bounds against this version's layout
            ranges = plan_row_reads(
                get_row_slices(),
                batch_size,
                read_request.row_range,
            )

            for start, end in ranges:
                # Read this planned range using the same loaded index
                batch_request = read_request._replace(
                    row_range=(start, end),
                )
                yield cast(pl.DataFrame, source.lib.read(**batch_request._asdict()).data)

                # Continue to the next planned range even if nothing matched.
                # Do not calculate the next position from the returned row count

        # Apply anything ArcticDB did not run and yield nonempty results
        yield from _apply_fallbacks(read_frames(), pushdown)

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
