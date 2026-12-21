"""
The translator builds ArcticDB expressions from the Polars expression tree.
Unsupported expressions are left to Polars. Numerical behaviour is delegated
to ArcticDB, and known differences are recorded in tests. The tree comes from
the ``polars-io-tools`` parser, which uses private Polars APIs.

Example: the filter ``(col("a") + 1) > 3`` is this tree:

            >
           / \\
          +   3
         / \\
     col(a)  1

Steps:
  1. ``translate`` calls the parser to get the tree of the filter.
  2. ``_convert`` walks the tree from the bottom up and builds the matching ArcticDB
     ``ExpressionNode`` for each node.
  3. ``translate`` adds the finished expression to the QueryBuilder.

Unsupported expressions raise NotImplementedError and are applied by Polars.
Supported expressions use ArcticDB's execution semantics, which can differ
from Polars for numerical edge cases. Tests record the known differences.
"""

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from arcticdb import QueryBuilder
from arcticdb.version_store.processing import ExpressionNode, where
from arcticdb_ext.version_store import OperationType
from polars_io_tools.io_sources.base import (
    FAILED_LITERAL_RESULT,
    BaseExprNode,
    BinaryExprNode,
    CastNode,
    ColumnNode,
    FunctionNode,
    LiteralNode,
    NodeTraverserParser,
    TernaryNode,
    has_exact_value,
)
from polars_io_tools.io_sources.enum import (
    BooleanFunctionType,
    FunctionType,
    GenericFunctionType,
    OperatorType,
    StringFunctionType,
)


class ArithmeticFunctionType(FunctionType):
    """Arithmetic functions reported as unknown by polars-io-tools 0.3.0 and 0.4.0."""

    NEGATE = "Negate"
    ABS = "Abs"
    POW = "Pow"


class _Parser(NodeTraverserParser):
    """The package parser, plus the three functions above."""

    def _function_type_and_options(
        self,
        function_data: tuple[Any, ...],
    ) -> tuple[FunctionType, dict[str, Any]]:
        # Prefer original polars-io-tools support whenever it recognises the function
        kind, options = super()._function_type_and_options(function_data)
        if kind != GenericFunctionType.UNKNOWN:
            return kind, options

        # These parser versions return UNKNOWN rather than raising an exception
        head = function_data[0] if function_data else None
        if isinstance(head, str):
            name = "".join(part.capitalize() for part in head.split("_"))
            try:
                return ArithmeticFunctionType(name), options
            except ValueError:
                pass

        return kind, options


_PARSER = _Parser()

# ---------------------------------------------------------------------------
# Lookup tables to match Polars operations to corresponding ArcticDB operations
# ---------------------------------------------------------------------------

# Comparisons
_COMPARISONS = {
    OperatorType.EQ: OperationType.EQ,
    OperatorType.NOT_EQ: OperationType.NE,
    OperatorType.LT: OperationType.LT,
    OperatorType.LT_EQ: OperationType.LE,
    OperatorType.GT: OperationType.GT,
    OperatorType.GT_EQ: OperationType.GE,
}

# The four comparisons that depend on ORDER (ArcticDB cannot order strings)
_ORDERING = {OperatorType.LT, OperatorType.LT_EQ, OperatorType.GT, OperatorType.GT_EQ}

# Arithmetic: % and // are missing as ArcticDB has no such operations.
# Numerical behaviour is now fully delegated to ArcticDB.
# Overflow and mixed-type differences are covered by backend semantics tests
_ARITHMETIC = {
    OperatorType.PLUS: OperationType.ADD,
    OperatorType.MINUS: OperationType.SUB,
    OperatorType.MULTIPLY: OperationType.MUL,
    OperatorType.TRUE_DIVIDE: OperationType.DIV,
}

# Combining true/false values, e.g. (a > 1) & (b < 2)
# Polars has two names for "and" and two for "or"; both map to the same ArcticDB operation
_LOGICAL = {
    OperatorType.AND: OperationType.AND,
    OperatorType.LOGICAL_AND: OperationType.AND,
    OperatorType.OR: OperationType.OR,
    OperatorType.LOGICAL_OR: OperationType.OR,
    OperatorType.XOR: OperationType.XOR,
}

# Regex pieces that match different text in Polars and ArcticDB, so they are not pushed down.
# Polars understands letters, digits and spaces of every language, ArcticDB understands only ASCII:
# \w \W (word character), \d \D (digit), \s \S (space), \b \B (word edge) and \p \P (letter
# class, e.g. \p{L}). (?i) (ignore case) also differs: Polars ignores case for "e with accent",
# ArcticDB does not.
_UNICODE_REGEX = re.compile(r"\\[bBdDsSwWpP]|\(\?[a-zA-Z]*i")


_Literal = (
    bool
    | int
    | float
    | str
    | np.integer[Any]
    | np.floating[Any]
    | list[Any]
    | dt.datetime
    | dt.timedelta
)


@dataclass(frozen=True)
class Converted:
    """A converted operand and the information its parent needs."""

    value: ExpressionNode | _Literal
    dtype: pl.DataType | None
    literal_expr: pl.Expr | None = None


class PolarsTreeToArcticDBTranslator:
    """Build an ArcticDB filter and record the type of each converted part.

    Example: a column produces Int64; comparing it with 3 produces Boolean.
    A parent operation reads its children's recorded types rather than walking
    those children again. Only _convert() recursively visits expression nodes.
    """

    def translate(
        self,
        polars_expr: pl.Expr,
        query_builder: QueryBuilder,
        schema: pl.Schema,
    ) -> QueryBuilder:
        """Translate a Polars filter and append it to the existing ArcticDB query.

        Return the updated query, or raise NotImplementedError for unsupported pushdown.
        Unexpected conversion errors are allowed to propagate.
        """
        self._schema: pl.Schema = schema
        # The parser turns the Polars filter into nodes (columns, values, operations)
        tree = _PARSER.parse(polars_expr)
        if tree is None:
            raise NotImplementedError(f"Could not parse filter: {polars_expr}")

        # Translate the whole filter. The result includes its value and type
        converted = self._convert(tree)
        if isinstance(converted.value, bool):
            # ArcticDB does not accept scalar booleans as filter clauses
            if converted.value:
                return query_builder
            raise NotImplementedError("Constant False filter must be applied by Polars")

        # A filter root must be an expression, not a list, number or string
        assert isinstance(converted.value, ExpressionNode), (
            f"Expected an ArcticDB filter expression for {polars_expr}, "
            f"got {type(converted.value).__name__}"
        )
        assert converted.dtype == pl.Boolean(), (
            f"Expected a Boolean filter for {polars_expr}, got {converted.dtype}"
        )
        return query_builder[converted.value]

    def _convert(self, node: BaseExprNode) -> Converted:
        """Convert one expression node and record its result type.

        Convert operation children here once, then give their results to the relevant helper.
        """
        # Leaves do not need any recursive work
        if isinstance(node, ColumnNode):
            return Converted(ExpressionNode.column_ref(node.name), self._schema[node.name])

        # A constant timestamp can contain casts/functions in older Polars.
        # Extract the typed value, without choosing or changing its timezone
        if node.can_extract_literal:
            series = pl.select(node.expr).to_series()
            if len(series) == 1 and isinstance(series.dtype, (pl.Datetime, pl.Duration)):
                value = series.to_arrow()[0].as_py()
                if value is None:
                    raise NotImplementedError(f"Missing temporal literal: {node.expr}")
                return Converted(value, series.dtype, literal_expr=node.expr)

        # A cast of a constant is still a literal, not a cast of stored data so try to extract it
        if isinstance(node, CastNode) and node.can_extract_literal:
            series = pl.select(node.expr).to_series()
            if len(series) == 1 and (series.dtype.is_integer() or series.dtype.is_float()):
                scalar = series.item()
                if scalar is None or (isinstance(scalar, float) and np.isinf(scalar)):
                    raise NotImplementedError(f"Unsupported numeric literal: {node.expr}")
                return Converted(
                    scalar,
                    series.dtype,
                    literal_expr=node.expr,
                )

        if isinstance(node, LiteralNode):
            return self._literal(node)

        # Unsupported column casts must not be silently removed
        if not isinstance(node, (BinaryExprNode, FunctionNode, TernaryNode)):
            raise NotImplementedError(f"Cannot translate {type(node).__name__}: {node.expr}")

        # This is the ONLY recursive call in the translator
        children = [self._convert(child) for child in node.get_children()]
        if isinstance(node, BinaryExprNode):
            return self._binary(node, children[0], children[1])
        if isinstance(node, FunctionNode):
            return self._function(node, children)

        # The remaining node is when(condition).then(truthy).otherwise(falsy).
        # All three children have already been converted above
        condition, truthy, falsy = children
        if condition.dtype != pl.Boolean():
            raise NotImplementedError(f"Expected Boolean condition: {node.predicate.expr}")

        # The two possible answers may have different types; let Polars resolve them
        dtype = self._result_dtype("where", children)
        return Converted(
            where(condition.value, truthy.value, falsy.value),
            dtype,
        )

    def _literal(self, node: LiteralNode) -> Converted:
        """Read a literal value, and record its type when known."""
        if node.value is FAILED_LITERAL_RESULT or not has_exact_value(node, collection=True):
            raise NotImplementedError(f"Literal cannot be represented exactly: {node.expr}")

        value = node.value

        # is_in([1, 2]) needs a list. Keep the list for the membership helper.
        # A list by itself is not a valid filter; translate() checks that later
        if isinstance(value, (list, tuple, pl.Series)):
            return Converted(list(value), None, literal_expr=node.expr)

        # Record the type Polars gives this value
        dtype = pl.select(node.expr).to_series().dtype

        # Pass True/False, whole numbers and text to ArcticDB unchanged
        if isinstance(value, bool | int | str):
            return Converted(value, dtype, literal_expr=node.expr)

        if isinstance(value, float):
            if np.isinf(value):
                raise NotImplementedError(f"Infinity literal is unsupported: {value!r}")
            return Converted(value, dtype, literal_expr=node.expr)

        raise NotImplementedError(f"Unsupported literal {value!r} ({type(value).__name__})")

    def _comparison_literal(
        self,
        literal: Converted,
        other: Converted,
    ) -> ExpressionNode | _Literal:
        """Give a numeric comparison literal the type Polars resolves in context."""
        value = literal.value

        # Leave columns, Boolean values, strings, collections and dates unchanged
        if literal.literal_expr is None or isinstance(value, bool):
            return value
        if not isinstance(value, (int, float, np.integer, np.floating)):
            return value
        if other.dtype is None or not other.dtype.is_numeric():
            return value

        # An untyped literal may adopt the other operand's type.
        # An explicitly typed literal retains its type resolution
        expression = pl.when(pl.lit(True)).then(pl.col("other")).otherwise(literal.literal_expr)
        dtype = (
            pl.LazyFrame(schema={"other": other.dtype})
            .select(expression.alias("result"))
            .collect_schema()["result"]
        )

        # Only primitive integer and floating-point dtypes map this way
        if not (dtype.is_integer() or dtype.is_float()):
            raise NotImplementedError(f"Unsupported numeric comparison literal type: {dtype}")

        return np.dtype(str(dtype).lower()).type(value)

    def _binary(
        self,
        node: BinaryExprNode,
        left: Converted,
        right: Converted,
    ) -> Converted:
        """Build a two-input operation using the already-converted values and their types."""
        op = node.op
        dtype: pl.DataType

        if op in _COMPARISONS:
            if op in _ORDERING and (left.dtype == pl.String or right.dtype == pl.String):
                raise NotImplementedError(f"ArcticDB cannot order strings: {node.expr}")
            if op == OperatorType.NOT_EQ and (left.dtype == pl.String or right.dtype == pl.String):
                raise NotImplementedError(
                    f"String inequality with missing values differs from Polars: {node.expr}"
                )
            # Comparisons always produce true/false regardless of input types
            operation, dtype = _COMPARISONS[op], pl.Boolean()

        elif op in _ARITHMETIC:
            operation = _ARITHMETIC[op]
            # Do not assume arithmetic keeps the input type: division and
            # timestamp subtraction can produce a different result type
            dtype = self._result_dtype(op, [left, right])

        elif op in _LOGICAL:
            # The same Polars symbols also mean integer bit operations.
            # ArcticDB's AND/OR/XOR path is for Boolean inputs only
            if left.dtype != pl.Boolean() or right.dtype != pl.Boolean():
                raise NotImplementedError(f"Boolean operands required for {op.value}: {node.expr}")
            operation, dtype = _LOGICAL[op], pl.Boolean()
        else:
            raise NotImplementedError(f"Unsupported operator {op.value}: {node.expr}")

        left_value = left.value
        right_value = right.value

        if op in _COMPARISONS:
            left_value = self._comparison_literal(left, right)
            right_value = self._comparison_literal(right, left)

        expression = ExpressionNode.compose(left_value, operation, right_value)
        return Converted(expression, dtype)

    def _function(
        self,
        node: FunctionNode,
        inputs: list[Converted],
    ) -> Converted:
        """Translate a function using its already-converted arguments and record its result type."""
        kind = node.function_type
        operand = inputs[0]
        if kind == BooleanFunctionType.NOT:
            if operand.dtype != pl.Boolean():
                raise NotImplementedError(f"Boolean operand required for NOT: {node.expr}")
            expression = ExpressionNode.compose(operand.value, OperationType.NOT, None)
        elif kind in (BooleanFunctionType.IS_NULL, BooleanFunctionType.IS_NOT_NULL):
            expression = self._null_check(node, operand)
        elif kind == BooleanFunctionType.IS_IN:
            expression = self._is_in(node, inputs)
        elif kind == BooleanFunctionType.IS_BETWEEN:
            expression = self._is_between(node, inputs)
        elif kind == StringFunctionType.CONTAINS:
            expression = self._contains(node, inputs)
        elif kind.value in {"Negate", "Abs", "Pow"}:
            return self._arithmetic_function(node, inputs)
        else:
            raise NotImplementedError(f"Unsupported function {kind.value}: {node.expr}")
        return Converted(expression, pl.Boolean())

    def _null_check(
        self,
        node: FunctionNode,
        operand: Converted,
    ) -> ExpressionNode:
        """Build a plain-column null check, refusing known incompatible NaN/null semantics."""
        # TODO: align QueryBuilder's null/NaN semantics with Polars, then also add
        # support for null checks on calculated expressions:
        # https://man312219.monday.com/boards/7852509418/pulses/13567505476
        if not isinstance(node.inputs[0], ColumnNode):
            raise NotImplementedError(f"Null checks require a plain column: {node.expr}")

        assert isinstance(operand.value, ExpressionNode)
        assert operand.dtype is not None

        if operand.dtype.is_float() or operand.dtype == pl.String:
            raise NotImplementedError(
                f"Null checks on {operand.dtype} are left to Polars "
                f"pending QueryBuilder null handling: {node.expr}"
            )

        if node.function_type == BooleanFunctionType.IS_NULL:
            return operand.value.isnull()

        return operand.value.notnull()

    def _is_in(
        self,
        node: FunctionNode,
        inputs: list[Converted],
    ) -> ExpressionNode:
        """Pass a fixed membership list to ArcticDB without choosing its array dtype."""
        value, collection = inputs

        if value.dtype == pl.Float32():
            raise NotImplementedError(
                f"Float32 membership is left to Polars because list conversion differs: {node.expr}"
            )

        if not isinstance(node.inputs[1], LiteralNode) or collection.literal_expr is None:
            raise NotImplementedError(f"Membership requires a constant collection: {node.expr}")

        values = collection.value
        if not isinstance(values, list) or any(value is None for value in values):
            raise NotImplementedError(f"Unsupported membership values {values!r}: {node.expr}")

        # ArcticDB 7.2.0 rejects mixed integer/float lists so keep these in Polars
        has_integer = any(isinstance(item, int) and not isinstance(item, bool) for item in values)
        has_float = any(isinstance(item, float) for item in values)
        if has_integer and has_float:
            raise NotImplementedError(
                f"Cannot push down {node.expr}: mixed integer/float membership values "
                f"are not supported: {values!r}"
            )

        assert isinstance(value.value, ExpressionNode)

        return value.value.isin(values)

    def _is_between(
        self,
        node: FunctionNode,
        inputs: list[Converted],
    ) -> ExpressionNode:
        """Build lower- and upper-bound comparisons, respecting which endpoints are included."""
        value, low, high = inputs
        # closed decides whether to include each endpoint: >= / <= or > / <
        closed = node.options.get("closed", "Both")
        low_op = OperationType.GE if closed in ("Both", "Left") else OperationType.GT
        high_op = OperationType.LE if closed in ("Both", "Right") else OperationType.LT

        low_value = self._comparison_literal(low, value)
        high_value = self._comparison_literal(high, value)

        above = ExpressionNode.compose(value.value, low_op, low_value)
        below = ExpressionNode.compose(value.value, high_op, high_value)

        return ExpressionNode.compose(above, OperationType.AND, below)

    def _contains(
        self,
        node: FunctionNode,
        inputs: list[Converted],
    ) -> ExpressionNode:
        """Build a text-search expression, refusing incompatible regex."""
        text, pattern = inputs
        if not isinstance(node.inputs[1], LiteralNode) or not isinstance(pattern.value, str):
            raise NotImplementedError(f"Contains requires a constant string: {node.expr}")
        regex = pattern.value
        if node.options.get("literal"):
            # literal=True means dots, brackets, etc. are ordinary text, not regex syntax
            regex = re.escape(regex)
        elif _UNICODE_REGEX.search(regex):
            raise NotImplementedError(f"Regex semantics differ: {regex!r} in {node.expr}")
        assert isinstance(text.value, ExpressionNode)
        return text.value.regex_match(regex)

    def _arithmetic_function(
        self,
        node: FunctionNode,
        inputs: list[Converted],
    ) -> Converted:
        """Build negation, absolute value or a fixed-integer power."""
        kind = node.function_type.value
        operand = inputs[0]
        # Negate and abs have one argument, power has two
        if kind in {"Negate", "Abs"}:
            op = OperationType.NEG if kind == "Negate" else OperationType.ABS
            expression = ExpressionNode.compose(operand.value, op, None)

        else:
            exponent = inputs[1]
            if not (
                exponent.literal_expr is not None
                and isinstance(exponent.value, int)
                and not isinstance(exponent.value, bool)
            ):
                raise NotImplementedError(
                    f"Expected fixed integer power, got {node.inputs[1].expr}"
                )

            # TODO: ArcticDB can truncate float bases with Python-int exponents:
            # https://man312219.monday.com/boards/7852509418/pulses/13830392461
            if operand.dtype is not None and operand.dtype.is_float():
                raise NotImplementedError(
                    f"Float powers are left to Polars pending an ArcticDB fix: {node.expr}"
                )

            expression = ExpressionNode.compose(operand.value, OperationType.POW, exponent.value)

        return Converted(expression, self._result_dtype(kind, inputs))

    def _result_dtype(
        self,
        operation: OperatorType | str,
        inputs: list[Converted],
    ) -> pl.DataType:
        """Ask Polars for the type of ONE operation on already-typed children.

        This resolves a tiny schema only: no rows are read and no original
        expression subtree is traversed again.
        """
        # To find the result type, build a small example using the input types, e.g. replace a
        # complicated Int64 calculation with one empty Int64 column. No ArcticDB data is read
        # and the calculation is not repeated
        # TODO: Polars' inferred dtype may differ from ArcticDB's arithmetic result.
        # Align numeric literal and result-type handling in QueryBuilder:
        # https://man312219.monday.com/boards/7852509418/pulses/13793535810
        schema: dict[str, pl.DataType] = {}
        expressions: list[pl.Expr] = []

        for index, value in enumerate(inputs):
            assert value.dtype is not None
            name = f"input_{index}"
            if value.literal_expr is not None:
                # Preserve whether the original literal was untyped or explicitly typed
                expressions.append(value.literal_expr)
            else:
                # This input is a column or a calculation whose type we already know
                # so represent it by an empty column with that type
                schema[name] = value.dtype
                expressions.append(pl.col(name))

        # Apply just this node's operation to the placeholders/literals
        left = expressions[0]
        if operation == OperatorType.PLUS:
            expression = left + expressions[1]
        elif operation == OperatorType.MINUS:
            expression = left - expressions[1]
        elif operation == OperatorType.MULTIPLY:
            expression = left * expressions[1]
        elif operation == OperatorType.TRUE_DIVIDE:
            expression = left / expressions[1]
        elif operation == "Negate":
            expression = -left
        elif operation == "Abs":
            expression = left.abs()
        elif operation == "Pow":
            expression = left ** expressions[1]
        else:
            assert operation == "where", operation
            expression = pl.when(left).then(expressions[1]).otherwise(expressions[2])
        return (
            pl.LazyFrame(schema=schema)
            .select(expression.alias("result"))
            .collect_schema()["result"]
        )
