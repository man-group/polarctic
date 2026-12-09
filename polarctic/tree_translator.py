"""
Translate a Polars filter into an ArcticDB QueryBuilder filter by walking its expression tree.

The translator decides what is safe to push down to ArcticDB. Anything it cannot translate
with certainty is left to Polars. It does not read the Polars expression itself: the tree comes
from the ``polars-io-tools`` parser. (The parser uses private Polars API, so a new Polars
version can break it.)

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

If any part of the filter could return different rows in ArcticDB than in Polars, a
``NotImplementedError`` is raised. Polarctic catches it and Polars applies the filter itself.
"""

import re
from typing import Any
from dataclasses import dataclass

import numpy as np
import polars as pl
from arcticdb.version_store.processing import ExpressionNode, where
from arcticdb_ext.version_store import OperationType
from polars_io_tools.io_sources.base import (
    FAILED_LITERAL_RESULT,
    BaseExprNode,
    BinaryExprNode,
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
    def _function_type_and_options(self, function_data):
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

# Arithmetic: % and // are missing as ArcticDB has no such operation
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

# The two spellings Polars has for "and" and for "or" (used by the partial pushdown)
_AND = {OperatorType.AND, OperatorType.LOGICAL_AND}
_OR = {OperatorType.OR, OperatorType.LOGICAL_OR}

# Regex pieces that match different text in Polars and ArcticDB, so they are not pushed down.
# Polars understands letters, digits and spaces of every language, ArcticDB understands only ASCII:
# \w \W (word character), \d \D (digit), \s \S (space), \b \B (word edge) and \p \P (letter
# class, e.g. \p{L}). (?i) (ignore case) also differs: Polars ignores case for "e with accent",
# ArcticDB does not.
_UNICODE_REGEX = re.compile(r"\\[bBdDsSwWpP]|\(\?[a-zA-Z]*i")


@dataclass(frozen=True)
class Converted:

    """A converted operand and the information its parent needs."""
    value: Any
    dtype: pl.DataType | None
    contains_narrow_integer: bool = False
    is_literal: bool = False


def _and(left: Any, right: Any) -> Any:
    """AND of two optional filters. Used by partial pushdown.

    None means "no filter": ArcticDB has nothing to run, or Polars has nothing left to check.
    """
    if left is None:
        return right
    if right is None:
        return left
    return left & right


class PolarsTreeToArcticDBTranslator:
    """Build an ArcticDB filter and record the type of each converted part.

    Example: a column produces Int64; comparing it with 3 produces Boolean.
    A parent operation reads its children's recorded types rather than walking
    those children again. Only _convert() recursively visits expression nodes.
    """

    def translate(self, polars_expr, query_builder, schema=None):
        """Translate a Polars filter and append it to the existing ArcticDB query.

        Return the updated query, or raise NotImplementedError for unsupported pushdown.
        Unexpected conversion errors are allowed to propagate.
        """
        self._schema = schema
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
        assert converted.dtype is None or converted.dtype == pl.Boolean, (
            f"Expected a Boolean filter for {polars_expr}, got {converted.dtype}"
        )
        return query_builder[converted.value]

    def _convert(self, node: BaseExprNode) -> Converted:
        """Convert one expression node and record its result type.

<<<<<<< HEAD
        Convert operation children here once, then give their results to the relevant helper.
        """
        # Leaves do not need any recursive work
=======
        # Step 3: put it into the QueryBuilder
        return query_builder[arctic_expr]


    # ------------------------------------------------------------------
    # Partial pushdown: split one filter between ArcticDB and Polars
    # ------------------------------------------------------------------
    def split(
        self,
        polars_expr: pl.Expr,
        schema: pl.Schema | None = None,
    ) -> tuple[ExpressionNode | None, pl.Expr | None]:
        """
        Split a filter F into an ArcticDB filter A and a Polars filter P.

        The whole algorithm keeps ONE condition true, at every node of the filter tree:

            the node keeps a row   <=>   A keeps the row  AND  P keeps the row

        None stands for "keeps every row". ArcticDB runs A first, Polars runs P on what
        comes back, and the condition says the result is exactly the rows F keeps

        The same steps are followed at every node, top to bottom:

                                  _split(node)
                                       |
                       can ArcticDB run the whole node?
                          | yes                  | no
                          v                      v
                    A = node              what kind of node?
                    P = None                     |
                            +-----------+--------+---------+-------------+
                            |           |                  |             |
                           NOT         AND                 OR        anything else
                            |           |                  |             |
                      go to the     split both         split both     A = None
                      child, with   sides, then        sides, then    P = node
                      AND and OR                           |
                      swapped       A = A_left & A_right   |
                      below it      P = P_left & P_right   |
                                                           |
                                       do BOTH sides have an A?
                                          | yes                 | no
                                          v                     v
                                A = A_left | A_right         A = None
                                P = node                     P = node

        Why each step keeps the condition true:

            AND   The left side keeps a row when A_left and P_left both keep it.
                  The right side keeps a row when A_right and P_right both keep it.
                  AND needs both sides, so all four must keep the row. The order of the four
                  checks does not matter, so ArcticDB runs its two first (A_left & A_right)
                  and Polars runs the other two afterwards (P_left & P_right).
                  The AND itself checks nothing twice: this is an exact split.

            OR    Every row kept by "left OR right" is kept by one side, so by that side's A,
                  so by "A_left | A_right". ArcticDB can therefore not lose a match. It may
                  return rows that do not match, so Polars checks the whole node again:
                  this is a safe prefilter. If one side has no A, a row could match through
                  that side alone, and nothing can be sent to ArcticDB.

            NOT   NOT (x AND y) = (NOT x) OR (NOT y), and NOT (x OR y) = (NOT x) AND (NOT y).
                  Polars follows these rules for missing values too, so nothing changes.

        Example:  F = (price > 0) & ((desk == 1) & slow_1  |  (desk == 2) & slow_2)

                             AND                  A = (price > 0) & ((desk == 1) | (desk == 2))
                            /   \\                 P = (desk == 1) & slow_1 | (desk == 2) & slow_2
                     price > 0   OR
                                /  \\
                             AND    AND
                            /  \\   /  \\
                    desk == 1 slow_1 desk == 2 slow_2

        What the result means for the whole filter:

            A       P             what happens
            ------  ------------  -----------------------------------------------------
            set     None          1. ArcticDB runs the whole filter
            set     a part of F   2. exact split: ArcticDB runs A, Polars runs the rest
            set     F itself      3. safe prefilter: ArcticDB runs A, Polars re-checks F
            None    F             4. Polars runs the whole filter
        """
        # Remember the schema, so the helpers can look up column types (as in translate)
        self._schema = schema

        tree = _PARSER.parse(polars_expr)
        if tree is None:
            return None, polars_expr
        return self._split(tree, negated=False)

    def _split(
        self, node: BaseExprNode, negated: bool
    ) -> tuple[ExpressionNode | None, pl.Expr | None]:
        """One step of the diagram in ``split``. ``negated`` means there is a NOT above."""

        # Can ArcticDB run the whole node? Then there is nothing left for Polars.
        # This is asked first at every node so ArcticDB always gets the biggest piece it can run
        arctic_filter = self._convert_or_none(node, negated)
        if arctic_filter is not None:
            return arctic_filter, None

        # Prepare the node for Polars if it has to run it
        polars_filter = ~node.expr if negated else node.expr

        # NOT: carry it down to the child. The NOT is not kept as a node; it is remembered by
        # flipping the flag (two NOTs flip it back)
        if isinstance(node, FunctionNode) and node.function_type == BooleanFunctionType.NOT:
            return self._split(node.inputs[0], not negated)

        # Is the node an AND or an OR? If not, it is refused and Polars runs it
        is_and = isinstance(node, BinaryExprNode) and node.op in _AND
        is_or = isinstance(node, BinaryExprNode) and node.op in _OR
        if not (is_and or is_or):
            return None, polars_filter

        left_arctic, left_polars = self._split(node.left, negated)
        right_arctic, right_polars = self._split(node.right, negated)

        # A NOT above turns AND into OR and OR into AND
        if is_and != negated:
            return _and(left_arctic, right_arctic), _and(left_polars, right_polars)

        # OR: every side needs an ArcticDB filter, otherwise matches could be lost
        if left_arctic is None or right_arctic is None:
            return None, polars_filter
        return left_arctic | right_arctic, polars_filter

    def _convert_or_none(self, node: BaseExprNode, negated: bool) -> ExpressionNode | None:
        """The ArcticDB filter for a whole node, or None if ArcticDB cannot run it."""
        try:
            arctic_filter = self._convert(node)
        except Exception:
            # The same rule as in translate: anything that goes wrong means "use Polars"
            return None

        # A filter must be an ArcticDB expression, not a plain True or a number
        if not isinstance(arctic_filter, ExpressionNode):
            return None
        if not negated:
            return arctic_filter
        # ArcticDB can only negate true/false values (the same check as for ~ in _function)
        return ~arctic_filter if self._is_boolean(node) else None


    # ------------------------------------------------------------------
    # The main function: one node in, one ArcticDB expression out
    # ------------------------------------------------------------------
    def _convert(self, node: BaseExprNode) -> Any:
        """Convert one tree node (and everything below it) to an ArcticDB expression."""

        # A column, e.g. col("a")
>>>>>>> c894ba9 (Add partial pushdown of filters to ArcticDB)
        if isinstance(node, ColumnNode):
            dtype = None if self._schema is None else self._schema.get(node.name)
            # Preserve the existing overflow safeguard for non-Int64 integer columns.
            # ArcticDB can widen arithmetic where Polars keeps the original width
            narrow = dtype is not None and dtype.is_integer() and dtype != pl.Int64
            return Converted(ExpressionNode.column_ref(node.name), dtype, narrow)

        # A constant timestamp can contain casts/functions in older Polars.
        # Extract the typed value, without choosing or changing its timezone
        if node.can_extract_literal:
            series = pl.select(node.expr).to_series()
            if len(series) == 1 and isinstance(series.dtype, (pl.Datetime, pl.Duration)):
                value = series.to_arrow()[0].as_py()
                if value is None:
                    raise NotImplementedError(f"Missing temporal literal: {node.expr}")
                return Converted(value, series.dtype, is_literal=True)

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
        if condition.dtype not in (None, pl.Boolean):
            raise NotImplementedError(f"Expected Boolean condition: {node.predicate.expr}")
        
        # The two possible answers may have different types; let Polars resolve them
        dtype = self._result_dtype("where", children)
        return Converted(
            where(condition.value, truthy.value, falsy.value),
            dtype,
            any(child.contains_narrow_integer for child in children),
        )

    def _literal(self, node: LiteralNode) -> Converted:
        """Read a fixed value from the filter, such as 3, "abc" or [1, 2], and record its type when known."""
        if node.value is FAILED_LITERAL_RESULT or not has_exact_value(node, collection=True):
            raise NotImplementedError(f"Literal cannot be represented exactly: {node.expr}")
        
        value = node.value

        # is_in([1, 2]) needs a list. Keep the list for the membership helper.
        # A list by itself is not a valid filter; translate() checks that later
        if isinstance(value, (list, tuple, pl.Series)):
            return Converted(list(value), None, is_literal=True)
        
        # Record the type Polars gives this value
        dtype = pl.select(node.expr).to_series().dtype

        # Pass True/False, whole numbers and text to ArcticDB unchanged
        if isinstance(value, bool | int | str):
            return Converted(value, dtype, is_literal=True)
        
        if isinstance(value, float):
            if np.isinf(value):
                raise NotImplementedError(f"Infinity literal is unsupported: {value!r}")
            return Converted(np.float64(value), dtype, is_literal=True)
        
        raise NotImplementedError(f"Unsupported literal {value!r} ({type(value).__name__})")

    def _binary(self, node, left: Converted, right: Converted) -> Converted:
        """Build a two-input operation using the already-converted values and their types."""
        op = node.op
        # left and right are finished conversion results, not nodes to visit again
        narrow = left.contains_narrow_integer or right.contains_narrow_integer

        if op in _COMPARISONS:
            if op in _ORDERING and (left.dtype == pl.String or right.dtype == pl.String):
                raise NotImplementedError(f"ArcticDB cannot order strings: {node.expr}")
            if op == OperatorType.NOT_EQ and (left.dtype == pl.String or right.dtype == pl.String):
                raise NotImplementedError(f"String inequality with missing values differs from Polars: {node.expr}")
            # Comparisons always produce true/false regardless of input types
            operation, dtype = _COMPARISONS[op], pl.Boolean

        elif op in _ARITHMETIC:
            self._check_integer_arithmetic(node, [left, right])
            operation = _ARITHMETIC[op]
            # Do not assume arithmetic keeps the input type: division and
            # timestamp subtraction can produce a different result type
            dtype = self._result_dtype(op, [left, right])

        elif op in _LOGICAL:
            # The same Polars symbols also mean integer bit operations.
            # ArcticDB's AND/OR/XOR path is for Boolean inputs only
            if left.dtype != pl.Boolean or right.dtype != pl.Boolean:
                raise NotImplementedError(f"Boolean operands required for {op.value}: {node.expr}")
            operation, dtype = _LOGICAL[op], pl.Boolean
        else:
            raise NotImplementedError(f"Unsupported operator {op.value}: {node.expr}")

        expression = ExpressionNode.compose(left.value, operation, right.value)
        return Converted(expression, dtype, narrow)


    def _function(self, node, inputs: list[Converted]) -> Converted:
        """Translate a function using its already-converted arguments and record its result type."""
        kind = node.function_type
        operand = inputs[0]
        narrow = any(value.contains_narrow_integer for value in inputs)
        if kind == BooleanFunctionType.NOT:
            # Schema-free column translation is retained for existing callers
            if operand.dtype != pl.Boolean and not (
                operand.dtype is None and isinstance(node.inputs[0], ColumnNode)
            ):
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
        return Converted(expression, pl.Boolean, narrow)

    def _null_check(self, node, operand: Converted):
        """Build a plain-column null check, refusing known incompatible NaN/null semantics."""
        # TODO: align QueryBuilder's null/NaN semantics with Polars, then also add
        # support for null checks on calculated expressions:
        # https://man312219.monday.com/boards/7852509418/pulses/13567505476
        if not isinstance(node.inputs[0], ColumnNode):
            raise NotImplementedError(f"Null checks require a plain column: {node.expr}")

        if operand.dtype is None:
            raise NotImplementedError(
                f"Cannot safely push down a null check with an unknown input type: {node.expr}"
            )

        if operand.dtype.is_float() or operand.dtype == pl.String:
            raise NotImplementedError(
                f"Null checks on {operand.dtype} are left to Polars pending QueryBuilder null handling: "
                f"{node.expr}"
            )

        if node.function_type == BooleanFunctionType.IS_NULL:
            return operand.value.isnull()
        return operand.value.notnull()

    def _is_in(self, node, inputs):
        """Pass a fixed membership list to ArcticDB without choosing its array dtype."""
        value, collection = inputs

        if not isinstance(node.inputs[1], LiteralNode) or not collection.is_literal:
            raise NotImplementedError(f"Membership requires a constant collection: {node.expr}")
        
        values = collection.value
        if not isinstance(values, list) or any(value is None for value in values):
            raise NotImplementedError(f"Unsupported membership values {values!r}: {node.expr}")

        # ArcticDB 7.2.0 rejects mixed integer/float lists so keep these in Polars
        has_integer = any(
            isinstance(item, int) and not isinstance(item, bool)
            for item in values
        )
        has_float = any(isinstance(item, float) for item in values)
        if has_integer and has_float:
            raise NotImplementedError(
                f"Cannot push down {node.expr}: mixed integer/float membership values "
                f"are not supported: {values!r}"
            )

        return value.value.isin(values)

    def _is_between(self, node, inputs):
        """Build lower- and upper-bound comparisons, respecting which endpoints are included."""
        value, low, high = inputs
        # closed decides whether to include each endpoint: >= / <= or > / <
        closed = node.options.get("closed", "Both")
        low_op = OperationType.GE if closed in ("Both", "Left") else OperationType.GT
        high_op = OperationType.LE if closed in ("Both", "Right") else OperationType.LT
        above = ExpressionNode.compose(value.value, low_op, low.value)
        below = ExpressionNode.compose(value.value, high_op, high.value)
        return ExpressionNode.compose(above, OperationType.AND, below)

    def _contains(self, node, inputs):
        """Build a text-search expression, preserving literal matching and refusing incompatible regex."""
        text, pattern = inputs
        if not isinstance(node.inputs[1], LiteralNode) or not isinstance(pattern.value, str):
            raise NotImplementedError(f"Contains requires a constant string: {node.expr}")
        regex = pattern.value
        if node.options.get("literal"):
            # literal=True means dots, brackets, etc. are ordinary text, not regex syntax
            regex = re.escape(regex)
        elif _UNICODE_REGEX.search(regex):
            raise NotImplementedError(f"Regex semantics differ: {regex!r} in {node.expr}")
        return text.value.regex_match(regex)

    def _arithmetic_function(self, node, inputs) -> Converted:
        """Build negation, absolute value or a fixed-integer power, keeping the overflow safeguard."""
        self._check_integer_arithmetic(node, inputs)
        kind = node.function_type.value
        operand = inputs[0]
        # Negate and abs have one argument, power has two
        if kind in {"Negate", "Abs"}:
            op = OperationType.NEG if kind == "Negate" else OperationType.ABS
            expression = ExpressionNode.compose(operand.value, op, None)
        else:
            exponent = inputs[1]
            if not (
                exponent.is_literal
                and isinstance(exponent.value, int)
                and not isinstance(exponent.value, bool)
            ):
                raise NotImplementedError(f"Expected fixed integer power, got {node.inputs[1].expr}")
            expression = ExpressionNode.compose(operand.value, OperationType.POW, exponent.value)
        return Converted(
            expression,
            self._result_dtype(kind, inputs),
            any(value.contains_narrow_integer for value in inputs),
        )

    def _check_integer_arithmetic(self, node, inputs):
        """Refuse arithmetic involving non-Int64 integer columns using the recorded child flags."""
        if any(value.contains_narrow_integer for value in inputs):
            raise NotImplementedError(f"Integer overflow semantics differ: {node.expr}")

    def _result_dtype(self, operation, inputs) -> pl.DataType | None:
        """Ask Polars for the type of ONE operation on already-typed children.

        This resolves a tiny schema only: no rows are read and no original
        expression subtree is traversed again. Unknown inputs stay unknown.
        """
        if any(value.dtype is None for value in inputs):
            return None

        # To find the result type, build a small example using the input types, e.g. replace a 
        # complicated Int64 calculation with one empty Int64 column. No ArcticDB data is read 
        # and the calculation is not repeated
        schema = {}
        expressions = []
        for index, value in enumerate(inputs):
            name = f"input_{index}"
            if value.is_literal:
                # This input is a fixed value, such as 2. Keep it as pl.lit(2) instead of replacing 
                # it with a column: Polars can choose types differently for a fixed value and for a column
                literal = float(value.value) if isinstance(value.value, np.float64) else value.value
                expressions.append(pl.lit(literal, dtype=value.dtype))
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
        return pl.LazyFrame(schema=schema).select(expression.alias("result")).collect_schema()["result"]