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

import datetime as dt
import re
from typing import Any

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
    OperatorType,
    StringFunctionType,
)


class ArithmeticFunctionType(FunctionType):
    """Functions that polars-io-tools does not know: -x, abs(x) and x ** 2."""

    NEGATE = "Negate"
    ABS = "Abs"
    POW = "Pow"


class _Parser(NodeTraverserParser):
    """The package parser, plus the three functions above."""

    def _function_type_and_options(self, function_data):
        head = function_data[0] if function_data else None
        if isinstance(head, str):
            try:
                return ArithmeticFunctionType("".join(p.capitalize() for p in head.split("_"))), {}
            except ValueError:
                pass  # not one of ours, let the package decide
        return super()._function_type_and_options(function_data)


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


_BOOLEAN_FUNCTIONS = {
    BooleanFunctionType.IS_NULL,
    BooleanFunctionType.IS_NOT_NULL,
    BooleanFunctionType.IS_IN,
    BooleanFunctionType.IS_BETWEEN,
    BooleanFunctionType.NOT,
}

# Regex pieces that match different text in Polars and ArcticDB, so they are not pushed down.
# Polars understands letters, digits and spaces of every language, ArcticDB only ASCII:
# \w \W (word character), \d \D (digit), \s \S (space), \b \B (word edge) and \p \P (letter
# class, e.g. \p{L}). (?i) (ignore case) also differs: Polars ignores case for "e with accent",
# ArcticDB does not.
_UNICODE_REGEX = re.compile(r"\\[bBdDsSwWpP]|\(\?[a-zA-Z]*i")

# How many nanoseconds one unit of a Polars timestamp is
_NANOSECONDS_PER_UNIT = {"ms": 1_000_000, "us": 1_000, "ns": 1}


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
    """Translates Polars filters to ArcticDB QueryBuilder filters using the expression tree."""

    def translate(
        self,
        polars_expr: pl.Expr,
        query_builder: Any,
        schema: pl.Schema | None = None,
    ) -> Any:
        """
        Add a Polars filter to an ArcticDB QueryBuilder.

        Args:
            polars_expr: the Polars filter (the ``predicate`` Polars gives the plugin)
            query_builder: the ArcticDB QueryBuilder to add the filter to
            schema: column types of the symbol. Optional, but some safety checks
                (float null checks, string ordering, integer overflow) require it

        Returns:
            The QueryBuilder with the filter added.

        Raises:
            NotImplementedError: the filter cannot be translated correctly.
        """
        # Remember the schema, so every helper below can look up column types
        self._schema = schema

        # Step 1: turn the Polars expression into a tree of nodes
        tree = _PARSER.parse(polars_expr)
        if tree is None:
            raise NotImplementedError("Could not read the Polars expression")

        # A filter that is always True keeps every row so there is nothing to add
        if isinstance(tree, LiteralNode) and tree.value is True:
            return query_builder

        # Step 2: build the ArcticDB expression
        try:
            arctic_expr = self._convert(tree)
        except NotImplementedError:
            # Already the right kind of error, pass it on unchanged
            raise
        except Exception as error:
            # Anything unexpected (e.g. a type ArcticDB rejects) also means "use Polars"
            raise NotImplementedError(f"Cannot translate filter: {error}") from error

        # A filter must be an ArcticDB expression, not a plain number or text
        if not isinstance(arctic_expr, ExpressionNode):
            raise NotImplementedError("The filter is not a true/false expression")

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
        if isinstance(node, ColumnNode):
            return ExpressionNode.column_ref(node.name)

        # A fixed value, e.g. 2 or "text"
        if isinstance(node, LiteralNode):
            return self._literal(node)

        # Two values joined by an operator, e.g. a + b, a > 2, x & y
        if isinstance(node, BinaryExprNode):
            return self._binary(node)

        # A function call, e.g. is_null(), is_in(...), str.contains(...)
        if isinstance(node, FunctionNode):
            return self._function(node)

        # when(...).then(...).otherwise(...)
        if isinstance(node, TernaryNode):
            return where(
                self._convert(node.predicate),
                self._convert(node.truthy),
                self._convert(node.falsy),
            )

        # Everything else (casts, unknown nodes, parse errors, ...) is refused.
        # Casts are refused on purpose: ArcticDB has no cast operation (FOR NOW), and some casts
        # change values, e.g., Float64 to Int64 cuts off the decimals
        raise NotImplementedError(f"Not supported: {type(node).__name__}")

    # ------------------------------------------------------------------
    # Values
    # ------------------------------------------------------------------
    def _literal(self, node: LiteralNode) -> Any:
        """Turn a fixed value into something ArcticDB accepts."""

        # Refuse values Python cannot hold exactly: NaN, nanosecond timestamps, lists
        if node.value is FAILED_LITERAL_RESULT or not has_exact_value(node):
            raise NotImplementedError(f"Literal cannot be held exactly: {node.value!r}")

        value = node.value

        # True / False (check before int as in Python True is also a number)
        if isinstance(value, bool):
            return value

        # Whole numbers and text can be passed on unchanged
        if isinstance(value, int | str):
            return value

        # Decimals, e.g. 0.1. A plain Python float would be stored by ArcticDB in 32 bits, which
        # turns 0.1 into 0.10000000149, so we use np.float64 instead
        if isinstance(value, float):
            if np.isinf(value):
                raise NotImplementedError("ArcticDB does not accept infinity")
            return np.float64(value)

        # Durations, e.g. "end - start > 1 hour"
        if isinstance(value, dt.timedelta):
            return value

        # A timestamp next to a timestamp column is normally converted earlier, in _operand, by
        # _timestamp. A value with a timezone only gets here when the timestamp has no known timestamp 
        # column next to it, e.g. when there is no schema. We therefore cannot send it to ArcticDB, so 
        # it is refused and Polars applies the filtering. A value without a time zone is passed on unchanged
        if isinstance(value, dt.datetime) and value.tzinfo is None:
            return value

        # Dates (datetime.date), exact decimals (decimal.Decimal), missing values (None) and
        # lists are not supported
        raise NotImplementedError(f"Literal type not supported: {type(value).__name__}")

    # ------------------------------------------------------------------
    # Operators between two values
    # ------------------------------------------------------------------
    def _binary(self, node: BinaryExprNode) -> Any:
        """Convert ``left <operator> right``."""

        op = node.op

        # Comparisons: a > 2, a == b, ...
        # TODO: a missing value or NaN can make ArcticDB and Polars keep different rows here,
        # e.g. "x > 1" keeps NaN in Polars but not in ArcticDB. These are still pushed down
        if op in _COMPARISONS:
            # ArcticDB cannot compare strings by order (s < "b" raises an error)
            if op in _ORDERING and (self._is_string(node.left) or self._is_string(node.right)):
                raise NotImplementedError("ArcticDB cannot order strings")
            return self._compose(node, _COMPARISONS[op])

        # Arithmetic: a + b, a * 2, ...
        if op in _ARITHMETIC:
            # On small integer types Polars wraps around (127 + 127 = -2) but ArcticDB does not
            self._refuse_small_integers(node)
            return self._compose(node, _ARITHMETIC[op])

        # Combining true/false values: (a > 1) & (b < 2)
        if op in _LOGICAL:
            # ArcticDB only supports & | ^ on booleans, not on whole numbers.
            # Polars also uses & for whole-number bit operations, so check both sides
            if not (self._is_boolean(node.left) and self._is_boolean(node.right)):
                raise NotImplementedError("& | ^ are only supported on true/false values")
            return self._compose(node, _LOGICAL[op])

        # %, //, "equal if both missing", ... have no ArcticDB equivalent
        raise NotImplementedError(f"Operator not supported: {op.name}")

    def _compose(self, node: BinaryExprNode, operation: Any) -> Any:
        """Build the ArcticDB expression for ``left <operation> right``."""
        # Convert the left side and the right side, then join them with the operation.
        # Each side also gets to see the other side (needed for Float32 rounding and timestamps)
        return ExpressionNode.compose(
            self._operand(node.left, node.right),
            operation,
            self._operand(node.right, node.left),
        )

    def _operand(self, node: BaseExprNode, other: BaseExprNode) -> Any:
        """Convert one side of an operator. ``other`` is the node on the other side."""
        # A fixed timestamp next to a timestamp column is sent as exact UTC nanoseconds
        timestamp = self._timestamp(node, other)
        if timestamp is not None:
            return timestamp

        converted = self._convert(node)

        # A Float32 column stores 0.1 as 0.10000000149011612 (32 bits), and Polars compares with the
        # number rounded the same way; so we match the rounding here before passing on to ArcticDB
        is_decimal_literal = isinstance(node, LiteralNode) and isinstance(converted, np.float64)
        if is_decimal_literal and self._dtype(other) == pl.Float32:
            return np.float64(np.float32(converted))

        return converted

    def _timestamp(self, node: BaseExprNode, other: BaseExprNode) -> np.datetime64 | None:
        """A fixed timestamp next to a timestamp column, as exact UTC nanoseconds. Else None."""
        # What Polars sends for a timestamp filter depends on its version:
        #   - Polars before 2.0: ArcticDB stores nanoseconds but a Python datetime only has
        #     microseconds, so Polars may put a cast around the column (1.38 and earlier do, 1.39
        #     and later do not). Casts are refused (ArcticDB has no cast operation) so the filter
        #     is not pushed down and is applied by Polars instead.
        #   - Polars 2.0 and later: no cast, handled here below.
        #
        # A value WITH a timezone is handled here too. It is an exact moment, so it is pushed down to
        # ArcticDB as UTC nanoseconds. Polars itself cannot compare it with ArcticDB's columns as it refuses
        # comparisons between columns with and without timezones. Therefore, if ArcticDB cannot run the whole 
        # filter, Polars applies it as fallback and raises its own error (until partial pushdown is implemented)
        #
        # ArcticDB compares moments in time, so a timestamp column is accepted whether or not it was
        # stored with a timezone. We only execute the code below when the schema says the other side is one
        column_type = self._dtype(other)
        if not isinstance(column_type, pl.Datetime):
            return None
        if not node.can_extract_literal:
            return None

        # Let Polars work out the value. It uses unix timestamps, not a Python datetime:
        # newer Polars sends values with nanosecond precision, e.g. "ts > 01:00:00" arrives
        # as "ts > 01:00:00.000000999", which a datetime cannot hold. A value with a time zone,
        # like 13:00+03:00, is also a unix timestamp in UTC, so the same count works for any zone
        try:
            series = pl.select(node.expr).to_series()
        except (Exception, pl.exceptions.PanicException):
            return None
        if len(series) != 1 or not isinstance(series.dtype, pl.Datetime):
            return None
        count = series.to_physical().item()
        if count is None:
            return None
        nanoseconds = count * _NANOSECONDS_PER_UNIT[series.dtype.time_unit]
        if not -(2**63) < nanoseconds < 2**63:
            return None
        result: np.datetime64 = np.datetime64(nanoseconds, "ns")
        return result

    # ------------------------------------------------------------------
    # Functions
    # ------------------------------------------------------------------
    def _function(self, node: FunctionNode) -> Any:
        """Convert a function call such as ``is_null()`` or ``is_in([...])``."""

        # Which function it is, and what it is applied to
        kind = node.function_type
        inputs = node.inputs

        # ~x (the opposite of a boolean)
        if kind == BooleanFunctionType.NOT:
            # In Polars ~ on a whole number flips its bits, which ArcticDB cannot do
            if not self._is_boolean(inputs[0]):
                raise NotImplementedError("~ is only supported on booleans")
            return ExpressionNode.compose(self._convert(inputs[0]), OperationType.NOT, None)

        # x.is_null() and x.is_not_null()
        if kind in (BooleanFunctionType.IS_NULL, BooleanFunctionType.IS_NOT_NULL):
            return self._null_check(node)

        # x.is_in([1, 2, 3])
        if kind == BooleanFunctionType.IS_IN:
            return self._is_in(node)

        # x.is_between(low, high)
        if kind == BooleanFunctionType.IS_BETWEEN:
            return self._is_between(node)

        # x.str.contains("text")
        if kind == StringFunctionType.CONTAINS:
            return self._contains(node)

        # -x, x.abs() and x ** 2
        if kind in (ArithmeticFunctionType.NEGATE, ArithmeticFunctionType.ABS, ArithmeticFunctionType.POW):
            return self._arithmetic_function(node)

        raise NotImplementedError(f"Function not supported: {kind.value}")

    def _null_check(self, node: FunctionNode) -> Any:
        """Convert ``is_null()`` and ``is_not_null()``."""

        operand = node.inputs[0]

        # Only a plain column. A calculated value can contain NaN, which behaves differently
        if not isinstance(operand, ColumnNode):
            raise NotImplementedError("Null checks are only supported on plain columns")

        # ArcticDB counts NaN as missing, Polars does not, so float columns are refused for now
        # TODO: account for both meanings of NaN in Polars and ArcticDB, then push these down too
        dtype = self._dtype(operand)
        if dtype is not None and dtype.is_float():
            raise NotImplementedError("Null checks on float columns differ (NaN is not null)")

        # Safe to push down (text, integer, boolean, ... columns)
        column = self._convert(operand)
        if node.function_type == BooleanFunctionType.IS_NULL:
            return column.isnull()
        return column.notnull()

    def _is_in(self, node: FunctionNode) -> Any:
        """Convert ``x.is_in([...])``."""

        # The thing we test, and the list of allowed values
        value_node, list_node = node.inputs

        # The list must be fixed values written in the filter, not another column
        is_plain_list = isinstance(list_node, LiteralNode) and has_exact_value(
            list_node, collection=True
        )
        if not is_plain_list:
            raise NotImplementedError("is_in needs a plain list of values")

        values = list(list_node.value)

        # Polars can match missing values inside a list, ArcticDB cannot
        if not values or any(v is None for v in values):
            raise NotImplementedError("is_in with an empty list or missing values")

        # ArcticDB wants a NumPy array for numbers (float64 keeps all the digits)
        if all(isinstance(v, str) for v in values):
            # Text can stay a normal list
            array: Any = values
        elif all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            # Only whole numbers: keep them as whole numbers
            array = np.array(values, dtype=np.int64)
        elif all(isinstance(v, int | float) and not isinstance(v, bool) for v in values):
            # A mix of whole and decimal numbers: use decimals for all
            if any(np.isinf(v) for v in values):
                raise NotImplementedError("ArcticDB does not accept infinity")
            array = np.array(values, dtype=np.float64)
        else:
            # Mixed text and numbers, booleans, dates, ...
            raise NotImplementedError("is_in supports numbers or text only")

        return self._convert(value_node).isin(array)

    def _is_between(self, node: FunctionNode) -> Any:
        """Convert ``x.is_between(low, high, closed=...)`` into two comparisons."""

        # The tested value, the lower end and the upper end
        value_node, low_node, high_node = node.inputs
        closed = node.options.get("closed", "Both")

        # "Both" keeps both ends, "Left" only the low end, "Right" only the high end
        low_op = OperationType.GE if closed in ("Both", "Left") else OperationType.GT
        high_op = OperationType.LE if closed in ("Both", "Right") else OperationType.LT

        # x >= low AND x <= high (or > / < when the end is not included)
        value = self._convert(value_node)
        low = self._operand(low_node, value_node)
        high = self._operand(high_node, value_node)
        above_low = ExpressionNode.compose(value, low_op, low)
        below_high = ExpressionNode.compose(value, high_op, high)

        return ExpressionNode.compose(above_low, OperationType.AND, below_high)
    
    def _contains(self, node: FunctionNode) -> Any:
        """Convert ``x.str.contains("pattern")``."""

        # The text column, and the pattern we look for
        text_node, pattern_node = node.inputs

        # The pattern must be a fixed text written in the filter
        if not isinstance(pattern_node, LiteralNode) or not isinstance(pattern_node.value, str):
            raise NotImplementedError("contains needs a fixed text pattern")

        pattern = pattern_node.value

        if node.options.get("literal"):
            # literal=True means "find exactly this text", so switch off the regex meaning.
            # (re.escape turns "a.c" into "a\.c", so the dot only matches a dot.)
            pattern = re.escape(pattern)
        elif _UNICODE_REGEX.search(pattern):
            # \w, \d, \s, \b, \p{...} and (?i) match different text in Polars and ArcticDB
            raise NotImplementedError("Regex class differs between Polars and ArcticDB")

        return self._convert(text_node).regex_match(pattern)

    def _arithmetic_function(self, node: FunctionNode) -> Any:
        """Convert negate (-x), abs() and ** (powers)."""

        kind = node.function_type
        operand = node.inputs[0]

        # -x and x.abs() can overflow on small integer types
        if kind in (ArithmeticFunctionType.NEGATE, ArithmeticFunctionType.ABS):
            self._refuse_small_integers(node)
            operation = (
                OperationType.NEG if kind == ArithmeticFunctionType.NEGATE else OperationType.ABS
            )
            return ExpressionNode.compose(self._convert(operand), operation, None)

        # x ** 2. ArcticDB only supports whole-number powers, so refuse 0.5 and column powers
        exponent = node.inputs[1]
        # The exponent must be a whole number written in the filter (True/False do not count)
        if not (
            isinstance(exponent, LiteralNode)
            and isinstance(exponent.value, int)
            and not isinstance(exponent.value, bool)
        ):
            raise NotImplementedError("Only whole-number powers are supported")
        self._refuse_small_integers(node)
        return ExpressionNode.compose(self._convert(operand), OperationType.POW, exponent.value)

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    def _dtype(self, node: BaseExprNode) -> pl.DataType | None:
        """The stored type of a column, or None if we do not know it."""
        # Without a schema, or for anything that is not a plain column, we cannot tell
        if self._schema is None or not isinstance(node, ColumnNode):
            return None
        return self._schema.get(node.name)

    def _is_string(self, node: BaseExprNode) -> bool:
        """True if the node is a piece of text or a text column."""
        # Text written in the filter
        if isinstance(node, LiteralNode):
            return isinstance(node.value, str)
        # A text column
        return self._dtype(node) == pl.String

    def _is_boolean(self, node: BaseExprNode) -> bool:
        """True if the node gives true/false values (so & | ^ ~ are safe)."""

        # A comparison gives true/false
        if isinstance(node, BinaryExprNode):
            if node.op in _COMPARISONS:
                return True
            # & | ^ give true/false only if both sides do
            both_sides_boolean = self._is_boolean(node.left) and self._is_boolean(node.right)
            return node.op in _LOGICAL and both_sides_boolean

        # Some functions give true/false. ~x does so only if x does
        if isinstance(node, FunctionNode):
            if node.function_type == BooleanFunctionType.NOT:
                return self._is_boolean(node.inputs[0])
            return (
                node.function_type in _BOOLEAN_FUNCTIONS
                or node.function_type == StringFunctionType.CONTAINS
            )

        # when/then/otherwise gives true/false if both answers do
        if isinstance(node, TernaryNode):
            return self._is_boolean(node.truthy) and self._is_boolean(node.falsy)

        # True and False written in the filter
        if isinstance(node, LiteralNode):
            return isinstance(node.value, bool)

        # A column: true/false if its type is boolean. without a schema we assume it is
        if isinstance(node, ColumnNode):
            return self._schema is None or self._schema.get(node.name) == pl.Boolean

        # Anything else: not known to be true/false
        return False

    def _refuse_small_integers(self, node: BaseExprNode) -> None:
        """Refuse arithmetic that touches a whole-number column other than Int64."""
        # Without a schema we cannot see the column types, so we cannot check
        if self._schema is None:
            return

        # Look at every column used anywhere below this node.
        # "pending" is a to-do list of nodes to process
        pending = [node]
        while pending:
            current = pending.pop()
            if isinstance(current, ColumnNode):
                dtype = self._schema.get(current.name)
                # Int64 is fine; smaller (Int8/16/32) and unsigned types can overflow
                if dtype is not None and dtype.is_integer() and dtype != pl.Int64:
                    raise NotImplementedError(f"Integer overflow differs for {dtype}")
            # Add the children of this node to the to-do list
            pending.extend(current.get_children())
