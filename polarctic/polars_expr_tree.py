"""
Turn a Polars filter into a tree of simple Python objects.

    Entry point:  ``get_parsed_expr(expr)``, where ``expr`` is a ``pl.Expr``.

    Returns:    a tree of ColumnNode, LiteralNode, BinaryExprNode, FunctionNode, TernaryNode.
                What the parser does not understand (casts, sorts, window functions, ...) becomes an UnknownNode.
                A failure while reading becomes an ErrorNode. The translator refuses both, so Polars filters instead.
                ``has_exact_value(node)`` says whether a literal is held exactly by Python (the translator uses it).

Example: ``(pl.col("a") + 1) > 3`` becomes this tree:

    BinaryExprNode(GT)
      |-- BinaryExprNode(PLUS)
      |     |-- ColumnNode("a")
      |     `-- LiteralNode(1)
      `-- LiteralNode(3)

Source: the code below is taken from the ``polars-io-tools`` package, version 0.3.0
(``polars_io_tools/io_sources/enum.py`` and ``polars_io_tools/io_sources/base.py`` files).

    Project:    https://github.com/Point72/polars-io-tools
    Copyright:  2025 Point72, L.P.
    Licence:    Apache License 2.0  (https://www.apache.org/licenses/LICENSE-2.0)
"""

import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

import polars as pl
from polars._plr import _expr_nodes as en
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, computed_field, model_validator


# ====================================================================================================
# Copied from polars_io_tools/io_sources/enum.py
# ====================================================================================================


class OperatorType(str, Enum):
    """Binary operators that can be used in expressions."""

    # Comparison operators
    EQ = "Eq"
    EQ_VALIDITY = "EqValidity"
    NOT_EQ = "NotEq"
    NOT_EQ_VALIDITY = "NotEqValidity"
    LT = "Lt"
    LT_EQ = "LtEq"
    GT = "Gt"
    GT_EQ = "GtEq"

    # Arithmetic operators
    PLUS = "Plus"
    MINUS = "Minus"
    MULTIPLY = "Multiply"
    DIVIDE = "Divide"
    TRUE_DIVIDE = "TrueDivide"
    FLOOR_DIVIDE = "FloorDivide"
    MODULUS = "Modulus"

    # Logical operators
    AND = "And"
    OR = "Or"
    XOR = "Xor"
    LOGICAL_AND = "LogicalAnd"
    LOGICAL_OR = "LogicalOr"


class FunctionType(str, Enum):
    """Base class for function type enums."""


class GenericFunctionType(FunctionType):
    UNKNOWN = "Unknown"  # to signify unknown functions, not in Rust
    FILL_NULL = "FillNull"  # Fill null values with specified value
    NEGATE = "Negate"
    ABS = "Abs"
    POW = "Pow"


class StringFunctionType(FunctionType):
    """Types of string functions."""

    CONCAT_HORIZONTAL = "ConcatHorizontal"
    CONCAT_VERTICAL = "ConcatVertical"
    CONTAINS = "Contains"
    COUNT_MATCHES = "CountMatches"
    ENDS_WITH = "EndsWith"
    EXTRACT = "Extract"
    EXTRACT_ALL = "ExtractAll"
    EXTRACT_GROUPS = "ExtractGroups"
    FIND = "Find"
    TO_INTEGER = "ToInteger"
    LEN_BYTES = "LenBytes"
    LEN_CHARS = "LenChars"
    LOWERCASE = "Lowercase"
    JSON_DECODE = "JsonDecode"
    JSON_PATH_MATCH = "JsonPathMatch"
    REPLACE = "Replace"
    NORMALIZE = "Normalize"
    REVERSE = "Reverse"
    PAD_START = "PadStart"
    PAD_END = "PadEnd"
    SLICE = "Slice"
    HEAD = "Head"
    TAIL = "Tail"
    HEX_ENCODE = "HexEncode"
    HEX_DECODE = "HexDecode"
    BASE64_ENCODE = "Base64Encode"
    BASE64_DECODE = "Base64Decode"
    STARTS_WITH = "StartsWith"
    STRIP_CHARS = "StripChars"
    STRIP_CHARS_START = "StripCharsStart"
    STRIP_CHARS_END = "StripCharsEnd"
    STRIP_PREFIX = "StripPrefix"
    STRIP_SUFFIX = "StripSuffix"
    SPLIT_EXACT = "SplitExact"
    SPLIT_N = "SplitN"
    STRPTIME = "Strptime"
    SPLIT = "Split"
    TO_DECIMAL = "ToDecimal"
    TITLECASE = "Titlecase"
    UPPERCASE = "Uppercase"
    ZFILL = "ZFill"
    CONTAINS_ANY = "ContainsAny"
    REPLACE_MANY = "ReplaceMany"
    EXTRACT_MANY = "ExtractMany"
    FIND_MANY = "FindMany"
    ESCAPE_REGEX = "EscapeRegex"


class BooleanFunctionType(FunctionType):
    """Types of boolean functions."""

    ANY = "Any"
    ALL = "All"
    IS_NULL = "IsNull"
    IS_NOT_NULL = "IsNotNull"
    IS_FINITE = "IsFinite"
    IS_INFINITE = "IsInfinite"
    IS_NAN = "IsNan"
    IS_NOT_NAN = "IsNotNan"
    IS_FIRST_DISTINCT = "IsFirstDistinct"
    IS_LAST_DISTINCT = "IsLastDistinct"
    IS_UNIQUE = "IsUnique"
    IS_DUPLICATED = "IsDuplicated"
    IS_BETWEEN = "IsBetween"
    IS_IN = "IsIn"
    ALL_HORIZONTAL = "AllHorizontal"
    ANY_HORIZONTAL = "AnyHorizontal"
    NOT = "Not"


def get_function_enum(category_key: str, function_name: str) -> FunctionType | None:
    """
    Get the appropriate function enum instance based on a category key and function name.

    Args:
        category_key: The category identifier (e.g., "Boolean", "StringExpr", "ArrayExpr")
        function_name: The name of the function to look up in PascalCase (e.g., "Contains")

    Returns:
        The matching enum instance if found, None otherwise

    Examples:
        >>> get_function_enum("StringExpr", "Contains")
        <StringFunctionType.CONTAINS: 'Contains'>
    """
    # Map from category keys in function_info to their corresponding enum classes
    category_mapping = {
        "Boolean": BooleanFunctionType,
        "StringExpr": StringFunctionType,
    }

    # Get the enum class for the given category
    enum_class = category_mapping.get(category_key)
    if not enum_class:
        return None

    try:
        # Direct lookup of the function name in the enum class
        return enum_class(function_name)
    except ValueError:
        # Function name not found in the enum class
        return None


# ====================================================================================================
# Copied from polars_io_tools/io_sources/base.py
# ====================================================================================================


# Sentinel value for failed literal extraction
FAILED_LITERAL_RESULT = object()


# Configure logging
log = logging.getLogger(__name__)


class BaseExprNode(BaseModel, ABC):
    """Base model for all expression nodes."""

    expr: pl.Expr
    model_config = ConfigDict(
        arbitrary_types_allowed=True,  # Allow pl.Expr type
    )
    can_extract_literal: bool = False

    @property
    def value(self) -> Any:
        """Get the literal value of this node. Only valid if can_extract_literal is True.

        Subclasses that support literal extraction should override this.
        """
        return None

    @abstractmethod
    def get_children(self) -> list["BaseExprNode"]:
        """Get all child nodes."""


class ExtractableLiteralNode(BaseExprNode):
    """Base model for nodes that we might be able to extract a literal value from. `value` only has a meaning if `can_extract_literal` is True."""

    _value: Any = PrivateAttr(None)
    _has_set_value: bool = PrivateAttr(False)

    @model_validator(mode="after")
    def validate_can_extact_literal(self):
        # If we can extract a literal from this node
        # all([]) == True
        if all(x.can_extract_literal for x in self.get_children()):
            self.can_extract_literal = True
        return self

    # We add the ignore below for mypy compatibility
    @computed_field  # type: ignore[misc]
    @property
    def value(self) -> Any:
        if not self.can_extract_literal:
            return None
        if self._has_set_value:
            return self._value
        else:
            self._value = get_literal_value(self.expr)
            self._has_set_value = True
            return self._value


class BinaryExprNode(BaseExprNode):
    """Node representing a binary expression."""

    left: BaseExprNode
    op: OperatorType
    right: BaseExprNode

    def get_children(self) -> list[BaseExprNode]:
        """Get the left and right nodes."""
        return [self.left, self.right]


class ColumnNode(BaseExprNode):
    """Node representing a column reference."""

    name: str

    def get_children(self) -> list[BaseExprNode]:
        """No children to get."""
        return []


class ErrorNode(BaseExprNode):
    """Node representing a parsing error."""

    error: str

    def get_children(self) -> list[BaseExprNode]:
        """No children to get."""
        return []


class FunctionNode(ExtractableLiteralNode):
    """Node representing a general function call."""

    inputs: list[BaseExprNode]
    function_type: FunctionType
    options: dict[str, Any] = Field(default_factory=dict)

    def get_children(self) -> list[BaseExprNode]:
        """Get all input nodes."""
        return self.inputs


class LiteralNode(ExtractableLiteralNode):
    """Node representing a literal value."""

    can_extract_literal: bool = True  # we can always extract a literal value from this node

    def get_children(self) -> list[BaseExprNode]:
        """No children to get."""
        return []


class TernaryNode(BaseExprNode):
    """Node representing a ternary condition (if-then-else)."""

    predicate: BaseExprNode
    truthy: BaseExprNode
    falsy: BaseExprNode

    def get_children(self) -> list[BaseExprNode]:
        """Get the predicate, truthy, and falsy nodes."""
        return [self.predicate, self.truthy, self.falsy]


class UnknownNode(BaseExprNode):
    """Node representing an unrecognized expression type."""

    data: dict[str, Any]

    def get_children(self) -> list[BaseExprNode]:
        """No children to get."""
        return []


_OPERATOR_NAME_MAP: dict[str, OperatorType] = {op.value: op for op in OperatorType}


# (polars typed enum class, category key consumed by `get_function_enum`). Order does not matter; lookup is by isinstance on the head of
# `Function.function_data`. Some classes (e.g. `StructFunction`, added in polars 1.31) may be absent on older supported polars versions;
# `getattr` keeps the table compatible across the supported range and the missing categories fall through to `UNKNOWN`.
_FUNCTION_CATEGORY_MAP: list[tuple[type, str]] = [
    (cls, key)
    for cls, key in [
        (getattr(en, "BooleanFunction", None), "Boolean"),
        (getattr(en, "StringFunction", None), "StringExpr"),
    ]
    if cls is not None
]


# NodeTraverser returns lowercase `closed` strings; downstream visitors (range_visitor, dnf_visitor, sql_utils, translated_source) expect
# capitalized variants matching the legacy JSON parser's output.
_CLOSED_MAP = {"both": "Both", "left": "Left", "right": "Right", "none": "None"}


class NodeTraverserParser:
    """Parse a :class:`pl.Expr` into a :class:`BaseExprNode` tree using polars' ``NodeTraverser`` for typed dispatch and ``expr.meta.pop()``
    for sub-expression attribution.
    """

    def __init__(self) -> None:
        # Dispatch on the polars typed-view class.
        self._parser_map: dict[type, Any] = {
            en.Column: self._parse_column,
            en.Literal: self._parse_literal,
            en.BinaryExpr: self._parse_binary_expr,
            en.Ternary: self._parse_ternary,
            en.Function: self._parse_function_expr,
        }

    def parse(self, expr: pl.Expr) -> BaseExprNode:
        """Parse a Polars expression into structured node types via the NodeTraverser API."""
        try:
            visitor = self._build_visitor(expr)
            return self._parse(expr, visitor)
        except Exception as e:
            log.warning("NodeTraverserParser unexpected failure: %s", e, exc_info=True)
            return ErrorNode(expr=expr, error=str(e))

    def _build_visitor(self, expr: pl.Expr) -> Any:
        schema = {name: pl.Null for name in expr.meta.root_names()}
        return pl.LazyFrame(schema=schema)._ldf.visit()

    def _view(self, visitor: Any, expr: pl.Expr) -> Any | None:
        """Add ``expr`` to the traverser and return its typed view. Returns ``None`` if polars refuses or hasn't implemented the node — caller
        falls back to :class:`UnknownNode`.
        """
        try:
            [node_id], _ = visitor.add_expressions([expr._pyexpr])
        except Exception:  # noqa: BLE001 -- intentional broad catch (defensive fallback)
            return None
        try:
            return visitor.view_expression(node_id)
        except (NotImplementedError, pl.exceptions.PanicException):
            return None

    def _parse(self, expr: pl.Expr, visitor: Any) -> BaseExprNode:
        """Parse a single expression node by dispatching on the polars typed view's class.

        Per-subtree errors are isolated here: a failure in one ``_parse_<kind>`` method collapses that subtree to an
        :class:`ErrorNode` rather than the whole top-level expression.
        """
        # The typed view skips naming wrappers (alias, name.keep, ...), so skip them here too, or the children taken from
        # ``meta.pop()`` would belong to the wrapper.
        while len(children := expr.meta.pop()) == 1 and children[0].meta.undo_aliases().meta.eq(expr.meta.undo_aliases()):
            expr = children[0]
        obj = self._view(visitor, expr)
        if obj is None:
            # polars' NodeTraverser has no typed view for a few IR nodes that can appear in a pushed-down
            # predicate -- notably list functions (``col.list.*``) and array functions (``col.arr.*``), which
            # raise ``NotImplementedError`` from ``view_expression``. Those subtrees degrade to ``UnknownNode``
            # here, so predicates containing them are not pushed down. Recovering them requires polars to
            # expose ``ListFunction`` / ``ArrayFunction`` typed views *and* a matching entry in
            # ``_FUNCTION_CATEGORY_MAP`` here; it will not resolve automatically from the polars change alone.
            return UnknownNode(expr=expr, data={"reason": "node_traverser_refused"})
        handler = self._parser_map.get(type(obj))
        if handler is None:
            return UnknownNode(expr=expr, data={"node_type": type(obj).__name__})
        try:
            return handler(expr, obj, visitor)
        except Exception as e:  # noqa: BLE001 -- intentional broad catch (defensive fallback)
            return ErrorNode(expr=expr, error=str(e))

    # Leaves
    def _parse_column(self, expr: pl.Expr, obj: Any, visitor: Any) -> BaseExprNode:
        return ColumnNode(expr=expr, name=obj.name)

    def _parse_literal(self, expr: pl.Expr, obj: Any, visitor: Any) -> BaseExprNode:
        return LiteralNode(expr=expr)

    # Two-input
    def _parse_binary_expr(self, expr: pl.Expr, obj: Any, visitor: Any) -> BaseExprNode:
        children = list(reversed(expr.meta.pop()))
        if len(children) != 2:
            return ErrorNode(expr=expr, error=f"BinaryExpr expected 2 children, got {len(children)}")
        op_name = repr(obj.op).rsplit(".", 1)[-1]
        op = _OPERATOR_NAME_MAP.get(op_name)
        if op is None:
            return UnknownNode(expr=expr, data={"unknown_op": op_name})
        return BinaryExprNode(expr=expr, left=self._parse(children[0], visitor), op=op, right=self._parse(children[1], visitor))

    # Three-input
    def _parse_ternary(self, expr: pl.Expr, obj: Any, visitor: Any) -> BaseExprNode:
        children = list(expr.meta.pop())
        if len(children) != 3:
            return ErrorNode(expr=expr, error="Ternary expected 3 children")
        predicate_expr, falsy_expr, truthy_expr = children
        return TernaryNode(
            expr=expr,
            predicate=self._parse(predicate_expr, visitor),
            truthy=self._parse(truthy_expr, visitor),
            falsy=self._parse(falsy_expr, visitor),
        )

    # Variadic
    def _parse_function_expr(self, expr: pl.Expr, obj: Any, visitor: Any) -> BaseExprNode:
        child_exprs = list(reversed(expr.meta.pop()))
        fn_enum, options = self._function_type_and_options(obj.function_data)
        return FunctionNode(
            expr=expr,
            function_type=fn_enum,
            inputs=[self._parse(c, visitor) for c in child_exprs],
            options=options,
        )

    def _function_type_and_options(self, function_data: tuple[Any, ...]) -> tuple[FunctionType, dict[str, Any]]:
        """Resolve a ``Function.function_data`` tuple to ``(our function-type enum, options dict)``.

        Only the option keys that downstream consumers actually inspect are populated. In production these are ``closed`` (range/dnf/sql)
        and ``literal`` (sql); ``nulls_equal`` and ``strict`` are emitted for parity with one unmarked test assertion. Everything else
        collapses to ``{}`` — the legacy parser's broader option dict is dead code on the predicate-pushdown path.
        """
        if not function_data:
            return GenericFunctionType.UNKNOWN, {}
        head, args = function_data[0], function_data[1:]
        for polars_cls, category in _FUNCTION_CATEGORY_MAP:
            if isinstance(head, polars_cls):
                name = repr(head).rsplit(".", 1)[-1]
                fn_enum = get_function_enum(category, name) or GenericFunctionType.UNKNOWN
                return fn_enum, _named_function_options(category, name, args)
        if isinstance(head, str):
            name_pascal = "".join(part.capitalize() for part in head.split("_"))
            try:
                return GenericFunctionType(name_pascal), {}
            except ValueError:
                return GenericFunctionType.UNKNOWN, {}
        return GenericFunctionType.UNKNOWN, {}


def _named_function_options(category: str, name: str, args: tuple[Any, ...]) -> dict[str, Any]:
    if not args:
        return {}
    if category == "Boolean" and name == "IsBetween":
        closed = args[0]
        if isinstance(closed, str):
            closed = _CLOSED_MAP.get(closed, closed)
        return {"closed": closed}
    if category == "Boolean" and name == "IsIn":
        return {"nulls_equal": args[0]}
    if category == "StringExpr" and name == "Contains":
        out: dict[str, Any] = {"literal": args[0]}
        if len(args) >= 2:
            out["strict"] = args[1]
        return out
    return {}


def get_literal_value(expr: pl.Expr) -> Any:
    """Extract the value from a Polars expression as a python object. This does not neccessarily have to be a polars literal expression itself.

    Examples:

    >>> get_literal_value(pl.lit([1, 2, 3]))
    [1, 2, 3]

    >>> get_literal_value(pl.lit(12).cast(pl.Int32).alias("foo"))
    12
    """
    try:
        df_empty = pl.DataFrame()
        res = df_empty.select(expr).to_series().to_list()
        if len(res) != 1:
            return res
        return res[0]
    except (Exception, pl.exceptions.PanicException) as e:  # noqa: BLE001 -- intentional broad catch (defensive fallback)
        log.warning(f"Error getting literal value: {e}")
        return FAILED_LITERAL_RESULT  # Use a sentinel to indicate failure


def has_exact_value(node: BaseExprNode, *, collection: bool = False) -> bool:
    """Whether ``node`` is a literal whose ``value`` holds it exactly.

    With ``collection=False`` the literal must be a single scalar; with ``collection=True`` it may be a list or Series of values.
    Literals containing NaN are rejected, as Python NaNs never compare equal. Python temporal values hold microseconds, so a
    nanosecond literal with a sub-microsecond part is not held exactly.
    """
    return _exact_literal(node, collection=collection) is not None


def _exact_literal(node: BaseExprNode, *, collection: bool = False) -> pl.Series | None:
    """The values of ``node`` as a Series if :func:`has_exact_value` holds, else None."""
    if not node.can_extract_literal or node.value is FAILED_LITERAL_RESULT:
        return None
    series = pl.select(node.expr).to_series()
    if isinstance(series.dtype, pl.List):
        if not collection or len(series) != 1:
            return None
        series = series[0]
    elif not collection and len(series) != 1:
        return None
    if series.dtype.is_float() and series.is_nan().any():
        return None
    if series.dtype.is_temporal() and not series.equals(pl.Series(series.to_list(), dtype=series.dtype)):
        return None
    return series


def get_parsed_expr(expr_or_node: pl.Expr | BaseExprNode) -> BaseExprNode | None:
    """Parse a Polars expression or return the node if it's already parsed.

    This is designed to be run after polars has applied its optimizations, such as the predicate passed to a custom io
    plugin. Thus, we avoid handling some Polars expressions that cannot be passed as such, for example, like polars
    window functions or aggregations.
    """
    if isinstance(expr_or_node, BaseExprNode):
        return expr_or_node
    return NodeTraverserParser().parse(expr_or_node)
