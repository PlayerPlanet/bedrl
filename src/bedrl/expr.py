"""Safe expressions for spec files.

An expression is parsed with `ast` and run by a small whitelisted tree-walker: arithmetic,
single comparisons, numeric constants, the variable names it is compiled over, `pi`, and a fixed
set of numpy functions. There is no `eval`, no attribute access, no subscripting and no call
outside the whitelist. Changes to this module need a second reviewer (it is a security
boundary: spec files come from users).
"""

from __future__ import annotations

import ast
import copy
import operator

import numpy as np
from scipy.special import expit, ndtr


class SpecError(ValueError):
    """A spec file (or a model expression in it) is invalid."""


FUNCS = {  # name: (callable, arity)
    "exp": (np.exp, 1),
    "log": (np.log, 1),
    "sqrt": (np.sqrt, 1),
    "sin": (np.sin, 1),
    "cos": (np.cos, 1),
    "tanh": (np.tanh, 1),
    "abs": (np.abs, 1),
    "minimum": (np.minimum, 2),
    "maximum": (np.maximum, 2),
    "where": (np.where, 3),
    "Phi": (ndtr, 1),  # standard normal CDF
    "sigmoid": (expit, 1),  # 1 / (1 + exp(-x))
}
CONSTS = {"pi": np.float64(np.pi)}
_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_CMP = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
RESERVED = set(FUNCS) | set(CONSTS) | {"y"}
MAX_EXPR_LEN = 400


def parse_expr(src: str, names) -> ast.AST:
    """Parse and whitelist-check an expression; returns the checked AST body."""
    if not isinstance(src, str) or not src.strip():
        raise SpecError("expression must be a non-empty string")
    if len(src) > MAX_EXPR_LEN:
        raise SpecError(f"expression longer than {MAX_EXPR_LEN} characters")
    try:
        tree = ast.parse(src.strip(), mode="eval").body
    except SyntaxError as e:
        raise SpecError(f"cannot parse expression {src!r}: {e.msg}") from None
    _build(tree, frozenset(names))  # raises on anything outside the whitelist
    return tree


def _build(node: ast.AST, names: frozenset):
    """Turn a checked AST into a closure ns -> value. Raises SpecError on disallowed syntax."""
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise SpecError(f"only numeric constants are allowed, got {node.value!r}")
        v = np.float64(
            node.value
        )  # numpy floats only: no big-integer arithmetic, inf not OverflowError
        return lambda ns: v
    if isinstance(node, ast.Name):
        if node.id in CONSTS:
            c = CONSTS[node.id]
            return lambda ns: c
        if node.id in names:
            key = node.id
            return lambda ns: ns[key]
        raise SpecError(f"unknown name {node.id!r} (allowed: {sorted(names | set(CONSTS))})")
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BIN:
            raise SpecError(f"operator {type(node.op).__name__} is not allowed")
        op, a, b = _BIN[type(node.op)], _build(node.left, names), _build(node.right, names)
        return lambda ns: op(a(ns), b(ns))
    if isinstance(node, ast.UnaryOp):
        if type(node.op) not in _UNARY:
            raise SpecError(f"operator {type(node.op).__name__} is not allowed")
        op, a = _UNARY[type(node.op)], _build(node.operand, names)
        return lambda ns: op(a(ns))
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or type(node.ops[0]) not in _CMP:
            raise SpecError("only single <, <=, >, >= comparisons are allowed")
        op = _CMP[type(node.ops[0])]
        a, b = _build(node.left, names), _build(node.comparators[0], names)
        return lambda ns: op(a(ns), b(ns))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
            what = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
            raise SpecError(f"call to {what!r} is not allowed (allowed: {sorted(FUNCS)})")
        fn, arity = FUNCS[node.func.id]
        if (
            node.keywords
            or len(node.args) != arity
            or any(isinstance(a, ast.Starred) for a in node.args)
        ):
            raise SpecError(f"{node.func.id} takes exactly {arity} positional argument(s)")
        args = [_build(a, names) for a in node.args]
        return lambda ns: fn(*[a(ns) for a in args])
    raise SpecError(f"disallowed syntax: {type(node).__name__}")


def compile_expr(src: str, names):
    """Safe-compile `src` over the given variable names -> callable(dict of arrays) -> array."""
    names = frozenset(names)
    fn = _build(parse_expr(src, names), names)

    def run(ns: dict):
        with np.errstate(all="ignore"):
            return fn(ns)

    return run


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping: dict):
        self.mapping = mapping

    def visit_Name(self, node):
        if node.id in self.mapping:
            return ast.parse(self.mapping[node.id], mode="eval").body
        return node


def render_expr(src: str, names, mapping: dict) -> str:
    """The expression as text with variables replaced (surface names, unit conversions)."""
    tree = _Rename(mapping).visit(copy.deepcopy(parse_expr(src, names)))
    return ast.unparse(ast.fix_missing_locations(tree))


__all__ = ["CONSTS", "FUNCS", "RESERVED", "SpecError", "compile_expr", "parse_expr", "render_expr"]
