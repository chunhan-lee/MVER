"""Whitelisted AST evaluator for raster-calculator-style VI formulas.

Never uses `eval`/`exec` (security rule) — formulas are parsed with `ast.parse`
(parsing only, not execution) and walked against an explicit allowlist before
a plain recursive evaluator runs them over numpy arrays.
"""
from __future__ import annotations

import ast
import functools
import logging
from typing import Callable, Sequence

import numpy as np

from pipeline.vi_calculation.indices import _safe_divide

logger = logging.getLogger(__name__)

__all__ = ["FormulaError", "validate_formula", "compile_formula"]


class FormulaError(ValueError):
    """Raised when a formula fails validation or cannot be compiled."""


# Fixed M3M band parameters (matches the register_vi function signature).
_BAND_PARAMS = ("green", "red", "red_edge", "nir")


def _normalize(token: str) -> str:
    return token.lower().replace("_", "")


_FIXED_BAND_ALIASES = {_normalize(p): p for p in _BAND_PARAMS}

_FUNCS: dict[str, Callable] = {
    "sqrt": np.sqrt,
    "abs": np.abs,
    "min": lambda *args: functools.reduce(np.minimum, args),
    "max": lambda *args: functools.reduce(np.maximum, args),
}


def _parse(formula: str) -> ast.Expression:
    try:
        return ast.parse(formula.replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"Invalid syntax: {exc.msg}") from exc


def _validate_node(node: ast.AST, allowed: set[str]) -> None:
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            raise FormulaError(f"Operator not allowed: {type(node.op).__name__}")
        _validate_node(node.left, allowed)
        _validate_node(node.right, allowed)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.USub):
            raise FormulaError(f"Unary operator not allowed: {type(node.op).__name__}")
        _validate_node(node.operand, allowed)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise FormulaError(f"Only these functions are allowed: {sorted(_FUNCS)}")
        if node.keywords:
            raise FormulaError("Keyword arguments are not allowed")
        if not node.args:
            raise FormulaError(f"{node.func.id}() needs at least one argument")
        for arg in node.args:
            _validate_node(arg, allowed)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise FormulaError(f"Only numeric literals are allowed, got: {node.value!r}")
    elif isinstance(node, ast.Name):
        if _normalize(node.id) not in allowed:
            raise FormulaError(f"Unknown token: '{node.id}'")
    else:
        raise FormulaError(f"Disallowed expression: {type(node).__name__}")


def validate_formula(formula: str, bands: Sequence[str]) -> None:
    """Raise FormulaError(message) if invalid; return None if OK."""
    if not formula or not formula.strip():
        raise FormulaError("Formula is empty")
    allowed = {_normalize(b) for b in bands}
    tree = _parse(formula)
    _validate_node(tree.body, allowed)


def _evaluate(node: ast.AST, values: dict[str, np.ndarray]):
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left, values)
        right = _evaluate(node.right, values)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return _safe_divide(np.asarray(left), np.asarray(right))
        return np.asarray(left, dtype=np.float64) ** right  # ast.Pow
    if isinstance(node, ast.UnaryOp):
        return -_evaluate(node.operand, values)
    if isinstance(node, ast.Call):
        args = [_evaluate(arg, values) for arg in node.args]
        return _FUNCS[node.func.id](*args)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return values[_normalize(node.id)]
    raise FormulaError(f"Disallowed expression: {type(node).__name__}")


def compile_formula(formula: str) -> Callable[..., np.ndarray]:
    """Return f(green, red, red_edge, nir) -> ndarray using safe AST eval."""
    tree = _parse(formula)
    _validate_node(tree.body, set(_FIXED_BAND_ALIASES))

    def vi_func(
        *, green: np.ndarray, red: np.ndarray, red_edge: np.ndarray, nir: np.ndarray,
    ) -> np.ndarray:
        values = {"green": green, "red": red, "rededge": red_edge, "nir": nir}
        with np.errstate(divide="ignore", invalid="ignore"):
            result = _evaluate(tree.body, values)
        return np.asarray(result, dtype=np.float32)

    return vi_func
