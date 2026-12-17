"""Safe Python AST-based query validator and DataFrame boolean mask evaluator.

Replaces unsanitized ``DataFrame.query()`` and MNE string metadata indexing
``epochs[query]`` with a strict allowlist evaluator using Python's ``ast``
module (no third-party dependencies beyond pandas/numpy).
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd

_ALLOWED_CMP_OPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


_MAX_AST_DEPTH = 64


def _preprocess_backticks(query: str) -> tuple[str, dict[str, str]]:
    """Replace backticked column names outside string literals with synthetic identifiers.

    Also rejects ``@`` variable references outside string literals and properly tracks
    both single-quoted and triple-quoted Python string literals.
    """
    out: list[str] = []
    col_map: dict[str, str] = {}
    i = 0
    n = len(query)
    in_quote: str | None = None
    col_idx = 0

    while i < n:
        ch = query[i]
        if in_quote is not None:
            if ch == "\\" and i + 1 < n:
                out.append(ch)
                out.append(query[i + 1])
                i += 2
                continue
            qlen = len(in_quote)
            if query[i : i + qlen] == in_quote:
                out.append(in_quote)
                in_quote = None
                i += qlen
                continue
            out.append(ch)
            i += 1
            continue

        if ch == "#":
            end_line = query.find("\n", i)
            if end_line == -1:
                break
            out.append("\n")
            i = end_line + 1
            continue

        if ch in ("'", '"'):
            if query[i : i + 3] in ("'''", '"""'):
                in_quote = query[i : i + 3]
                out.append(in_quote)
                i += 3
            else:
                in_quote = ch
                out.append(ch)
                i += 1
            continue

        if ch == "@":
            raise ValueError(f"Unsafe query {query!r}: '@' variable references are not allowed")

        if ch == "`":
            end = query.find("`", i + 1)
            if end == -1:
                raise ValueError(f"Invalid query {query!r}: unclosed backtick")
            col_name = query[i + 1 : end]
            if not col_name:
                raise ValueError(f"Invalid query {query!r}: empty backticked column name")
            ident = f"__bp_col_{col_idx}__"
            while ident in query or ident in col_map:
                col_idx += 1
                ident = f"__bp_col_{col_idx}__"
            col_idx += 1
            col_map[ident] = col_name
            if out and (out[-1][-1].isalnum() or out[-1][-1] == "_"):
                out.append(" ")
            out.append(ident)
            if end + 1 < n and (query[end + 1].isalnum() or query[end + 1] == "_"):
                out.append(" ")
            i = end + 1
            continue

        out.append(ch)
        i += 1

    if in_quote is not None:
        raise ValueError(f"Invalid query {query!r}: unclosed string literal")

    return "".join(out), col_map


def _is_allowed_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and (node.value is None or type(node.value) in (bool, int, float, str))


def _validate_literal(node: ast.AST) -> None:
    if _is_allowed_constant(node):
        return
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return
    raise ValueError(f"Unsafe or unsupported literal in query: {type(node).__name__} is not allowed")


def _validate_node(node: ast.AST) -> None:
    stack: list[tuple[ast.AST, int]] = [(node, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > _MAX_AST_DEPTH:
            raise ValueError(f"Query exceeds maximum nesting depth ({_MAX_AST_DEPTH})")
        if isinstance(cur, ast.Expression):
            stack.append((cur.body, depth + 1))
            continue
        if isinstance(cur, ast.BoolOp):
            if not isinstance(cur.op, (ast.And, ast.Or)):
                raise ValueError(f"Unsafe or unsupported boolean operator {type(cur.op).__name__} in query")
            for value in cur.values:
                stack.append((value, depth + 1))
            continue
        if isinstance(cur, ast.UnaryOp):
            if isinstance(cur.op, ast.Not):
                stack.append((cur.operand, depth + 1))
                continue
            if (
                isinstance(cur.op, (ast.UAdd, ast.USub))
                and isinstance(cur.operand, ast.Constant)
                and type(cur.operand.value) in (int, float)
            ):
                continue
            raise ValueError(f"Unsafe or unsupported unary operator {type(cur.op).__name__} in query")
        if isinstance(cur, ast.Compare):
            stack.append((cur.left, depth + 1))
            for op, comparator in zip(cur.ops, cur.comparators):
                if not isinstance(op, _ALLOWED_CMP_OPS):
                    raise ValueError(f"Unsafe or unsupported comparison operator {type(op).__name__} in query")
                stack.append((comparator, depth + 1))
            continue
        if isinstance(cur, ast.Name):
            if not isinstance(cur.ctx, ast.Load):
                raise ValueError("Unsafe query: only load references are allowed")
            continue
        if _is_allowed_constant(cur):
            continue
        if isinstance(cur, (ast.List, ast.Tuple)):
            for elt in cur.elts:
                _validate_literal(elt)
            continue
        raise ValueError(f"Unsafe or unsupported syntax in query: {type(cur).__name__} is not allowed")


def _parse_and_validate(query: str) -> tuple[ast.Expression, dict[str, str]]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string")
    preprocessed, col_map = _preprocess_backticks(query)
    try:
        tree = ast.parse(preprocessed, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid query syntax {query!r}: {exc.msg}") from exc
    except (RecursionError, MemoryError) as exc:
        raise ValueError(f"Query exceeds maximum nesting depth: {query[:80]!r}") from exc
    _validate_node(tree)
    return tree, col_map


def validate_query(query: str) -> ast.Expression:
    """Validate that ``query`` uses only the safe AST subset; raise ``ValueError`` otherwise."""
    tree, _ = _parse_and_validate(query)
    return tree


def _to_bool_series(val: Any, index: pd.Index) -> pd.Series:
    if isinstance(val, pd.Series):
        return val.fillna(False).astype(bool)
    if isinstance(val, (bool, np.bool_)):
        return pd.Series(bool(val), index=index, dtype=bool)
    raise ValueError(f"Query predicate must evaluate to a boolean mask, got {type(val).__name__}")


def _eval_node(node: ast.AST, df: pd.DataFrame, col_map: dict[str, str], query: str) -> Any:
    if isinstance(node, ast.Name):
        col = col_map.get(node.id, node.id)
        if col not in df.columns:
            raise ValueError(f"Unknown column {col!r} in query {query!r}; available: {list(df.columns)}")
        return df[col]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return -_eval_node(node.operand, df, col_map, query)
        if isinstance(node.op, ast.UAdd):
            return +_eval_node(node.operand, df, col_map, query)
        if isinstance(node.op, ast.Not):
            return ~_to_bool_series(_eval_node(node.operand, df, col_map, query), df.index)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(elt, df, col_map, query) for elt in node.elts]
    if isinstance(node, ast.BoolOp):
        masks = [_to_bool_series(_eval_node(v, df, col_map, query), df.index) for v in node.values]
        result = masks[0]
        if isinstance(node.op, ast.And):
            for m in masks[1:]:
                result = result & m
        else:
            for m in masks[1:]:
                result = result | m
        return result
    if isinstance(node, ast.Compare):
        cur = _eval_node(node.left, df, col_map, query)
        combined: pd.Series | None = None
        for op, comp_node in zip(node.ops, node.comparators):
            rhs = _eval_node(comp_node, df, col_map, query)
            if isinstance(op, ast.Eq):
                if rhs is None and isinstance(cur, pd.Series):
                    step = cur.isna()
                elif cur is None and isinstance(rhs, pd.Series):
                    step = rhs.isna()
                else:
                    step = cur == rhs
            elif isinstance(op, ast.NotEq):
                if rhs is None and isinstance(cur, pd.Series):
                    step = cur.notna()
                elif cur is None and isinstance(rhs, pd.Series):
                    step = rhs.notna()
                else:
                    step = cur != rhs
            elif isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                if isinstance(cur, (list, tuple)) or isinstance(rhs, (list, tuple)):
                    raise ValueError(f"Ordering comparison against list/tuple is not allowed in query {query!r}")
                if isinstance(op, ast.Lt):
                    step = cur < rhs
                elif isinstance(op, ast.LtE):
                    step = cur <= rhs
                elif isinstance(op, ast.Gt):
                    step = cur > rhs
                else:
                    step = cur >= rhs
            elif isinstance(op, (ast.In, ast.NotIn)):
                if not isinstance(rhs, (list, tuple)):
                    raise ValueError(f"'in'/'not in' right-hand side must be a list or tuple in query {query!r}")
                if isinstance(cur, pd.Series):
                    step = cur.isin(rhs)
                else:
                    step = cur in rhs
                if isinstance(op, ast.NotIn):
                    step = ~step if isinstance(step, pd.Series) else (not step)
            else:
                raise ValueError(f"Unsupported comparison operator {type(op).__name__} in query {query!r}")
            step_mask = _to_bool_series(step, df.index)
            combined = step_mask if combined is None else (combined & step_mask)
            cur = rhs
        assert combined is not None
        return combined
    raise ValueError(f"Unsupported AST node {type(node).__name__} in query {query!r}")


def eval_query_mask(df: pd.DataFrame, query: str) -> pd.Series:
    """Validate and evaluate ``query`` against ``df``, returning a boolean ``pd.Series`` mask."""
    tree, col_map = _parse_and_validate(query)
    result = _eval_node(tree.body, df, col_map, query)
    return _to_bool_series(result, df.index)


def filter_dataframe(df: pd.DataFrame, query: str | None) -> pd.DataFrame:
    """Return a filtered copy of ``df`` using the safe AST query evaluator."""
    if not query:
        return df.copy()
    mask = eval_query_mask(df, query)
    return df.loc[mask].copy()
