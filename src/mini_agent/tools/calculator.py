"""Safe AST-based math calculator tool (never uses eval)."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable

from pydantic import BaseModel, Field

from mini_agent.tools.base import BaseTool, ToolContext

_MAX_EXPONENT = 1000
_MAX_EXPR_LENGTH = 256
_MAX_AST_NODES = 64
_MAX_AST_DEPTH = 12
_MAX_LOG10_MAGNITUDE = 100.0

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": math.pow,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _validate_ast_limits(root: ast.AST) -> None:
    node_count = 0
    stack: list[tuple[ast.AST, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise ValueError(f"Expression complexity exceeds safe node limit ({_MAX_AST_NODES}).")
        if depth > _MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting exceeds safe depth limit ({_MAX_AST_DEPTH}).")
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))


def _check_power_safe(base: float | int, exp: float | int) -> None:
    if abs(exp) > _MAX_EXPONENT:
        raise ValueError(f"Exponent {exp} exceeds safe limit ({_MAX_EXPONENT}).")
    if exp > 0 and abs(base) > 1:
        if exp * math.log10(abs(base)) > _MAX_LOG10_MAGNITUDE:
            raise ValueError("Power result exceeds safe magnitude limit.")


def safe_eval_math(expression: str) -> float | int:
    """Evaluate a pure mathematical expression via AST allowlist with DoS limits."""
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Expression cannot be empty.")
    if len(cleaned) > _MAX_EXPR_LENGTH:
        raise ValueError(f"Expression length exceeds safe limit ({_MAX_EXPR_LENGTH} chars).")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math syntax: {exc.msg}") from exc
    _validate_ast_limits(tree.body)
    result = _eval_node(tree.body)
    if not math.isfinite(result):
        raise ValueError("Result is not finite.")
    return result


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"Unsupported identifier: '{node.id}'")

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            _check_power_safe(left, right)
        return op(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Only whitelisted math function calls are allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in math expressions.")
        fn = _SAFE_FUNCS[node.func.id]
        args = [_eval_node(arg) for arg in node.args]
        if node.func.id == "pow" and len(args) >= 2:
            _check_power_safe(args[0], args[1])
        return fn(*args)

    raise ValueError(f"Disallowed expression node: {type(node).__name__}")


class CalculatorArgs(BaseModel):
    expression: str = Field(
        description="Mathematical expression to evaluate safely, e.g. '(12 + 8) * 3 / 4' or 'sqrt(144)'."
    )


class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Safely evaluate arithmetic and basic math expressions using an AST parser."
    args_schema = CalculatorArgs

    def execute(self, args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, CalculatorArgs)
        result = safe_eval_math(args.expression)
        return {"ok": True, "expression": args.expression, "result": result}
