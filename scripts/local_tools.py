# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Typed Allowlisted Tool Registry & JSON Schema Contract for Local Voice Actions.

Provides:
- Explicit `RiskTier` classification (`READ_ONLY` vs. `SIDE_EFFECT`).
- Strictly typed `ToolParamSpec` validation (types, numeric bounds, string length/regex/enum,
  control-character blocking, rejection of unknown/injected keys, bool-as-int guard).
- Non-blocking timeout-isolated execution via daemon worker threads (`never shell=True`).
- OpenAI/Ollama `/api/chat`-compatible JSON schema export for `qwen3:4b-instruct` tool calling.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Literal


DEFAULT_TOOL_TIMEOUT_SEC = 5.0
TOOL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
PARAM_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
INT_STRING_PATTERN = re.compile(r"^[+-]?\d+$")

ParamType = Literal["string", "integer", "number", "boolean"]
ToolHandler = Callable[..., dict[str, Any]]


class RiskTier(str, Enum):
    """Safety tier dictating whether a tool requires explicit user confirmation."""

    READ_ONLY = "READ_ONLY"
    SIDE_EFFECT = "SIDE_EFFECT"

    @property
    def requires_confirmation(self) -> bool:
        """Return True when invoking this tier modifies state or external apps."""
        return self is RiskTier.SIDE_EFFECT


class ToolValidationError(ValueError):
    """Raised when tool registration or invocation arguments violate the schema contract."""


def _has_disallowed_control_chars(value: str, *, allow_newlines: bool) -> bool:
    """Return True if string contains null bytes or unsafe control characters."""
    for ch in value:
        code = ord(ch)
        if code == 0 or code == 127:
            return True
        if code < 32:
            if allow_newlines and ch in ("\n", "\r", "\t"):
                continue
            return True
    return False


@dataclass(frozen=True)
class ToolParamSpec:
    """Typed parameter definition with Ollama JSON Schema export and runtime validation."""

    name: str
    param_type: ParamType
    description: str
    required: bool = True
    default: Any = None
    enum: tuple[str, ...] | None = None
    min_value: float | None = None
    max_value: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    allow_control_chars: bool = False

    def __post_init__(self) -> None:
        if not PARAM_NAME_PATTERN.fullmatch(self.name):
            raise ToolValidationError(f"Invalid parameter name {self.name!r}.")
        if self.param_type not in ("string", "integer", "number", "boolean"):
            raise ToolValidationError(f"Unsupported parameter type {self.param_type!r}.")
        if self.enum is not None and len(self.enum) == 0:
            raise ToolValidationError(f"Parameter {self.name!r} enum cannot be empty.")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ToolValidationError(f"Parameter {self.name!r} min_value exceeds max_value.")
        if (
            self.min_length is not None
            and self.max_length is not None
            and self.min_length > self.max_length
        ):
            raise ToolValidationError(f"Parameter {self.name!r} min_length exceeds max_length.")
        if self.pattern is not None:
            re.compile(self.pattern)

    def validate_and_coerce(self, raw_value: Any) -> Any:
        """Validate and coerce an untrusted argument value against this spec."""
        if raw_value is None:
            raise ToolValidationError(f"Argument '{self.name}' cannot be null.")

        if self.param_type == "boolean":
            if isinstance(raw_value, bool):
                return raw_value
            if isinstance(raw_value, str):
                norm = raw_value.strip().lower()
                if norm == "true":
                    return True
                if norm == "false":
                    return False
            raise ToolValidationError(f"Argument '{self.name}' must be a boolean.")

        if self.param_type == "integer":
            if isinstance(raw_value, bool):
                raise ToolValidationError(f"Argument '{self.name}' must be an integer, not boolean.")
            if isinstance(raw_value, int):
                coerced_int = raw_value
            elif isinstance(raw_value, float):
                if not math.isfinite(raw_value) or not raw_value.is_integer():
                    raise ToolValidationError(f"Argument '{self.name}' must be a whole integer.")
                coerced_int = int(raw_value)
            elif isinstance(raw_value, str) and INT_STRING_PATTERN.fullmatch(raw_value.strip()):
                coerced_int = int(raw_value.strip())
            else:
                raise ToolValidationError(f"Argument '{self.name}' must be an integer.")
            self._check_numeric_bounds(float(coerced_int))
            return coerced_int

        if self.param_type == "number":
            if isinstance(raw_value, bool):
                raise ToolValidationError(f"Argument '{self.name}' must be a number, not boolean.")
            if isinstance(raw_value, (int, float)):
                coerced_num = float(raw_value)
            elif isinstance(raw_value, str):
                stripped = raw_value.strip()
                if not stripped:
                    raise ToolValidationError(f"Argument '{self.name}' must be a number.")
                try:
                    coerced_num = float(stripped)
                except ValueError as err:
                    raise ToolValidationError(f"Argument '{self.name}' must be a finite number.") from err
            else:
                raise ToolValidationError(f"Argument '{self.name}' must be a number.")
            if not math.isfinite(coerced_num):
                raise ToolValidationError(f"Argument '{self.name}' must be finite.")
            self._check_numeric_bounds(coerced_num)
            return coerced_num

        # String validation
        if not isinstance(raw_value, str):
            raise ToolValidationError(f"Argument '{self.name}' must be a string.")
        if _has_disallowed_control_chars(raw_value, allow_newlines=self.allow_control_chars):
            raise ToolValidationError(f"Argument '{self.name}' contains disallowed control characters.")
        text = raw_value.strip()
        if self.min_length is not None and len(text) < self.min_length:
            raise ToolValidationError(
                f"Argument '{self.name}' length {len(text)} is below minimum {self.min_length}."
            )
        if self.max_length is not None and len(text) > self.max_length:
            raise ToolValidationError(
                f"Argument '{self.name}' length {len(text)} exceeds maximum {self.max_length}."
            )
        if self.enum is not None and text not in self.enum:
            allowed = ", ".join(self.enum)
            raise ToolValidationError(f"Argument '{self.name}'={text!r} must be one of: {allowed}.")
        if self.pattern is not None and re.fullmatch(self.pattern, text) is None:
            raise ToolValidationError(f"Argument '{self.name}'={text!r} failed format validation.")
        return text

    def _check_numeric_bounds(self, val: float) -> None:
        if self.min_value is not None and val < self.min_value:
            raise ToolValidationError(
                f"Argument '{self.name}'={val:g} is below minimum {self.min_value:g}."
            )
        if self.max_value is not None and val > self.max_value:
            raise ToolValidationError(
                f"Argument '{self.name}'={val:g} exceeds maximum {self.max_value:g}."
            )

    def to_json_schema(self) -> dict[str, Any]:
        """Serialize parameter specification into JSON Schema property fields."""
        schema: dict[str, Any] = {
            "type": self.param_type,
            "description": self.description,
        }
        if self.enum is not None:
            schema["enum"] = list(self.enum)
        if self.min_value is not None:
            schema["minimum"] = self.min_value
        if self.max_value is not None:
            schema["maximum"] = self.max_value
        if self.min_length is not None:
            schema["minLength"] = self.min_length
        if self.max_length is not None:
            schema["maxLength"] = self.max_length
        if self.pattern is not None:
            schema["pattern"] = self.pattern
        return schema


@dataclass(frozen=True)
class ToolResult:
    """Structured outcome returned by `ToolRegistry.execute()`."""

    tool_name: str
    ok: bool
    risk_tier: RiskTier
    output: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    error: str = ""
    elapsed_ms: float = 0.0
    timed_out: bool = False
    confirmation_required: bool = False
    confirmed: bool = True

    def to_message_content(self) -> str:
        """Format compact JSON tool output for downstream LLM `role='tool'` turns."""
        payload: dict[str, Any] = {
            "tool": self.tool_name,
            "ok": self.ok,
            "risk_tier": self.risk_tier.value,
            "summary": self.summary,
            "output": self.output,
        }
        if self.error:
            payload["error"] = self.error
        return json.dumps(payload, ensure_ascii=False)


@dataclass(frozen=True)
class ToolSpec:
    """Allowlisted tool contract binding metadata, parameter schemas, and callable handler."""

    name: str
    description: str
    risk_tier: RiskTier
    handler: ToolHandler
    params: tuple[ToolParamSpec, ...] = ()
    timeout_sec: float = DEFAULT_TOOL_TIMEOUT_SEC

    def __post_init__(self) -> None:
        if not TOOL_NAME_PATTERN.fullmatch(self.name):
            raise ToolValidationError(
                f"Invalid tool name {self.name!r}; must match {TOOL_NAME_PATTERN.pattern}."
            )
        if not self.description.strip():
            raise ToolValidationError(f"Tool {self.name!r} requires a non-empty description.")
        if self.timeout_sec <= 0.0 or not math.isfinite(self.timeout_sec):
            raise ToolValidationError(f"Tool {self.name!r} timeout_sec must be > 0.")
        seen: set[str] = set()
        for spec in self.params:
            if spec.name in seen:
                raise ToolValidationError(
                    f"Duplicate parameter {spec.name!r} declared on tool {self.name!r}."
                )
            seen.add(spec.name)

    def validate_arguments(self, raw_arguments: dict[str, Any] | None) -> dict[str, Any]:
        """Validate, bound-check, and populate defaults for a raw tool call argument dict."""
        if raw_arguments is None:
            args_map: dict[str, Any] = {}
        elif isinstance(raw_arguments, dict):
            args_map = raw_arguments
        else:
            raise ToolValidationError(f"Tool '{self.name}' arguments must be a JSON object.")

        declared = {p.name: p for p in self.params}
        unknown_keys = sorted(k for k in args_map if k not in declared)
        if unknown_keys:
            raise ToolValidationError(
                f"Unexpected argument(s) for tool '{self.name}': {', '.join(unknown_keys)}."
            )

        validated: dict[str, Any] = {}
        for param in self.params:
            if param.name in args_map:
                validated[param.name] = param.validate_and_coerce(args_map[param.name])
            elif param.required:
                raise ToolValidationError(
                    f"Missing required argument '{param.name}' for tool '{self.name}'."
                )
            elif param.default is not None:
                validated[param.name] = param.validate_and_coerce(param.default)
        return validated

    def to_ollama_schema(self) -> dict[str, Any]:
        """Export OpenAI/Ollama `/api/chat` tool function schema."""
        properties = {param.name: param.to_json_schema() for param in self.params}
        required = [param.name for param in self.params if param.required]
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description.strip(),
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }


class ToolRegistry:
    """Allowlist-only local tool registry with typed validation, confirmation checks, and timeouts."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec, *, replace: bool = False) -> ToolSpec:
        """Register an allowlisted tool contract cleanly."""
        if not replace and spec.name in self._tools:
            raise ToolValidationError(f"Tool '{spec.name}' is already registered.")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        """Return registered ToolSpec if allowlisted, else None."""
        return self._tools.get(name)

    def names(self) -> tuple[str, ...]:
        """Return registered allowlisted tool names in registration order."""
        return tuple(self._tools.keys())

    def ollama_tools(self, names: Iterable[str] | None = None) -> list[dict[str, Any]]:
        """Return Ollama `/api/chat` `tools` definitions for all or selected allowlisted tools."""
        if names is None:
            selected = self._tools.values()
        else:
            selected = [self._tools[n] for n in names if n in self._tools]
        return [spec.to_ollama_schema() for spec in selected]

    def validate_call(
        self,
        name: str,
        arguments: dict[str, Any] | str | None = None,
    ) -> tuple[ToolSpec, dict[str, Any]]:
        """Validate allowlist membership, JSON payload shape, and typed parameters without executing."""
        spec = self._tools.get(name)
        if spec is None:
            raise ToolValidationError(f"Tool '{name}' is not allowlisted.")

        if isinstance(arguments, str):
            stripped = arguments.strip()
            if not stripped:
                parsed: dict[str, Any] | None = {}
            else:
                try:
                    loaded = json.loads(stripped)
                except json.JSONDecodeError as err:
                    raise ToolValidationError(
                        f"Tool '{name}' received invalid JSON arguments: {err}"
                    ) from err
                if not isinstance(loaded, dict):
                    raise ToolValidationError(f"Tool '{name}' arguments JSON must decode to an object.")
                parsed = loaded
        else:
            parsed = arguments

        return spec, spec.validate_arguments(parsed)

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | str | None = None,
        *,
        confirmed: bool = False,
        timeout_sec: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ToolResult:
        """Validate arguments, enforce `SIDE_EFFECT` confirmation, and execute within `timeout_sec`."""
        t0 = time.perf_counter()
        try:
            spec, validated_args = self.validate_call(name, arguments)
        except ToolValidationError as err:
            existing = self._tools.get(name)
            return ToolResult(
                tool_name=name,
                ok=False,
                risk_tier=existing.risk_tier if existing is not None else RiskTier.SIDE_EFFECT,
                error=str(err),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if spec.risk_tier.requires_confirmation and confirmed is not True:
            return ToolResult(
                tool_name=spec.name,
                ok=False,
                risk_tier=spec.risk_tier,
                output={"proposed_arguments": validated_args},
                summary=f"Confirmation required before running '{spec.name}'.",
                error=f"Tool '{spec.name}' requires explicit spoken/user confirmation before execution.",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                confirmation_required=True,
                confirmed=False,
            )

        effective_timeout = spec.timeout_sec if timeout_sec is None else float(timeout_sec)
        if effective_timeout <= 0.0 or not math.isfinite(effective_timeout):
            effective_timeout = spec.timeout_sec

        outcome: dict[str, Any] = {}
        err_box: list[BaseException] = []

        expired = threading.Event()

        def _invoke() -> None:
            try:
                if expired.is_set() or (cancel_event is not None and cancel_event.is_set()):
                    raise RuntimeError("Tool cancelled before dispatch")
                res = spec.handler(**validated_args)
                if not isinstance(res, dict):
                    raise TypeError(
                        f"Tool '{spec.name}' handler must return a dict, got {type(res).__name__}."
                    )
                outcome.update(res)
            except BaseException as exc:
                err_box.append(exc)

        worker = threading.Thread(
            target=_invoke,
            daemon=True,
            name=f"LocalTool-{spec.name}",
        )
        worker.start()
        worker.join(timeout=effective_timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if worker.is_alive():
            expired.set()
            return ToolResult(
                tool_name=spec.name,
                ok=False,
                risk_tier=spec.risk_tier,
                error=f"Tool '{spec.name}' timed out after {effective_timeout:.2f}s.",
                elapsed_ms=elapsed_ms,
                timed_out=True,
                confirmed=True,
            )

        if err_box:
            exc = err_box[0]
            return ToolResult(
                tool_name=spec.name,
                ok=False,
                risk_tier=spec.risk_tier,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_ms=elapsed_ms,
                confirmed=True,
            )

        summary = str(outcome.get("summary") or f"Executed {spec.name} successfully.").strip()
        return ToolResult(
            tool_name=spec.name,
            ok=True,
            risk_tier=spec.risk_tier,
            output=outcome,
            summary=summary,
            elapsed_ms=elapsed_ms,
            confirmed=True,
        )


def run_self_tests() -> bool:
    """Verify Stage 25.1 ToolRegistry schema export, bounds validation, tiers, and timeouts."""
    print("=" * 72)
    print(" Stage 25.1: Typed Allowlisted ToolRegistry Verification Battery")
    print("=" * 72)

    registry = ToolRegistry()

    def _read_status(unit: str = "percent") -> dict[str, Any]:
        return {"battery": 88, "unit": unit, "summary": f"Battery is 88 {unit}."}

    def _set_timer(duration_minutes: float, label: str = "timer") -> dict[str, Any]:
        return {
            "duration_minutes": duration_minutes,
            "label": label,
            "summary": f"Set {label} for {duration_minutes:g} minutes.",
        }

    def _slow_tool() -> dict[str, Any]:
        time.sleep(0.4)
        return {"summary": "Finished slowly."}

    registry.register(
        ToolSpec(
            name="get_battery_status",
            description="Read current Mac battery percentage.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_read_status,
            params=(
                ToolParamSpec(
                    name="unit",
                    param_type="string",
                    description="Display unit for battery level.",
                    required=False,
                    default="percent",
                    enum=("percent", "fraction"),
                ),
            ),
        )
    )
    registry.register(
        ToolSpec(
            name="set_countdown_timer",
            description="Create a local countdown timer in minutes.",
            risk_tier=RiskTier.SIDE_EFFECT,
            handler=_set_timer,
            params=(
                ToolParamSpec(
                    name="duration_minutes",
                    param_type="number",
                    description="Timer length in minutes (0.1 to 1440).",
                    required=True,
                    min_value=0.1,
                    max_value=1440.0,
                ),
                ToolParamSpec(
                    name="label",
                    param_type="string",
                    description="Optional short timer label.",
                    required=False,
                    default="timer",
                    min_length=1,
                    max_length=40,
                    pattern=r"[A-Za-z0-9 _-]+",
                ),
            ),
        )
    )
    registry.register(
        ToolSpec(
            name="slow_diagnostic",
            description="Slow diagnostic tool used for timeout isolation verification.",
            risk_tier=RiskTier.READ_ONLY,
            handler=_slow_tool,
            timeout_sec=0.05,
        )
    )

    # Test 1: Ollama JSON Schema contract
    schemas = registry.ollama_tools()
    assert len(schemas) == 3
    timer_schema = schemas[1]
    assert timer_schema["type"] == "function"
    assert timer_schema["function"]["name"] == "set_countdown_timer"
    params_schema = timer_schema["function"]["parameters"]
    assert params_schema["required"] == ["duration_minutes"]
    assert params_schema["additionalProperties"] is False
    assert params_schema["properties"]["duration_minutes"]["minimum"] == 0.1
    assert params_schema["properties"]["duration_minutes"]["maximum"] == 1440.0
    print("  [Pass 1/6] Ollama JSON schema contract verified cleanly.")

    # Test 2: Non-allowlisted / injected tool rejection & shell safety
    bad_tool = registry.execute("rm_rf_root", {"cmd": "rm -rf /"})
    assert not bad_tool.ok and "not allowlisted" in bad_tool.error
    print("  [Pass 2/6] Unknown / non-allowlisted tool call blocked cleanly.")

    # Test 3: Parameter bounds, type guards, control chars & unexpected keys
    assert not registry.execute("set_countdown_timer", {}).ok
    assert not registry.execute("set_countdown_timer", {"duration_minutes": -5}).ok
    assert not registry.execute("set_countdown_timer", {"duration_minutes": True}, confirmed=True).ok
    assert not registry.execute("set_countdown_timer", {"duration_minutes": float("nan")}, confirmed=True).ok
    assert not registry.execute(
        "set_countdown_timer",
        {"duration_minutes": 5, "label": "tea; rm -rf"},
        confirmed=True,
    ).ok
    assert not registry.execute(
        "set_countdown_timer",
        {"duration_minutes": 5, "extra_shell": "echo pwn"},
        confirmed=True,
    ).ok
    assert not registry.execute(
        "set_countdown_timer",
        {"duration_minutes": 5, "label": "tea\x00"},
        confirmed=True,
    ).ok
    print("  [Pass 3/6] Schema coercion, bounds, bool guard, pattern, and unexpected-key rejection verified.")

    # Test 4: Risk tier enforcement (READ_ONLY immediate vs SIDE_EFFECT gated)
    ro_res = registry.execute("get_battery_status")
    assert ro_res.ok and ro_res.risk_tier is RiskTier.READ_ONLY
    assert ro_res.output["unit"] == "percent"
    assert json.loads(ro_res.to_message_content())["tool"] == "get_battery_status"

    # Invalid arguments must fail validation even before requesting confirmation
    se_bad = registry.execute("set_countdown_timer", {"duration_minutes": 0.0}, confirmed=False)
    assert not se_bad.ok and not se_bad.confirmation_required

    se_unconfirmed = registry.execute("set_countdown_timer", '{"duration_minutes": "15", "label": "pasta"}')
    assert not se_unconfirmed.ok and se_unconfirmed.confirmation_required and not se_unconfirmed.confirmed

    se_confirmed = registry.execute(
        "set_countdown_timer",
        {"duration_minutes": "15", "label": "pasta"},
        confirmed=True,
    )
    assert se_confirmed.ok and se_confirmed.output["duration_minutes"] == 15.0
    assert se_confirmed.output["label"] == "pasta"
    print("  [Pass 4/6] RiskTier gate verified (READ_ONLY immediate; SIDE_EFFECT confirmation-gated).")

    # Test 5: Non-blocking timeout isolation
    t_start = time.perf_counter()
    slow_res = registry.execute("slow_diagnostic")
    elapsed_s = time.perf_counter() - t_start
    assert not slow_res.ok and slow_res.timed_out is True and elapsed_s < 0.25
    print(f"  [Pass 5/6] Execution timeout isolated cleanly in {slow_res.elapsed_ms:.1f} ms (< 250 ms).")

    # Test 6: AST-verified zero arbitrary shell execution / dynamic code eval in local_tools.py
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                raise AssertionError(f"Disallowed builtin call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "system":
                raise AssertionError("Disallowed system() call")
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    raise AssertionError("Disallowed subprocess call with shell=True")
    print("  [Pass 6/6] AST-verified zero-arbitrary-shell / no-eval contract passed.")

    print("=" * 72)
    print("  >>> ALL 6 STAGE 25.1 TOOL REGISTRY VERIFICATION TESTS PASSED! <<<")
    print("=" * 72)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Allowlisted local tool registry & schema contract.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="run automated Stage 25.1 ToolRegistry contract & security verification tests",
    )
    args = parser.parse_args()
    if args.test:
        sys.exit(0 if run_self_tests() else 1)
    parser.print_help()


if __name__ == "__main__":
    main()
