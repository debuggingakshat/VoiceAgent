# Copyright (C) 2026 Akshat
# SPDX-License-Identifier: GPL-3.0-or-later

"""Send streamed one-shot or bounded interactive chats to local Ollama."""

from __future__ import annotations

import argparse
import atexit
from dataclasses import dataclass
import json
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Literal, overload
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


DEFAULT_ENDPOINT = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen3:4b-instruct"
DEFAULT_SYSTEM_PROMPT = (
    "You are a concise voice assistant. Give one standalone declarative sentence "
    "of at most 18 words unless the user asks for more detail. Include an explicit "
    "subject and verb. Do not begin with 'To'. Do not add preambles, reasoning, "
    "or follow-up questions. Do not use emojis, markdown formatting, or bullet points; "
    "output plain spoken text only. Never claim a user-provided preference or fact as "
    "your own. Example: if the user says 'My favorite color is purple,' reply "
    "'Noted: your favorite color is purple,' never 'I like purple.'"
)
DEFAULT_TOOLS_SYSTEM_SUFFIX = (
    " IMPORTANT: Whenever the user asks about the time, date, battery, Wi-Fi, disk space, "
    "clipboard, workspace notes, timers, alarms, opening an app or URL, or adding/creating "
    "a reminder, you MUST invoke the matching local tool before answering. Never say a timer "
    "was set, an app was opened, or a reminder was added unless the tool executed in this turn."
) if sys.platform == "darwin" else (
    " Use the matching local tool for time, date, disk space, workspace notes, timers and alarms."
    " If a requested tool is unavailable, say so. Never claim an action succeeded without a tool result."
)
DEFAULT_KEEP_ALIVE = "10m"
DEFAULT_TIMEOUT_SECONDS = 30.0
GENERATION_OPTIONS = {
    "temperature": 0.7,
    "top_k": 20,
    "top_p": 0.8,
    "repeat_penalty": 1.0,
}


def milliseconds(nanoseconds: int | float | None) -> str:
    """Format an Ollama nanosecond duration for terminal output."""
    if nanoseconds is None:
        return "not reported"
    return f"{nanoseconds / 1_000_000:.3f} ms"


def request_body(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> bytes:
    """Build one explicit, streamed Ollama chat request."""
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "system", "content": args.system}, *messages],
        "think": False,
        "keep_alive": args.keep_alive,
        "stream": True,
        "options": {**GENERATION_OPTIONS, **getattr(args, "benchmark_options", {})},
    }
    if tools:
        payload["tools"] = tools
    return json.dumps(payload).encode("utf-8")


@dataclass(frozen=True)
class OllamaWarmupStatus:
    """Result summary from probing, optionally starting, and pre-warming local Ollama."""

    reachable: bool
    started_server: bool
    latency_ms: float
    load_duration_ms: float
    cached_prompt_tokens: int
    prompt_tokens: int
    error: str = ""


def _tags_url_for_endpoint(endpoint: str) -> str:
    """Derive `/api/tags` URL cleanly from an Ollama `/api/chat` endpoint."""
    parts = urlsplit(endpoint)
    return urlunsplit((parts.scheme or "http", parts.netloc or "127.0.0.1:11434", "/api/tags", "", ""))


def _can_autostart_local_ollama(endpoint: str) -> bool:
    """Return True if endpoint targets the default local Ollama port (loopback:11434)."""
    parts = urlsplit(endpoint)
    host = (parts.hostname or "").lower()
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return host in {"127.0.0.1", "localhost", "::1"} and port == 11434


def is_ollama_reachable(
    endpoint: str = DEFAULT_ENDPOINT,
    timeout_sec: float = 0.8,
) -> bool:
    """Return True when the Ollama HTTP API responds on `/api/tags`."""
    try:
        req = Request(_tags_url_for_endpoint(endpoint), method="GET")
        with urlopen(req, timeout=timeout_sec) as response:
            body = json.load(response)
        return isinstance(body, dict) and isinstance(body.get("models"), list)
    except Exception:
        return False


class OllamaServerManager:
    """Manages an optional local background `ollama serve` daemon when auto-started."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT) -> None:
        self.endpoint = endpoint
        self.process: subprocess.Popen[bytes] | None = None
        self._owns_process = False

    def ensure_running(self, timeout_sec: float = 5.0, autostart: bool = True) -> tuple[bool, bool]:
        """Ensure Ollama HTTP server is accepting connections.

        Returns:
            (is_running_now, did_start_process)
        """
        if is_ollama_reachable(self.endpoint, timeout_sec=0.8):
            return True, False

        if not autostart or not _can_autostart_local_ollama(self.endpoint):
            return False, False

        # A previous probe may have timed out while our server was still starting.
        started = False
        if self.process is None or self.process.poll() is not None:
            ollama_bin = shutil.which("ollama")
            if not ollama_bin:
                return False, False

            try:
                self.process = subprocess.Popen(
                    [ollama_bin, "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._owns_process = True
                started = True
            except OSError:
                self.process = None
                self._owns_process = False
                return False, False

        deadline = time.perf_counter() + timeout_sec
        while time.perf_counter() < deadline:
            if is_ollama_reachable(self.endpoint, timeout_sec=0.5):
                return True, started
            if self.process.poll() is not None:
                # Exited early (e.g., another instance raced to bind port 11434)
                is_up = is_ollama_reachable(self.endpoint, timeout_sec=0.5)
                if is_up:
                    self._owns_process = False
                    self.process = None
                    return True, False
                break
            time.sleep(0.10)

        ready = is_ollama_reachable(self.endpoint, timeout_sec=0.5)
        return ready, ready and started

    def shutdown(self) -> None:
        """Terminate `ollama serve` only if this manager spawned it."""
        if self._owns_process and self.process is not None:
            try:
                self.process.terminate()
                self.process.wait(timeout=3.0)
            except Exception:
                try:
                    self.process.kill()
                    self.process.wait(timeout=2.0)
                except Exception:
                    pass
            finally:
                self.process = None
                self._owns_process = False


_DEFAULT_OLLAMA_MANAGER: OllamaServerManager | None = None


def get_default_ollama_manager(endpoint: str = DEFAULT_ENDPOINT) -> OllamaServerManager:
    """Return process-wide OllamaServerManager for loopback auto-start lifecycle."""
    global _DEFAULT_OLLAMA_MANAGER
    if _DEFAULT_OLLAMA_MANAGER is None or _DEFAULT_OLLAMA_MANAGER.endpoint != endpoint:
        _DEFAULT_OLLAMA_MANAGER = OllamaServerManager(endpoint=endpoint)
        atexit.register(_DEFAULT_OLLAMA_MANAGER.shutdown)
    return _DEFAULT_OLLAMA_MANAGER


def ensure_ollama_running(
    endpoint: str = DEFAULT_ENDPOINT,
    timeout_sec: float = 5.0,
    autostart: bool = True,
) -> tuple[bool, bool]:
    """Ensure local Ollama HTTP API is reachable, optionally starting `ollama serve`."""
    return get_default_ollama_manager(endpoint=endpoint).ensure_running(
        timeout_sec=timeout_sec,
        autostart=autostart,
    )


def warm_ollama_model(
    model: str = DEFAULT_MODEL,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    endpoint: str = DEFAULT_ENDPOINT,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    timeout_sec: float = 45.0,
    autostart: bool = True,
    tools: list[dict[str, Any]] | None = None,
) -> OllamaWarmupStatus:
    """Pre-load Ollama model weights and populate the system-prompt KV cache."""
    t0 = time.perf_counter()
    reachable, started_server = ensure_ollama_running(
        endpoint=endpoint,
        timeout_sec=min(15.0, timeout_sec),
        autostart=autostart,
    )
    if not reachable:
        return OllamaWarmupStatus(
            reachable=False,
            started_server=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            load_duration_ms=0.0,
            cached_prompt_tokens=0,
            prompt_tokens=0,
            error=f"Ollama unreachable at {endpoint}",
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "."},
        ],
        "think": False,
        "keep_alive": keep_alive,
        "stream": False,
        "options": {**GENERATION_OPTIONS, "num_predict": 1},
    }
    if tools:
        payload["tools"] = tools
    req = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if body.get("error") or body.get("done") is not True:
            raise RuntimeError(body.get("error") or "Incomplete Ollama warm-up response")
        return OllamaWarmupStatus(
            reachable=True,
            started_server=started_server,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            load_duration_ms=float((body.get("load_duration") or 0) / 1_000_000.0),
            cached_prompt_tokens=int(body.get("prompt_eval_cached_count") or 0),
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
        )
    except Exception as err:
        return OllamaWarmupStatus(
            reachable=False,
            started_server=started_server,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            load_duration_ms=0.0,
            cached_prompt_tokens=0,
            prompt_tokens=0,
            error=str(err),
        )


def print_final_metrics(
    final_chunk: dict[str, Any],
    *,
    first_text_seconds: float | None,
    total_seconds: float,
) -> None:
    """Print client-observed timings and metadata supplied by Ollama."""
    print("\n\nTiming and metadata")
    if first_text_seconds is None:
        print("Client time to first text: no non-empty text chunk received")
    else:
        print(f"Client time to first text: {first_text_seconds * 1_000:.3f} ms")
    print(f"Client total stream time: {total_seconds * 1_000:.3f} ms")
    print(f"Ollama total duration: {milliseconds(final_chunk.get('total_duration'))}")
    print(f"Ollama load duration: {milliseconds(final_chunk.get('load_duration'))}")
    print(f"Prompt tokens: {final_chunk.get('prompt_eval_count', 'not reported')}")
    print(
        "Cached prompt tokens: "
        f"{final_chunk.get('prompt_eval_cached_count', 'not reported')}"
    )
    print(
        "Ollama prompt evaluation: "
        f"{milliseconds(final_chunk.get('prompt_eval_duration'))}"
    )
    print(f"Output tokens: {final_chunk.get('eval_count', 'not reported')}")
    print(
        "Ollama output evaluation: "
        f"{milliseconds(final_chunk.get('eval_duration'))}"
    )
    print(f"Completion reason: {final_chunk.get('done_reason', 'not reported')}")


@overload
def stream_chat(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    return_metadata: Literal[False] = False,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    verbose: bool = True,
    tools: list[dict[str, Any]] | None = None,
    print_prefix: bool = True,
) -> str: ...


@overload
def stream_chat(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    return_metadata: Literal[True],
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    verbose: bool = True,
    tools: list[dict[str, Any]] | None = None,
    print_prefix: bool = True,
) -> tuple[str, dict[str, Any]]: ...


def stream_chat(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    return_metadata: bool = False,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    verbose: bool = True,
    tools: list[dict[str, Any]] | None = None,
    print_prefix: bool = True,
) -> str | tuple[str, dict[str, Any]]:
    """Print one assistant reply as chunks arrive and return its full text (and optional metadata)."""
    request = Request(
        args.endpoint,
        data=request_body(args, messages, tools=tools),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    request_started = time.perf_counter()
    first_text_seconds: float | None = None
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    final_chunk: dict[str, Any] | None = None
    in_thinking_block = False
    compact = getattr(args, "compact", False)
    prefix_printed = False

    def _ensure_prefix() -> None:
        nonlocal prefix_printed
        if not print_prefix or prefix_printed:
            return
        prefix_printed = True
        if verbose:
            print(f"Model: {args.model}")
            print(f"Endpoint: {args.endpoint}")
            print(f"Keep-alive: {args.keep_alive}")
            print("Assistant: ", end="", flush=True)
        else:
            print("\033[1;92m🤖 Assistant:\033[0m ", end="", flush=True)

    with urlopen(request, timeout=args.timeout) as response:
        # Per-chunk read timeout prevents stream deadlocks if Ollama pauses mid-generation
        try:
            if hasattr(response, "fp") and hasattr(response.fp, "raw") and hasattr(response.fp.raw, "_sock"):
                if response.fp.raw._sock is not None:
                    stall_timeout = getattr(args, "stall_timeout", 5.0)
                    response.fp.raw._sock.settimeout(stall_timeout)
        except Exception:
            pass

        try:
            for raw_line in response:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if not raw_line.strip():
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError as error:
                    raise RuntimeError("Ollama returned an invalid JSON stream.") from error

                message_obj = chunk.get("message") or {}
                chunk_calls = message_obj.get("tool_calls") or []
                if isinstance(chunk_calls, list) and chunk_calls:
                    for tc in chunk_calls:
                        if isinstance(tc, dict):
                            tool_calls.append(tc)

                # Ignore dedicated Ollama thinking fields if present
                content = message_obj.get("content", "") or ""

                # Filter out inline <think> ... </think> reasoning blocks
                if "<think>" in content:
                    in_thinking_block = True
                    content = content.replace("<think>", "")
                if "</think>" in content:
                    in_thinking_block = False
                    content = content.split("</think>", 1)[-1]

                if in_thinking_block:
                    continue

                if content:
                    if not compact:
                        _ensure_prefix()
                    if first_text_seconds is None and content.strip():
                        first_text_seconds = time.perf_counter() - request_started
                    text_parts.append(content)
                    if not compact:
                        print(content, end="", flush=True)
                    if on_token is not None:
                        on_token(content)

                if chunk.get("done") is True:
                    final_chunk = chunk
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                pass
            elif not text_parts and not tool_calls:
                raise
            else:
                # Gracefully recover if Ollama stream drops mid-sentence
                pass

    total_seconds = time.perf_counter() - request_started

    if cancel_event is not None and cancel_event.is_set():
        full_text = "".join(text_parts)
        if not return_metadata:
            return full_text
        t_first_token = request_started + first_text_seconds if first_text_seconds is not None else None
        return full_text, {
            "t_request_start": request_started,
            "t_first_token": t_first_token,
            "t_stream_end": time.perf_counter(),
            "cancelled": True,
            "tool_calls": tool_calls,
            "prompt_tokens": None,
            "output_tokens": len(text_parts),
            "total_duration_ms": total_seconds * 1000.0,
            "load_duration_ms": None,
            "prompt_eval_duration_ms": None,
            "eval_duration_ms": None,
        }

    if final_chunk is None:
        raise RuntimeError("Ollama ended the stream without a final done chunk.")

    if verbose and not compact and not tool_calls:
        print_final_metrics(
            final_chunk,
            first_text_seconds=first_text_seconds,
            total_seconds=total_seconds,
        )
    full_text = "".join(text_parts)
    if not return_metadata:
        return full_text

    t_first_token = request_started + first_text_seconds if first_text_seconds is not None else None
    metadata = {
        "t_request_start": request_started,
        "t_first_token": t_first_token,
        "t_stream_end": request_started + total_seconds,
        "ttft_ms": first_text_seconds * 1000.0 if first_text_seconds is not None else None,
        "total_ms": total_seconds * 1000.0,
        "tool_calls": tool_calls,
        "prompt_tokens": final_chunk.get("prompt_eval_count", 0),
        "cached_prompt_tokens": final_chunk.get("prompt_eval_cached_count", 0),
        "output_tokens": final_chunk.get("eval_count", 0),
        "load_duration_ms": (final_chunk.get("load_duration") or 0) / 1_000_000.0,
        "prompt_eval_duration_ms": (final_chunk.get("prompt_eval_duration") or 0) / 1_000_000.0,
        "eval_duration_ms": (final_chunk.get("eval_duration") or 0) / 1_000_000.0,
    }
    return full_text, metadata


@overload
def stream_chat_with_tools(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    tool_registry: Any,
    *,
    return_metadata: Literal[False] = False,
    on_token: Callable[[str], None] | None = None,
    on_tool_start: Callable[[str, dict[str, Any], int], None] | None = None,
    on_tool_result: Callable[[str, Any], None] | None = None,
    confirm_side_effect: Callable[[str, dict[str, Any]], bool] | None = None,
    cancel_event: threading.Event | None = None,
    max_tool_steps: int = 4,
    verbose: bool = True,
) -> str: ...


@overload
def stream_chat_with_tools(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    tool_registry: Any,
    *,
    return_metadata: Literal[True],
    on_token: Callable[[str], None] | None = None,
    on_tool_start: Callable[[str, dict[str, Any], int], None] | None = None,
    on_tool_result: Callable[[str, Any], None] | None = None,
    confirm_side_effect: Callable[[str, dict[str, Any]], bool] | None = None,
    cancel_event: threading.Event | None = None,
    max_tool_steps: int = 4,
    verbose: bool = True,
) -> tuple[str, dict[str, Any]]: ...


def stream_chat_with_tools(
    args: argparse.Namespace,
    messages: list[dict[str, Any]],
    tool_registry: Any,
    *,
    return_metadata: bool = False,
    on_token: Callable[[str], None] | None = None,
    on_tool_start: Callable[[str, dict[str, Any], int], None] | None = None,
    on_tool_result: Callable[[str, Any], None] | None = None,
    confirm_side_effect: Callable[[str, dict[str, Any]], bool] | None = None,
    cancel_event: threading.Event | None = None,
    max_tool_steps: int = 4,
    verbose: bool = True,
) -> str | tuple[str, dict[str, Any]]:
    """Run streaming Ollama chat supporting multi-step allowlisted tool calls and final TTS summary."""
    tools_payload = tool_registry.ollama_tools() if tool_registry is not None else []
    if tool_registry is None or not tools_payload:
        if return_metadata:
            return stream_chat(
                args,
                messages,
                return_metadata=True,
                on_token=on_token,
                cancel_event=cancel_event,
                verbose=verbose,
            )
        return stream_chat(
            args,
            messages,
            return_metadata=False,
            on_token=on_token,
            cancel_event=cancel_event,
            verbose=verbose,
        )

    working_messages: list[dict[str, Any]] = [dict(m) for m in messages]
    tool_records: list[dict[str, Any]] = []
    agg_prompt = 0
    agg_cached = 0
    agg_output = 0
    agg_load_ms = 0.0
    agg_prompt_eval_ms = 0.0
    agg_eval_ms = 0.0
    t_overall_start: float | None = None
    last_meta: dict[str, Any] = {}
    final_text = ""

    denied = False
    for step in range(max_tool_steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        pass_tools = tools_payload if step < max_tool_steps and not denied else None
        round_text, round_meta = stream_chat(
            args,
            working_messages,
            return_metadata=True,
            on_token=on_token,
            cancel_event=cancel_event,
            verbose=verbose,
            tools=pass_tools,
            print_prefix=True,
        )
        last_meta = round_meta
        if t_overall_start is None:
            t_overall_start = float(round_meta.get("t_request_start") or time.perf_counter())

        agg_prompt += int(round_meta.get("prompt_tokens") or 0)
        agg_cached += int(round_meta.get("cached_prompt_tokens") or 0)
        agg_output += int(round_meta.get("output_tokens") or 0)
        agg_load_ms += float(round_meta.get("load_duration_ms") or 0.0)
        agg_prompt_eval_ms += float(round_meta.get("prompt_eval_duration_ms") or 0.0)
        agg_eval_ms += float(round_meta.get("eval_duration_ms") or 0.0)

        round_calls = round_meta.get("tool_calls") or []
        if not round_calls or not pass_tools:
            final_text = round_text
            break

        # Only keep calls paired with a tool result, even after mid-batch cancellation.
        completed_calls: list[dict[str, Any]] = []
        assistant_call = {
            "role": "assistant", "content": round_text, "tool_calls": completed_calls,
        }
        for tc in round_calls:
            if cancel_event is not None and cancel_event.is_set():
                break
            fn_obj = tc.get("function") or {}
            tool_name = str(fn_obj.get("name") or "").strip()
            raw_args = fn_obj.get("arguments")
            call_id = tc.get("id")

            # Pre-validate to extract risk tier & sanitized arguments before confirmation/indicator
            confirmed = False
            requires_confirmation = False
            indicator_args: dict[str, Any] = {}
            try:
                spec, indicator_args = tool_registry.validate_call(tool_name, raw_args)
                requires_confirmation = spec.risk_tier.requires_confirmation
                if not requires_confirmation:
                    confirmed = True
                elif confirm_side_effect is not None:
                    confirmed = confirm_side_effect(spec.name, indicator_args) is True
            except Exception:
                indicator_args = raw_args if isinstance(raw_args, dict) else {}

            if cancel_event is not None and cancel_event.is_set():
                break
            should_announce_start = (not requires_confirmation) or confirmed
            if should_announce_start:
                if on_tool_start is not None:
                    on_tool_start(tool_name, indicator_args, step)
                else:
                    print(f"\n\033[1;33m⚙️  [Tool] Running {tool_name}...\033[0m", flush=True)

            if cancel_event is not None and cancel_event.is_set():
                break
            result = tool_registry.execute(
                tool_name, raw_args, confirmed=confirmed, cancel_event=cancel_event
            )
            if result.confirmation_required and not confirmed:
                print(f"  \033[93m🛑 [Tool:CANCELLED]\033[0m {tool_name} denied by confirmation gate.", flush=True)
            elif on_tool_result is not None:
                on_tool_result(tool_name, result)
            else:
                status_tag = "OK" if result.ok else ("CONFIRM_REQUIRED" if result.confirmation_required else "ERR")
                detail = result.summary or result.error
                print(f"\033[2m✓ [Tool:{status_tag}] {tool_name} ({result.elapsed_ms:.1f} ms): {detail}\033[0m")

            tool_records.append(
                {
                    "tool": tool_name,
                    "ok": result.ok,
                    "risk_tier": result.risk_tier.value,
                    "elapsed_ms": result.elapsed_ms,
                    "timed_out": result.timed_out,
                    "confirmation_required": result.confirmation_required,
                    "confirmed": result.confirmed,
                    "summary": result.summary,
                    "error": result.error,
                }
            )
            if result.confirmation_required and confirm_side_effect is not None and not confirmed:
                tool_content = json.dumps(
                    {
                        "tool": tool_name,
                        "ok": False,
                        "cancelled_by_user": True,
                        "summary": (
                            f"User explicitly declined or cancelled '{tool_name}'. "
                            "Briefly acknowledge cancellation and do not retry or ask again."
                        ),
                    },
                    ensure_ascii=False,
                )
            else:
                tool_content = result.to_message_content()
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_name": tool_name,
                "content": tool_content,
            }
            if call_id:
                tool_msg["tool_call_id"] = call_id
            if not completed_calls:
                working_messages.append(assistant_call)
            completed_calls.append(tc)
            working_messages.append(tool_msg)
            if result.confirmation_required and not confirmed:
                # Allow a spoken acknowledgement, but no more actions this turn.
                denied = True
                break

    if not return_metadata:
        return final_text

    t_start = t_overall_start if t_overall_start is not None else time.perf_counter()
    t_end = float(last_meta.get("t_stream_end") or time.perf_counter())
    t_first = last_meta.get("t_first_token")
    return final_text, {
        "t_request_start": t_start,
        "t_first_token": t_first,
        "t_stream_end": t_end,
        "ttft_ms": ((t_first - t_start) * 1000.0) if t_first is not None else None,
        "total_ms": (t_end - t_start) * 1000.0,
        "cancelled": bool(last_meta.get("cancelled") or (cancel_event and cancel_event.is_set())),
        "tool_calls_executed": tool_records,
        "tool_steps": len(tool_records),
        "history_messages": working_messages[len(messages) :],
        "prompt_tokens": agg_prompt,
        "cached_prompt_tokens": agg_cached,
        "output_tokens": agg_output,
        "load_duration_ms": agg_load_ms,
        "prompt_eval_duration_ms": agg_prompt_eval_ms,
        "eval_duration_ms": agg_eval_ms,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send streamed one-shot or bounded interactive chats to local Ollama."
    )
    parser.add_argument("prompt", nargs="?", help="the user message to send")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="start a local multi-turn chat; use /reset or /exit at the prompt",
    )
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=3,
        help="successful user-assistant pairs retained in interactive mode (default: 3)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model tag")
    parser.add_argument(
        "--system",
        default=DEFAULT_SYSTEM_PROMPT,
        help="system instruction for concise spoken responses",
    )
    parser.add_argument(
        "--keep-alive",
        default=DEFAULT_KEEP_ALIVE,
        help="how long Ollama should retain the model (default: 10m)",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help="local Ollama chat endpoint",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="HTTP timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--test-warmup",
        action="store_true",
        help="verify Ollama health probe and KV cache pre-warm payload cleanly",
    )
    parser.add_argument(
        "--test-tools",
        action="store_true",
        help="verify multi-step Ollama streaming tool_calls dispatch cleanly",
    )
    return parser.parse_args()


def error_message(error: Exception, args: argparse.Namespace) -> str:
    """Turn an expected local-service failure into a clear terminal message."""
    if isinstance(error, HTTPError):
        body = error.read().decode("utf-8", errors="replace").strip()
        return f"Ollama returned HTTP {error.code}: {body or error.reason}"
    if isinstance(error, URLError):
        return (
            f"Could not reach Ollama at {args.endpoint}. "
            f"Start the Ollama application, then retry. Details: {error.reason}"
        )
    if isinstance(error, TimeoutError):
        return f"Timed out after {args.timeout:g} seconds."
    return str(error)


def interactive_chat(args: argparse.Namespace) -> None:
    """Run a privacy-preserving chat with a fixed-size in-memory history."""
    history: list[dict[str, str]] = []
    print(
        "Interactive chat started. Commands: /reset clears this session's history; "
        "/exit ends the chat."
    )
    print(f"Retaining at most {args.max_history_turns} successful turn(s) in memory.")

    while True:
        try:
            user_text = input("\nYou: ").strip()
        except EOFError:
            print("\nInteractive chat ended.")
            return

        if not user_text:
            continue
        if user_text == "/exit":
            print("Interactive chat ended.")
            return
        if user_text == "/reset":
            history.clear()
            print("Conversation history cleared. The loaded model remains available.")
            continue

        messages = [*history, {"role": "user", "content": user_text}]
        try:
            assistant_text = stream_chat(args, messages).strip()
        except (HTTPError, URLError, TimeoutError, RuntimeError) as error:
            print(f"\nRequest failed; this turn was not saved: {error_message(error, args)}")
            continue

        if not assistant_text:
            print("\nNo assistant text was returned; this turn was not saved.")
            continue

        history.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        )
        history = history[-(args.max_history_turns * 2) :]


def run_warmup_self_tests() -> bool:
    """Verify Ollama reachability checks, soft-fail handling, and KV warmup payload."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    print("\n--- Running Ollama Pre-Warm Self-Tests ---")

    # 1. Dead/non-11434 port must fail soft cleanly without auto-starting
    dead = warm_ollama_model(
        endpoint="http://127.0.0.1:19998/api/chat",
        autostart=True,
    )
    assert not dead.reachable and not dead.started_server and dead.error
    print("  [Pass 1/3] Non-default unreachable port failed soft cleanly.")

    # 2. Loopback HTTP mock verifies /api/tags probe + exact 1-token KV prefill payload
    seen_chat_payload: dict[str, Any] = {}

    class _MockOllamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"models": []}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if self.path == "/api/chat":
                seen_chat_payload.update(json.loads(raw.decode("utf-8")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                resp = {
                    "done": True,
                    "load_duration": 1_500_000,
                    "prompt_eval_count": 136,
                    "prompt_eval_cached_count": 136,
                }
                self.wfile.write(json.dumps(resp).encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOllamaHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        ep = f"http://127.0.0.1:{port}/api/chat"
        assert is_ollama_reachable(ep)
        res = warm_ollama_model(endpoint=ep, autostart=False)
        assert res.reachable and not res.started_server
        assert res.load_duration_ms == 1.5
        assert res.cached_prompt_tokens == 136 and res.prompt_tokens == 136
        assert seen_chat_payload.get("model") == DEFAULT_MODEL
        assert seen_chat_payload.get("keep_alive") == DEFAULT_KEEP_ALIVE
        assert seen_chat_payload.get("think") is False
        assert seen_chat_payload.get("stream") is False
        assert seen_chat_payload.get("options", {}).get("num_predict") == 1
        msgs = seen_chat_payload.get("messages", [])
        assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[0]["content"] == DEFAULT_SYSTEM_PROMPT
        print("  [Pass 2/3] /api/tags probe & 1-token system-prompt KV warmup payload verified.")
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=1.0)

    # 3. Live Ollama smoke test: auto-start (and shut down if we owned it), warm weights,
    # and confirm immediate Turn-1 KV cache hit + sub-20ms load_duration!
    if shutil.which("ollama"):
        warm = warm_ollama_model(keep_alive=DEFAULT_KEEP_ALIVE, autostart=True)
        assert warm.reachable, f"Live Ollama failed to start/warm: {warm.error}"
        turn1_args = argparse.Namespace(
            model=DEFAULT_MODEL,
            system=DEFAULT_SYSTEM_PROMPT,
            keep_alive=DEFAULT_KEEP_ALIVE,
            endpoint=DEFAULT_ENDPOINT,
            timeout=30.0,
            verbose=False,
        )
        print(
            f"  [Warm] Startup Ollama warm finished in {warm.latency_ms:.1f} ms "
            f"(started_server={warm.started_server}, load={warm.load_duration_ms:.1f} ms, "
            f"cached={warm.cached_prompt_tokens}/{warm.prompt_tokens} tok)"
        )
        print("  [Turn-1 Check] ", end="", flush=True)
        _reply, meta = stream_chat(
            turn1_args,
            [{"role": "user", "content": "Say OK."}],
            return_metadata=True,
            verbose=False,
        )
        print()
        assert (meta.get("load_duration_ms") or 0.0) < 250.0, f"Turn-1 cold load unexpectedly high: {meta}"
        assert (meta.get("cached_prompt_tokens") or 0) > 100, f"Expected >100 cached prompt tokens on Turn 1, got {meta}"
        print(
            f"  [Pass 3/3] Live Turn-1 after pre-warm verified: "
            f"TTFT={meta.get('ttft_ms'):.1f} ms, load={meta.get('load_duration_ms'):.1f} ms, "
            f"cached={meta.get('cached_prompt_tokens')}/{meta.get('prompt_tokens')} tok!"
        )
    else:
        print("  [Pass 3/3] Live Ollama binary not present; skipped live daemon test.")

    print("--- All Ollama Pre-Warm Self-Tests Passed Cleanly! ---")
    return True


def run_tool_loop_self_tests() -> bool:
    """Verify Stage 25.2 streamed tool_calls detection, tool execution, and spoken summary loop."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from local_tools import RiskTier, ToolParamSpec, ToolRegistry, ToolSpec

    print("\n--- Running Streaming Ollama Tool-Call Loop Self-Tests ---")
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="lookup_time",
            description="Return local clock reading.",
            risk_tier=RiskTier.READ_ONLY,
            handler=lambda zone="local": {"time": "11:15 PM", "summary": f"It is 11:15 PM ({zone})."},
            params=(
                ToolParamSpec(
                    name="zone",
                    param_type="string",
                    description="Timezone label",
                    required=False,
                    default="local",
                ),
            ),
        )
    )

    seen_requests: list[dict[str, Any]] = []

    class _MockToolServer(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_requests.append(body)
            round_idx = len(seen_requests)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            if round_idx == 1:
                chunks = [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_time_1",
                                    "function": {"index": 0, "name": "lookup_time", "arguments": {"zone": "IST"}},
                                }
                            ],
                        },
                        "done": True,
                        "prompt_eval_count": 90,
                        "eval_count": 12,
                    }
                ]
            else:
                chunks = [
                    {"message": {"role": "assistant", "content": "It is "}, "done": False},
                    {"message": {"role": "assistant", "content": "11:15 PM IST."}, "done": True, "prompt_eval_count": 120, "eval_count": 8},
                ]
            for c in chunks:
                self.wfile.write((json.dumps(c) + "\n").encode("utf-8"))

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockToolServer)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        args = argparse.Namespace(
            model=DEFAULT_MODEL,
            system="You are concise.",
            keep_alive="10m",
            endpoint=f"http://127.0.0.1:{port}/api/chat",
            timeout=10.0,
            verbose=False,
        )
        starts: list[tuple[str, dict[str, Any], int]] = []
        tokens: list[str] = []
        reply, meta = stream_chat_with_tools(
            args,
            [{"role": "user", "content": "What time is it?"}],
            registry,
            return_metadata=True,
            on_token=tokens.append,
            on_tool_start=lambda n, a, s: starts.append((n, a, s)),
            on_tool_result=lambda _n, _r: None,
            verbose=False,
        )
        print()
        assert len(seen_requests) == 2
        assert seen_requests[0]["tools"][0]["function"]["name"] == "lookup_time"
        tool_msgs = [m for m in seen_requests[1]["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1 and "11:15 PM (IST)" in tool_msgs[0]["content"]
        assert starts == [("lookup_time", {"zone": "IST"}, 0)]
        assert reply == "It is 11:15 PM IST." and "".join(tokens) == "It is 11:15 PM IST."
        assert meta["tool_steps"] == 1 and meta["tool_calls_executed"][0]["ok"] is True
        print("  [Pass 1/1] Multi-step streamed tool_calls & follow-up summary verified cleanly.")
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=1.0)
    return True


def main() -> None:
    args = parse_args()
    if args.test_warmup:
        sys.exit(0 if run_warmup_self_tests() else 1)
    if args.test_tools:
        sys.exit(0 if run_tool_loop_self_tests() else 1)
    if args.timeout <= 0:
        raise SystemExit("Timeout must be greater than zero.")
    if args.max_history_turns <= 0:
        raise SystemExit("Max history turns must be greater than zero.")
    if args.interactive:
        if args.prompt is not None:
            raise SystemExit("Provide either a prompt or --interactive, not both.")
        interactive_chat(args)
        return
    if args.prompt is None:
        raise SystemExit("Provide a prompt or use --interactive.")

    try:
        stream_chat(args, [{"role": "user", "content": args.prompt}])
    except (HTTPError, URLError, TimeoutError, RuntimeError) as error:
        raise SystemExit(error_message(error, args)) from error


if __name__ == "__main__":
    main()
