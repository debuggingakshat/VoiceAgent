"""Send streamed one-shot or bounded interactive chats to local Ollama."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from typing import Any, Callable, Literal, overload
from urllib.error import HTTPError, URLError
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
    args: argparse.Namespace, messages: list[dict[str, str]]
) -> bytes:
    """Build one explicit, streamed Ollama chat request."""
    payload = {
        "model": args.model,
        "messages": [{"role": "system", "content": args.system}, *messages],
        "think": False,
        "keep_alive": args.keep_alive,
        "stream": True,
        "options": GENERATION_OPTIONS,
    }
    return json.dumps(payload).encode("utf-8")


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
    messages: list[dict[str, str]],
    return_metadata: Literal[False] = False,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    verbose: bool = True,
) -> str: ...


@overload
def stream_chat(
    args: argparse.Namespace,
    messages: list[dict[str, str]],
    return_metadata: Literal[True],
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    verbose: bool = True,
) -> tuple[str, dict[str, Any]]: ...


def stream_chat(
    args: argparse.Namespace,
    messages: list[dict[str, str]],
    return_metadata: bool = False,
    on_token: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    verbose: bool = True,
) -> str | tuple[str, dict[str, Any]]:
    """Print one assistant reply as chunks arrive and return its full text (and optional metadata)."""
    request = Request(
        args.endpoint,
        data=request_body(args, messages),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    request_started = time.perf_counter()
    first_text_seconds: float | None = None
    text_parts: list[str] = []
    final_chunk: dict[str, Any] | None = None
    in_thinking_block = False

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

                # Ignore dedicated Ollama thinking fields if present
                content = chunk.get("message", {}).get("content", "")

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
                    if first_text_seconds is None and content.strip():
                        first_text_seconds = time.perf_counter() - request_started
                    text_parts.append(content)
                    print(content, end="", flush=True)
                    if on_token is not None:
                        on_token(content)

                if chunk.get("done") is True:
                    final_chunk = chunk
        except Exception as stream_err:
            if cancel_event is not None and cancel_event.is_set():
                pass
            elif not text_parts:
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
            "prompt_tokens": None,
            "output_tokens": len(text_parts),
            "total_duration_ms": total_seconds * 1000.0,
            "load_duration_ms": None,
            "prompt_eval_duration_ms": None,
            "eval_duration_ms": None,
        }

    if final_chunk is None:
        raise RuntimeError("Ollama ended the stream without a final done chunk.")

    if verbose:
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
        "prompt_tokens": final_chunk.get("prompt_eval_count", 0),
        "cached_prompt_tokens": final_chunk.get("prompt_eval_cached_count", 0),
        "output_tokens": final_chunk.get("eval_count", 0),
        "load_duration_ms": (final_chunk.get("load_duration") or 0) / 1_000_000.0,
        "prompt_eval_duration_ms": (final_chunk.get("prompt_eval_duration") or 0) / 1_000_000.0,
        "eval_duration_ms": (final_chunk.get("eval_duration") or 0) / 1_000_000.0,
    }
    return full_text, metadata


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


def main() -> None:
    args = parse_args()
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
