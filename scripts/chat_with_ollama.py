"""Send one streamed chat request to a local Ollama service."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_ENDPOINT = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen3:4b-instruct"
DEFAULT_SYSTEM_PROMPT = (
    "You are a concise voice assistant. Give one standalone declarative sentence "
    "of at most 18 words unless the user asks for more detail. Include an explicit "
    "subject and verb. Do not begin with 'To'. Do not add preambles, reasoning, "
    "or follow-up questions."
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


def request_body(args: argparse.Namespace) -> bytes:
    """Build one explicit, streamed Ollama chat request."""
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": args.prompt},
        ],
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


def stream_chat(args: argparse.Namespace) -> str:
    """Print one assistant reply as chunks arrive and return its full text."""
    request = Request(
        args.endpoint,
        data=request_body(args),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    request_started = time.perf_counter()
    first_text_seconds: float | None = None
    text_parts: list[str] = []
    final_chunk: dict[str, Any] | None = None

    print(f"Model: {args.model}")
    print(f"Endpoint: {args.endpoint}")
    print(f"Keep-alive: {args.keep_alive}")
    print("Assistant: ", end="", flush=True)

    with urlopen(request, timeout=args.timeout) as response:
        for raw_line in response:
            if not raw_line.strip():
                continue
            try:
                chunk = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise RuntimeError("Ollama returned an invalid JSON stream.") from error

            content = chunk.get("message", {}).get("content", "")
            if content:
                if first_text_seconds is None:
                    first_text_seconds = time.perf_counter() - request_started
                text_parts.append(content)
                print(content, end="", flush=True)

            if chunk.get("done") is True:
                final_chunk = chunk

    total_seconds = time.perf_counter() - request_started
    if final_chunk is None:
        raise RuntimeError("Ollama ended the stream without a final done chunk.")

    print_final_metrics(
        final_chunk,
        first_text_seconds=first_text_seconds,
        total_seconds=total_seconds,
    )
    return "".join(text_parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send one streamed chat request to a local Ollama service."
    )
    parser.add_argument("prompt", help="the user message to send")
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


def main() -> None:
    args = parse_args()
    if args.timeout <= 0:
        raise SystemExit("Timeout must be greater than zero.")

    try:
        stream_chat(args)
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace").strip()
        message = f"Ollama returned HTTP {error.code}: {body or error.reason}"
        raise SystemExit(message) from error
    except URLError as error:
        message = (
            f"Could not reach Ollama at {args.endpoint}. "
            f"Start the Ollama application, then retry. Details: {error.reason}"
        )
        raise SystemExit(message) from error
    except TimeoutError as error:
        raise SystemExit(f"Timed out after {args.timeout:g} seconds.") from error
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
