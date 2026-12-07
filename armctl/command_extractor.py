#!/usr/bin/env python3
"""Extract the object/target from a natural-language command using local Ollama."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODEL = "qwen2.5:0.5b-instruct"
DEFAULT_HOST = "http://127.0.0.1:11434"
MAX_PROMPT_CHARS = 3000

SYSTEM_PROMPT = """You are a precise target-extraction function for a robot.
Your only task is to identify the single object or target the user wants to
interact with in their request.

Return a JSON object with exactly one field named \"target\".
The target must be a short noun phrase, not a sentence.

Rules:
- Understand different ways of asking: pick, fetch, find, get, bring, grab,
  take, collect, retrieve, hand me, go for, and natural paraphrases.
- Do not depend on a particular action verb. Understand the meaning of the
  complete request.
- Keep useful identifying details such as color, size, type, and location.
  Example: \"the blue cup beside the keyboard\" ->
  \"blue cup beside the keyboard\".
- Remove filler and politeness. Do not include the action verb or explanation.
- Resolve pronouns such as \"it\" only when the object is clear from the same
  request.
- Respect corrections and negation. For \"not the red cup, the blue one\",
  the target is \"blue cup\".
- If there is no clear object/target, use null.
- If more than one object is requested, return the complete concise phrase
  naming the requested objects.

Examples:
User: Pick the red bottle.
JSON: {\"target\": \"red bottle\"}
User: Could you please fetch me the screwdriver?
JSON: {\"target\": \"screwdriver\"}
User: Find the blue box next to the monitor.
JSON: {\"target\": \"blue box next to the monitor\"}
User: Bring me that small object on the table.
JSON: {\"target\": \"small object on the table\"}
User: Don't get the red cup; get the white mug instead.
JSON: {\"target\": \"white mug\"}
User: Hello, how are you?
JSON: {\"target\": null}
"""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target": {"type": ["string", "null"]},
    },
    "required": ["target"],
    "additionalProperties": False,
}


class ExtractorError(RuntimeError):
    """Raised when the local model cannot return a usable extraction."""


def _request_ollama(
    prompt: str,
    *,
    model: str,
    host: str,
    gpu_layers: int,
    timeout: int,
) -> dict[str, Any]:
    """Send one non-streaming generation request to the local Ollama API."""
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "format": OUTPUT_SCHEMA,
        "stream": False,
        # num_gpu=0 means keep all model layers on the CPU.
        "options": {
            "temperature": 0,
            "top_p": 0.1,
            "seed": 42,
            "num_ctx": 1024,
            "num_predict": 64,
            "num_gpu": gpu_layers,
        },
        # Keep the small model available briefly during interactive use.
        "keep_alive": "2m",
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_text = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ExtractorError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise ExtractorError(
            "Cannot connect to Ollama at " + host + ".\n"
            "Make sure Ollama is installed and running. On Windows, open the "
            "Ollama app or run `ollama serve` in another terminal.\n"
            f"Connection detail: {reason}"
        ) from exc
    except TimeoutError as exc:
        raise ExtractorError(
            f"The model did not respond within {timeout} seconds. "
            "Try again or increase --timeout."
        ) from exc

    try:
        result = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ExtractorError("Ollama returned an invalid API response.") from exc

    if not isinstance(result, dict):
        raise ExtractorError("Ollama returned an unexpected response format.")
    if result.get("error"):
        raise ExtractorError(str(result["error"]))
    return result


# These phrases describe where an object is, rather than what it is.
# Remove the location clause if a small model accidentally includes it.
_LOCATION_CUE = re.compile(
    r"\s+(?:"
    r"in\s+front\s+of|to\s+the\s+(?:left|right)\s+of|"
    r"next\s+to|close\s+to|on\s+top\s+of|"
    r"beside|near|behind|under|beneath|below|above|over|between|"
    r"inside|outside"
    r")\b.*$",
    re.IGNORECASE,
)
_LOCATION_NOUN = re.compile(
    r"\s+(?:on|in|at)\s+(?:(?:the|a|an|my|your|his|her|our|their)\s+)?"
    r"(?:[a-z]+\s+){0,2}"
    r"(?:table|desk|shelf|counter|floor|ground|chair|monitor|screen|"
    r"keyboard|laptop|computer|door|wall|corner|side|left|right|top|bottom|"
    r"drawer|cabinet|cupboard|box|bag|bed|sofa|bench|rack|conveyor)\b.*$",
    re.IGNORECASE,
)

def _remove_location_context(target: str) -> str:
    """Keep object identity words and remove a trailing spatial description."""
    matches = [
        match.start()
        for pattern in (_LOCATION_CUE, _LOCATION_NOUN)
        if (match := pattern.search(target)) is not None
    ]
    if matches:
        target = target[: min(matches)].rstrip(" \t,;:-")
    return target


def _parse_target(api_result: dict[str, Any]) -> str | None:
    """Parse the model's JSON target and remove any location context."""
    raw_output = api_result.get("response", "")
    if not isinstance(raw_output, str) or not raw_output.strip():
        raise ExtractorError("The model returned an empty response.")

    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise ExtractorError(
            "The model response was not valid JSON. Try the request again. "
            f"Raw response: {raw_output[:250]}"
        ) from exc

    if not isinstance(parsed, dict) or "target" not in parsed:
        raise ExtractorError("The model response did not contain a 'target' field.")

    target = parsed["target"]
    if target is None:
        return None
    if not isinstance(target, str):
        raise ExtractorError("The model returned a target that was not text.")

    target = " ".join(target.strip().strip(" \t\r\n\"'`.,;:").split())
    target = _remove_location_context(target)
    return target or None


def extract_target(
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    host: str | None = None,
    gpu_layers: int = 0,
    timeout: int = 120,
) -> str | None:
    """Extract the requested object/target from natural-language text.

    Args:
        prompt: The user's full natural-language request.
        model: Ollama model tag. Defaults to Qwen2.5 0.5B Instruct.
        host: Ollama API host. Defaults to OLLAMA_HOST or localhost.
        gpu_layers: Number of layers to offload to the GPU. Default 0 = CPU-only.
        timeout: Maximum API wait time in seconds.

    Returns:
        The object/target phrase, or None when no clear target is present.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"Prompt is too long ({len(prompt)} characters). "
            f"Please keep it under {MAX_PROMPT_CHARS} characters."
        )
    if gpu_layers < 0:
        raise ValueError("gpu_layers cannot be negative")

    api_host = host or os.environ.get("OLLAMA_HOST", DEFAULT_HOST)
    result = _request_ollama(
        prompt.strip(),
        model=model,
        host=api_host,
        gpu_layers=gpu_layers,
        timeout=timeout,
    )
    return _parse_target(result)


def _interactive(args: argparse.Namespace) -> int:
    print("Object Command Extractor")
    print(f"Model: {args.model} | GPU layers: {args.gpu_layers}")
    print("Type a command, or type 'exit' to quit.\n")

    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "/exit"}:
            print("Goodbye.")
            return 0

        try:
            target = extract_target(
                user_text,
                model=args.model,
                host=args.host,
                gpu_layers=args.gpu_layers,
                timeout=args.timeout,
            )
            if target is None:
                print("Target> No clear target found.\n")
            else:
                print(f"Target> {target}\n")
        except (ExtractorError, ValueError) as exc:
            print(f"Error> {exc}\n", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract an object name from a natural-language command."
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="A command to process. Leave empty for interactive mode.",
    )
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL))
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", DEFAULT_HOST))
    parser.add_argument(
        "--gpu-layers",
        type=int,
        default=0,
        help="GPU layers to use (default: 0, CPU-only).",
    )
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    if args.gpu_layers < 0:
        parser.error("--gpu-layers must be 0 or greater")
    if args.timeout < 1:
        parser.error("--timeout must be at least 1 second")

    if args.prompt:
        user_text = " ".join(args.prompt)
        try:
            target = extract_target(
                user_text,
                model=args.model,
                host=args.host,
                gpu_layers=args.gpu_layers,
                timeout=args.timeout,
            )
            if target is None:
                print("No clear target found.")
            else:
                print(target)
            return 0
        except (ExtractorError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return _interactive(args)


if __name__ == "__main__":
    raise SystemExit(main())
