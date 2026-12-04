"""Send a question to a local Ollama server and print the answer.

Usage:
    python ask_ollama.py "Why is the sky blue?"
    python ask_ollama.py --model devstral-small-2 "Explain recursion briefly."
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "gpt-oss:20b"


def ask(question: str, model: str, base_url: str) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    # Ollama streams one JSON object per line; print tokens as they arrive.
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            print(chunk.get("message", {}).get("content", ""), end="", flush=True)
            if chunk.get("done"):
                break
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask a local Ollama model a question.")
    parser.add_argument("question", nargs="*", help="The question to ask (prompted if omitted).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Ollama base URL (default: {DEFAULT_URL})")
    args = parser.parse_args()

    question = " ".join(args.question) or input("Question: ").strip()
    if not question:
        print("No question given.", file=sys.stderr)
        return 1

    try:
        ask(question, args.model, args.url)
    except urllib.error.HTTPError as e:
        print(f"Ollama returned HTTP {e.code}: {e.read().decode(errors='replace')}", file=sys.stderr)
        return 1
    except urllib.error.URLError as e:
        print(f"Could not reach Ollama at {args.url}: {e.reason}. Is `ollama serve` running?", file=sys.stderr)
        return 1
    except RuntimeError as e:
        print(f"Ollama error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
