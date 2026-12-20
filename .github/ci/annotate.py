#!/usr/bin/env python3
"""Emit GitHub workflow annotations from a log file.

  annotate.py error  "<title>" log   -> ::error with the compiler/test error lines
  annotate.py notice "<title>" file  -> ::notice with the whole file (chunked)
"""
import re
import sys

CHUNK = 3500
ERROR = re.compile(r"(error:|fatal error|FAIL|Error |Traceback|failed|\*\* BUILD FAILED)", re.I)


def esc(s: str) -> str:
    return s.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def emit(kind: str, title: str, text: str) -> None:
    parts = [text[i:i + CHUNK] for i in range(0, len(text), CHUNK)] or [""]
    for n, part in enumerate(parts[:12], 1):
        t = title if len(parts) == 1 else f"{title} ({n}/{len(parts)})"
        print(f"::{kind} title={esc(t)}::{esc(part)}")


def main() -> int:
    kind, title, path = sys.argv[1:4]
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError as e:
        lines = [f"(no log: {e})"]
    if kind == "error":
        hits = [l for l in lines if ERROR.search(l)]
        body = "\n".join(hits[:40]) if hits else "\n".join(lines[-40:])
        emit("error", title, body)
    else:
        emit("notice", title, "\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
