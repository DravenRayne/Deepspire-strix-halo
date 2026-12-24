#!/usr/bin/env python3
"""Split launcher EXTRA_ARGS into NUL-separated tokens for start.sh.

Uses shlex.split so quoted paths and empty arguments match preflight.py and the
server's option parser instead of bash word splitting.
"""
from __future__ import annotations

import shlex
import sys


def split_extra_args(text: str) -> list[str]:
    return shlex.split(text)


def main() -> int:
    text = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        tokens = split_extra_args(text)
    except ValueError as exc:
        print(f"invalid EXTRA_ARGS: {exc}", file=sys.stderr)
        return 2
    sys.stdout.buffer.write(
        b"".join(t.encode("utf-8") + b"\0" for t in tokens)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
