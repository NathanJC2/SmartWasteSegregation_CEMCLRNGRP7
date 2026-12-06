"""Compile project Python sources and reports any syntax error."""

from pathlib import Path
import py_compile
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    failed = False
    for pattern in ("ml/**/*.py", "backend/**/*.py", "scripts/**/*.py"):
        for path in sorted(root.glob(pattern)):
            if "__pycache__" in path.parts:
                continue
            try:
                py_compile.compile(str(path), doraise=True)
            except py_compile.PyCompileError as error:
                print(error)
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
