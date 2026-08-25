#!/usr/bin/env python3
"""Execute code cells from a notebook in one persistent Python namespace.

This runner is intentionally small: it avoids the Jupyter kernel/ZMQ layer while
executing the notebook's scientific code cells without modifying their source.
It also emits a durable timing/checkpoint record after every completed cell.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--timings", type=Path, required=True)
    return parser.parse_args()


def write_timings(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    notebook_path = args.notebook.resolve()
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {
        "__name__": "__main__",
        "__file__": str(notebook_path),
    }
    timings: list[dict[str, object]] = []

    print(f"[runner] python={sys.executable}", flush=True)
    print(f"[runner] version={platform.python_version()}", flush=True)
    print(f"[runner] notebook={notebook_path}", flush=True)

    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue

        started = time.monotonic()
        print(f"[runner] START cell={index}", flush=True)
        try:
            code = compile(
                source,
                filename=f"{notebook_path.name}:cell-{index}",
                mode="exec",
            )
            exec(code, namespace, namespace)
        except BaseException:
            elapsed = time.monotonic() - started
            timings.append(
                {"cell": index, "status": "failed", "elapsed_seconds": elapsed}
            )
            write_timings(args.timings, timings)
            print(
                f"[runner] FAILED cell={index} elapsed_seconds={elapsed:.6f}",
                file=sys.stderr,
                flush=True,
            )
            traceback.print_exc()
            return 1

        elapsed = time.monotonic() - started
        timings.append(
            {"cell": index, "status": "completed", "elapsed_seconds": elapsed}
        )
        write_timings(args.timings, timings)
        print(
            f"[runner] COMPLETE cell={index} elapsed_seconds={elapsed:.6f}",
            flush=True,
        )

    print("[runner] all code cells completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
