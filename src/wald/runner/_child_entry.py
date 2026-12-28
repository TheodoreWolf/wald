"""Private entry point for an isolated Python attempt."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from wald.spec import resolve_entrypoint


def main(payload_path: str) -> None:
    payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    try:
        fn = resolve_entrypoint(payload["entrypoint"])
        value = fn(**payload["kwargs"])
        if isinstance(value, dict):
            value = value.get(payload["metric_name"])
        try:
            if hasattr(value, "item"):
                value = value.item()
            if isinstance(value, (bool, str, bytes)):
                return
            objective = float(value)
        except (ValueError, TypeError, OverflowError, RuntimeError):
            return  # A non-scalar return value does not supply an objective.
        if math.isfinite(objective):
            Path(payload["output_path"]).write_text(json.dumps(objective), encoding="utf-8")
    finally:
        try:
            from wald.client.runtime import flush_and_close
        except ImportError:
            pass
        else:
            flush_and_close()


if __name__ == "__main__":
    main(sys.argv[1])
