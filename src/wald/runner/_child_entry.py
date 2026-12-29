"""Private entry point for an isolated Python run."""

from __future__ import annotations

import json
import math
import sys
from contextlib import suppress
from pathlib import Path

from wald.spec import resolve_entrypoint

_IGNORED_PARTS = frozenset({"__pycache__", "node_modules", ".venv", "venv"})


def _imported_repo_files(git_root_str: str | None) -> list[str]:
    root = Path(git_root_str).resolve() if git_root_str else None
    if root is None:
        cwd = Path.cwd().resolve()
        for candidate in (cwd, *cwd.parents):
            if (candidate / ".git").exists():
                root = candidate
                break
    if root is None:
        return []
    files: set[str] = set()
    for mod in list(sys.modules.values()):
        raw = getattr(mod, "__file__", None)
        if not raw or not isinstance(raw, str):
            continue
        try:
            rel = Path(raw).resolve().relative_to(root)
        except (OSError, ValueError):
            continue
        if any(p.startswith(".") or p in _IGNORED_PARTS for p in rel.parts):
            continue
        files.add(rel.as_posix())
    return sorted(files)[:2000]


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
        imported_path = payload.get("imported_files_path")
        if imported_path:
            with suppress(OSError):
                files = _imported_repo_files(payload.get("git_root"))
                if files:
                    Path(imported_path).write_text(json.dumps(files), encoding="utf-8")
        try:
            from wald.client.runtime import flush_and_close
        except ImportError:
            pass
        else:
            flush_and_close()


if __name__ == "__main__":
    main(sys.argv[1])
