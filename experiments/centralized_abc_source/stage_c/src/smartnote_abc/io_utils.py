from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def environment_snapshot() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for module_name in ("numpy", "pandas", "scipy", "sklearn", "openpyxl", "joblib"):
        try:
            module = __import__(module_name)
            packages[module_name] = str(getattr(module, "__version__", "unknown"))
        except Exception as exc:  # pragma: no cover - defensive metadata capture
            packages[module_name] = f"unavailable: {exc}"
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "packages": packages,
    }


def build_manifest(root: Path, relative_paths: list[Path]) -> dict[str, Any]:
    artifacts = []
    for relative in sorted(set(relative_paths), key=lambda p: p.as_posix()):
        absolute = root / relative
        artifacts.append(
            {
                "path": relative.as_posix(),
                "bytes": absolute.stat().st_size,
                "sha256": sha256_file(absolute),
            }
        )
    return {"artifact_count": len(artifacts), "artifacts": artifacts}

