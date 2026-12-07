"""Environment diagnostics for OwnAI.

This module deliberately does not install packages or modify the system.
Run it from the repository root with: python -m ownai.doctor
"""

from __future__ import annotations

import json
import os
import platform
import sys
from typing import Any


def _read_memory_mib() -> dict[str, int] | None:
    """Read Linux/Android memory data when /proc/meminfo is available."""
    path = "/proc/meminfo"
    try:
        values: dict[str, int] = {}
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                key, separator, remainder = line.partition(":")
                if not separator:
                    continue
                parts = remainder.strip().split()
                if len(parts) >= 2 and parts[1].lower() == "kb":
                    values[key] = int(parts[0])

        total = values.get("MemTotal")
        available = values.get("MemAvailable")
        if total is None:
            return None

        result = {"total_mib": total // 1024}
        if available is not None:
            result["available_mib"] = available // 1024
        return result
    except (OSError, ValueError):
        return None


def _torch_report() -> dict[str, Any]:
    """Check whether PyTorch is importable without making it a hard requirement."""
    try:
        import torch  # type: ignore[import-not-found]

        return {
            "available": True,
            "version": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count())
            if torch.cuda.is_available()
            else 0,
        }
    except Exception as exc:  # Import can fail because of missing native libraries.
        return {
            "available": False,
            "error_type": type(exc).__name__,
            "error": str(exc)[:500],
        }


def collect_report() -> dict[str, Any]:
    """Return a JSON-serializable summary of the current Python environment."""
    android = "ANDROID_ROOT" in os.environ or hasattr(sys, "getandroidapilevel")
    return {
        "ownai_version": "0.1.0",
        "python": {
            "version": platform.python_version(),
            "version_info": list(sys.version_info[:3]),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "android_detected": android,
        },
        "memory": _read_memory_mib(),
        "pytorch": _torch_report(),
    }


def main() -> int:
    report = collect_report()
    print(json.dumps(report, indent=2, sort_keys=True))

    if tuple(report["python"]["version_info"]) < (3, 10, 0):
        print("\nWARNING: OwnAI requires Python 3.10 or newer.")
        return 1

    if report["pytorch"]["available"]:
        print("\nPyTorch is importable. Stage 1 environment check passed.")
    else:
        print(
            "\nPyTorch is not importable in this environment. "
            "The diagnostic still completed; do not install a random wheel. "
            "Check the official PyTorch platform guidance first."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
