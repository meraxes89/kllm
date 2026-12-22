#!/usr/bin/env python3
"""Non-destructively merge the OpenCode v2.4.1 kllm/qwen4-35b-a3b worker config into opencode.jsonc."""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
from pathlib import Path

WORKER_CONFIG = {
    "$schema": "https://opencode.ai/config.json",
    "model": "kllm/qwen4-35b-a3b",
    "default_agent": "build",
    "permission": {
        "edit": "allow",
        "bash": "allow",
        "read": "allow",
        "glob": "allow",
        "grep": "allow",
    },
    "providers": {
        "kllm": {
            "name": "Kaggle Qwen4 (kllm)",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": "http://127.0.0.1:8080/v1",
                "apiKey": "{env:KLLM_API_KEY}",
                "headerTimeout": 900000,
                "chunkTimeout": 900000,
                "timeout": False,
            },
            "models": {
                "qwen4-35b-a3b": {
                    "modelID": "qwen4-35b-a3b",
                    "name": "Qwen4-35B-A3B (Kaggle 2xT4)",
                    "capabilities": {
                        "tools": True,
                        "input": ["text"],
                        "output": ["text"],
                    },
                    "limit": {
                        "context": 262144,
                        "output": 16384,
                    },
                }
            },
        }
    },
}


def strip_jsonc(text: str) -> str:
    """Strip // and /* */ comments and trailing commas from JSONC text."""
    out = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*[\s\S]*?\*/', lambda m: m.group(1) or "", text)
    return re.sub(r",\s*([}\]])", r"\1", out)


def deep_merge(base: dict, overlay: dict) -> dict:
    result = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def merge_opencode_config(target: Path, backup: bool = True) -> Path:
    existing: dict = {}
    if target.exists():
        raw = target.read_text(encoding="utf-8").strip()
        if raw:
            existing = json.loads(strip_jsonc(raw))
        if backup:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            shutil.copy2(target, target.with_name(f"{target.name}.bak.{ts}"))
    merged = deep_merge(existing, WORKER_CONFIG)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--target",
        type=Path,
        default=Path.home() / ".config" / "opencode" / "opencode.jsonc",
        help="Target opencode.jsonc path",
    )
    ap.add_argument("--no-backup", action="store_true", help="Skip timestamped backup")
    args = ap.parse_args()
    out = merge_opencode_config(args.target, backup=not args.no_backup)
    print(f"Updated {out}")


if __name__ == "__main__":
    main()
