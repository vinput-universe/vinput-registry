#!/usr/bin/env python3
"""Managed local LLM adapter: OpenCC Chinese Conversion.

Converts ASR transcripts between Simplified and Traditional Chinese variants
(e.g. s2hk, s2twp, s2t, t2s) by invoking the system `opencc` CLI.
Operates as a stateless command pipe filter (stdin -> stdout) for vinput-daemon.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

EXIT_SUCCESS = 0
EXIT_RUNTIME_ERROR = 1
EXIT_USAGE_ERROR = 2

DEFAULT_OPENCC_CONFIG = "s2t"
OPENCC_TIMEOUT_SECS = 5.0

MESSAGES: dict[str, dict[str, str]] = {
    "en_US": {
        "title": "OpenCC Conversion Adapter",
        "err_opencc_not_found": (
            "The 'opencc' command was not found in PATH. Please install OpenCC (e.g. 'opencc' package) and try again."
        ),
        "err_invalid_config": (
            "Invalid OPENCC_CONFIG value '{config}'. Use a profile name such as 's2hk', 's2twp', 's2t', or 't2s'."
        ),
        "err_convert_failed": "OpenCC conversion failed: {detail}",
    },
    "zh_CN": {
        "title": "OpenCC 简繁转换适配器",
        "err_opencc_not_found": "在 PATH 中未找到 'opencc' 命令，请先安装 OpenCC 软件包后重试。",
        "err_invalid_config": (
            "OPENCC_CONFIG 配置无效：'{config}'。请使用如 's2hk'、's2twp'、's2t' 或 't2s' 等方案名。"
        ),
        "err_convert_failed": "OpenCC 转换失败：{detail}",
    },
}


class VInputError(Exception):
    """Base exception for structured vinput provider/adapter errors."""

    exit_code = EXIT_RUNTIME_ERROR

    def __init__(self, key: str, **kwargs: object) -> None:
        super().__init__(key)
        self.key = key
        self.kwargs = kwargs


class ConfigError(VInputError):
    """Configuration error resulting in usage exit code."""

    exit_code = EXIT_USAGE_ERROR


def detect_locale() -> str:
    """Detect system locale from LC_ALL, LC_MESSAGES, or LANG."""
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = os.getenv(var, "").strip()
        if not val:
            continue
        base = val.split(".")[0].split("@")[0]
        if base in MESSAGES:
            return base
        prefix = base.split("_")[0]
        for key in MESSAGES:
            if key.startswith(prefix + "_"):
                return key
    return "en_US"


def get_message(key: str, **kwargs: object) -> str:
    """Retrieve localized message string with fallback chain."""
    loc = detect_locale()
    tpl = MESSAGES.get(loc, {}).get(key)
    if not tpl:
        tpl = MESSAGES.get("en_US", {}).get(key, key)
    try:
        return tpl.format(**kwargs)
    except Exception:
        return tpl


def notify_error(key: str, **kwargs: object) -> None:
    """Emit JSONL user desktop notification to stderr."""
    title = get_message("title")
    msg = get_message(key, **kwargs)
    payload = json.dumps({"title": title, "body": msg}, ensure_ascii=False)
    sys.stderr.write(f"{payload}\n")
    sys.stderr.flush()


@dataclass(frozen=True)
class AdapterConfig:
    """Configuration parsed from environment variables."""

    config_file: str


def normalize_opencc_config(raw: str) -> str:
    """Validate and normalize an OpenCC profile name to a `.json` filename."""
    profile = raw.strip()
    if not profile or "/" in profile or "\\" in profile or ".." in profile:
        raise ConfigError("err_invalid_config", config=raw)
    if not profile.endswith(".json"):
        profile = f"{profile}.json"
    return profile


def load_config() -> AdapterConfig:
    """Load and validate all adapter runtime configuration from environment."""
    raw = os.getenv("OPENCC_CONFIG")
    if raw is None or not raw.strip():
        raw = DEFAULT_OPENCC_CONFIG
    return AdapterConfig(config_file=normalize_opencc_config(raw))


def convert_text(text: str, config: AdapterConfig) -> str:
    """Run the system `opencc` CLI to convert input text."""
    if not text.strip():
        return text

    executable = shutil.which("opencc")
    if not executable:
        raise ConfigError("err_opencc_not_found")

    try:
        completed = subprocess.run(
            [executable, "-c", config.config_file],
            input=text,
            text=True,
            capture_output=True,
            timeout=OPENCC_TIMEOUT_SECS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise VInputError("err_convert_failed", detail="timed out") from exc
    except OSError as exc:
        raise VInputError("err_convert_failed", detail=str(exc)) from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise VInputError("err_convert_failed", detail=detail)

    return completed.stdout.strip()


def rewrite_text(text: str, config: AdapterConfig) -> str | list[str]:
    """Rewrite raw dictation transcript."""
    return convert_text(text, config)


def rewrite_command(text: str, selected: str, config: AdapterConfig) -> str | list[str]:
    """Rewrite text in command mode by converting the selected text (or transcript)."""
    target = selected if selected.strip() else text
    return convert_text(target, config)


def run() -> int:
    """Main filter loop reading stdin and writing converted text to stdout."""
    config = load_config()

    raw_input = sys.stdin.read()
    if not raw_input:
        return EXIT_SUCCESS

    is_json = False
    text = raw_input
    selected = ""

    try:
        data = json.loads(raw_input)
        if isinstance(data, dict) and "text" in data:
            is_json = True
            text = str(data.get("text", ""))
            selected = str(data.get("selected", data.get("selected_text", "")))
    except json.JSONDecodeError:
        is_json = False

    if is_json and selected:
        output = rewrite_command(text, selected, config)
    else:
        output = rewrite_text(text, config)

    if isinstance(output, list):
        sys.stdout.write(json.dumps({"candidates": output}, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(f"{output}\n")
    sys.stdout.flush()
    return EXIT_SUCCESS


def main() -> int:
    """CLI wrapper returning standard exit code."""
    try:
        return run()
    except VInputError as exc:
        notify_error(exc.key, **exc.kwargs)
        return exc.exit_code
    except Exception as exc:
        notify_error("err_convert_failed", detail=str(exc))
        return EXIT_RUNTIME_ERROR


if __name__ == "__main__":
    sys.exit(main())
