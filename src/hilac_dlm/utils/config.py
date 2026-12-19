from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """یک فایل YAML را خوانده و به دیکشنری پایتون تبدیل می‌کند."""
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def deep_get(data: dict[str, Any], dotted_key: str) -> Any:
    """مقدار یک کلید تو در تو را با نگارش نقطه‌ای دریافت می‌کند."""
    current: Any = data
    for part in dotted_key.split("."):
        current = current[part]
    return current


def deep_set(data: dict[str, Any], dotted_key: str, value: Any) -> dict[str, Any]:
    """نسخه‌ای جدید از تنظیمات می‌سازد و مقدار یک کلید تو در تو را تغییر می‌دهد."""
    updated = deepcopy(data)
    current = updated
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = value
    return updated
