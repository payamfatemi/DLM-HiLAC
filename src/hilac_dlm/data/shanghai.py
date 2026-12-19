from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "start_time": ("start_time", "start", "begin_time", "stime", "starttime", "date_time", "datetime", "timestamp"),
    "end_time": ("end_time", "end", "finish_time", "etime", "endtime"),
    "user_id": ("user_id", "userid", "uid", "user", "subscriber_id"),
    "station_id": ("station_id", "base_station", "bs_id", "cell_id", "station", "location_id"),
    "latitude": ("latitude", "lat", "station_lat", "bs_lat"),
    "longitude": ("longitude", "lon", "lng", "station_lon", "bs_lon"),
}


def _normalized_columns(columns: Iterable[str]) -> dict[str, str]:
    """نام ستون‌ها را برای تطبیق مقاوم در برابر فاصله و حروف بزرگ آماده می‌کند."""
    return {str(col).strip().lower(): str(col) for col in columns}


def detect_columns(frame: pd.DataFrame) -> dict[str, str]:
    """ستون‌های اصلی Shanghai Telecom را با چند نام متداول پیدا می‌کند."""
    normalized = _normalized_columns(frame.columns)
    mapping: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                mapping[canonical] = normalized[alias]
                break
    if "start_time" not in mapping:
        raise ValueError(
            "ستون زمان شروع پیدا نشد. نام ستون زمان را به start_time تغییر دهید یا alias جدید اضافه کنید."
        )
    if "station_id" not in mapping:
        raise ValueError(
            "ستون شناسه ایستگاه پیدا نشد. نام آن را به station_id تغییر دهید یا alias جدید اضافه کنید."
        )
    return mapping


def preprocess_shanghai_csv(
    input_path: str | Path,
    output_path: str | Path,
    slot_minutes: int = 10,
) -> pd.DataFrame:
    """CSV خام را به trace سبک و مناسب شبیه‌ساز تبدیل می‌کند."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    frame = pd.read_csv(input_path)
    mapping = detect_columns(frame)

    timestamp = pd.to_datetime(frame[mapping["start_time"]], errors="coerce")
    station = frame[mapping["station_id"]].astype(str)

    clean = pd.DataFrame({"timestamp": timestamp, "station_id": station}).dropna()
    clean["slot_time"] = clean["timestamp"].dt.floor(f"{slot_minutes}min")

    grouped = (
        clean.groupby(["slot_time", "station_id"], as_index=False)
        .size()
        .rename(columns={"size": "arrival_count"})
        .sort_values(["slot_time", "station_id"])
    )

    unique_times = {value: idx for idx, value in enumerate(grouped["slot_time"].drop_duplicates())}
    grouped["step"] = grouped["slot_time"].map(unique_times).astype(int)
    station_codes = {value: idx for idx, value in enumerate(grouped["station_id"].drop_duplicates())}
    grouped["source_station"] = grouped["station_id"].map(station_codes).astype(int)

    max_count = max(1, int(grouped["arrival_count"].max()))
    grouped["normalized_demand"] = grouped["arrival_count"] / max_count
    grouped = grouped[["step", "slot_time", "source_station", "arrival_count", "normalized_demand"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        grouped.to_csv(output_path, index=False)
    else:
        grouped.to_parquet(output_path, index=False)
    return grouped


@dataclass(slots=True)
class WorkloadTrace:
    """دسترسی ساده به رکوردهای ورود داده در هر بازه تصمیم."""

    frame: pd.DataFrame

    @classmethod
    def from_file(cls, path: str | Path) -> "WorkloadTrace":
        """trace پردازش‌شده را از CSV یا Parquet می‌خواند."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"فایل trace پیدا نشد: {path}")
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
        else:
            frame = pd.read_parquet(path)
        required = {"step", "source_station", "arrival_count", "normalized_demand"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"ستون‌های لازم در trace وجود ندارند: {sorted(missing)}")
        return cls(frame.sort_values("step").reset_index(drop=True))

    @classmethod
    def synthetic(
        cls,
        steps: int,
        sources: int,
        base_arrival_rate: float,
        seed: int,
    ) -> "WorkloadTrace":
        """برای تست و smoke-test یک trace مصنوعی ولی پویا می‌سازد."""
        rng = np.random.default_rng(seed)
        rows: list[dict[str, float | int]] = []
        for step in range(steps):
            seasonal = 0.65 + 0.35 * (1.0 + np.sin(2.0 * np.pi * step / max(12, steps // 4)))
            total_rate = max(1.0, base_arrival_rate * seasonal)
            shares = rng.dirichlet(np.ones(sources))
            for source in range(sources):
                count = int(rng.poisson(max(0.01, total_rate * shares[source])))
                if count <= 0:
                    continue
                rows.append(
                    {
                        "step": step,
                        "source_station": source,
                        "arrival_count": count,
                        "normalized_demand": float(min(1.0, count / max(1.0, base_arrival_rate))),
                    }
                )
        return cls(pd.DataFrame(rows))

    def arrivals(self, step: int) -> list[dict[str, float | int]]:
        """تمام رکوردهای مربوط به یک step را برمی‌گرداند."""
        part = self.frame[self.frame["step"] == step]
        return part.to_dict(orient="records")
