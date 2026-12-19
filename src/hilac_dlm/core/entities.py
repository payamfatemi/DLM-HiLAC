from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable


class NodeType(IntEnum):
    """نوع گره در معماری سه‌لایه."""

    IOT = 0
    EDGE = 1
    CLOUD = 2


class Operation(IntEnum):
    """عملیات اصلی چرخه عمر داده."""

    RETAIN = 0
    PROCESS = 1
    TRANSFER = 2
    ARCHIVE = 3
    DISCARD = 4


class ReductionLevel(IntEnum):
    """سطح کاهش حجم داده."""

    NONE = 0
    COMPRESS = 1
    AGGREGATE = 2


class RetentionClass(IntEnum):
    """کلاس مدت نگهداری داده."""

    VERY_SHORT = 0
    SHORT = 1
    MEDIUM = 2
    LONG = 3


REDUCTION_FACTORS: dict[ReductionLevel, float] = {
    ReductionLevel.NONE: 1.0,
    ReductionLevel.COMPRESS: 0.60,
    ReductionLevel.AGGREGATE: 0.40,
}

RETENTION_MULTIPLIERS: dict[RetentionClass, float] = {
    RetentionClass.VERY_SHORT: 0.25,
    RetentionClass.SHORT: 0.50,
    RetentionClass.MEDIUM: 0.75,
    RetentionClass.LONG: 1.00,
}


@dataclass(slots=True)
class DataBatch:
    """نماینده یک Micro-batch فعال در شبیه‌ساز."""

    batch_id: int
    source_node: int
    size_mb: float
    generation_step: int
    arrival_rate: float
    priority: float
    max_age: int
    compute_demand: float
    min_reliability: float
    privacy_level: int
    recent_demand: float
    event_score: float = 0.0
    time_sensitivity: float = 2.0
    current_size_mb: float | None = None
    locations: list[int] = field(default_factory=list)
    last_selected_step: int = -1
    last_migration_step: int = -10_000
    retention_until: int | None = None
    discarded: bool = False
    delivered: bool = False

    def __post_init__(self) -> None:
        if self.current_size_mb is None:
            self.current_size_mb = float(self.size_mb)
        if not self.locations:
            self.locations = [self.source_node]

    def age(self, step: int) -> int:
        """سن داده را بر حسب تعداد بازه تصمیم برمی‌گرداند."""
        return max(0, step - self.generation_step)

    def is_expired(self, step: int) -> bool:
        """مشخص می‌کند داده از عمر مفید خود عبور کرده است یا خیر."""
        return self.age(step) >= self.max_age


@dataclass(slots=True)
class NodeState:
    """وضعیت یک گره محاسباتی/ذخیره‌سازی در لحظه جاری."""

    node_id: int
    node_type: NodeType
    storage_capacity_mb: float
    storage_used_mb: float
    energy_initial_j: float
    energy_remaining_j: float
    compute_capacity: float
    compute_available: float
    queue_load: float
    reliability: float
    tx_power_w: float
    failure_domain: int
    available: bool = True

    @property
    def free_storage_mb(self) -> float:
        """فضای ذخیره‌سازی آزاد را برمی‌گرداند."""
        return max(0.0, self.storage_capacity_mb - self.storage_used_mb)

    @property
    def storage_pressure(self) -> float:
        """نسبت استفاده از ذخیره‌سازی را در بازه صفر تا یک برمی‌گرداند."""
        if self.storage_capacity_mb <= 0:
            return 1.0
        return min(1.0, self.storage_used_mb / self.storage_capacity_mb)

    @property
    def energy_ratio(self) -> float:
        """نسبت انرژی باقی‌مانده را در بازه صفر تا یک برمی‌گرداند."""
        if self.energy_initial_j <= 0:
            return 0.0
        return min(1.0, max(0.0, self.energy_remaining_j / self.energy_initial_j))

    @property
    def compute_ratio(self) -> float:
        """نسبت ظرفیت پردازشی آزاد را برمی‌گرداند."""
        if self.compute_capacity <= 0:
            return 0.0
        return min(1.0, max(0.0, self.compute_available / self.compute_capacity))


@dataclass(slots=True)
class LifecycleAction:
    """تصمیم چندبخشی عامل برای یک Micro-batch."""

    operation: Operation
    destination: int | None = None
    reduction: ReductionLevel | None = None
    retention: RetentionClass | None = None
    replica_count: int | None = None


@dataclass(slots=True)
class ActionBatch:
    """مجموعه تصمیم‌های یک بازه برای K داده انتخاب‌شده."""

    operations: list[int]
    destinations: list[int]
    reductions: list[int]
    retentions: list[int]
    replicas: list[int]

    @classmethod
    def from_iterables(
        cls,
        operations: Iterable[int],
        destinations: Iterable[int],
        reductions: Iterable[int],
        retentions: Iterable[int],
        replicas: Iterable[int],
    ) -> "ActionBatch":
        """ورودی‌های iterable را به لیست استاندارد تبدیل می‌کند."""
        return cls(
            list(operations),
            list(destinations),
            list(reductions),
            list(retentions),
            list(replicas),
        )
