from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .entities import DataBatch, NodeState, NodeType, Operation


@dataclass(slots=True)
class ActionMasks:
    """ماسک‌های لازم برای سرهای مختلف سیاست سلسله‌مراتبی."""

    active: np.ndarray
    operation: np.ndarray
    destination: np.ndarray
    reduction: np.ndarray
    retention: np.ndarray
    replica: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        """ماسک‌ها را برای ذخیره در Rollout Buffer به دیکشنری تبدیل می‌کند."""
        return {
            "active": self.active,
            "operation": self.operation,
            "destination": self.destination,
            "reduction": self.reduction,
            "retention": self.retention,
            "replica": self.replica,
        }


def privacy_allows(batch: DataBatch, node: NodeState, source_edge_id: int) -> bool:
    """یک سیاست ساده و قابل تغییر برای مجازبودن مقصد از نظر حریم خصوصی اعمال می‌کند."""
    if batch.privacy_level <= 0:
        return True
    if batch.privacy_level == 1:
        return node.node_type != NodeType.CLOUD
    return node.node_id in {batch.source_node, source_edge_id}


def build_action_masks(
    selected: list[DataBatch],
    nodes: dict[int, NodeState],
    top_k: int,
    source_edge_for_iot: dict[int, int],
    max_replicas: int,
    step: int,
) -> ActionMasks:
    """قیود سخت را پیش از نمونه‌گیری به ماسک قابل استفاده برای Actor تبدیل می‌کند."""
    num_nodes = len(nodes)
    active = np.zeros(top_k, dtype=np.bool_)
    operation = np.zeros((top_k, 5), dtype=np.bool_)
    destination = np.zeros((top_k, num_nodes), dtype=np.bool_)
    reduction = np.zeros((top_k, 3), dtype=np.bool_)
    retention = np.zeros((top_k, 4), dtype=np.bool_)
    replica = np.zeros((top_k, max_replicas), dtype=np.bool_)

    for slot in range(top_k):
        if slot >= len(selected):
            operation[slot, Operation.RETAIN] = True
            destination[slot, 0] = True
            reduction[slot, 0] = True
            retention[slot, 0] = True
            replica[slot, 0] = True
            continue

        batch = selected[slot]
        active[slot] = True

        # نگهداری و پردازش معمولاً ممکن هستند؛ حذف برای داده بحرانی تازه محدود می‌شود.
        operation[slot, Operation.RETAIN] = True
        operation[slot, Operation.PROCESS] = True
        operation[slot, Operation.TRANSFER] = True
        operation[slot, Operation.ARCHIVE] = True
        operation[slot, Operation.DISCARD] = batch.priority < 0.90 or batch.is_expired(step)

        source_edge = source_edge_for_iot.get(batch.source_node, batch.source_node)
        for node_id, node in nodes.items():
            if not node.available:
                continue
            if node.free_storage_mb + 1e-9 < float(batch.current_size_mb or batch.size_mb):
                continue
            if not privacy_allows(batch, node, source_edge):
                continue
            destination[slot, node_id] = True

        cloud_id = max(nodes)
        operation[slot, Operation.ARCHIVE] = bool(destination[slot, cloud_id])
        reduction[slot, :] = True
        retention[slot, :] = True

        feasible_ids = np.flatnonzero(destination[slot])
        reliabilities = sorted(
            (nodes[int(node_id)].reliability for node_id in feasible_ids),
            reverse=True,
        )
        for idx in range(max_replicas):
            requested = idx + 1
            if requested > len(reliabilities):
                continue
            failure = 1.0
            for reliability in reliabilities[:requested]:
                failure *= 1.0 - reliability
            combined = 1.0 - failure
            replica[slot, idx] = combined + 1e-9 >= batch.min_reliability

        # همیشه حداقل یک گزینه معتبر برای هر سر نگه داشته می‌شود تا توزیع کاتگوریکال خراب نشود.
        if not destination[slot].any():
            current = batch.locations[0] if batch.locations else batch.source_node
            destination[slot, current] = True
        if not replica[slot].any():
            replica[slot, 0] = True

    return ActionMasks(active, operation, destination, reduction, retention, replica)
