from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

from ..core.constraints import build_action_masks, privacy_allows
from ..core.entities import (
    REDUCTION_FACTORS,
    RETENTION_MULTIPLIERS,
    DataBatch,
    LifecycleAction,
    NodeState,
    NodeType,
    Operation,
    ReductionLevel,
    RetentionClass,
)
from ..core.lyapunov import LyapunovConfig, LyapunovController
from ..core.models import (
    CostWeights,
    aggregate_reliability,
    context_utility,
    data_node_compatibility,
    freshness,
    instantaneous_cost,
    processing_delay_seconds,
    processing_energy_j,
    storage_energy_j,
    transfer_delay_seconds,
    transfer_energy_j,
)
from ..core.reconfiguration import ReconfigurationConfig, ReconfigurationGate
from ..core.selection import select_top_k, waiting_debt
from ..data.shanghai import WorkloadTrace


BaseEnv = gym.Env if gym is not None else object


@dataclass(slots=True)
class StepMetrics:
    """شاخص‌های جمع‌شده برای یک بازه تصمیم."""

    delay: float = 0.0
    energy: float = 0.0
    traffic: float = 0.0
    migration: float = 0.0
    data_loss_utility: float = 0.0
    delivered_utility: float = 0.0


class IoTEdgeCloudEnv(BaseEnv):
    """محیط Trace-driven برای اجرای HiLAC-DLM در معماری IoT–Edge–Cloud."""

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any], workload: WorkloadTrace, seed: int | None = None) -> None:
        self.config = config
        self.env_cfg = config["environment"]
        self.model_cfg = config["model"]
        self.training_cfg = config["training"]
        self.workload = workload
        self.seed_value = int(config.get("seed", 42) if seed is None else seed)
        self.rng = np.random.default_rng(self.seed_value)

        self.n_iot = int(self.env_cfg["n_iot"])
        self.n_edge = int(self.env_cfg["n_edge"])
        self.n_cloud = int(self.env_cfg.get("n_cloud", 1))
        self.num_nodes = self.n_iot + self.n_edge + self.n_cloud
        self.top_k = int(self.env_cfg["top_k"])
        self.max_replicas = int(self.env_cfg["max_replicas"])
        self.max_steps = int(self.env_cfg["simulation_steps"])

        self.edge_start = self.n_iot
        self.cloud_id = self.num_nodes - 1
        self.source_edge_for_iot = {
            device_id: self.edge_start + (device_id % self.n_edge)
            for device_id in range(self.n_iot)
        }

        self.nodes: dict[int, NodeState] = {}
        self.bandwidth = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        self.latency_ms = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
        self.link_reliability = np.ones((self.num_nodes, self.num_nodes), dtype=np.float32)

        self.active_batches: list[DataBatch] = []
        self.selected_batches: list[DataBatch] = []
        self.current_step = 0
        self.next_batch_id = 0
        self.last_instant_cost = 0.0

        lyap_cfg = config["lyapunov"]
        self.lyapunov = LyapunovController(
            self.num_nodes,
            LyapunovConfig(
                V=float(lyap_cfg["V"]),
                beta_energy=float(lyap_cfg["beta_energy"]),
                beta_traffic=float(lyap_cfg["beta_traffic"]),
                beta_freshness=float(lyap_cfg["beta_freshness"]),
                per_node_energy_budget_j=float(lyap_cfg["per_node_energy_budget_j"]),
                traffic_budget_mb=float(self.env_cfg["traffic_budget_mb"]),
                freshness_violation_budget=float(self.env_cfg["freshness_violation_budget"]),
            ),
        )

        self.reconfiguration = ReconfigurationGate(
            ReconfigurationConfig(
                utility_threshold=float(self.env_cfg["trigger_utility_threshold"]),
                node_threshold=float(self.env_cfg["trigger_node_threshold"]),
                cost_threshold=float(self.env_cfg["trigger_cost_threshold"]),
                hysteresis_threshold=float(self.env_cfg["hysteresis_threshold"]),
                migration_budget_mb=float(self.env_cfg["migration_budget_mb"]),
                dwell_time_steps=int(self.env_cfg["dwell_time_steps"]),
            )
        )

        weights = config["cost_weights"]
        self.cost_weights = CostWeights(
            delay=float(weights["delay"]),
            freshness_violation=float(weights["freshness_violation"]),
            storage_pressure=float(weights["storage_pressure"]),
            load_imbalance=float(weights["load_imbalance"]),
            migration=float(weights["migration"]),
            data_loss=float(weights["data_loss"]),
            delivered_utility=float(weights["delivered_utility"]),
        )

        self.observation_dim = self.top_k * 10 + self.num_nodes * 7 + 8
        if spaces is not None:
            self.observation_space = spaces.Box(
                low=-10.0,
                high=10.0,
                shape=(self.observation_dim,),
                dtype=np.float32,
            )
            self.action_space = spaces.Dict(
                {
                    "operations": spaces.MultiDiscrete([5] * self.top_k),
                    "destinations": spaces.MultiDiscrete([self.num_nodes] * self.top_k),
                    "reductions": spaces.MultiDiscrete([3] * self.top_k),
                    "retentions": spaces.MultiDiscrete([4] * self.top_k),
                    "replicas": spaces.MultiDiscrete([self.max_replicas] * self.top_k),
                }
            )
        else:
            self.observation_space = None
            self.action_space = None

    def _create_nodes(self) -> None:
        """گره‌های IoT، Edge و Cloud را با ظرفیت‌های تعریف‌شده می‌سازد."""
        self.nodes.clear()
        for node_id in range(self.n_iot):
            self.nodes[node_id] = NodeState(
                node_id=node_id,
                node_type=NodeType.IOT,
                storage_capacity_mb=float(self.env_cfg["iot_storage_mb"]),
                storage_used_mb=0.0,
                energy_initial_j=float(self.env_cfg["iot_energy_j"]),
                energy_remaining_j=float(self.env_cfg["iot_energy_j"]),
                compute_capacity=float(self.env_cfg["iot_compute"]),
                compute_available=float(self.env_cfg["iot_compute"]),
                queue_load=0.0,
                reliability=float(self.env_cfg["iot_reliability"]),
                tx_power_w=float(self.env_cfg["tx_power_iot_w"]),
                failure_domain=node_id,
            )

        for offset in range(self.n_edge):
            node_id = self.edge_start + offset
            self.nodes[node_id] = NodeState(
                node_id=node_id,
                node_type=NodeType.EDGE,
                storage_capacity_mb=float(self.env_cfg["edge_storage_mb"]),
                storage_used_mb=0.0,
                energy_initial_j=float(self.env_cfg["edge_energy_j"]),
                energy_remaining_j=float(self.env_cfg["edge_energy_j"]),
                compute_capacity=float(self.env_cfg["edge_compute"]),
                compute_available=float(self.env_cfg["edge_compute"]),
                queue_load=0.0,
                reliability=float(self.env_cfg["edge_reliability"]),
                tx_power_w=float(self.env_cfg["tx_power_edge_w"]),
                failure_domain=10_000 + offset,
            )

        self.nodes[self.cloud_id] = NodeState(
            node_id=self.cloud_id,
            node_type=NodeType.CLOUD,
            storage_capacity_mb=float(self.env_cfg["cloud_storage_mb"]),
            storage_used_mb=0.0,
            energy_initial_j=float(self.env_cfg["cloud_energy_j"]),
            energy_remaining_j=float(self.env_cfg["cloud_energy_j"]),
            compute_capacity=float(self.env_cfg["cloud_compute"]),
            compute_available=float(self.env_cfg["cloud_compute"]),
            queue_load=0.0,
            reliability=float(self.env_cfg["cloud_reliability"]),
            tx_power_w=float(self.env_cfg["tx_power_cloud_w"]),
            failure_domain=99_999,
        )

    def _create_network(self) -> None:
        """پارامترهای ارتباطی را برای همه جفت‌گره‌ها ایجاد می‌کند."""
        base_bw = float(self.env_cfg["default_bandwidth_mbps"])
        base_lat = float(self.env_cfg["default_latency_ms"])
        base_rel = float(self.env_cfg["link_reliability"])

        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                if i == j:
                    self.bandwidth[i, j] = 10_000.0
                    self.latency_ms[i, j] = 0.0
                    self.link_reliability[i, j] = 1.0
                    continue
                ti = self.nodes[i].node_type
                tj = self.nodes[j].node_type
                if NodeType.CLOUD in {ti, tj}:
                    bw_factor, lat_factor, rel_factor = 0.80, 2.0, 0.99
                elif ti == NodeType.EDGE and tj == NodeType.EDGE:
                    bw_factor, lat_factor, rel_factor = 1.50, 0.75, 1.0
                elif NodeType.EDGE in {ti, tj}:
                    bw_factor, lat_factor, rel_factor = 1.0, 1.0, 1.0
                else:
                    bw_factor, lat_factor, rel_factor = 0.60, 1.50, 0.98
                self.bandwidth[i, j] = max(0.1, base_bw * bw_factor)
                self.latency_ms[i, j] = max(0.0, base_lat * lat_factor)
                self.link_reliability[i, j] = float(np.clip(base_rel * rel_factor, 0.0, 1.0))

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """اپیزود را از یک وضعیت معتبر و خالی شروع می‌کند."""
        if seed is not None:
            self.seed_value = int(seed)
        self.rng = np.random.default_rng(self.seed_value)
        self._create_nodes()
        self._create_network()
        self.active_batches = []
        self.selected_batches = []
        self.current_step = 0
        self.next_batch_id = 0
        self.last_instant_cost = 0.0
        self.lyapunov.reset()
        self.reconfiguration.reset()

        self._ingest_arrivals(self.current_step)
        self._refresh_node_loads()
        self._select_batches()
        observation = self._build_observation()
        info = self._build_info(0.0, 0.0, 0.0, 0.0)
        return observation, info

    def _ingest_arrivals(self, step: int) -> None:
        """رکوردهای workload را به Micro-batchهای واقعی شبیه‌ساز تبدیل می‌کند."""
        max_batch = float(self.env_cfg["max_batch_size_mb"])
        max_compute = float(self.env_cfg["max_compute_demand"])
        max_age = int(self.env_cfg["max_age_steps"])

        for row in self.workload.arrivals(step):
            source = int(row["source_station"]) % self.n_iot
            count = max(1, int(row["arrival_count"]))
            demand = float(np.clip(float(row["normalized_demand"]), 0.0, 1.0))
            size = float(np.clip(0.20 + 0.05 * count + self.rng.lognormal(-1.0, 0.45), 0.05, max_batch))
            priority = float(np.clip(self.rng.beta(2.2, 1.8), 0.05, 1.0))
            lifetime = int(self.rng.integers(max(8, max_age // 6), max_age + 1))
            compute = float(np.clip(self.rng.gamma(2.0, 1.0), 0.1, max_compute))
            min_rel = float(self.rng.uniform(0.95, 0.999))
            privacy = int(self.rng.choice([0, 1, 2], p=[0.55, 0.30, 0.15]))
            event_score = float(np.clip(demand + self.rng.normal(0.0, 0.10), 0.0, 1.0))
            sensitivity = float(self.rng.uniform(1.0, 4.0))

            batch = DataBatch(
                batch_id=self.next_batch_id,
                source_node=source,
                size_mb=size,
                generation_step=step,
                arrival_rate=float(count),
                priority=priority,
                max_age=lifetime,
                compute_demand=compute,
                min_reliability=min_rel,
                privacy_level=privacy,
                recent_demand=demand,
                event_score=event_score,
                time_sensitivity=sensitivity,
            )
            self.next_batch_id += 1

            if self.nodes[source].free_storage_mb >= size:
                self.nodes[source].storage_used_mb += size
                batch.locations = [source]
            else:
                edge = self.source_edge_for_iot[source]
                if self.nodes[edge].free_storage_mb >= size:
                    self.nodes[edge].storage_used_mb += size
                    batch.locations = [edge]
                else:
                    # اگر هیچ فضای محلی امنی وجود نداشته باشد، این ورودی به جای نقض قید حذف می‌شود.
                    continue
            self.active_batches.append(batch)

        self._enforce_active_limit()

    def _enforce_active_limit(self) -> None:
        """برای جلوگیری از رشد کنترل‌نشده حافظه، داده‌های بسیار قدیمی را به شکل امن پاک می‌کند."""
        limit = int(self.env_cfg["max_active_batches"])
        if len(self.active_batches) <= limit:
            return
        ranked = sorted(
            self.active_batches,
            key=lambda batch: (context_utility(batch, self.current_step), -batch.age(self.current_step)),
        )
        to_remove = ranked[: len(self.active_batches) - limit]
        for batch in to_remove:
            self._remove_batch_storage(batch)
            batch.discarded = True
        self.active_batches = [batch for batch in self.active_batches if not batch.discarded]

    def _remove_batch_storage(self, batch: DataBatch) -> None:
        """فضای اشغال‌شده تمام نسخه‌های یک داده را آزاد می‌کند."""
        size = float(batch.current_size_mb or batch.size_mb)
        for node_id in list(batch.locations):
            node = self.nodes[node_id]
            node.storage_used_mb = max(0.0, node.storage_used_mb - size)
        batch.locations.clear()

    def _refresh_node_loads(self) -> None:
        """فشار صف و ظرفیت پردازشی آزاد هر گره را از وضعیت جاری تقریب می‌زند."""
        counts = {node_id: 0 for node_id in self.nodes}
        for batch in self.active_batches:
            for node_id in batch.locations:
                counts[node_id] += 1
        for node_id, node in self.nodes.items():
            divisor = 40.0 if node.node_type == NodeType.CLOUD else 15.0 if node.node_type == NodeType.EDGE else 8.0
            node.queue_load = float(np.clip(counts[node_id] / divisor, 0.0, 1.0))
            node.compute_available = max(0.05, node.compute_capacity * (1.0 - 0.80 * node.queue_load))

    def _select_batches(self) -> None:
        """داده‌های فعال را با سازوکار Top-K انتخاب می‌کند."""
        storage_pressure = self._mean_storage_pressure()
        self.selected_batches = select_top_k(
            self.active_batches,
            self.current_step,
            storage_pressure,
            self.top_k,
        )

    def get_action_masks(self) -> dict[str, np.ndarray]:
        """ماسک جاری را برای استفاده مستقیم عامل برمی‌گرداند."""
        masks = build_action_masks(
            self.selected_batches,
            self.nodes,
            self.top_k,
            self.source_edge_for_iot,
            self.max_replicas,
            self.current_step,
        )
        return masks.as_dict()

    def _batch_features(self, batch: DataBatch | None) -> list[float]:
        """ویژگی‌های نرمال‌شده یک Micro-batch را برای بردار حالت تولید می‌کند."""
        if batch is None:
            return [0.0] * 10
        age_ratio = min(1.0, batch.age(self.current_step) / max(batch.max_age, 1))
        return [
            float((batch.current_size_mb or batch.size_mb) / max(float(self.env_cfg["max_batch_size_mb"]), 1e-6)),
            float(age_ratio),
            float(freshness(batch, self.current_step)),
            float(batch.priority),
            float(batch.recent_demand),
            float(batch.compute_demand / max(float(self.env_cfg["max_compute_demand"]), 1e-6)),
            float(batch.min_reliability),
            float(batch.privacy_level / 2.0),
            float(waiting_debt(batch, self.current_step)),
            float(len(batch.locations) / max(self.max_replicas, 1)),
        ]

    def _node_features(self, node: NodeState) -> list[float]:
        """وضعیت نرمال‌شده گره را برای observation می‌سازد."""
        return [
            float(1.0 - node.storage_pressure),
            float(node.energy_ratio),
            float(node.compute_ratio),
            float(node.queue_load),
            float(node.reliability),
            float(node.node_type == NodeType.EDGE),
            float(node.node_type == NodeType.CLOUD),
        ]

    def _build_observation(self) -> np.ndarray:
        """بردار حالت ثابت‌طول را از داده، گره، شبکه و صف‌های مجازی می‌سازد."""
        features: list[float] = []
        for slot in range(self.top_k):
            batch = self.selected_batches[slot] if slot < len(self.selected_batches) else None
            features.extend(self._batch_features(batch))
        for node_id in range(self.num_nodes):
            features.extend(self._node_features(self.nodes[node_id]))

        energy_q, traffic_q, fresh_q = self.lyapunov.normalized_summary()
        upper = self.bandwidth[np.triu_indices(self.num_nodes, 1)]
        latency_upper = self.latency_ms[np.triu_indices(self.num_nodes, 1)]
        features.extend(
            [
                float(np.mean(upper) / max(float(self.env_cfg["default_bandwidth_mbps"]), 1e-6)),
                float(np.mean(latency_upper) / max(float(self.env_cfg["default_latency_ms"]), 1e-6)),
                energy_q,
                traffic_q,
                fresh_q,
                float(len(self.active_batches) / max(int(self.env_cfg["max_active_batches"]), 1)),
                float(len(self.selected_batches) / max(self.top_k, 1)),
                float(self.current_step / max(self.max_steps, 1)),
            ]
        )
        observation = np.asarray(features, dtype=np.float32)
        if observation.shape != (self.observation_dim,):
            raise RuntimeError(
                f"ابعاد observation اشتباه است: {observation.shape} به جای {(self.observation_dim,)}"
            )
        return observation

    def _destination_compatibility(self, batch: DataBatch, destination: int) -> float:
        """سازگاری داده با مقصد را برای رتبه‌بندی داخلی محاسبه می‌کند."""
        current = batch.locations[0] if batch.locations else batch.source_node
        bw = float(self.bandwidth[current, destination])
        lat = float(self.latency_ms[current, destination]) / 1000.0
        transfer_energy = transfer_energy_j(
            self.nodes[current].tx_power_w,
            float(batch.current_size_mb or batch.size_mb),
            bw,
        )
        compute_ratio = batch.compute_demand / max(self.nodes[destination].compute_capacity, 1e-6)
        return data_node_compatibility(
            batch,
            self.nodes[destination],
            lat,
            float(self.link_reliability[current, destination]),
            transfer_energy,
            compute_ratio,
            float(self.env_cfg["reference_delay_seconds"]),
            float(self.env_cfg["reference_energy_j"]),
            bw / max(float(self.env_cfg["default_bandwidth_mbps"]), 1e-6),
        )

    def _apply_reduction(self, batch: DataBatch, reduction: ReductionLevel) -> None:
        """حجم داده و مصرف ذخیره‌سازی تمام نسخه‌ها را پس از کاهش حجم اصلاح می‌کند."""
        old_size = float(batch.current_size_mb or batch.size_mb)
        new_size = max(0.01, old_size * REDUCTION_FACTORS[reduction])
        if new_size >= old_size:
            return
        difference = old_size - new_size
        for node_id in batch.locations:
            self.nodes[node_id].storage_used_mb = max(
                0.0,
                self.nodes[node_id].storage_used_mb - difference,
            )
        batch.current_size_mb = new_size

    def _transfer_copy(
        self,
        batch: DataBatch,
        source: int,
        destination: int,
        move_primary: bool,
        metrics: StepMetrics,
        energy_by_node: np.ndarray,
    ) -> bool:
        """یک انتقال یا ایجاد نسخه را با کنترل ظرفیت انجام می‌دهد."""
        if destination in batch.locations:
            return True
        size = float(batch.current_size_mb or batch.size_mb)
        if self.nodes[destination].free_storage_mb + 1e-9 < size:
            return False
        bw = float(self.bandwidth[source, destination])
        latency = float(self.latency_ms[source, destination])
        delay = transfer_delay_seconds(size, bw, latency)
        energy = transfer_energy_j(self.nodes[source].tx_power_w, size, bw)

        metrics.delay += delay
        metrics.energy += energy
        metrics.traffic += size
        metrics.migration += size
        energy_by_node[source] += energy

        self.nodes[destination].storage_used_mb += size
        batch.locations.append(destination)

        if move_primary and source in batch.locations and len(batch.locations) > 1:
            self.nodes[source].storage_used_mb = max(0.0, self.nodes[source].storage_used_mb - size)
            batch.locations.remove(source)
            batch.last_migration_step = self.current_step
        return True

    def _ensure_replica_count(
        self,
        batch: DataBatch,
        target_count: int,
        metrics: StepMetrics,
        energy_by_node: np.ndarray,
    ) -> None:
        """در صورت امکان تعداد نسخه‌ها را تا حد درخواست‌شده افزایش می‌دهد."""
        target_count = max(1, min(target_count, self.max_replicas))
        if len(batch.locations) >= target_count:
            return
        source = batch.locations[0]
        source_edge = self.source_edge_for_iot.get(batch.source_node, batch.source_node)
        used_domains = {self.nodes[node_id].failure_domain for node_id in batch.locations}
        candidates = [
            node_id
            for node_id, node in self.nodes.items()
            if node_id not in batch.locations
            and node.available
            and privacy_allows(batch, node, source_edge)
        ]
        candidates.sort(key=lambda node_id: self._destination_compatibility(batch, node_id), reverse=True)
        for destination in candidates:
            if len(batch.locations) >= target_count:
                break
            size = float(batch.current_size_mb or batch.size_mb)
            node = self.nodes[destination]
            if node.free_storage_mb < size:
                continue
            if batch.priority >= 0.90 and node.failure_domain in used_domains:
                continue
            if self._transfer_copy(batch, source, destination, False, metrics, energy_by_node):
                used_domains.add(node.failure_domain)
                source = destination

    def _execute_action(
        self,
        batch: DataBatch,
        action: LifecycleAction,
        metrics: StepMetrics,
        energy_by_node: np.ndarray,
    ) -> None:
        """یک تصمیم چرخه عمر را روی وضعیت واقعی محیط اعمال می‌کند."""
        if batch.discarded:
            return

        current = batch.locations[0] if batch.locations else batch.source_node
        reduction = action.reduction or ReductionLevel.NONE
        self._apply_reduction(batch, reduction)
        size = float(batch.current_size_mb or batch.size_mb)
        utility = context_utility(batch, self.current_step)

        if action.retention is not None:
            multiplier = RETENTION_MULTIPLIERS[action.retention]
            batch.retention_until = self.current_step + max(1, int(multiplier * batch.max_age))

        if action.operation == Operation.DISCARD:
            if not batch.is_expired(self.current_step):
                metrics.data_loss_utility += utility
            self._remove_batch_storage(batch)
            batch.discarded = True
            return

        if action.operation == Operation.RETAIN:
            for node_id in batch.locations:
                energy = storage_energy_j(size, float(self.env_cfg["storage_energy_coeff"]))
                metrics.energy += energy
                energy_by_node[node_id] += energy
            return

        destination = current if action.destination is None else int(action.destination)
        if action.operation == Operation.ARCHIVE:
            destination = self.cloud_id

        if destination != current:
            trigger = self.reconfiguration.trigger(
                utility,
                self._destination_compatibility(batch, destination),
                self.last_instant_cost,
            )
            current_cost = 1.0 - self._destination_compatibility(batch, current)
            candidate_cost = 1.0 - self._destination_compatibility(batch, destination)
            allowed = trigger and self.reconfiguration.allow(
                current_cost=current_cost,
                candidate_cost=candidate_cost,
                migration_cost_mb=size,
                step=self.current_step,
                last_migration_step=batch.last_migration_step,
            )
            if allowed:
                self._transfer_copy(batch, current, destination, True, metrics, energy_by_node)
                current = batch.locations[0]

        if action.operation in {Operation.PROCESS, Operation.ARCHIVE}:
            node = self.nodes[current]
            proc_delay = processing_delay_seconds(
                batch.compute_demand,
                node.compute_available,
                float(self.env_cfg["processing_delay_coeff"]),
            )
            proc_energy = processing_energy_j(
                batch.compute_demand,
                float(self.env_cfg["compute_energy_coeff"]),
            )
            metrics.delay += proc_delay
            metrics.energy += proc_energy
            energy_by_node[current] += proc_energy
            metrics.delivered_utility += utility
            batch.delivered = True

        if action.operation == Operation.TRANSFER:
            metrics.delivered_utility += utility * 0.5

        target_replicas = int(action.replica_count or 1)
        self._ensure_replica_count(batch, target_replicas, metrics, energy_by_node)

    def _cleanup_expired(self) -> None:
        """داده‌های بسیار فراتر از عمر مفید را بدون جریمه حذف زودهنگام پاک می‌کند."""
        for batch in self.active_batches:
            if batch.discarded:
                continue
            if batch.age(self.current_step) > int(1.5 * batch.max_age):
                self._remove_batch_storage(batch)
                batch.discarded = True
            elif batch.retention_until is not None and self.current_step > batch.retention_until and batch.is_expired(self.current_step):
                self._remove_batch_storage(batch)
                batch.discarded = True
        self.active_batches = [batch for batch in self.active_batches if not batch.discarded]

    def _mean_storage_pressure(self) -> float:
        """میانگین فشار ذخیره‌سازی گره‌های IoT و Edge را برمی‌گرداند."""
        values = [
            node.storage_pressure
            for node in self.nodes.values()
            if node.node_type != NodeType.CLOUD
        ]
        return float(np.mean(values)) if values else 0.0

    def _freshness_stats(self) -> tuple[float, float]:
        """میانگین تازگی و نرخ نقض آستانه تازگی را محاسبه می‌کند."""
        if not self.active_batches:
            return 1.0, 0.0
        values = np.asarray(
            [freshness(batch, self.current_step) for batch in self.active_batches],
            dtype=np.float32,
        )
        target = float(self.env_cfg["freshness_target"])
        return float(values.mean()), float(np.mean(values < target))

    def _mean_reliability(self) -> float:
        """قابلیت اطمینان میانگین داده‌های فعال را محاسبه می‌کند."""
        if not self.active_batches:
            return 1.0
        values = [
            aggregate_reliability(batch, batch.locations, self.nodes)
            for batch in self.active_batches
        ]
        return float(np.mean(values))

    def _build_info(self, reward: float, delay: float, energy: float, traffic: float) -> dict[str, float | int]:
        """خروجی قابل ذخیره برای لاگ و ارزیابی را می‌سازد."""
        fresh, violation = self._freshness_stats()
        return {
            "step": int(self.current_step),
            "reward": float(reward),
            "freshness": float(fresh),
            "freshness_violation": float(violation),
            "delay": float(delay),
            "energy": float(energy),
            "traffic": float(traffic),
            "storage_pressure": float(self._mean_storage_pressure()),
            "reliability": float(self._mean_reliability()),
            "active_batches": int(len(self.active_batches)),
            "instant_cost": float(self.last_instant_cost),
        }

    def step(self, action: dict[str, np.ndarray | list[int]]):
        """یک بازه تصمیم را اجرا کرده و وضعیت بعدی و پاداش را تولید می‌کند."""
        masks = self.get_action_masks()
        metrics = StepMetrics()
        energy_by_node = np.zeros(self.num_nodes, dtype=np.float32)

        operations = np.asarray(action["operations"], dtype=np.int64)
        destinations = np.asarray(action["destinations"], dtype=np.int64)
        reductions = np.asarray(action["reductions"], dtype=np.int64)
        retentions = np.asarray(action["retentions"], dtype=np.int64)
        replicas = np.asarray(action["replicas"], dtype=np.int64)

        for slot, batch in enumerate(list(self.selected_batches)):
            if not masks["active"][slot]:
                continue
            op = int(operations[slot])
            if not masks["operation"][slot, op]:
                op = int(Operation.RETAIN)
            destination = int(destinations[slot])
            if not masks["destination"][slot, destination]:
                destination = batch.locations[0] if batch.locations else batch.source_node
            reduction = int(reductions[slot])
            if not masks["reduction"][slot, reduction]:
                reduction = int(ReductionLevel.NONE)
            retention = int(retentions[slot])
            if not masks["retention"][slot, retention]:
                retention = int(RetentionClass.SHORT)
            replica_index = int(replicas[slot])
            if not masks["replica"][slot, replica_index]:
                replica_index = 0

            lifecycle_action = LifecycleAction(
                operation=Operation(op),
                destination=destination,
                reduction=ReductionLevel(reduction),
                retention=RetentionClass(retention),
                replica_count=replica_index + 1,
            )
            self._execute_action(batch, lifecycle_action, metrics, energy_by_node)

        for node_id, energy in enumerate(energy_by_node):
            self.nodes[node_id].energy_remaining_j = max(
                0.0,
                self.nodes[node_id].energy_remaining_j - float(energy),
            )

        self.active_batches = [batch for batch in self.active_batches if not batch.discarded]
        self._refresh_node_loads()

        mean_freshness, freshness_violation = self._freshness_stats()
        storage_pressure = self._mean_storage_pressure()
        edge_loads = [
            node.queue_load
            for node in self.nodes.values()
            if node.node_type == NodeType.EDGE
        ]
        load_imbalance = float(np.std(edge_loads)) if edge_loads else 0.0
        count = max(1, len(self.selected_batches))
        mean_delay = metrics.delay / count
        delay_norm = mean_delay / max(float(self.env_cfg["reference_delay_seconds"]), 1e-6)
        migration_norm = metrics.migration / max(float(self.env_cfg["migration_budget_mb"]), 1e-6)
        data_loss_norm = metrics.data_loss_utility / count
        delivered_norm = metrics.delivered_utility / count

        self.last_instant_cost = instantaneous_cost(
            delay_norm=delay_norm,
            freshness_violation=freshness_violation,
            storage_pressure=storage_pressure,
            load_imbalance=load_imbalance,
            migration_norm=migration_norm,
            data_loss_norm=data_loss_norm,
            delivered_utility_norm=delivered_norm,
            weights=self.cost_weights,
        )

        reward = self.lyapunov.reward(
            self.last_instant_cost,
            energy_by_node,
            metrics.traffic,
            freshness_violation,
            float(self.training_cfg["reward_clip"]),
        )
        self.lyapunov.update(energy_by_node, metrics.traffic, freshness_violation)

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        if not terminated:
            self._cleanup_expired()
            self._ingest_arrivals(self.current_step)
            self._refresh_node_loads()
            self._select_batches()
            observation = self._build_observation()
        else:
            observation = np.zeros(self.observation_dim, dtype=np.float32)

        info = self._build_info(reward, mean_delay, metrics.energy, metrics.traffic)
        info["mean_freshness_before_next_arrival"] = float(mean_freshness)
        return observation, reward, terminated, truncated, info
