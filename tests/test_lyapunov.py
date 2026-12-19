import numpy as np

from hilac_dlm.core.lyapunov import LyapunovConfig, LyapunovController


def test_virtual_queues_accumulate_excess():
    """مصرف بالاتر از بودجه باید بدهی صف مجازی را افزایش دهد."""
    controller = LyapunovController(
        2,
        LyapunovConfig(
            V=1.0,
            beta_energy=0.1,
            beta_traffic=0.1,
            beta_freshness=0.1,
            per_node_energy_budget_j=5.0,
            traffic_budget_mb=10.0,
            freshness_violation_budget=0.1,
        ),
    )
    controller.update(np.array([7.0, 3.0], dtype=np.float32), 12.0, 0.2)
    assert controller.energy_queues[0] > 0
    assert controller.energy_queues[1] == 0
    assert controller.traffic_queue > 0
    assert controller.freshness_queue > 0
