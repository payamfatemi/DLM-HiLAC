from hilac_dlm.core.entities import DataBatch, NodeState, NodeType
from hilac_dlm.core.models import freshness, aggregate_reliability


def test_freshness_decreases_with_age():
    """تازگی باید با افزایش سن کاهش پیدا کند."""
    batch = DataBatch(
        batch_id=1,
        source_node=0,
        size_mb=1.0,
        generation_step=0,
        arrival_rate=1.0,
        priority=0.8,
        max_age=100,
        compute_demand=1.0,
        min_reliability=0.95,
        privacy_level=0,
        recent_demand=0.5,
    )
    assert freshness(batch, 10) > freshness(batch, 50)


def test_replication_improves_reliability():
    """با فرض استقلال تقریبی، دو نسخه باید قابلیت اطمینان بیشتری از یک نسخه داشته باشند."""
    nodes = {
        0: NodeState(0, NodeType.EDGE, 100, 0, 100, 100, 10, 10, 0, 0.9, 1, 1),
        1: NodeState(1, NodeType.EDGE, 100, 0, 100, 100, 10, 10, 0, 0.9, 1, 2),
    }
    batch = DataBatch(1, 0, 1, 0, 1, 0.5, 10, 1, 0.95, 0, 0.5)
    one = aggregate_reliability(batch, [0], nodes)
    two = aggregate_reliability(batch, [0, 1], nodes)
    assert two > one
