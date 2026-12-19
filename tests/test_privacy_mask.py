from hilac_dlm.core.constraints import build_action_masks
from hilac_dlm.core.entities import DataBatch, NodeState, NodeType, Operation


def test_sensitive_data_cannot_archive_to_cloud():
    """داده با سطح حریم خصوصی بالا نباید Cloud را به عنوان مقصد مجاز داشته باشد."""
    nodes = {
        0: NodeState(0, NodeType.IOT, 100, 1, 100, 100, 1, 1, 0, 0.95, 1, 0),
        1: NodeState(1, NodeType.EDGE, 100, 0, 100, 100, 10, 10, 0, 0.98, 2, 1),
        2: NodeState(2, NodeType.CLOUD, 1000, 0, 1e9, 1e9, 100, 100, 0, 0.999, 5, 2),
    }
    batch = DataBatch(1, 0, 1, 0, 1, 0.8, 100, 1, 0.95, 2, 0.5)
    masks = build_action_masks([batch], nodes, 1, {0: 1}, 3, 0)
    assert not masks.destination[0, 2]
    assert not masks.operation[0, int(Operation.ARCHIVE)]
