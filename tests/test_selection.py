from hilac_dlm.core.entities import DataBatch
from hilac_dlm.core.selection import waiting_debt, urgency_score


def make_batch(batch_id: int, priority: float, last_selected: int):
    """یک داده کوچک برای تست Top-K می‌سازد."""
    return DataBatch(
        batch_id=batch_id,
        source_node=0,
        size_mb=1.0,
        generation_step=0,
        arrival_rate=1.0,
        priority=priority,
        max_age=100,
        compute_demand=1.0,
        min_reliability=0.95,
        privacy_level=0,
        recent_demand=0.2,
        last_selected_step=last_selected,
    )


def test_waiting_debt_grows():
    """بدهی انتظار برای داده‌ای که مدت بیشتری انتخاب نشده باید بزرگ‌تر باشد."""
    recent = make_batch(1, 0.5, 45)
    old = make_batch(2, 0.5, 5)
    assert waiting_debt(old, 50) > waiting_debt(recent, 50)
    assert urgency_score(old, 50, 0.5) > urgency_score(recent, 50, 0.5)
