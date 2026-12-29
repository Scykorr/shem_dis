from app.stats.holdout import HoldoutFilterError, isolate_holdout_frame
import pytest


def test_mixed_units_blocked_without_filter():
    records = [
        {"indicator_code": "wage", "unit": "руб.", "value": 10, "period_start": "2024-01-01"},
        {"indicator_code": "cpi", "unit": "%", "value": 101, "period_start": "2024-01-01"},
    ]
    with pytest.raises(HoldoutFilterError):
        isolate_holdout_frame(records, {"variable_mapping": {}})


def test_filter_by_indicator_code():
    records = [
        {"indicator_code": "wage", "unit": "руб.", "value": 10, "period_start": "2024-01-01"},
        {"indicator_code": "cpi", "unit": "%", "value": 101, "period_start": "2024-01-01"},
        {"indicator_code": "wage", "unit": "руб.", "value": 12, "period_start": "2024-02-01"},
    ]
    frame, info = isolate_holdout_frame(records, {"variable_mapping": {"indicator_code": "wage"}})
    assert len(frame) == 2
    assert set(frame["unit"]) == {"руб."}
    assert info["filters"]["indicator_code"] == "wage"
