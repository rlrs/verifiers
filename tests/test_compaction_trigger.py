import pytest

from verifiers.v1.harnesses.compaction_trigger import EarlyCompaction


def test_early_compaction_is_off_by_default():
    assert EarlyCompaction().threshold("task") is None


def test_early_compaction_draw_is_per_task_and_bounded():
    early = EarlyCompaction(fraction=0.5, min_tokens=24576, max_tokens=49152)
    draws = [early.threshold(f"task-{i}") for i in range(2000)]
    hits = [d for d in draws if d is not None]
    assert 0.45 < len(hits) / len(draws) < 0.55
    assert min(hits) >= 24576 and max(hits) <= 49152
    assert [early.threshold(f"task-{i}") for i in range(2000)] == draws
    assert early.threshold(None) is None


def test_early_compaction_rejects_inverted_range():
    with pytest.raises(ValueError):
        EarlyCompaction(min_tokens=4096, max_tokens=2048)
