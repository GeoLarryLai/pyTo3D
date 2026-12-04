import pytest
from pyto3d import resources


def test_boost_uses_more_of_the_machine_than_standard():
    s, b = resources.profile("standard", device="cpu"), resources.profile("boost", device="cpu")
    assert s.threads <= b.threads
    assert s.mem_floor_gb >= b.mem_floor_gb
    assert s.mem_budget_gb <= b.mem_budget_gb
    assert s.work_px <= b.work_px and s.max_frames <= b.max_frames


def test_sizes_suit_the_depth_models():
    p = resources.profile("standard", device="cpu")
    assert p.work_px % 14 == 0 and p.tile_px % 14 == 0 and p.pano360_px % 14 == 0
    assert not p.fp16                    # half precision only on GPUs


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        resources.profile("turbo")


def test_memory_check_stops_impossible_steps():
    p = resources.profile("standard", device="cpu")
    with pytest.raises(resources.MemoryLimit):
        resources.check_memory(p, need_gb=10_000, what="test")
    resources.check_memory(p, need_gb=0.01, what="test")


def test_timer_records_each_stage():
    t = resources.Timer()
    with t.stage("a"):
        sum(range(1000))
    with t.stage("b"):
        pass
    assert [r["stage"] for r in t.rows] == ["a", "b"]
    assert all(r["peak_ram_gb"] > 0 for r in t.rows)
