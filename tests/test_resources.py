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



def test_machine_prefers_cuda_then_xpu_then_mps(monkeypatch):
    import types
    import torch

    def props(name="GPU", mem=8 * 1024 ** 3):
        return types.SimpleNamespace(name=name, total_memory=mem)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props("GPU 0"))
    assert resources.machine()["device"] == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Xpu:
        def is_available(self):
            return True
        def get_device_properties(self, i):
            return props("XPU", 16 * 1024 ** 3)
    monkeypatch.setattr(torch, "xpu", Xpu(), raising=False)
    info = resources.machine()
    assert info["device"] == "xpu" and info["gpu"] == "XPU"

    class XpuOff:
        def is_available(self):
            return False
    monkeypatch.setattr(torch, "xpu", XpuOff(), raising=False)
    class Mps:
        def is_available(self):
            return True
    if getattr(torch.backends, "mps", None) is None:
        monkeypatch.setattr(torch.backends, "mps", Mps(), raising=False)
    else:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resources.machine()["device"] == "mps"
