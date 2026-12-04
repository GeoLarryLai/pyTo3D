# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Machine check, Standard/Boost run modes, memory safety caps and a stage timer.

Every heavy step asks the active profile how big to work (image size, tile size, frame count,
threads), so a small laptop runs the same workflow as a large desktop, only slower.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
import gc, os, platform, threading, time

import psutil

GB = 1024 ** 3


def machine() -> dict:
    """RAM, CPU cores and the best compute device (cuda, mps or cpu)."""
    vm = psutil.virtual_memory()
    info = dict(system=platform.system(), arch=platform.machine(), cpus=os.cpu_count() or 1,
                ram_gb=round(vm.total / GB, 1), free_gb=round(vm.available / GB, 1), device="cpu", gpu=None)
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(device="cuda", gpu=p.name, gpu_gb=round(p.total_memory / GB, 1))
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            name, gpu_gb = "XPU", None
            try:
                p = torch.xpu.get_device_properties(0)
                name = getattr(p, "name", None) or name
                mem = getattr(p, "total_memory", None)
                if mem:
                    gpu_gb = round(mem / GB, 1)
            except Exception:
                pass
            extra = dict(gpu=name)
            if gpu_gb is not None:
                extra["gpu_gb"] = gpu_gb
            info.update(device="xpu", **extra)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info.update(device="mps", gpu="GPU (shares system memory)")
    except ImportError:
        pass
    return info


@dataclass
class Profile:
    """How hard to run. Built by ``profile(mode)``; every field can be changed by hand."""
    mode: str
    device: str
    threads: int
    mem_budget_gb: float          # what one run may use on top of what is already in use
    mem_floor_gb: float           # always leave at least this much free for the rest of the computer
    work_px: int                  # long side for single-photo depth (multiple of 14)
    tile_px: int                  # tile height for panoramas / cube faces (multiple of 14)
    pano360_px: int               # equirect width for 360 depth (DA360)
    view_px: int                  # long side of video frames sent to SfM
    max_frames: int               # most video frames used for SfM
    sift_features: int
    fp16: bool                    # half precision on GPU only
    machine: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def _m14(x):
    return int(max(14, round(x / 14) * 14))


def profile(mode: str = "standard", device: str | None = None) -> Profile:
    """Pick sizes from this machine's RAM, cores and GPU.

    Standard (default) leaves cores and memory for other work. Boost uses most of the machine,
    but both modes keep a hard memory floor so the computer never runs out of memory."""
    mode = mode.lower()
    if mode not in ("standard", "boost"):
        raise ValueError("mode is 'standard' or 'boost'")
    m = machine()
    dev = device or m["device"]
    boost = mode == "boost"
    cpus = m["cpus"]
    threads = cpus if boost else max(1, min(cpus - 2, int(cpus * 0.75)))
    floor = max(1.5, 0.12 * m["ram_gb"]) if boost else max(2.5, 0.25 * m["ram_gb"])
    budget = max(0.5, min(m["free_gb"] - floor, (0.85 if boost else 0.6) * m["ram_gb"]))
    # sizes scale with memory; GPU machines can afford bigger inputs because they finish sooner
    big = budget >= 6 or dev != "cpu"
    work = 1008 if big else (756 if budget >= 3 else 504)
    if boost and dev != "cpu":
        work = 1512
    tile = 1008 if big else 756
    p360 = 1036 if (budget >= 3 or dev != "cpu") else 518
    if boost and budget >= 8:
        p360 = 1554
    view = 1600 if budget >= 6 else (1280 if budget >= 3 else 960)
    frames = int(min(300, max(30, budget * (25 if boost else 15))))
    return Profile(mode, dev, threads, round(budget, 1), round(floor, 1), _m14(work), _m14(tile), int(p360 // 14 * 14),
                   view, frames, 8192 if budget >= 3 else 4096, dev in ("cuda", "xpu", "mps"), m)


def apply(p: Profile) -> None:
    """Set thread counts for torch, OpenCV and BLAS to the profile."""
    os.environ["OMP_NUM_THREADS"] = str(p.threads)
    try:
        import torch
        torch.set_num_threads(p.threads)
    except ImportError:
        pass
    try:
        import cv2
        cv2.setNumThreads(p.threads)
    except ImportError:
        pass


def free_memory() -> None:
    """Drop cached tensors and run the garbage collector between stages."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            try:
                torch.xpu.empty_cache()
            except Exception:
                pass
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


class MemoryLimit(RuntimeError):
    pass


def hard_floor_gb(ram_gb: float) -> float:
    """Free memory that is never given away, in any mode."""
    return max(1.0, 0.06 * ram_gb)


def check_memory(p: Profile, need_gb: float, what: str) -> None:
    """Hard safety stop: refuse a step that would leave less than the hard floor free.
    (The mode's own headroom is used earlier, to pick smaller working sizes.)"""
    free = psutil.virtual_memory().available / GB
    floor = hard_floor_gb(p.machine.get("ram_gb", 8))
    if free - need_gb < floor:
        raise MemoryLimit(f"{what} needs about {need_gb:.1f} GB but only {free:.1f} GB is free "
                          f"(pyTo3D always keeps {floor:.1f} GB for the rest of the computer). "
                          "Close other programs, or pick a smaller model in More options.")


class Timer:
    """Collects wall time and peak memory (RSS of this process and its children) per stage.

    with timer.stage("depth"): ...
    timer.rows -> [{"stage": "depth", "seconds": 12.3, "peak_ram_gb": 2.1}, ...]
    """
    def __init__(self, on_stage=None):
        self.rows, self.on_stage = [], on_stage

    def stage(self, name):
        return _Stage(self, name)

    def total(self):
        return dict(seconds=round(sum(r["seconds"] for r in self.rows), 1),
                    peak_ram_gb=max((r["peak_ram_gb"] for r in self.rows), default=0))


def _rss():
    me = psutil.Process()
    total = me.memory_info().rss
    for c in me.children(recursive=True):
        try:
            total += c.memory_info().rss
        except psutil.Error:
            pass
    return total


class _Stage:
    def __init__(self, timer, name):
        self.t, self.name = timer, name

    def __enter__(self):
        if self.t.on_stage:
            self.t.on_stage(self.name)
        self.peak, self.stop = _rss(), False

        def poll():
            while not self.stop:
                self.peak = max(self.peak, _rss())
                time.sleep(0.05)
        self.th = threading.Thread(target=poll, daemon=True)
        self.th.start()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        self.stop = True
        self.th.join()
        self.t.rows.append(dict(stage=self.name, seconds=round(dt, 1), peak_ram_gb=round(self.peak / GB, 2)))
        return False
