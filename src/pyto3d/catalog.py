# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Downloadable models and tools, recommendations, and a rough pre-run time/memory/disk estimate."""
from __future__ import annotations
from pathlib import Path
import os, shutil

from . import models, resources

# Sizes are the official weight files (on-disk once cached). "MB" here is 1e6 bytes, rounded.
ITEMS = [
    dict(id="da3-small", name="Depth Anything 3 Small", mb=137, purpose="Depth for photos and panoramas (default on smaller computers).",
         license="Apache-2.0", recommend="8 GB of memory, any computer", group="depth",
         kind="hf", repo="depth-anything/DA3-SMALL"),
    dict(id="da3-base", name="Depth Anything 3 Base", mb=542, purpose="Sharper depth for photos and panoramas when there is enough memory.",
         license="Apache-2.0", recommend="16 GB or more, or an Apple GPU / NVIDIA GPU", group="depth",
         kind="hf", repo="depth-anything/DA3-BASE"),
    dict(id="da3-metric-large", name="Depth Anything 3 Metric-Large", mb=1337, purpose="Metric depth used to estimate real size from photos or video frames.",
         license="Apache-2.0", recommend="16 GB or more; first size estimate", group="depth",
         kind="hf", repo="depth-anything/DA3METRIC-LARGE"),
    dict(id="da3-mono-large", name="Depth Anything 3 Mono-Large", mb=1337, purpose="Optional sharper monocular depth for panoramas.",
         license="Apache-2.0", recommend="16 GB or more", group="depth",
         kind="hf", repo="depth-anything/DA3MONO-LARGE"),
    dict(id="da360-small", name="DA360 Small", mb=100, purpose="Depth for a single 360 photo (one pass).",
         license="Apache-2.0 (built on Depth Anything V2 Small)", recommend="8 GB of memory", group="depth",
         kind="hf-file", repo="hljiang/DA360", file="DA360_small.pth"),
    dict(id="sam2-tiny", name="SAM 2.1 Tiny", mb=156, purpose="People outlines for 360 video (default). Boxes are used if this is missing.",
         license="Apache-2.0", recommend="Any computer; about 156 MB", group="masks",
         kind="url", url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt", file="sam2.1_hiera_tiny.pt"),
    dict(id="sam2-small", name="SAM 2.1 Small", mb=176, purpose="Slightly sharper people outlines than Tiny, a bit slower.",
         license="Apache-2.0", recommend="A GPU helps; about 176 MB", group="masks",
         kind="url", url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt", file="sam2.1_hiera_small.pt"),
    dict(id="aliked", name="ALIKED keypoints", mb=3, purpose="Finds points in 360 video views.",
         license="BSD-3-Clause", recommend="Any computer", group="matching",
         kind="url", url="https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth", file="aliked-n16.pth"),
    dict(id="lightglue", name="LightGlue matcher", mb=48, purpose="Matches ALIKED points across 360 video frames.",
         license="Apache-2.0", recommend="A GPU is faster; works on CPU", group="matching",
         kind="url", url="https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth", file="aliked_lightglue.pth"),
    dict(id="fasterrcnn", name="Faster R-CNN (people boxes)", mb=78, purpose="Finds people in 360 views so SAM 2 can draw their outline (or the box is used alone).",
         license="BSD-3-Clause (torchvision, trained on COCO)", recommend="Any computer", group="masks",
         kind="torch", file="fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth"),
    dict(id="brush", name="Brush (splat training)", mb=40, purpose="The official Brush program that trains a Gaussian splat. Size depends on the computer (about 40 to 160 MB).",
         license="Apache-2.0", recommend="A GPU finishes in about a minute; CPU is much slower", group="tools",
         kind="brush"),
]


def _known_paths(item):
    """Candidate files for a model in the cache and the default Hugging Face / Torch folders."""
    out = []
    md, cd = models.models_dir(), models.cache_dir()
    if item["kind"] == "url":
        out += [md / "sam2" / item["file"], md / item["file"], cd / "torch" / "hub" / "checkpoints" / item["file"]]
        # LightGlue official filename vs torch hub name
        if item["id"] == "lightglue":
            out.append(cd / "torch" / "hub" / "checkpoints" / "aliked_lightglue_v0-1_arxiv.pth")
    elif item["kind"] == "torch":
        out.append(cd / "torch" / "hub" / "checkpoints" / item["file"])
        out.append(Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / item["file"])
    elif item["kind"] in ("hf", "hf-file"):
        repo = item["repo"]
        hub = Path(os.environ.get("HF_HOME", md / "hf")) / "hub" / f"models--{repo.replace('/', '--')}"
        name = item.get("file", "model.safetensors")
        out += list(hub.rglob(name))
    elif item["kind"] == "brush":
        root = cd / "brush"
        out += list(root.rglob("brush_app")) + list(root.rglob("brush_app.exe"))
        if os.environ.get("PYTO3D_BRUSH"):
            out.append(Path(os.environ["PYTO3D_BRUSH"]))
    return out


def status(item=None):
    """One item or the full list, each with ``present`` (path or None) and cache totals."""
    items = ITEMS if item is None else [item if isinstance(item, dict) else next(i for i in ITEMS if i["id"] == item)]
    out = []
    for it in items:
        path = next((p for p in _known_paths(it) if p and p.is_file()), None)
        rec = dict(it, present=str(path) if path else None, on_disk_mb=round(path.stat().st_size / 1e6, 1) if path else 0)
        out.append(rec)
    return out if item is None else out[0]


def cache_usage():
    """How much of the cache folders is used, plus free disk."""
    folders = []
    for label, d in (("models", models.models_dir()), ("cache", models.cache_dir())):
        d = Path(d)
        size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) if d.exists() else 0
        folders.append(dict(name=label, path=str(d), mb=round(size / 1e6, 1)))
    hf = os.environ.get("HF_HOME")
    if hf and Path(hf).exists() and Path(hf).resolve() != models.models_dir().resolve():
        size = sum(p.stat().st_size for p in Path(hf).rglob("*") if p.is_file())
        folders.append(dict(name="huggingface", path=hf, mb=round(size / 1e6, 1)))
    disk = shutil.disk_usage(str(models.cache_dir()))
    return dict(folders=folders, total_mb=round(sum(f["mb"] for f in folders), 1),
                disk_free_gb=round(disk.free / 1e9, 1), offline=models.offline())


def recommend(kind="photo", machine=None):
    """Pick a depth model (and a few other settings) from this computer's RAM and GPU."""
    m = machine or resources.machine()
    ram, dev = float(m.get("ram_gb") or 8), m.get("device") or "cpu"
    gpu = dev != "cpu"
    out = dict(mode="standard", train_splat=gpu, sam2="tiny")
    if kind in ("photo", "panorama"):
        if ram >= 24 or (gpu and ram >= 16):
            out.update(model="base", reason=f"This computer has {ram:.0f} GB of memory"
                       + (" and a GPU" if gpu else "") + ", so the Base depth model is a good default (sharper than Small).")
        else:
            out.update(model="small", reason=f"With about {ram:.0f} GB of memory, Small is the safer depth model and leaves room for other work.")
    elif kind == "pano360":
        out.update(model="small", method="da360",
                   reason="DA360 Small is the open-licensed one-pass method for a 360 photo.")
    elif kind in ("video", "video360"):
        out.update(model="small", train_splat=True,
                   reason=("A GPU is available, so splat training should finish in about a minute." if gpu
                           else f"No GPU was found. Splat training still works on the CPU, but it is slow (tens of minutes). "
                                f"This computer has {ram:.0f} GB of memory."))
        if ram < 8:
            out["reason"] += " Memory is tight: keep Standard mode and a modest frame count."
    else:
        out.update(model="small", reason="A 3D scan is already in meters; no depth model is needed.")
    return out


def estimate(kind, mode="standard", options=None, machine=None):
    """Rough time, RAM and disk for one run. ``ok`` is False when memory or disk looks too tight."""
    m = machine or resources.machine()
    o = options or {}
    dev, ram, free = m.get("device") or "cpu", float(m.get("ram_gb") or 8), float(m.get("free_gb") or 4)
    gpu = dev != "cpu"
    boost = mode == "boost"
    # Baselines measured on an 8-core CPU; a GPU is treated as much faster for depth and splat training.
    cpu_mult = 1.0 if not gpu else 0.25
    t, ram_need, disk = 10.0, 2.0, 0.2
    if kind in ("photo", "panorama", "pano360"):
        model = o.get("model") or "small"
        t = (25 if kind == "photo" else 45 if kind == "panorama" else 40) * cpu_mult
        if model == "base":
            t *= 2; ram_need = 3.5
        elif "large" in str(model):
            t *= 4; ram_need = 6.0
        disk = 0.4 + (0.14 if model == "small" else 0.54 if model == "base" else 1.4)
    elif kind in ("video", "video360"):
        n = int(o.get("frames") or (75 if kind == "video360" else 50))
        from . import video360 as v360
        view_scale = (v360.n_views(o.get("view_layout")) / 12.0) if kind == "video360" else 1.0
        t = 15 + n * (3.5 if kind == "video" else 8 * view_scale) * cpu_mult
        ram_need = 3.5 if kind == "video" else 4.0
        if o.get("train_splat", True):
            steps = int(o.get("splat_steps") or 40_000)
            px = int(o.get("splat_px") or 1600)
            # measured: about 0.11 s a step on an Apple M4 Pro GPU (40k steps, 1600 or 800 px); CPU about 0.5 s at 640 px
            t += steps * (0.5 * max(1.0, px / 640) if not gpu else 0.11)
            ram_need = max(ram_need, 4.0 if not gpu else 8.0)
            disk += 0.4
        disk += n * (0.015 if kind == "video" else 0.08 * view_scale)
        if kind == "video360" and o.get("people_masks", True):
            t += n * 3 * view_scale * cpu_mult
            disk += 0.16  # SAM 2.1 tiny, first time
    elif kind == "animate":
        n = int(o.get("frames") or {"showcase": 1446, "combined": 1115}.get(o.get("which", "combined"), 270))
        w, h = (1280, 720)
        px = {"360p": 640 * 360, "480p": 854 * 480, "720p": 1280 * 720, "1080p": 1920 * 1080, "4k": 3840 * 2160}.get(o.get("res") or "720p", w * h)
        t = 5 + n * 0.45 * (px / (1280 * 720)) * cpu_mult * (1.0 if not gpu else 0.1)
        ram_need = 1.5 + px / (1280 * 720) * 0.8
        disk = 0.05 + n * px * 3 / 1e9 * 0.05
    elif kind == "convert":
        n = min(int(o.get("points") or 100_000), 300_000)
        t = 10 + n / 6000 * cpu_mult
        ram_need = 1.0 + n * 6e-6
        disk = 0.1
    if boost:
        t *= 0.85
    disk_free = shutil.disk_usage(str(models.cache_dir())).free / 1e9
    warn = []
    floor = resources.hard_floor_gb(ram)
    if free - ram_need < floor:
        warn.append(f"This step wants about {ram_need:.1f} GB of memory, but only {free:.1f} GB is free. "
                    f"pyTo3D always keeps {floor:.1f} GB for the rest of the computer. Close other programs, or pick a smaller model.")
    if disk > disk_free * 0.9:
        warn.append(f"This run may need about {disk:.1f} GB of disk, but only {disk_free:.1f} GB is free.")
    rec = recommend(kind, m)
    return dict(seconds=int(max(5, t)), ram_gb=round(ram_need, 1), disk_gb=round(disk, 1),
                disk_free_gb=round(disk_free, 1), ok=not warn, warnings=warn, recommend=rec,
                note=("Quality varies: thin or noisy point clouds give lumpy surfaces. These are rough figures." if kind == "convert"
                      else "These are rough figures from similar runs. A first run also downloads model files."))


def download(item_id, progress=None):
    """Download one catalog item into the model cache. Returns the local path."""
    if models.offline():
        raise RuntimeError("Offline mode is on: pyTo3D will not download. Turn offline mode off, or copy the file into the model folder.")
    item = next(i for i in ITEMS if i["id"] == item_id)
    if item["kind"] == "url":
        return str(models.download_file(item["url"], models.models_dir() / "weights" / item["file"], progress=progress, expected=int(item["mb"] * 1e6)))
    if item["kind"] == "hf":
        models.apply_env()
        from huggingface_hub import snapshot_download
        return snapshot_download(item["repo"], local_files_only=models.offline())
    if item["kind"] == "hf-file":
        models.apply_env()
        from huggingface_hub import hf_hub_download
        return hf_hub_download(item["repo"], item["file"], local_files_only=models.offline())
    if item["kind"] == "torch":
        import torchvision
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
        fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
        return str(status(item)["present"])
    if item["kind"] == "brush":
        from .splat import brush_path
        return str(brush_path(progress=progress))
    raise ValueError(item_id)


def delete(item_id):
    """Remove a cached model file (not the official Brush path set with PYTO3D_BRUSH)."""
    st = status(item_id)
    if not st["present"]:
        return False
    p = Path(st["present"])
    if os.environ.get("PYTO3D_BRUSH") and p.resolve() == Path(os.environ["PYTO3D_BRUSH"]).resolve():
        raise RuntimeError("This Brush program was set with PYTO3D_BRUSH; remove that setting first.")
    # For HF snapshots, delete the whole model folder
    if "models--" in str(p):
        for parent in p.parents:
            if parent.name.startswith("models--"):
                shutil.rmtree(parent, ignore_errors=True)
                return True
    p.unlink(missing_ok=True)
    return True
