# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Depth models. Weights are never shipped: they download on first use into the user cache.

Default models have open licenses that allow any use (Apache-2.0 or MIT). Models with
research-only or non-commercial weights are optional, need ``accept_license=True``, and are
downloaded by the user from the original source.
"""
from __future__ import annotations
import os, sys, warnings
from pathlib import Path

import numpy as np

# DA3 weights with Apache-2.0 licenses (Hugging Face ids).
DA3 = {
    "small": "depth-anything/DA3-SMALL",
    "base": "depth-anything/DA3-BASE",
    "metric-large": "depth-anything/DA3METRIC-LARGE",
    "mono-large": "depth-anything/DA3MONO-LARGE",
}
# DA360 checkpoints (Hugging Face repo hljiang/DA360). Small is built on Apache-2.0 weights.
DA360_REPO = "hljiang/DA360"
DA360 = {"small": "DA360_small.pth"}
# Optional, user download only, never bundled: weights are non-commercial or research-only.
RESTRICTED = {
    "da360-base": ("DA360_base.pth", "built on Depth Anything V2 Base (CC BY-NC 4.0): non-commercial use only"),
    "da360-large": ("DA360_large.pth", "built on Depth Anything V2 Large (CC BY-NC 4.0): non-commercial use only"),
    "da3-large": ("depth-anything/DA3-LARGE", "CC BY-NC 4.0: non-commercial use only"),
    "da3-giant": ("depth-anything/DA3-GIANT", "CC BY-NC 4.0: non-commercial use only"),
    "depth-pro": ("apple/DepthPro", "Apple research license: research use only"),
}


def cache_dir() -> Path:
    """Folder for downloaded tools and cached results (set PYTO3D_CACHE to move it)."""
    if os.environ.get("PYTO3D_CACHE"):
        d = Path(os.environ["PYTO3D_CACHE"])
    elif sys.platform == "darwin":
        d = Path.home() / "Library" / "Caches" / "pyto3d"
    elif os.name == "nt":
        d = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "pyto3d" / "cache"
    else:
        d = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "pyto3d"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir() -> Path:
    """Folder for model weights. Set PYTO3D_MODELS to use your own folder (for example a copy you keep offline)."""
    d = Path(os.environ["PYTO3D_MODELS"]).expanduser() if os.environ.get("PYTO3D_MODELS") else (cache_dir() / "models")
    d.mkdir(parents=True, exist_ok=True)
    return d


def offline() -> bool:
    """True when PYTO3D_OFFLINE is set: no network, only files already in the cache."""
    return os.environ.get("PYTO3D_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


def apply_env():
    """Point Hugging Face and Torch at the model folder, and lock them to local files when offline."""
    os.environ.setdefault("HF_HOME", str(Path(os.environ.get("HF_HOME") or (models_dir() / "hf"))))
    os.environ.setdefault("TORCH_HOME", str(Path(os.environ.get("TORCH_HOME") or (models_dir() / "torch"))))
    if offline():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def need_torch_weights(fname):
    """Before a Torch hub download: in offline mode, stop with a clear message when the file is not cached yet."""
    if not offline():
        return
    import torch
    if not (Path(torch.hub.get_dir()) / "checkpoints" / fname).exists():
        raise RuntimeError(f"Offline mode is on and {fname} is not downloaded yet. "
                           "Turn offline mode off once to download it, or choose the SIFT matching setting.")


def download_file(url, dest, progress=None, expected=None):
    """Download ``url`` to ``dest`` unless it is already there. Honours offline mode."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if offline():
        raise RuntimeError(f"Offline mode is on and {dest.name} is not in the model folder ({models_dir()}).")
    dest.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request
    tmp = dest.with_suffix(dest.suffix + ".part")
    def hook(b, bs, t):
        if progress and t:
            progress(min(1.0, b * bs / t))
    urllib.request.urlretrieve(url, tmp, hook if progress else None)
    if expected and tmp.stat().st_size < expected * 0.9:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {dest.name} was incomplete.")
    tmp.replace(dest)
    return dest


class LicenseNotAccepted(RuntimeError):
    pass


def _check_license(name, accept_license):
    if name in RESTRICTED and not accept_license:
        raise LicenseNotAccepted(f"{name}: {RESTRICTED[name][1]}. Pass accept_license=True to download it yourself.")


# ---------- Depth Anything 3 (vendored inference code) ----------
def _import_da3():
    """Load the DepthAnything3 class from the copy shipped in ``_vendor``."""
    import importlib.util
    os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")
    vendor = Path(__file__).resolve().parent / "_vendor" / "depth_anything_3"
    init = vendor / "__init__.py"
    existing = sys.modules.get("depth_anything_3")
    here = Path(getattr(existing, "__file__", "") or "").resolve() if existing else None
    if here != init.resolve():
        for k in [k for k in list(sys.modules) if k == "depth_anything_3" or k.startswith("depth_anything_3.")]:
            del sys.modules[k]
        spec = importlib.util.spec_from_file_location(
            "depth_anything_3", init, submodule_search_locations=[str(vendor)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["depth_anything_3"] = mod
        spec.loader.exec_module(mod)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from depth_anything_3.api import DepthAnything3
    return DepthAnything3


_loaded = {}


def _quiet_hub():
    try:
        from huggingface_hub.utils import logging as hub_logging
        hub_logging.set_verbosity_error()
    except ImportError:
        pass


def load_da3(name="base", device="cpu", fp16=False, accept_license=False):
    """Load a Depth Anything 3 model (cached in memory until ``unload()``)."""
    if name in DA3:
        repo = DA3[name]
    else:
        _check_license(name, accept_license)
        if name not in RESTRICTED or not RESTRICTED[name][0].startswith("depth-anything/"):
            raise ValueError(f"unknown DA3 model {name!r}; choose from {sorted(DA3)}")
        repo = RESTRICTED[name][0]
    key = ("da3", repo, device, fp16)
    if key in _loaded:
        return _loaded[key]
    os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")      # keep DA3's progress messages quiet
    apply_env()
    _quiet_hub()
    import torch
    DepthAnything3 = _import_da3()

    def forward(self, image, extrinsics=None, intrinsics=None, export_feat_layers=None, infer_gs=False,
                use_ray_pose=False, ref_view_strategy="saddle_balanced"):
        with torch.inference_mode():
            args = (image, extrinsics, intrinsics, export_feat_layers, infer_gs, use_ray_pose, ref_view_strategy)
            if getattr(self, "_pyto3d_fp16", False) and image.device.type in ("cuda", "mps"):
                with torch.autocast(device_type=image.device.type, dtype=torch.float16):
                    return self.model(*args)
            return self.model(*args)        # CPU: plain float32 (fast and exact)
    DepthAnything3.forward = forward
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = DepthAnything3.from_pretrained(repo, local_files_only=offline()).eval().to(device)
        except Exception as e:
            if offline():
                raise RuntimeError(f"Offline mode is on and the depth model {repo} is not downloaded yet. "
                                   "Turn offline mode off once to download it.") from e
            raise
    model._pyto3d_fp16 = bool(fp16)
    _loaded.clear()                          # keep at most one model in memory
    _loaded[key] = model
    return model


def da3_depth(model, image, process_px):
    """Run DA3 on one PIL image. Returns (depth HxW float32, sky mask or None, info)."""
    pred = model.inference([image], process_res=process_px, process_res_method="upper_bound_resize")
    depth = pred.depth[0].astype(np.float32)
    sky = None if getattr(pred, "sky", None) is None else pred.sky[0] > 0.5
    return depth, sky, dict(is_metric=bool(getattr(pred, "is_metric", False)))


def is_loaded(kind, name):
    return any(k[0] == kind and (k[1] == DA3.get(name) or k[1] == DA360.get(name) or k[1] == name) for k in _loaded)


def unload():
    _loaded.clear()
    from .resources import free_memory
    free_memory()


# ---------- DA360 (360 photos) ----------
def load_da360(name="small", device="cpu", accept_license=False):
    """Load DA360 for equirectangular (2:1) images. Returns (model, input height, input width)."""
    if name in DA360:
        fname = DA360[name]
    else:
        _check_license(name, accept_license)
        fname = RESTRICTED[name][0]
    key = ("da360", fname, device)
    if key in _loaded:
        return _loaded[key]
    import torch
    from huggingface_hub import hf_hub_download
    from ._vendor.da360 import DA360 as Net
    apply_env()
    _quiet_hub()
    try:
        path = hf_hub_download(DA360_REPO, fname, local_files_only=offline())
    except Exception as e:
        if offline():
            raise RuntimeError(f"Offline mode is on and {fname} is not downloaded yet. "
                               "Turn offline mode off once to download it.") from e
        raise
    ckpt = torch.load(path, map_location="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = Net(ckpt["height"], ckpt["width"], dinov2_encoder=ckpt["dinov2_encoder"])
    net.load_state_dict({k: v for k, v in ckpt.items() if k in net.state_dict()}, strict=False)
    net = net.eval().to(device)
    _loaded.clear()
    _loaded[key] = (net, ckpt["height"], ckpt["width"])
    return _loaded[key]


def da360_depth(model, rgb, width, device="cpu"):
    """Relative depth (smallest = 1) for an equirectangular RGB array, at ``width`` x ``width/2``."""
    import cv2, torch
    w = int(width // 14 * 14)
    h = int((w // 2) // 14 * 14)
    x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = torch.from_numpy(x).permute(2, 0, 1)[None].float().to(device)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        disp = model(x)["pred_disp"].squeeze().float().cpu().numpy()
    depth = 1.0 / np.maximum(disp, 1e-6)
    return (depth / depth.min()).astype(np.float32)


# ---------- SAM 2.1 (people masks for 360 video) ----------
SAM2 = {
    "tiny": dict(config="sam2.1_hiera_t.yaml", file="sam2.1_hiera_tiny.pt", mb=156,
                 url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"),
    "small": dict(config="sam2.1_hiera_s.yaml", file="sam2.1_hiera_small.pt", mb=176,
                  url="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"),
}


def _import_sam2():
    """Load the vendored SAM 2 package as ``sam2`` (not a PyPI install)."""
    import importlib.util
    vendor = Path(__file__).resolve().parent / "_vendor" / "sam2"
    init = vendor / "__init__.py"
    existing = sys.modules.get("sam2")
    here = Path(getattr(existing, "__file__", "") or "").resolve() if existing else None
    if here != init.resolve():
        for k in [k for k in list(sys.modules) if k == "sam2" or k.startswith("sam2.")]:
            del sys.modules[k]
        spec = importlib.util.spec_from_file_location("sam2", init, submodule_search_locations=[str(vendor)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["sam2"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["sam2"]


def sam2_checkpoint(size="tiny"):
    """Path to a SAM 2.1 checkpoint, downloaded into the model cache on first use."""
    if size not in SAM2:
        raise ValueError(f"SAM 2 size is 'tiny' or 'small', not {size!r}")
    info = SAM2[size]
    dest = models_dir() / "sam2" / info["file"]
    # reuse a copy already downloaded through Hugging Face if present
    if not dest.exists():
        hf = Path(os.environ.get("HF_HOME", models_dir() / "hf")) / "hub" / "models--facebook--sam2.1-hiera-tiny" if size == "tiny" else Path(os.environ.get("HF_HOME", models_dir() / "hf")) / "hub" / "models--facebook--sam2.1-hiera-small"
        hits = list(hf.rglob(info["file"])) if hf.exists() else []
        if hits:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                try:
                    os.link(hits[0], dest)
                except OSError:
                    import shutil
                    shutil.copy(hits[0], dest)
    if not dest.exists():
        download_file(info["url"], dest, expected=int(info["mb"] * 1e6 * 0.9))
    return dest, Path(__file__).resolve().parent / "_vendor" / "sam2" / "configs" / "sam2.1" / info["config"]


def sam2_image_predictor(device="cpu", size="tiny"):
    """SAM 2.1 image predictor on ``device``. Weights download on first use (~156 MB for Tiny)."""
    apply_env()
    _import_sam2()
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    ckpt, cfg = sam2_checkpoint(size)
    return SAM2ImagePredictor(build_sam2(cfg, ckpt, device=device))
