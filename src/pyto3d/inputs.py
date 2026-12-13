# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Open local files: guess what kind of input a file is, read photos (with focal length and
phone depth when present) and read basic video facts."""
from __future__ import annotations
from pathlib import Path
import re, shutil, subprocess

import numpy as np
from PIL import Image, ImageOps
import pillow_heif

Image.MAX_IMAGE_PIXELS = 400_000_000          # large panoramas are normal here
pillow_heif.register_heif_opener()

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".heic", ".heif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".insv"}
SCAN_EXT = {".obj", ".glb", ".gltf", ".ply", ".stl", ".spz"}

KINDS = {
    "photo": ("Single photo", "a relief or a front view in 3D; the hidden back is guessed"),
    "panorama": ("Panorama", "a wide 3D scene you can look around in"),
    "pano360": ("360 photo", "a full 3D room or landscape around the camera"),
    "video": ("Phone video", "a full 3D model from many views (walk around the subject)"),
    "video360": ("360 video", "a full 3D scene from a 360 camera walk"),
    "scan": ("3D scan", "a LiDAR scan or 3D model from a phone app"),
}


COLMAP_INSTALL = "conda install -c conda-forge pycolmap"


def colmap_ok() -> bool:
    """True when pycolmap (camera positions for phone and 360 videos) is installed. pip has no build of it for
    Intel Macs or Linux aarch64; conda-forge has one for every system."""
    import importlib.util
    return importlib.util.find_spec("pycolmap") is not None


def require_colmap():
    if not colmap_ok():
        raise RuntimeError("Phone video and 360 video need pycolmap, which pip cannot install on this computer. "
                           f"Install it with: {COLMAP_INSTALL}")


def _xmp_projection(path: Path) -> str | None:
    """GPano ProjectionType from the XMP block, read from the first 256 kB of the file."""
    try:
        head = path.open("rb").read(262144)
    except OSError:
        return None
    m = re.search(rb"ProjectionType[\"'=>\s]+([A-Za-z]+)", head)
    return m.group(1).decode().lower() if m else None


def video_info(path) -> dict:
    """Width/height as displayed (rotation applied), fps, frame count, duration, 360 metadata."""
    import cv2
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok:
        raise ValueError(f"cannot read video {path.name}")
    h, w = frame.shape[:2]                     # OpenCV applies the phone's rotation flag
    spherical = False
    if shutil.which("ffprobe"):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-select_streams", "v:0", "-of", "json", str(path)],
                           capture_output=True, text=True)
        spherical = "spherical" in r.stdout.lower() or "equirectangular" in r.stdout.lower()
    return dict(width=w, height=h, fps=round(fps, 3), frames=n, seconds=round(n / fps, 2), spherical=spherical)


def detect(path) -> dict:
    """Guess the input kind. Returns kind, a one-line sentence for people, and the facts used."""
    path = Path(path)
    if path.is_dir():
        if (path / "project.json").exists() or (path / "work" / "project.json").exists():
            return dict(kind="scan", sentence="Looks like a pyTo3D project folder. Not right? Pick another.", facts={})
        if (path / "rgb.mp4").exists() and (path / "odometry.csv").exists():
            return dict(kind="scan", sentence="Looks like a Stray Scanner LiDAR folder. Not right? Pick another.", facts={})
        raise ValueError("folder is not a known scan folder (expected rgb.mp4, depth/ and odometry.csv, or a pyTo3D project.json)")
    ext = path.suffix.lower()
    if ext in SCAN_EXT:
        return dict(kind="scan", sentence=f"Looks like a 3D scan or model ({ext[1:].upper()}). Not right? Pick another.", facts={})
    if ext in VIDEO_EXT:
        v = video_info(path)
        ratio = v["width"] / v["height"]
        if v["spherical"] or abs(ratio - 2) < 0.03:
            why = "360 metadata" if v["spherical"] else "2:1"
            return dict(kind="video360", sentence=f"Looks like a 360 video ({why}, {v['seconds']:.0f} s). Not right? Pick another.", facts=v)
        return dict(kind="video", sentence=f"Looks like a phone video ({v['seconds']:.0f} s, {v['width']}x{v['height']}). Not right? Pick another.", facts=v)
    if ext in PHOTO_EXT:
        with Image.open(path) as im:
            w, h = ImageOps.exif_transpose(im).size
        proj = _xmp_projection(path)
        ratio = max(w, h) / min(w, h)
        facts = dict(width=w, height=h, projection=proj)
        if proj == "equirectangular" or abs(w / h - 2) < 0.03:
            why = "equirectangular metadata" if proj == "equirectangular" else "2:1"
            return dict(kind="pano360", sentence=f"Looks like a 360 photo ({why}). Not right? Pick another.", facts=facts)
        if ratio >= 2.3 or proj == "cylindrical":
            return dict(kind="panorama", sentence=f"Looks like a panorama ({ratio:.1f}:1). Not right? Pick another.", facts=facts)
        return dict(kind="photo", sentence="Looks like a single photo. Not right? Pick another.", facts=facts)
    raise ValueError(f"unsupported file type {ext or '(none)'}")


# ---------- photos ----------
DEFAULT_EQUIV_MM = 26.0     # typical phone main camera (35 mm equivalent) when EXIF has no focal length


def load_photo(path, long_side=None):
    """Open a photo upright. Returns (RGB PIL image, info) where info has the focal length in
    pixels of the returned image and where it came from (EXIF or assumed)."""
    path = Path(path)
    raw = Image.open(path)
    im = ImageOps.exif_transpose(raw).convert("RGB")
    exif = raw.getexif().get_ifd(0x8769)
    f35 = exif.get(0xA405)
    src = "EXIF" if f35 else f"assumed {DEFAULT_EQUIV_MM:g} mm (no focal length in EXIF)"
    f35 = float(f35 or DEFAULT_EQUIV_MM)
    if long_side and max(im.size) > long_side:
        s = long_side / max(im.size)
        im = im.resize((max(14, round(im.width * s / 14) * 14), max(14, round(im.height * s / 14) * 14)), Image.LANCZOS)
    # 35 mm-equivalent focal is measured against the 36 mm side, so it maps to the long side
    return im, dict(focal_35mm=f35, focal_source=src, focal_px=f35 / 36.0 * max(im.size), size=im.size)


def phone_depth(path):
    """Depth map stored inside an iPhone HEIC (Portrait or LiDAR photos), or None.

    Returns (depth HxW float32, info). ``info['metric']`` is True when the file gives near/far
    distances, so the depth is in meters; otherwise it is relative."""
    path = Path(path)
    if path.suffix.lower() not in (".heic", ".heif"):
        return None
    hf = pillow_heif.open_heif(str(path))
    imgs = hf.info.get("depth_images") or []
    if not imgs:
        return None
    d = imgs[0]
    meta = d.info.get("metadata") or {}
    a = np.asarray(d.to_pillow(), dtype=np.float32)
    a = a / (65535.0 if a.max() > 255 else 255.0)
    rep = int(meta.get("representation_type", 2))
    near, far = meta.get("z_near"), meta.get("z_far")
    metric = bool(near and far)
    if rep == 2:                                    # uniform Z
        z = (near + a * (far - near)) if metric else a + 1e-3
    else:                                           # inverse Z or disparity: near = large values
        if metric:
            z = 1.0 / (a * (1.0 / near - 1.0 / far) + 1.0 / far)
        else:
            z = 1.0 / np.maximum(a, 1e-3)
    return z.astype(np.float32), dict(metric=metric, representation=rep, size=d.size)
