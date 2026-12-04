# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Depth for photos, panoramas and 360 photos, plus a first real-world scale estimate."""
from __future__ import annotations
import numpy as np
import cv2
from PIL import Image

from . import models
from .geometry import Pano, cube_views, strip_views, sample_view, stitch
from .resources import check_memory, free_memory, MemoryLimit

# rough model sizes in memory (GB, float32 on CPU) for the safety check
MODEL_GB = {"small": 1.0, "base": 1.6, "metric-large": 3.0, "mono-large": 3.0, "da360": 1.2}


def _room(prof, kind, name, what):
    """Free the previous model, then make sure the next one fits in memory."""
    if not models.is_loaded(kind, name):
        models.unload()
        check_memory(prof, MODEL_GB.get(name if kind == "da3" else "da360", 3.0), what)


def metric_depth(image, f_px, prof, process_px=504):
    """Depth in meters from DA3 Metric-Large (focal length in pixels of ``image``).
    Returns (None, None) when there is not enough free memory: the size estimate is skipped."""
    try:
        _room(prof, "da3", "metric-large", "Scale estimate (DA3 Metric-Large)")
    except MemoryLimit:
        return None, None
    m = models.load_da3("metric-large", prof.device, prof.fp16)
    raw, sky, _ = models.da3_depth(m, image, process_px)
    f_net = f_px * raw.shape[1] / image.width            # focal length at the network's output size
    return raw * f_net / 300.0, sky                      # conversion given by the DA3 authors


def scale_from_metric(relative, metric, sky=None, skip=None):
    """Meters per model unit = median ratio of metric to relative depth (robust to outliers).
    ``sky`` (any size) and ``skip`` (same size as ``relative``) mark pixels to ignore."""
    m = cv2.resize(metric, relative.shape[::-1], interpolation=cv2.INTER_LINEAR)
    ok = np.isfinite(m) & (m > 0) & (relative > 0)
    if skip is not None:
        ok &= ~skip
    if sky is not None:
        ok &= ~cv2.resize(sky.astype(np.uint8), relative.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    r = m[ok] / relative[ok]
    s = float(np.median(r))
    spread = float(np.median(np.abs(np.log(r / s))))
    return s, spread


def _scale_info(s, spread, outdoor, method):
    base = 0.2 if outdoor else 0.1               # published errors: ~6-10 % indoors, more outdoors
    return dict(meters_per_unit=s, source="estimated", method=method,
                rough_error=round(min(0.5, base + spread / 2), 2), outdoor=bool(outdoor))


def photo(path, prof, model="base", estimate_scale=True):
    """Single photo -> depth map (model units) with color, focal length and scale estimate."""
    from .inputs import load_photo, phone_depth
    img, info = load_photo(path, prof.work_px)
    _room(prof, "da3", model, f"Depth model DA3 {model}")
    m = models.load_da3(model, prof.device, prof.fp16)
    depth, sky, _ = models.da3_depth(m, img, max(img.size))
    rgb = np.asarray(img.resize(depth.shape[::-1], Image.LANCZOS))
    f_px = info["focal_px"] * depth.shape[1] / img.width
    out = dict(kind="photo", rgb=rgb, depth=depth, f_px=f_px, sky=sky, info=info, scale=None)
    if model == "metric-large":
        depth *= f_px / 300.0
        out["scale"] = _scale_info(1.0, 0.0, sky is not None and sky.mean() > 0.05, "DA3 Metric-Large")
    elif estimate_scale:
        md, msky = metric_depth(img, info["focal_px"], prof)
        if md is not None:
            s, spread = scale_from_metric(depth, md, msky)
            out["scale"] = _scale_info(s, spread, msky is not None and msky.mean() > 0.05, "DA3 Metric-Large")
    pd = phone_depth(path)
    if pd is not None and pd[1]["metric"]:
        s, spread = scale_from_metric(depth, pd[0])
        out["scale"] = dict(meters_per_unit=s, source="iPhone depth", method="depth map stored in the photo",
                            rough_error=round(min(0.3, 0.03 + spread), 2), outdoor=False)
    models.unload()
    return out


def panorama(path, prof, model="mono-large", estimate_scale=True, tile_hfov=48.0):
    """Cylindrical panorama -> overlapping tiles -> DA3 per tile -> aligned distance map."""
    im = Image.open(path).convert("RGB")
    W0, H0 = im.size
    exif = im.getexif().get_ifd(0x8769)
    f35 = float(exif.get(0xA405, 26))
    H = prof.tile_px
    # the panorama height is the long side of one 4:3 photo; 35 mm diagonal = 43.27 mm
    f = f35 * (H0 * 1.25) / 43.27 * H / H0
    W = round(W0 * H / H0)
    work = np.asarray(im.resize((W, H), Image.LANCZOS))
    pano = Pano("cyl", W, H, f)
    views = strip_views(pano, H, tile_hfov)
    tiles = [Image.fromarray(sample_view(work, pano, v)) for v in views]
    _room(prof, "da3", model, f"Depth model DA3 {model}")
    m = models.load_da3(model, prof.device, prof.fp16)
    preds = [models.da3_depth(m, t, max(t.size))[:2] for t in tiles]
    zs = [cv2.resize(d, t.size) if d.shape != t.size[::-1] else d for (d, _), t in zip(preds, tiles)]
    skies = [None if s is None else cv2.resize(s.astype(np.uint8), t.size, interpolation=cv2.INTER_NEAREST).astype(bool)
             for (_, s), t in zip(preds, tiles)]
    R, sky, sinfo = stitch(views, pano, zs, skies if all(s is not None for s in skies) else None)
    out = dict(kind="panorama", rgb=work, distance=R, sky=sky, pano=pano, info=dict(tiles=len(views), focal_35mm=f35, **sinfo), scale=None)
    if estimate_scale:
        k = len(views) // 2
        md, msky = metric_depth(tiles[k], views[k].f, prof)
        if md is not None:
            c = np.exp(sinfo["log_scales"][k])
            s, spread = scale_from_metric(zs[k] * c, md, msky)
            out["scale"] = _scale_info(s, spread, sky.mean() > 0.05, "DA3 Metric-Large on the middle tile")
    models.unload()
    return out


def pano360(path, prof, method="da360", model="small", estimate_scale=True):
    """360 photo (2:1) -> distance map. ``method`` 'da360' (default, one pass, no seams) or
    'cube' (six DA3 views, aligned; slower)."""
    im = Image.open(path).convert("RGB")
    GW = min(2048, prof.pano360_px * 2)
    work = np.asarray(im.resize((GW, GW // 2), Image.LANCZOS))
    pano = Pano("equi", GW, GW // 2)
    big = np.asarray(im.resize((min(im.width, 4096), min(im.width, 4096) // 2), Image.LANCZOS))
    pbig = Pano("equi", big.shape[1], big.shape[0])
    faces = cube_views(min(prof.tile_px, 756))
    imgs = [Image.fromarray(sample_view(big, pbig, v)) for v in faces]
    info = dict(method=method)
    if method == "da360":
        _room(prof, "da360", model, "Depth model DA360")
        net, h, w = models.load_da360(model, prof.device)
        R = models.da360_depth(net, work, prof.pano360_px, prof.device)
        R = cv2.resize(R, (GW, GW // 2), interpolation=cv2.INTER_LINEAR)
        sky = R >= 0.99 * R.max()            # DA360 pushes the sky to its largest depth
    else:
        model = model if model in models.DA3 else "mono-large"
        _room(prof, "da3", model, f"Depth model DA3 {model}")
        m = models.load_da3(model, prof.device, prof.fp16)
        preds = [models.da3_depth(m, t, max(t.size))[:2] for t in imgs]
        zs = [cv2.resize(d, t.size) for (d, _), t in zip(preds, imgs)]
        skies = [None if s is None else cv2.resize(s.astype(np.uint8), t.size, interpolation=cv2.INTER_NEAREST).astype(bool)
                 for (_, s), t in zip(preds, imgs)]
        R, sky, sinfo = stitch(faces, pano, zs, skies if all(s is not None for s in skies) else None)
        info.update(sinfo)
    out = dict(kind="pano360", rgb=work, distance=R, sky=sky, pano=pano, info=info, scale=None, faces=imgs)
    if estimate_scale:
        ratios = []
        for k in range(4):                    # the four level faces
            v = faces[k]
            md, msky = metric_depth(imgs[k], v.f, prof)
            if md is None:
                break
            dirs = v.ray_dirs()
            u_, v_ = pano.to_pix(dirs)
            Rf = cv2.remap(R.astype(np.float32), u_.astype(np.float32), v_.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            skyf = cv2.remap(sky.astype(np.uint8), u_.astype(np.float32), v_.astype(np.float32), cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP) > 0
            ratios.append(scale_from_metric(Rf / v.z_to_range, md, msky, skyf))
        if ratios:
            s = float(np.median([r[0] for r in ratios]))
            spread = float(np.median(np.abs(np.log([r[0] / s for r in ratios]))))
            out["scale"] = _scale_info(s, spread, sky.mean() > 0.05, f"DA3 Metric-Large on {len(ratios)} level views")
    models.unload()
    free_memory()
    return out
