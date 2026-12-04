# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Phone video -> sharp frames -> camera positions and sparse points (COLMAP via pycolmap)
-> a folder Brush can train a Gaussian splat from."""
from __future__ import annotations
from pathlib import Path
import shutil

import numpy as np
import cv2


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def pick_frames(video, out_dir, n_target, long_side, drop_blurriest=0.1, progress=None):
    """Split the video into ``n_target`` equal windows and keep the sharpest frame of each,
    then drop the blurriest ``drop_blurriest`` share. Frames keep the phone's rotation and
    aspect ratio; the long side becomes ``long_side`` (never upscaled)."""
    out = Path(out_dir)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    n_target = max(2, min(n_target, n))
    edges = np.linspace(0, n, n_target + 1).astype(int)
    best = {}                                   # window -> (score, index, frame)
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        win = int(np.searchsorted(edges, i, side="right") - 1)
        # score every 2nd frame on a small gray copy (fast), keep the best per window
        if i % 2 == 0:
            ok, f = cap.retrieve()
            if ok:
                g = cv2.cvtColor(cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                s = sharpness(g)
                if win not in best or s > best[win][0]:
                    best[win] = (s, i, f)
        if progress and i % 30 == 0:
            progress(i / n)
        i += 1
    cap.release()
    items = sorted(best.values(), key=lambda x: x[1])
    thr = np.percentile([s for s, _, _ in items], 100 * drop_blurriest) if drop_blurriest else -1
    kept = []
    for s, idx, f in items:
        if s < thr:
            continue
        h, w = f.shape[:2]
        k = min(1.0, long_side / max(h, w))
        if k < 1:
            f = cv2.resize(f, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        name = f"f{idx:05d}.jpg"
        cv2.imwrite(str(out / name), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        kept.append(name)
    return dict(video_frames=i, windows=len(items), kept=len(kept), blur_threshold=round(float(thr), 1),
                size=list(cv2.imread(str(out / kept[0])).shape[1::-1]) if kept else None)


def sfm(images, work, prof, mapper="incremental", matching="sift", camera_model="SIMPLE_RADIAL"):
    """Camera positions + sparse points with COLMAP. ``matching`` picks features, frame pairs and
    matcher (see ``pyto3d.matching``). Returns the largest model and stats."""
    import pycolmap
    from . import matching as mt
    pycolmap.logging.minloglevel = 2           # errors only; COLMAP is chatty
    work = Path(work)
    db = work / "database.db"
    sparse = work / "sparse"
    if db.exists():
        db.unlink()
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir(parents=True)
    mt.run(db, images, prof, matching, camera_model)
    if mapper == "global":
        go = pycolmap.GlobalPipelineOptions()
        recs = pycolmap.global_mapping(db, images, sparse, go)
    else:
        io = pycolmap.IncrementalPipelineOptions()
        io.num_threads = prof.threads
        recs = pycolmap.incremental_mapping(db, images, sparse, io)
    if not recs:
        raise RuntimeError("COLMAP found no camera positions: the video may be too blurry, too short, "
                           "or the camera only turned in place. Walk around the subject and try again.")
    best = max(recs.values(), key=lambda r: r.num_reg_images())
    stats = dict(frames=len(list(Path(images).glob("*.jpg"))), registered=best.num_reg_images(), points=best.num_points3D(),
                 reprojection_error_px=round(best.compute_mean_reprojection_error(), 3),
                 track_length=round(best.compute_mean_track_length(), 1), models=len(recs), mapper=mapper,
                 matching=mt.describe(matching))
    return best, stats


def sparse_points(rec, trim=0.3):
    """Sparse points and colors, without far-off stray points."""
    P = np.array([p.xyz for p in rec.points3D.values()])
    C = np.array([p.color for p in rec.points3D.values()], np.uint8)
    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    m = np.all((P > lo - (hi - lo) * trim) & (P < hi + (hi - lo) * trim), axis=1)
    return P[m], C[m]


def cameras(rec, prefix=None):
    """Camera centers (Nx3) and rotations (camera -> world), in frame order.
    ``prefix`` keeps only images whose name starts with it (one view of a 360 rig)."""
    out = []
    for im in sorted(rec.images.values(), key=lambda i: i.name):
        if prefix and not im.name.startswith(prefix):
            continue
        M = im.cam_from_world().matrix()
        R, t = M[:, :3], M[:, 3]
        out.append((im.name, -R.T @ t, R.T))
    return out


def brush_dataset(rec, images, out_dir, masks=None):
    """Folder Brush trains from: images/, sparse/0 (COLMAP binary) and optional masks/ (white = keep)."""
    out = Path(out_dir)
    shutil.rmtree(out, ignore_errors=True)
    (out / "sparse" / "0").mkdir(parents=True)
    shutil.copytree(images, out / "images")
    if masks:
        shutil.copytree(masks, out / "masks")
    rec.write_binary(str(out / "sparse" / "0"))
    return str(out)


def estimate_scale(rec, images, prof, n=3, prefix=None):
    """Meters per SfM unit: DA3 Metric-Large depth on a few frames vs the SfM depth of the
    sparse points seen in those frames."""
    from PIL import Image
    from .depth import metric_depth, _scale_info
    from . import models
    ims = sorted((i for i in rec.images.values() if not prefix or i.name.startswith(prefix)), key=lambda i: i.name)
    pick = [ims[k] for k in np.linspace(0, len(ims) - 1, min(n, len(ims))).astype(int)]
    ratios = []
    for im in pick:
        cam = rec.cameras[im.camera_id]
        img = Image.open(Path(images) / im.name).convert("RGB")
        md, sky = metric_depth(img, float(cam.params[0]), prof)
        if md is None:
            break
        M = im.cam_from_world().matrix()
        xyz = np.array([rec.points3D[p.point3D_id].xyz for p in im.points2D if p.has_point3D()])
        uv = np.array([p.xy for p in im.points2D if p.has_point3D()])
        if len(xyz) < 20:
            continue
        z = (xyz @ M[:, :3].T + M[:, 3])[:, 2]
        sx, sy = md.shape[1] / img.width, md.shape[0] / img.height
        u = np.clip((uv[:, 0] * sx).astype(int), 0, md.shape[1] - 1)
        v = np.clip((uv[:, 1] * sy).astype(int), 0, md.shape[0] - 1)
        ok = z > 0
        ratios.extend((md[v, u][ok] / z[ok]).tolist())
    models.unload()
    if not ratios:
        return None
    r = np.array(ratios)
    s = float(np.median(r))
    return _scale_info(s, float(np.median(np.abs(np.log(r / s)))), False, f"DA3 Metric-Large on {len(pick)} frames")
