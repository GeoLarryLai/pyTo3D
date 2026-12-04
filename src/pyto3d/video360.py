# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""360 video -> camera positions and a folder Brush can train a splat from.

Steps (each one writes into the project folder and is skipped when its files are already there):

1. pick sharp 360 frames (2:1 pictures)
2. cut every frame into 12 normal camera views that move together as one rig
3. mask the person holding the camera (bottom of the picture) and anyone walking by (by default people are found
   once per 360 frame and outlined only in the views that show them)
4. find keypoints in each view (ALIKED, only on the unmasked part of the view it "owns")
5. choose frame pairs: the same view in frames 1, 3 and 8 apart, plus pairs across every cut in the video
6. match them with LightGlue (batched, fixed size; GPU when there is one, CPU otherwise; by default in half
   precision on a GPU, and longer frame gaps are skipped for views that already found no partner)
7. check the matches with the rig, then solve all cameras at once (COLMAP global mapper)

The matching setting is swappable, see ``PRESETS``, ``RigMatching`` and ``match_function``.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import json, os, shutil

import numpy as np
import cv2

NADIR_DEG = -58.0               # below this pitch the picture shows the camera holder and tripod
DEFAULT_LAYOUT = "balanced_12"

# Each layout covers the whole sphere (including up and down). ``fov`` is the square field of view
# in degrees of every virtual camera; it is wide enough that neighbouring views overlap.
LAYOUTS = {
    "cube_6": dict(title="Cube 6",
                   blurb="Six views, one per face of a cube.",
                   speed="Fastest", fov=110.0, recommended=False),
    "octahedron_8": dict(title="Octahedron 8",
                         blurb="Eight views, one per face of an octahedron.",
                         speed="Faster", fov=120.0, recommended=False),
    "balanced_12": dict(title="Balanced 12",
                        blurb="Four directions around, each looking down, level, and up.",
                        speed="Balanced", fov=90.0, recommended=True),
    "full_14": dict(title="Full 14",
                    blurb="The 12 balanced views, plus straight up and straight down.",
                    speed="A bit slower", fov=90.0, recommended=False),
    "icosahedron_20": dict(title="Icosahedron 20",
                           blurb="Twenty views, one per face of an icosahedron. Most overlap.",
                           speed="Slowest", fov=90.0, recommended=False),
}


def resolve_layout(setting=None):
    name = DEFAULT_LAYOUT if setting in (None, "") else setting
    if name not in LAYOUTS:
        raise ValueError(f"Unknown view layout {setting!r}. Choose one of: {', '.join(LAYOUTS)}")
    return name


def layout_fov(setting=None):
    return float(LAYOUTS[resolve_layout(setting)]["fov"])


def layouts():
    """Id, title, description, speed, view count, field of view and recommended flag, for the app."""
    return [dict(id=k, title=m["title"], description=m["blurb"], speed=m["speed"],
                 views=len(layout_rotations(k)), fov=m["fov"], recommended=m["recommended"])
            for k, m in LAYOUTS.items()]


# ---------- the matching setting ----------
@dataclass(frozen=True)
class RigMatching:
    features: str = "aliked"            # "aliked" (torch, fast, default) or "sift" (COLMAP on the CPU, no extra downloads)
    keypoints: int = 512                # kept per view, strongest first
    offsets: tuple = (1, 3, 8)          # same view, frames this far apart
    loop_window: int = 2                # frames on each side of a cut that are matched with each other
    same_view_only: bool = True         # False: also match neighbouring views (about 12 times more pairs)
    batch: int | None = None            # LightGlue pairs per batch (None = from the computer)


PRESETS = {
    "kp512_self_wide": RigMatching(),                                         # tuned default
    "kp1024_self": RigMatching(keypoints=1024, offsets=(1, 2, 4)),            # more points, 2.4x slower matching
    "sift": RigMatching(features="sift", keypoints=2048),                     # no PyTorch models; slower, finds fewer joins
}
_CUSTOM = {}


def register(name, fn):
    """Use your own matcher: ``fn(features, pairs, device)`` gets ``{view/frame: (keypoints, descriptors)}``
    and a list of ``(a, b)`` names, and returns ``{"a|b": Nx2 array of matching keypoint indices}``."""
    _CUSTOM[name] = fn


def names():
    return list(PRESETS) + list(_CUSTOM)


def resolve(setting):
    """A preset name, a dict of changes (optionally with "preset"), a ``RigMatching`` or your own function."""
    if callable(setting):
        return setting
    if isinstance(setting, RigMatching):
        return setting
    if isinstance(setting, dict):
        base = PRESETS[setting.get("preset", "kp512_self_wide")]
        return replace(base, **{k: tuple(v) if k == "offsets" else v for k, v in setting.items() if k != "preset"})
    if setting in _CUSTOM:
        return _CUSTOM[setting]
    if setting in PRESETS:
        return PRESETS[setting]
    raise ValueError(f"Unknown matching setting {setting!r}. Choose one of: {', '.join(names())}")


def describe(setting):
    m = resolve(setting)
    return getattr(m, "__name__", "custom") if callable(m) else asdict(m)


# ---------- view layouts (directions and field of view) ----------
def _rot(pitch_deg, yaw_deg):
    p, y = np.deg2rad([-pitch_deg, -yaw_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    return rx @ ry


def _look_rot(axis):
    """Rotation whose third row is the unit look direction (same convention as ``_rot``)."""
    z = np.asarray(axis, dtype=float)
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(z @ up)) > 0.99:
        up = np.array([0.0, 0.0, -1.0 if z[1] > 0 else 1.0])
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def layout_rotations(layout=None):
    """World-to-camera rotations for every view in a named layout."""
    name = resolve_layout(layout)
    if name == "cube_6":
        return [_rot(0, y) for y in (0, 90, 180, 270)] + [_rot(90, 0), _rot(-90, 0)]
    if name == "octahedron_8":
        return [_look_rot((sx, sy, sz)) for sz in (1, -1) for sy in (-1, 1) for sx in (1, -1)]
    if name == "balanced_12":
        return [_rot(p, yw + (45 if p > 0 else 0)) for p in (-35.0, 0.0, 35.0) for yw in (0, 90, 180, 270)]
    if name == "full_14":
        return layout_rotations("balanced_12") + [_rot(90, 0), _rot(-90, 0)]
    phi, inv = (1 + np.sqrt(5)) / 2, 2 / (1 + np.sqrt(5))
    dirs = [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    for i in range(3):
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                p = [0.0, 0.0, 0.0]
                p[(i + 1) % 3] = s1 * inv
                p[(i + 2) % 3] = s2 * phi
                dirs.append(tuple(p))
    return [_look_rot(d) for d in dirs]


def n_views(layout=None):
    return len(layout_rotations(layout))


def view_focal(S, layout=None):
    """Focal length in pixels for a square view ``S`` wide at the layout's field of view."""
    return (S / 2.0) / np.tan(np.deg2rad(layout_fov(layout) / 2.0))


def view_size(pano_width, layout=None):
    return int(pano_width * layout_fov(layout) // 360)


def forward_index(layout=None):
    """Index of the near-level view that looks forward (used for the camera path)."""
    axes = np.array([R[2] for R in layout_rotations(layout)])
    dots = axes @ np.array([0.0, 0.0, 1.0])
    level = np.abs(axes[:, 1]) < 0.35
    return int(np.argmax(np.where(level, dots, -np.inf))) if level.any() else int(np.argmax(dots))


def rig_rotations():
    """Rotation of each of the 12 views (same order and convention as COLMAP's panorama rig)."""
    return layout_rotations("balanced_12")


def view_layout(S, layout=None):
    """Sampling grids into the 2:1 picture, the part of each view that belongs to it (not nearer to another
    view's axis) and the nadir part, for square views ``S`` pixels wide at the layout's field of view."""
    import torch
    Rs = layout_rotations(layout)
    axes = np.array([R[2] for R in Rs])
    x, y = np.meshgrid(np.arange(S) + 0.5, np.arange(S) + 0.5)
    f = view_focal(S, layout)
    rays = np.stack([(x - S / 2) / f, (y - S / 2) / f, np.ones_like(x)], -1).reshape(-1, 3)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    grids, owner, nadir = [], [], []
    for ci, R in enumerate(Rs):
        rp = rays @ R
        yaw = np.arctan2(rp[:, 0], rp[:, 2])
        pitch = -np.arctan2(rp[:, 1], np.linalg.norm(rp[:, [0, 2]], axis=1))
        u, v = (1 + yaw / np.pi) / 2, (1 - pitch * 2 / np.pi) / 2
        grids.append(torch.tensor(np.stack([u * 2 - 1, v * 2 - 1], -1).reshape(1, S, S, 2), dtype=torch.float32))
        owner.append((np.argmax(rp @ axes.T, 1) == ci).reshape(S, S))
        nadir.append((np.degrees(pitch) < NADIR_DEG).reshape(S, S))
    return torch.cat(grids), np.array(owner), np.array(nadir), axes


def cut_into_views(pano_files, out_dir, device="cpu", progress=None, layout=None):
    """Write the views of every 2:1 picture to ``out_dir/pano_camera<k>/<name>``. Returns the view size."""
    import torch
    import torch.nn.functional as F
    first = cv2.imread(str(pano_files[0]))
    ph, pw = first.shape[:2]
    n, S = n_views(layout), view_size(pw, layout)
    grid = view_layout(S, layout)[0].to(device)
    pad = 8                                    # wrap the picture around so the left/right seam samples correctly
    for k in range(n):
        (Path(out_dir) / f"pano_camera{k}").mkdir(parents=True, exist_ok=True)
    for i, pth in enumerate(pano_files):
        img = cv2.imread(str(pth))[:, :, ::-1].copy()
        pano = torch.from_numpy(img).permute(2, 0, 1).float().to(device)[None]
        pano = torch.cat([pano[..., -pad:], pano, pano[..., :pad]], -1)
        g = grid.clone()
        g[..., 0] = g[..., 0] * pw / (pw + 2 * pad)
        out = F.grid_sample(pano.expand(n, -1, -1, -1), g, mode="bilinear", align_corners=False)
        out = out.clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        for k in range(n):
            cv2.imwrite(str(Path(out_dir) / f"pano_camera{k}" / Path(pth).name), out[k][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        if progress:
            progress((i + 1) / len(pano_files))
    return S


# ---------- people masks ----------
def people_masks(views_dir, out_dir, files, S, device="cpu", progress=None, layout=None):
    """White = keep. Hides people (Faster R-CNN finds them, SAM 2.1 tiny draws their outline; without SAM
    the boxes are used) and the nadir. Returns the method used."""
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
    nadir = view_layout(S, layout)[2]
    n = n_views(layout)
    from .models import need_torch_weights
    need_torch_weights("fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth")
    det = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
                                            min_size=S, max_size=2 * S).eval().to(device)
    sam, method = None, "boxes (SAM 2.1 not available)"
    try:
        from .models import sam2_image_predictor
        sam = sam2_image_predictor(device=device, size="tiny")
        method = "SAM 2.1 tiny"
    except Exception:
        sam = None
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    total = n * len(files)
    done = 0
    for k in range(n):
        d = Path(out_dir) / f"pano_camera{k}"
        d.mkdir(parents=True, exist_ok=True)
        for name in files:
            img = cv2.imread(str(Path(views_dir) / f"pano_camera{k}" / name))[:, :, ::-1].copy()
            with torch.no_grad():
                o = det([torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(device)])[0]
            boxes = o["boxes"][(o["labels"] == 1) & (o["scores"] > 0.5)].cpu().numpy()
            person = np.zeros((S, S), bool)
            if len(boxes):
                if sam is not None:
                    with torch.inference_mode():
                        sam.set_image(img)
                        m, _, _ = sam.predict(box=boxes, multimask_output=False)
                    person = (m.reshape(-1, S, S) > 0).any(0)
                else:
                    for x0, y0, x1, y1 in boxes.astype(int):
                        person[max(y0, 0):y1, max(x0, 0):x1] = True
            person = cv2.dilate(person.astype(np.uint8), grow) > 0
            cv2.imwrite(str(d / (Path(name).stem + ".png")), np.where(person | nadir[k], 0, 255).astype(np.uint8))
            done += 1
            if progress and done % 20 == 0:
                progress(done / total)
    return method


def people_masks_once(pano_dir, views_dir, out_dir, files, S, device="cpu", progress=None, layout=None):
    """Same masks as ``people_masks``, faster: people are found once in each whole 360 picture, their boxes are
    carried into the views, and only views that show someone get an outline (SAM 2.1). Returns the method used."""
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
    nadir = view_layout(S, layout)[2]
    Rs = np.array(layout_rotations(layout))
    n, f = len(Rs), view_focal(S, layout)
    first = cv2.imread(str(Path(pano_dir) / files[0]))
    ph, pw = first.shape[:2]
    pad = pw // 8                                       # wrap the picture so people on the left/right seam are whole
    from .models import need_torch_weights
    need_torch_weights("fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth")
    det = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
                                            min_size=ph, max_size=pw + 2 * pad).eval().to(device)
    sam, method = None, "boxes (SAM 2.1 not available), found once per 360 frame"
    try:
        from .models import sam2_image_predictor
        sam = sam2_image_predictor(device=device, size="tiny")
        method = "SAM 2.1 tiny, people found once per 360 frame"
    except Exception:
        sam = None
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    g = np.linspace(0, 1, 9)
    for k in range(n):
        (Path(out_dir) / f"pano_camera{k}").mkdir(parents=True, exist_ok=True)
    for fi, name in enumerate(files):
        img = cv2.imread(str(Path(pano_dir) / name))[:, :, ::-1]
        img = np.ascontiguousarray(np.concatenate([img[:, -pad:], img, img[:, :pad]], 1))
        with torch.no_grad():
            o = det([torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(device)])[0]
        boxes = o["boxes"][(o["labels"] == 1) & (o["scores"] > 0.5)].cpu().numpy()
        per_view = [[] for _ in range(n)]
        for x0, y0, x1, y1 in boxes:                    # 9 x 9 points over the box -> directions -> each view
            px, py = np.meshgrid(x0 + g * (x1 - x0) - pad, y0 + g * (y1 - y0))
            yaw, pitch = (2 * px.ravel() / pw - 1) * np.pi, (1 - 2 * py.ravel() / ph) * np.pi / 2
            d = np.stack([np.cos(pitch) * np.sin(yaw), -np.sin(pitch), np.cos(pitch) * np.cos(yaw)], 1)
            for k in range(n):
                c = d @ Rs[k].T
                front = c[:, 2] > 0.05
                if not front.any():
                    continue
                u, v = f * c[front, 0] / c[front, 2] + S / 2, f * c[front, 1] / c[front, 2] + S / 2
                bx = np.array([max(u.min(), 0), max(v.min(), 0), min(u.max(), S), min(v.max(), S)])
                if bx[2] > bx[0] + 1 and bx[3] > bx[1] + 1:
                    per_view[k].append(bx)
        for k in range(n):
            person = np.zeros((S, S), bool)
            if per_view[k]:
                bk = np.array(per_view[k], np.float32)
                if sam is not None:
                    view = cv2.imread(str(Path(views_dir) / f"pano_camera{k}" / name))[:, :, ::-1].copy()
                    with torch.inference_mode():
                        sam.set_image(view)
                        m, _, _ = sam.predict(box=bk, multimask_output=False)
                    person = (m.reshape(-1, S, S) > 0).any(0)
                else:
                    for x0, y0, x1, y1 in bk.astype(int):
                        person[max(y0, 0):y1, max(x0, 0):x1] = True
                person = cv2.dilate(person.astype(np.uint8), grow) > 0
            cv2.imwrite(str(Path(out_dir) / f"pano_camera{k}" / (Path(name).stem + ".png")),
                        np.where(person | nadir[k], 0, 255).astype(np.uint8))
        if progress:
            progress((fi + 1) / len(files))
    return method


# ---------- features ----------
def aliked_features(views_dir, masks_dir, files, S, keypoints, device="cpu", progress=None, layout=None):
    """{"pano_camera<k>/<name>": (keypoints Nx2, descriptors Nx128)}: strongest first, only inside the view's
    own part of the picture and outside the masks."""
    import torch
    from ._vendor.lightglue import ALIKED
    owner = view_layout(S, layout)[1]
    n = n_views(layout)
    from .models import need_torch_weights
    need_torch_weights("aliked-n16.pth")
    ext = ALIKED(max_num_keypoints=2048, detection_threshold=0.01).eval().to(device)
    feats, done, total = {}, 0, n * len(files)
    for k in range(n):
        for name in files:
            img = cv2.imread(str(Path(views_dir) / f"pano_camera{k}" / name))[:, :, ::-1].copy()
            x = torch.tensor(img / 255.0, dtype=torch.float).permute(2, 0, 1).to(device)
            with torch.no_grad():
                r = ext.extract(x, resize=None)
            kp, ds, sc = (r[a][0].cpu().numpy() for a in ("keypoints", "descriptors", "keypoint_scores"))
            keep = cv2.imread(str(Path(masks_dir) / f"pano_camera{k}" / (Path(name).stem + ".png")), 0) > 0
            xi, yi = np.clip(kp[:, 0].astype(int), 0, S - 1), np.clip(kp[:, 1].astype(int), 0, S - 1)
            ok = owner[k][yi, xi] & keep[yi, xi]
            order = np.argsort(-sc[ok])[:keypoints]
            feats[f"pano_camera{k}/{name}"] = (kp[ok][order].astype(np.float32), ds[ok][order].astype(np.float32))
            done += 1
            if progress and done % 20 == 0:
                progress(done / total)
    return feats


# ---------- pairs ----------
def find_cuts(pano_files):
    """Indexes of the first frame after each hard cut (a sudden change of the whole picture)."""
    th = [cv2.resize(cv2.imread(str(p), 0), (64, 32)).astype(np.float32).ravel() for p in pano_files]
    th = [(v - v.mean()) / (v.std() + 1e-6) for v in th]
    if len(th) < 8:
        return []
    corr = np.array([float(th[i] @ th[i + 1]) / len(th[i]) for i in range(len(th) - 1)])
    return [int(i) + 1 for i in np.where(corr < corr.mean() - 2.0 * corr.std())[0]]


def make_pairs(files, offsets, cuts, loop_window, same_view_only=True, layout=None):
    """Pairs ``(a, b)`` of view names. Same view across the frame offsets; across every cut, the same view and its
    neighbours for frames within ``loop_window`` of the cut (all views when ``same_view_only`` is off).
    For the 12- and 14-view layouts, neighbours on a cut are same-pitch yaw neighbours (as before)."""
    Rs = layout_rotations(layout)
    n = len(Rs)
    axes = np.array([R[2] for R in Rs])
    near = [[b for b in range(n) if np.degrees(np.arccos(np.clip(axes[a] @ axes[b], -1, 1))) < 60] for a in range(n)]
    name = resolve_layout(layout)
    if name in ("balanced_12", "full_14"):
        yaw_nb = []
        for a in range(n):
            if a < 12:
                yaw_nb.append([b for b in range(12) if (b // 4 == a // 4 and (b - a) % 4 in (0, 1, 3)) or b == a])
            else:
                yaw_nb.append([a])
    else:
        yaw_nb = [[b for b in range(n) if b == a or np.degrees(np.arccos(np.clip(axes[a] @ axes[b], -1, 1))) <= 90.5]
                  for a in range(n)]
    nm = lambda k, i: f"pano_camera{k}/{files[i]}"
    P, N = set(), len(files)
    for i in range(N):
        for o in offsets:
            if i + o < N:
                for a in range(n):
                    for b in ([a] if same_view_only else near[a]):
                        P.add((nm(a, i), nm(b, i + o)))
    for c in cuts:
        for i in range(max(0, c - loop_window), c):
            for j in range(c, min(N, c + loop_window)):
                for a in range(n):
                    for b in (yaw_nb[a] if same_view_only else range(n)):
                        P.add((nm(a, i), nm(b, j)))
    return sorted(P)


# ---------- matching ----------
def match_lightglue(feats, pairs, keypoints, size, device="cpu", batch=16, progress=None, fp16=False, gaps=None, keep=()):
    """LightGlue on batches of equally sized inputs (keypoints are padded, pruning is off): this keeps the GPU
    working on one fixed shape. Returns {"a|b": Nx2 uint32} for pairs with at least 15 matches.

    ``fp16``: half precision on a GPU (about twice as fast; falls back to full precision if the GPU cannot).
    ``gaps``: {pair: frame gap} for same-view pairs. Then pairs run shortest gap first, and once a view of a frame
    finds no partner at one gap, its longer gaps are skipped (sky, blur, blank walls). Pairs in ``keep`` always run."""
    import torch
    from ._vendor.lightglue import LightGlue
    from .models import need_torch_weights
    need_torch_weights("aliked_lightglue_v0-1_arxiv.pth")
    lg = LightGlue(features="aliked", depth_confidence=-1, width_confidence=-1, filter_threshold=0.1).eval().to(device)
    cache, out = {}, {}
    half = [bool(fp16) and str(device).split(":")[0] in ("mps", "cuda")]

    def dev(name, size):
        kp, ds = feats[name][0][:keypoints], feats[name][1][:keypoints]
        n = len(kp)
        kpp = np.full((keypoints, 2), size / 2, np.float32)
        dsp = np.zeros((keypoints, ds.shape[1]), np.float32)
        kpp[:n], dsp[:n] = kp, ds
        return {"keypoints": torch.from_numpy(kpp)[None].to(device), "descriptors": torch.from_numpy(dsp)[None].to(device),
                "image_size": torch.tensor([[size, size]], device=device, dtype=torch.float32)}, n

    def run_lg(d0, d1):
        if half[0]:
            try:
                with torch.no_grad(), torch.autocast(device_type=str(device).split(":")[0], dtype=torch.float16):
                    return lg({"image0": d0, "image1": d1})["matches0"].cpu().numpy()
            except Exception:
                half[0] = False                             # this GPU cannot do it in half precision
        with torch.no_grad():
            return lg({"image0": d0, "image1": d1})["matches0"].cpu().numpy()

    size = float(size)
    todo = [(a, b) for a, b in pairs if len(feats[a][0]) >= 8 and len(feats[b][0]) >= 8]
    total, done = max(1, len(todo)), [0]

    def match(todo):
        for bi in range(0, len(todo), batch):
            chunk = todo[bi:bi + batch]
            if len(cache) > 800:
                cache.clear()
            for a, b in chunk:
                for nm in (a, b):
                    if nm not in cache:
                        cache[nm] = dev(nm, size)
            full = chunk + [chunk[-1]] * (batch - len(chunk))
            d0 = {k: torch.cat([cache[a][0][k] for a, _ in full]) for k in ("keypoints", "descriptors", "image_size")}
            d1 = {k: torch.cat([cache[b][0][k] for _, b in full]) for k in ("keypoints", "descriptors", "image_size")}
            m0 = run_lg(d0, d1)
            for k, (a, b) in enumerate(chunk):
                na, nb = cache[a][1], cache[b][1]
                j = m0[k, :na]
                ok = (j >= 0) & (j < nb)
                if ok.sum() >= 15:
                    out[f"{a}|{b}"] = np.stack([np.arange(na)[ok], j[ok]], 1).astype(np.uint32)
            done[0] += len(chunk)
            if progress:
                progress(min(1.0, done[0] / total))

    if not gaps:
        match(todo)
        return out
    keep = set(keep)
    rounds = {}
    for pr in todo:
        rounds.setdefault(0 if pr in keep else gaps.get(pr, 0), []).append(pr)
    lost = set()                                        # views of a frame whose last gap found no partner
    for g in sorted(rounds):
        run = [pr for pr in rounds[g] if g == 0 or pr[0] not in lost]
        done[0] += len(rounds[g]) - len(run)
        match(run)
        if g:
            for a, b in run:
                (lost.discard if f"{a}|{b}" in out else lost.add)(a)
    return out


# ---------- COLMAP ----------
def _rig(pw, ph, layout=None):
    from pycolmap import panorama as pano
    Rs = layout_rotations(layout)
    if resolve_layout(layout) == "balanced_12":
        Rs = pano.get_virtual_rotations(4, (-35.0, 0.0, 35.0))
    rig = pano.create_pano_rig_config(Rs)
    fov = layout_fov(layout)
    cam = pano.create_virtual_camera(pano_width=pw, pano_height=ph, hfov_deg=fov, vfov_deg=fov)
    for rc in rig.cameras:
        rc.camera = cam
    return rig


def solve(db_path, images, pano_size, S, feats=None, matches=None, sift_masks=None, pairs=None, mapper="global",
          threads=4, sift_features=2048, layout=None):
    """Fill the COLMAP database (from ALIKED/LightGlue results, or SIFT when ``feats`` is None), set up the rig,
    verify matches with it and solve all cameras. Returns the largest model."""
    import pycolmap
    pycolmap.logging.minloglevel = 2
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()
    rig = _rig(*pano_size, layout=layout)
    f = view_focal(S, layout)
    cam_params = f"{f},{S / 2},{S / 2}"
    if feats is not None:
        with pycolmap.Database.open(db_path):
            pass
        pycolmap.import_images(db_path, images, pycolmap.CameraMode.PER_FOLDER,
                               options=pycolmap.ImageReaderOptions(camera_model="SIMPLE_PINHOLE", camera_params=cam_params))
        with pycolmap.Database.open(db_path) as db:
            ids = {im.name: im.image_id for im in db.read_all_images()}
            for name, (kp, _) in feats.items():
                db.write_keypoints(ids[name], (kp + 0.5).astype(np.float32))      # COLMAP pixel origin
            for key, m in matches.items():
                a, b = key.split("|")
                db.write_matches(ids[a], ids[b], m)
            pycolmap.apply_rig_config([rig], db)
        pycolmap.geometric_verification(db_path, verifier_options=pycolmap.GeometricVerifierOptions(rig_verification=True))
    else:
        ro = pycolmap.ImageReaderOptions(camera_model="SIMPLE_PINHOLE", camera_params=cam_params, mask_path=str(sift_masks))
        ex = pycolmap.FeatureExtractionOptions()
        ex.num_threads = threads
        ex.sift.max_num_features = sift_features
        pycolmap.extract_features(db_path, images, camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=ro,
                                  extraction_options=ex, device=pycolmap.Device.cpu)
        with pycolmap.Database.open(db_path) as db:
            pycolmap.apply_rig_config([rig], db)
        lst = db_path.with_name("pairs.txt")
        lst.write_text("".join(f"{a} {b}\n" for a, b in pairs))
        mo = pycolmap.FeatureMatchingOptions()
        mo.num_threads = threads
        mo.rig_verification = True
        po = pycolmap.ImportedPairingOptions()
        po.match_list_path = str(lst)
        pycolmap.match_image_pairs(db_path, matching_options=mo, pairing_options=po, device=pycolmap.Device.cpu)
    sp = db_path.parent / "sparse"
    shutil.rmtree(sp, ignore_errors=True)
    sp.mkdir()
    if mapper == "global":
        go = pycolmap.GlobalPipelineOptions(mapper=pycolmap.GlobalMapperOptions(refine_sensor_from_rig=False))
        go.mapper.bundle_adjustment.refine_focal_length = False
        go.mapper.bundle_adjustment.refine_principal_point = False
        go.mapper.bundle_adjustment.refine_extra_params = False
        recs = pycolmap.global_mapping(db_path, images, sp, go)
    else:
        io = pycolmap.IncrementalPipelineOptions()
        io.num_threads = threads
        recs = pycolmap.incremental_mapping(db_path, images, sp, io)
    if not recs:
        raise RuntimeError("COLMAP found no camera positions: the video may be too blurry or the camera did not move. "
                           "Walk through the place and try again.")
    return max(recs.values(), key=lambda r: r.num_reg_images()), len(recs)


def brush_dataset(rec, images, masks, out_dir):
    """Flat folder for Brush: images/c<view>_<frame>.jpg, masks/ (white = keep) and sparse/0. Renames the images in ``rec``."""
    out = Path(out_dir)
    shutil.rmtree(out, ignore_errors=True)
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    (out / "sparse" / "0").mkdir(parents=True)
    for im in rec.images.values():
        cam_dir, fname = im.name.split("/", 1)
        new = f"c{cam_dir.replace('pano_camera', '')}_{fname}"
        shutil.copy(Path(images) / im.name, out / "images" / new)
        shutil.copy(Path(masks) / cam_dir / (Path(fname).stem + ".png"), out / "masks" / (Path(new).stem + ".png"))
        im.name = new
    rec.write_binary(str(out / "sparse" / "0"))
    return str(out)


# ---------- the whole workflow ----------
def pick_panos(video, out_dir, prof, fps=2.0, max_width=2160, progress=None, frames=None):
    """Sharp 2:1 frames: about ``fps`` per second (or ``frames`` of them), never more than the run mode allows."""
    from . import video as vid, inputs
    info = inputs.video_info(video)
    n = int(min(prof.max_frames, frames or max(8, info["seconds"] * fps)))
    got = vid.pick_frames(video, out_dir, n, max_width, drop_blurriest=0.07, progress=progress)
    files = sorted(p.name for p in Path(out_dir).glob("*.jpg"))
    h, w = cv2.imread(str(Path(out_dir) / files[0])).shape[:2]
    if abs(w / h - 2) > 0.05:
        raise ValueError("A 360 video must be a stitched 2:1 picture (for example an MP4 exported from the camera's app).")
    return files, got


def _with_fallback(dev, fn):
    """Run ``fn(device)``; if the GPU fails (an operation MPS or CUDA lacks, or out of memory), run it again on the CPU."""
    try:
        return fn(dev)
    except Exception as e:
        if dev == "cpu":
            raise
        import warnings
        from . import resources
        warnings.warn(f"{type(e).__name__} on {dev}; running this stage on the CPU instead.")
        resources.free_memory()
        return fn("cpu")


def build(video, out_dir, prof, matching="kp512_self_wide", mapper="global", fps=2.0, people=True, reuse_frames=False,
          progress=None, stage=None, frames=None, layout=None, fast_masks=True, fast_matching=True):
    """Run the workflow. Returns ``(rec, stats, dataset_folder)``; ``rec`` is the solved ``pycolmap.Reconstruction``
    (images renamed like the Brush dataset). ``stage(name)`` is an optional context manager for timing;
    ``progress(text, fraction)`` is optional. ``reuse_frames`` keeps frames already picked in ``out_dir``; ``frames`` sets how many to pick.
    ``layout`` is one of the names in ``LAYOUTS`` (default: balanced 12 views).
    ``fast_masks``: find people once per 360 frame and outline them only in the views that show them.
    ``fast_matching``: skip frame pairs that cannot match (see ``match_lightglue``) and use half precision on a GPU.
    Turn either off for the original, slower behaviour."""
    from . import resources, models
    os.environ.setdefault("TORCH_HOME", str(models.cache_dir() / "torch"))     # keypoint, matcher and detector weights
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    stage = stage or (lambda name: nullcontext())
    say = lambda text: (lambda f: progress(text, f)) if progress else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = resolve(matching)
    lay = resolve_layout(layout)
    n = n_views(lay)
    dev = prof.device
    resources.check_memory(prof, 3.0, "360 video")
    if reuse_frames and list((out / "pano").glob("*.jpg")):
        files = sorted(p.name for p in (out / "pano").glob("*.jpg"))
    else:
        with stage("pick sharp 360 frames"):
            files, _ = pick_panos(video, out / "pano", prof, fps, progress=say("picking frames"), frames=frames)
    pano_files = [out / "pano" / f for f in files]
    ph, pw = cv2.imread(str(pano_files[0])).shape[:2]
    S = view_size(pw, lay)
    cuts = find_cuts(pano_files)
    with stage(f"cut into {n} views"):
        if len(list((out / "images").glob("pano_camera*/*.jpg"))) != n * len(files):
            shutil.rmtree(out / "images", ignore_errors=True)
            cut_into_views(pano_files, out / "images", dev, say("cutting views"), layout=lay)
    with stage("hide people"):
        method = "none"
        if people:
            if len(list((out / "masks").glob("pano_camera*/*.png"))) != n * len(files):
                shutil.rmtree(out / "masks", ignore_errors=True)
                if fast_masks:
                    method = _with_fallback(dev, lambda d: people_masks_once(out / "pano", out / "images", out / "masks", files, S, d,
                                                                             say("hiding people"), layout=lay))
                else:
                    method = _with_fallback(dev, lambda d: people_masks(out / "images", out / "masks", files, S, d, say("hiding people"), layout=lay))
                (out / "masks_method.txt").write_text(method)
            else:
                method = (out / "masks_method.txt").read_text() if (out / "masks_method.txt").exists() else "kept from before"
        else:                                           # nadir only
            shutil.rmtree(out / "masks", ignore_errors=True)
            nadir = view_layout(S, lay)[2]
            for k in range(n):
                (out / "masks" / f"pano_camera{k}").mkdir(parents=True)
                for f in files:
                    cv2.imwrite(str(out / "masks" / f"pano_camera{k}" / (Path(f).stem + ".png")), np.where(nadir[k], 0, 255).astype(np.uint8))
    feats = matches = pairs = None
    use_torch = callable(m) or m.features == "aliked"
    kp_n = 512 if callable(m) else m.keypoints
    pairs = make_pairs(files, (1, 3, 8) if callable(m) else m.offsets, cuts, 2 if callable(m) else m.loop_window,
                       True if callable(m) else m.same_view_only, layout=lay)
    if use_torch:
        with stage("keypoints (ALIKED)"):
            feats = _with_fallback(dev, lambda d: aliked_features(out / "images", out / "masks", files, S, kp_n, d, say("finding keypoints"), layout=lay))
        with stage("matching (LightGlue)"):
            batch = (m.batch if not callable(m) else None) or (32 if dev != "cpu" else 8)
            gaps = keep = None
            if fast_matching and not callable(m):
                at = {f: i for i, f in enumerate(files)}
                gaps = {(a, b): at[b.split("/", 1)[1]] - at[a.split("/", 1)[1]] for a, b in pairs if a.split("/")[0] == b.split("/")[0]}
                keep = make_pairs(files, (), cuts, m.loop_window, m.same_view_only, layout=lay)      # pairs across cuts always run
            matches = _with_fallback(dev, lambda d: m(feats, pairs, d) if callable(m) else
                                     match_lightglue(feats, pairs, kp_n, S, d, batch if d == dev else 8, say("matching"),
                                                     fp16=fast_matching, gaps=gaps, keep=keep or ()))
    else:
        sift_masks = out / "masks_colmap"                       # COLMAP wants <image name>.png
        owner = view_layout(S, lay)[1]
        shutil.rmtree(sift_masks, ignore_errors=True)
        for k in range(n):
            (sift_masks / f"pano_camera{k}").mkdir(parents=True)
            for f in files:
                keep = cv2.imread(str(out / "masks" / f"pano_camera{k}" / (Path(f).stem + ".png")), 0) > 0
                cv2.imwrite(str(sift_masks / f"pano_camera{k}" / f"{f}.png"), np.where(keep & owner[k], 255, 0).astype(np.uint8))
    with stage("camera positions (COLMAP rig)"):
        rec, n_models = solve(out / "database.db", out / "images", (pw, ph), S, feats, matches, sift_masks if not use_torch else None,
                              pairs, mapper, prof.threads, m.keypoints if not callable(m) else 2048, layout=lay)
    stats = dict(frames=len(files), views=len(files) * n, views_per_frame=n, view_layout=lay,
                 registered_views=rec.num_reg_images(),
                 registered=len({im.name.split("/", 1)[1] for im in rec.images.values()}),
                 points=rec.num_points3D(), reprojection_error_px=round(rec.compute_mean_reprojection_error(), 3),
                 track_length=round(rec.compute_mean_track_length(), 1), models=n_models, mapper=mapper,
                 cuts=cuts, pairs=len(pairs), matched_pairs=len(matches) if matches is not None else None,
                 people_masks=method, matching=describe(matching), fast_masks=bool(fast_masks), fast_matching=bool(fast_matching))
    dataset = brush_dataset(rec, out / "images", out / "masks", out / "brush_dataset")
    (out / "stats360.json").write_text(json.dumps(stats, indent=1, default=str))
    return rec, stats, dataset
