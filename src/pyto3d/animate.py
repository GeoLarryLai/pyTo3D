# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Short videos made from a finished scene (a camera solution plus a splat):

* ``showcase``: an establishing oblique partial orbit, fly in and join the camera path, an in-place
  360 at the start (pitched up so a bit of sky stays in frame), follow the path (no mid-path look),
  a 360 at the end, a straight pull-back, then one
  slower slightly-up orbit that ends there.
* ``buildup``: one slow, near-overhead sweep of the whole model. The cameras and points appear in the
  order they were captured, then the splat fades in from its early training pictures to the finished one.
* ``combined`` (the default in the app): the build-up, a flight to the first camera, the whole camera track,
  a flight out, then one orbit, in one video.

Both draw with ``pyto3d.splat.render`` (the graphics card when PyTorch supports it, else all CPU cores), so they run
anywhere. Frames go straight to a compressed H.264 MP4 (yuv420p, faststart; 720p by default) as they are drawn,
and a small GIF is made from it.
"""
from __future__ import annotations
from pathlib import Path
import re, shutil, subprocess

import numpy as np

from . import splat as sp
from .raster import sizes


# ---------- small math helpers ----------
def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _smooth(x, sigma):
    """Gaussian blur along the first axis (ends repeated)."""
    k = np.exp(-0.5 * (np.arange(-int(4 * sigma) - 1, int(4 * sigma) + 2) / sigma) ** 2)
    k /= k.sum()
    pad = len(k) // 2
    x = np.asarray(x, float)
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)], 0)
    if x.ndim == 1:
        return np.convolve(xp, k, "valid")
    return np.stack([np.convolve(xp[:, i], k, "valid") for i in range(x.shape[1])], 1)


def _ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _slerp(a, b, w):
    a, b = _unit(a), _unit(b)
    th = np.arccos(np.clip((a * b).sum(-1, keepdims=True), -1, 1))
    s = np.where(np.sin(th) < 1e-6, 1.0, np.sin(th))
    out = (np.sin((1 - w) * th) * a + np.sin(w * th) * b) / s
    return _unit(np.where(th < 1e-6, a, out))


def _rot_around(v, axis, ang):
    """Rotate ``v`` (1d or Nx3) around ``axis`` by ``ang`` radians (scalar or (N,))."""
    axis = _unit(np.asarray(axis, float))
    v = np.asarray(v, float)
    ang = np.asarray(ang, float)[..., None]
    if v.ndim == 1:
        v = np.broadcast_to(v, (ang.shape[0], 3))
    c, s = np.cos(ang), np.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * (v * axis).sum(-1, keepdims=True) * (1 - c)


def _hermite(p0, m0, p1, m1, n):
    t = np.linspace(0, 1, n)[:, None]
    return (2 * t**3 - 3 * t**2 + 1) * p0 + (t**3 - 2 * t**2 + t) * m0 + (-2 * t**3 + 3 * t**2) * p1 + (t**3 - t**2) * m1


def _look_at(pos, direction, up):
    """COLMAP-style pose (world -> camera) for a camera at ``pos`` looking along ``direction``."""
    fwd = _unit(direction)
    right = np.cross(-up, fwd)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(-up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 0.0, 1.0])
    right = _unit(right)
    R = np.stack([right, np.cross(fwd, right), fwd])
    return R.astype(np.float32), (-R @ pos).astype(np.float32)


def _moment(name):
    """Capture moment of an image name: 'c4_frame_0007.jpg' or 'pano_camera4/frame_0007.jpg' -> 'frame_0007.jpg'."""
    return re.sub(r"^(pano_camera\d+/|c\d+_)", "", name)


def scene_from_rec(rec):
    """From a COLMAP model: camera positions in capture order (one per moment), world up, sparse points."""
    centres = {}
    for im in rec.images.values():
        centres.setdefault(_moment(im.name), im.projection_center())
    C = np.array([centres[k] for k in sorted(centres)])
    up = _unit(np.mean([-im.cam_from_world().rotation.matrix()[1] for im in rec.images.values()], 0))
    return C, up, np.array([p.xyz for p in rec.points3D.values()])


def _orbit_frame(points, path, up):
    """Centre, two horizontal axes and a size for the whole scene."""
    c = np.median(points, 0)
    e1 = _unit(np.cross(up, [1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.cross(up, [0.0, 1.0, 0.0]))
    e2 = np.cross(up, e1)
    rel = points - c
    r = np.percentile(np.hypot(rel @ e1, rel @ e2), 92)
    return c, e1, e2, max(r, 0.5 * np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), 1e-3)


# ---------- video size and compression ----------
RESOLUTIONS = {"360p": (640, 360), "480p": (854, 480), "720p": (1280, 720), "1080p": (1920, 1080), "4k": (3840, 2160)}
DEFAULT_CRF = 26   # 23-28: always compressed, still sharp enough to share


def frame_size(res="720p", width=None, height=None):
    """Pixel size. ``width`` and ``height`` win when both are set; ``res`` is 360p, 480p, 720p, 1080p or 4k."""
    if width is not None and height is not None:
        return int(width), int(height)
    key = str(res).lower().replace(" ", "")
    if key not in RESOLUTIONS:
        raise ValueError("res is one of: " + ", ".join(RESOLUTIONS))
    return RESOLUTIONS[key]


def h264_args(fps, n_frames, crf=DEFAULT_CRF, target_mb=None, bitrate=None):
    """ffmpeg flags: H.264, yuv420p, faststart. ``target_mb`` or ``bitrate`` (kbps, or a string like '800k')
    overrides CRF."""
    args = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if target_mb or bitrate:
        if bitrate is None:
            duration = max(n_frames / max(float(fps), 1e-6), 1e-3)
            bitrate = f"{max(1, int(float(target_mb) * 8000 / duration))}k"
        elif isinstance(bitrate, (int, float)):
            bitrate = f"{int(bitrate)}k"
        args += ["-b:v", str(bitrate), "-maxrate", str(bitrate), "-bufsize", str(bitrate)]
    else:
        args += ["-crf", str(int(crf if crf is not None else DEFAULT_CRF))]
    return args


# ---------- the showcase flight ----------
PHASES = ("establish", "fly_in", "join", "look_start", "path", "look_end", "pullback", "orbit2")
# 1086 frames at 30 fps ≈ 36.2 s. The two in-place 360s (look_start, look_end) share one pace (5.5 s);
# there is no mid-path look. The final orbit stays slower (8 s). Path travel is 8 s.
SPLIT = (150, 45, 36, 165, 240, 165, 45, 240)
DEFAULT_FPS = 30
# brief hold at the start of the establishing view, and a short beat after the fly-in
HOLDS = (("establish", 0.0, 0.02), ("fly_in", 1.0, 0.012))
LOOK_UP_DEG = 28.0   # in-place 360s are pitched up so a bit of sky sits at the top of the frame


def _flat(v, up, fallback):
    h = v - (np.asarray(v, float) @ up) * up
    n = np.linalg.norm(h)
    return _unit(h) if n > 1e-8 else _unit(fallback)


def showcase_poses(path, up, points, n_frames=1086, split=SPLIT, god_hfov=70.0, path_hfov=100.0, god_elev=50.0,
                   end_elev=50.0, yaw_amp=32.0, pitch_amp=8.0, look_cycles=1.25, holds=HOLDS):
    """Camera flight: ``path`` = camera positions in capture order, ``up`` = world up, ``points`` = scene points.
    Returns positions, look directions, field of view and the phase name for every frame."""
    up = _unit(np.asarray(up, float))
    C, P = np.asarray(path, float), np.asarray(points, float)
    c, e1, e2, R = _orbit_frame(P, C, up)
    path_len = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
    D, el = 1.5 * R, np.radians(god_elev)
    sph = lambda d, e, a: c + d * (np.cos(e) * (np.cos(a) * e1 + np.sin(a) * e2) + np.sin(e) * up)
    tangent_at = lambda a: -np.sin(a) * e1 + np.cos(a) * e2
    az0 = np.arctan2((C[0] - c) @ e2, (C[0] - c) @ e1) + np.pi
    n = 400
    t = np.linspace(0, 1, n)
    e = _ease(t)
    # establishing shot: closer than the old far fly-in start, moderate elevation, slow 90° parallax
    est_D, est_el = 1.8 * D, np.radians(40.0)
    az_est0, az_est1 = az0, az0 + np.pi / 2
    establish = np.stack([sph(est_D, est_el, az_est0 + (az_est1 - az_est0) * u) for u in t])
    # zoom in (slightly faster), no extra yaw, then join the path directly (no second god's-eye orbit)
    fly_in = np.stack([sph(est_D + (D - est_D) * ee, est_el + (el - est_el) * ee, az_est1) for ee in e])
    Cs = _smooth(C, 1.5)                                     # hand-held wobble out, then even steps along the path
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Cs, axis=0), axis=1))]
    s = np.linspace(0, arc[-1], max(200, int(arc[-1] / (path_len / 400))))
    walk = np.stack([np.interp(s, arc, Cs[:, k]) for k in range(3)], 1)
    tang = _unit(_smooth(np.gradient(walk, axis=0), 4.0))
    join = _hermite(fly_in[-1], 1.2 * D * tangent_at(az_est1), walk[0], 0.8 * np.linalg.norm(walk[0] - fly_in[-1]) * tang[0], n // 2)
    # pull back along a locked look that still shows the canyon from the path end, but is biased
    # toward a point slightly above the centre so the model stays framed at the far viewpoint.
    look_h = _flat(c - walk[-1], up, -tang[-1])
    nat = _unit(c - walk[-1])
    nat_down = float(np.arcsin(np.clip(-(nat @ up), -1, 1)))
    pitch = float(np.clip(max(nat_down, np.radians(22)), np.radians(18), np.radians(36)))
    canyon_look = _unit(np.cos(pitch) * look_h - np.sin(pitch) * up)
    aim = c + 0.22 * R * up
    # keep the path-end look close to the canyon view (a 50° arrival would force a steep
    # look into the ground). A short settle at the start of orbit2 takes us to the final pose.
    d_pull = _unit(0.88 * canyon_look + 0.12 * _unit(aim - walk[-1]))
    D_end, el_end = 1.7 * R, np.radians(end_elev)

    def _pull_score(L):
        q = walk[-1] - L * d_pull
        dist = np.linalg.norm(q - c)
        ang = np.arccos(np.clip(d_pull @ _unit(aim - q), -1, 1))
        return ang + 0.35 * abs(dist - 1.45 * R) / R + 1.4 * max(0.0, dist - 1.9 * R) / R

    L = float(min(np.linspace(0.25 * R, 3.5 * R, 200), key=_pull_score))
    q_mid = walk[-1] - L * d_pull
    pullback = walk[-1] * (1 - e)[:, None] + q_mid * e[:, None]
    rel_m = q_mid - c
    az_q = np.arctan2(rel_m @ e2, rel_m @ e1)
    # first ~8% of the dense path eases onto the final orbit pose; the rest is one 360, then stop
    n_settle = 32
    ts = _ease(np.linspace(0, 1, n_settle))
    settle = np.stack([sph(np.linalg.norm(rel_m) * (1 - w) + D_end * w,
                           np.arctan2(rel_m @ up, max(np.linalg.norm(rel_m - (rel_m @ up) * up), 1e-9)) * (1 - w) + el_end * w,
                           az_q) for w in ts])
    orb = np.stack([sph(D_end, el_end, az_q + 2 * np.pi * u) for u in np.linspace(0, 1, n - n_settle + 1)[1:]])
    orb2 = np.concatenate([settle, orb], 0)
    q0 = settle[-1]
    look_start_pos = np.repeat(walk[0][None, :], n, 0)
    look_end_pos = np.repeat(walk[-1][None, :], n, 0)
    legs = dict(zip(PHASES, (establish, fly_in, join, look_start_pos, walk, look_end_pos, pullback, orb2)))
    fwd0 = _flat(tang[0], up, e1)
    fwd1 = _flat(tang[-1], up, e1)
    def _pitch_up(fwd, deg=LOOK_UP_DEG):
        return _unit(np.cos(np.radians(deg)) * _unit(fwd) + np.sin(np.radians(deg)) * up)
    start_base, end_base = _pitch_up(fwd0), _pitch_up(fwd1)
    # path look-around over the whole walk, then ease into the pitched-up in-place 360s
    u_w = np.linspace(0, 1, len(walk))
    fade = np.minimum(1, np.minimum(u_w, 1 - u_w) * 12)
    yaw = np.radians(yaw_amp) * np.sin(2 * np.pi * look_cycles * u_w) * fade
    pit = np.radians(pitch_amp) * np.sin(2 * np.pi * look_cycles * 1.7 * u_w + 0.6) * fade
    side_w = np.cross(tang, up)
    side_w = _unit(np.where(np.linalg.norm(side_w, axis=1, keepdims=True) < 1e-6, e1, side_w))
    fwd_w = _unit(tang - (tang @ up)[:, None] * up)
    path_look = _unit(np.cos(yaw)[:, None] * fwd_w + np.sin(yaw)[:, None] * side_w + np.tan(pit)[:, None] * up)
    p_look = path_look.copy()
    k0 = max(2, int(0.2 * len(p_look)))
    p_look[:k0] = _slerp(np.broadcast_to(start_base, (k0, 3)), p_look[:k0], _ease(np.linspace(0, 1, k0))[:, None])
    k3 = max(2, int(0.2 * len(p_look)))
    p_look[-k3:] = _slerp(p_look[-k3:], np.broadcast_to(end_base, (k3, 3)), _ease(np.linspace(0, 1, k3))[:, None])
    pos, dirs, hfov, ph = [], [], [], []
    for i, name in enumerate(PHASES):
        pl = legs[name]
        m = len(pl)
        u = np.linspace(0, 1, m)
        god = _unit(c - pl)
        god_aim = _unit(aim - pl)
        if name == "look_start":                             # one full in-place 360, pitched up, start and end on that look
            d = _unit(_rot_around(start_base, up, 2 * np.pi * u))
            h = np.full(m, path_hfov)
        elif name == "look_end":                              # one full pitched-up turn, then ease onto the pull-back look
            spin = _unit(_rot_around(end_base, up, 2 * np.pi * np.minimum(1.0, u / 0.85)))
            w = _ease(np.clip((u - 0.85) / 0.15, 0, 1))[:, None]
            d = _slerp(spin, np.broadcast_to(d_pull, spin.shape), w)
            h = np.full(m, path_hfov)
        elif name == "path":
            d, h = p_look, np.full(m, path_hfov)
        elif name == "join":                                  # leave the overview looking at the model, arrive on the start look
            w = 1 - _ease(u)
            d = _slerp(np.broadcast_to(start_base, god.shape), god, w[:, None])
            h = path_hfov + (god_hfov - path_hfov) * w
        elif name == "pullback":                              # back up, look stays fixed
            d = np.broadcast_to(d_pull, pl.shape)
            h = path_hfov + (god_hfov - path_hfov) * _ease(u)
        elif name == "orbit2":                                # settle the look, then a slightly-up 360 that ends there
            w = np.minimum(1.0, _ease(u) / 0.08)
            d = _slerp(np.broadcast_to(d_pull, god_aim.shape), god_aim, w[:, None])
            h = np.full(m, god_hfov)
        else:
            d, h = god, np.full(m, god_hfov)
        pos.append(pl); dirs.append(d); hfov.append(h); ph += [i] * m
    pos, dirs, hfov, ph = np.concatenate(pos), np.concatenate(dirs), np.concatenate(hfov), np.array(ph)
    # each phase gets its exact frame budget (in-place looks use turning as their path)
    budget = np.maximum(2, np.round(np.array(split) / np.sum(split) * n_frames)).astype(int)
    extra = int(n_frames) - int(budget.sum())
    while extra != 0:
        j = int(np.argmax(budget) if extra < 0 else np.argmax(split))
        if extra < 0 and budget[j] <= 2:
            break
        budget[j] += 1 if extra > 0 else -1
        extra = int(n_frames) - int(budget.sum())
    out_p, out_d, out_h, names = [], [], [], []
    for i, name in enumerate(PHASES):
        sel = np.flatnonzero(ph == i)
        p_i, d_i, h_i = pos[sel], dirs[sel], hfov[sel]
        step = np.r_[0, np.linalg.norm(np.diff(p_i, axis=0), axis=1)]
        dang = np.r_[0, np.arccos(np.clip((d_i[:-1] * d_i[1:]).sum(-1), -1, 1))]
        if step.sum() < 1e-8:
            step = dang
        u_dense = np.linspace(0, 1, len(p_i)) if step.sum() < 1e-12 else np.cumsum(step) / max(step.sum(), 1e-15)
        n_out, SUB = int(budget[i]), 10
        nsub = max(n_out * SUB, 2)
        spd = np.ones(nsub)
        edge = max(int(0.08 * nsub), 2)
        k = np.arange(nsub)
        spd *= 0.55 + 0.45 * _ease(np.minimum(k, nsub - 1 - k) / edge)
        for ph_n, u_h, frac in holds:
            if ph_n != name:
                continue
            n_hold = int(round(frac * n_frames))
            if n_hold < 2:
                continue
            center = float(np.clip(u_h, 0, 1)) * (nsub - 1)
            half = n_hold * SUB / 2
            lo, hi = max(0, int(center - half)), min(nsub, int(center + half) + 1)
            x = (np.arange(lo, hi) - center) / max(half, 1.0)
            spd[lo:hi] *= 1 - 0.96 * 0.5 * (1 + np.cos(np.clip(x, -1, 1) * np.pi))
        su = np.cumsum(spd)
        u_s = np.interp(np.linspace(0, 1, n_out), np.linspace(0, 1, nsub), (su - su[0]) / max(su[-1] - su[0], 1e-15))
        idx = np.interp(u_s, u_dense, np.arange(len(p_i)))
        i0 = np.floor(idx).astype(int).clip(0, len(p_i) - 2)
        w = (idx - i0)[:, None]
        out_p.append(p_i[i0] * (1 - w) + p_i[i0 + 1] * w)
        out_d.append(_slerp(d_i[i0], d_i[i0 + 1], w))
        out_h.append(h_i[i0] * (1 - w[:, 0]) + h_i[i0 + 1] * w[:, 0])
        names += [name] * n_out
    out_p, out_d, out_h = np.concatenate(out_p), np.concatenate(out_d), np.concatenate(out_h)
    smoothed = _unit(_smooth(out_d, 1.0))
    pull = np.array(names) == "pullback"
    smoothed[pull] = _unit(out_d[pull])
    return dict(pos=out_p, dirs=smoothed, hfov=out_h, phase=names, up=up, centre=c, radius=R, end_pos=q0)


def _cull(G, min_opacity, max_size=None, radius=1.0):
    """Drop faint splats, and (for views from far away) very large ones that look like streaks."""
    keep = G["op"] > min_opacity
    if max_size is not None:
        keep &= sizes(G) < max_size * radius
    return {k: (v[keep] if hasattr(v, "shape") and len(v) == len(keep) else v) for k, v in G.items()}


def near_points(xyz, points, cell, dilate=2):
    """True for splats within about ``dilate`` voxels (size ``cell``) of a solved 3D point. Floaters and
    sky splats far from any surface the cameras saw fall outside and can be dropped for distant views."""
    P = np.asarray(points, np.float64)
    X = np.asarray(xyz, np.float64)
    if len(P) == 0 or cell <= 0:
        return np.ones(len(X), bool)
    lo = P.min(0) - (dilate + 1) * cell
    dims = np.floor((P.max(0) + (dilate + 1) * cell - lo) / cell).astype(np.int64) + 1
    base = np.unique(np.floor((P - lo) / cell).astype(np.int64), axis=0)
    r = np.arange(-dilate, dilate + 1)
    off = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    occ = (base[:, None, :] + off[None]).reshape(-1, 3)
    occ = np.unique(occ[:, 0] * dims[1] * dims[2] + occ[:, 1] * dims[2] + occ[:, 2])
    g = np.floor((X - lo) / cell).astype(np.int64)
    ok = ((g >= 0) & (g < dims)).all(1)
    key = g[:, 0] * dims[1] * dims[2] + g[:, 1] * dims[2] + g[:, 2]
    return ok & np.isin(key, occ)


def _keep(G, keep):
    return {k: (v[keep] if hasattr(v, "shape") and len(v) == len(keep) else v) for k, v in G.items()}


NEAR_CELL = 0.01     # voxel size for the floater cull, as a share of the scene radius
NEAR_DILATE = 1      # voxels of slack around each solved point
DROP_PX = 60         # outside/clean views: drop splats wider than this on screen (lens-hugging blobs)
NEAR_FRAC = 0.02     # ... or closer to the camera than this share of the scene radius

# Same cull the build-up uses for the finished splat. A looser floor (0.035) and a larger
# size cap (0.12) filled holes but read as a blurry, noisy cloud from far away.
OUTSIDE_OPACITY = 0.1
OUTSIDE_MAX_SIZE = 0.03


def _prepare_outside(G, radius, min_opacity=OUTSIDE_OPACITY, max_size=OUTSIDE_MAX_SIZE, opacity_pow=1.0, scale_floor=0.0, points=None):
    """Far-view splat, culled like the finished frame of the build-up animation.

    Mid-opacity and oversized gaussians are dropped so a distant view stays sharp against black,
    the same look as ``buildup``'s end state. Opacity and size are otherwise left unchanged
    unless the caller asks for a boost.
    """
    out = _cull(G, min_opacity, max_size, radius)
    if points is not None:                                # floaters and sky far from any solved point
        out = _keep(out, near_points(out["xyz"], points, NEAR_CELL * radius, NEAR_DILATE))
    out = dict(out)
    if float(opacity_pow) != 1.0:
        out["op"] = np.clip(np.asarray(out["op"], np.float32) ** float(opacity_pow), 0, 0.99)
    if scale_floor:
        cov = np.array(out["cov"], dtype=np.float32, copy=True)
        sf = float(scale_floor * radius) ** 2
        cov[:, 0, 0] += sf
        cov[:, 1, 1] += sf
        cov[:, 2, 2] += sf
        out["cov"] = cov
    return out


def _lens_cut(G, pos, direction, f, radius):
    """Drop splats that would cover more than DROP_PX on screen or sit right at the lens (blurry floaters)."""
    z = (np.asarray(G["xyz"]) - pos) @ direction
    return _keep(G, (z > NEAR_FRAC * radius) & (f * sizes(G) / np.maximum(z, 1e-6) < DROP_PX))


def _draw(G, pos, direction, hfov, up, W, H, bg=None, norm=False, lens_cut=None):
    R, t = _look_at(pos, direction, up)
    f = W / 2 / np.tan(np.radians(hfov) / 2)
    cut = dict(near=NEAR_FRAC * lens_cut, max_px=DROP_PX) if lens_cut else {}   # lens_cut = scene radius (same rule as _lens_cut)
    rgb, _, acc = sp.render(G, R, t, f, W / 2, H / 2, H, W, 0.0, 300.0, **cut)
    if norm:                                   # thinned (culled) surfaces at full brightness instead of fading to black
        rgb = rgb / np.maximum(acc, 0.3)[..., None] * np.minimum(1.0, acc / 0.08)[..., None]
    if bg is not None:
        rgb = rgb + (1.0 - acc[..., None]) * np.asarray(bg, np.float32)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def showcase(splat_file, rec, out_dir, n_frames=1086, width=None, height=None, name="showcase", fps=DEFAULT_FPS, progress=None,
             res="720p", crf=DEFAULT_CRF, target_mb=None, bitrate=None, caption=None):
    """Fly-through video of a splat. ``rec`` = the camera solution. Writes ``<name>.mp4`` and ``<name>.gif``."""
    C, up, P = scene_from_rec(rec)
    poses = showcase_poses(C, up, P, n_frames)
    W, H = frame_size(res, width, height)
    G = sp.load(splat_file)
    inside = _cull(G, 0.03)
    outside = _prepare_outside(G, poses["radius"], points=P)
    clean = _keep(inside, near_points(inside["xyz"], P, NEAR_CELL * poses["radius"], NEAR_DILATE))   # inside, minus floaters
    names = list(poses["phase"])
    # first and last index of a phase, for smooth mesh-like-to-splat blends
    first = {ph: names.index(ph) for ph in dict.fromkeys(names)}
    last = {ph: len(names) - 1 - names[::-1].index(ph) for ph in first}
    def frames():
        for i, (p, d, h, ph) in enumerate(zip(poses["pos"], poses["dirs"], poses["hfov"], poses["phase"])):
            cut = poses["radius"]
            if ph in ("establish", "fly_in", "orbit2"):
                fr = _draw(outside, p, d, h, up, W, H, lens_cut=cut)
            elif ph == "join":     # outside -> floater-free splat through the in-between views -> full splat (sky) at the path
                u = _ease((i - first[ph]) / max(1, last[ph] - first[ph]))
                if u < 0.35:
                    a, b, w = outside, clean, _ease(u / 0.35)
                else:
                    a, b, w = clean, inside, _ease((u - 0.7) / 0.3)
                fr = _blend(lambda: _draw(a, p, d, h, up, W, H, lens_cut=cut),
                            lambda: _draw(b, p, d, h, up, W, H, lens_cut=None if b is inside else cut), w)
            elif ph == "pullback":
                u = _ease((i - first[ph]) / max(1, last[ph] - first[ph]))
                fr = _blend(lambda: _draw(inside, p, d, h, up, W, H), lambda: _draw(outside, p, d, h, up, W, H, lens_cut=cut), u)
            else:
                fr = _draw(inside, p, d, h, up, W, H)
            if progress:
                progress("drawing fly-through", (i + 1) / len(poses["pos"]))
            yield fr
    return save_video(frames(), out_dir, name, fps, crf=crf, target_mb=target_mb, bitrate=bitrate, caption=caption,
                      n_frames=len(poses["pos"]))


def _blend(draw_a, draw_b, w):
    """Cross-fade of two pictures; a picture with no weight is not drawn."""
    if w <= 0:
        return draw_a()
    if w >= 1:
        return draw_b()
    return (draw_a() * (1 - w) + draw_b() * w).astype(np.uint8)


# ---------- the build-up ----------
def godseye_poses(points, path, up, n, hfov=55.0, elev=75.0, turns=0.125, focus_pct=None, dist_mult=1.7):
    """A short, near-overhead sweep of the whole model (default 45 degrees), eased only at the very ends.
    ``focus_pct``: frame only the points nearest the camera path (that percentile), so far or tall background
    does not push the model into a corner."""
    up = _unit(np.asarray(up, float))
    points, path = np.asarray(points, float), np.asarray(path, float)
    if focus_pct:
        dn = np.min(np.linalg.norm(points[:, None, :] - path[None, ::max(1, len(path) // 40)], axis=2), 1)
        points = points[dn <= np.percentile(dn, focus_pct)]
    c, e1, e2, R = _orbit_frame(points, path, up)
    D = dist_mult * 1.9 * R / np.tan(np.radians(hfov) / 2) / 2.2
    u = np.linspace(0, 1, n)
    sp_ = np.cumsum(np.minimum(1, np.minimum(u, 1 - u) * 15) * 0.6 + 0.4)
    az = 2 * np.pi * turns * (sp_ - sp_[0]) / (sp_[-1] - sp_[0]) + 0.3
    el = np.radians(elev) + np.radians(2) * np.sin(2 * np.pi * u)
    pos = c + D * (np.cos(el)[:, None] * (np.cos(az)[:, None] * e1 + np.sin(az)[:, None] * e2) + np.sin(el)[:, None] * up)
    return dict(pos=pos, dirs=_unit(c - pos), hfov=np.full(n, hfov), up=up, centre=c, radius=R)


def reveal_data(rec, min_track=3):
    """Per capture moment: its cameras. Per point: the first moment that saw it."""
    keys = sorted({_moment(im.name) for im in rec.images.values()})
    k_of = {k: i for i, k in enumerate(keys)}
    moment = {i: k_of[_moment(im.name)] for i, im in rec.images.items()}
    cams = [[] for _ in keys]
    for i, im in rec.images.items():
        cams[moment[i]].append((im.projection_center(), im.cam_from_world().rotation.matrix().T, rec.cameras[im.camera_id]))
    xyz, rgb, first = [], [], []
    for p in rec.points3D.values():
        if p.track.length() >= min_track:
            xyz.append(p.xyz); rgb.append(p.color); first.append(min(moment[e.image_id] for e in p.track.elements))
    return cams, np.array(xyz), np.array(rgb, np.uint8), np.array(first)


def _sparse_frame(R, t, f, W, H, xyz, rgb, first, cams, now, frustum):
    """Points and camera frames of every moment up to ``now`` (-1 = none)."""
    import cv2
    img = np.zeros((H, W, 3), np.uint8)
    sel = first <= now
    if sel.any():
        pc = xyz[sel] @ R.T + t
        ok = pc[:, 2] > 1e-6
        z = pc[ok, 2]
        u = (f * pc[ok, 0] / z + W / 2).astype(int)
        v = (f * pc[ok, 1] / z + H / 2).astype(int)
        col = np.clip(rgb[sel][ok].astype(float) * 1.15 + 20, 0, 255).astype(np.uint8)
        ins = (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        o = np.argsort(-z[ins])
        u, v, col = u[ins][o], v[ins][o], col[ins][o]
        for dx in (0, 1):
            for dy in (0, 1):
                img[v + dy, u + dx] = col
    for m in range(min(now, len(cams) - 1) + 1):
        newest = now - m < 1
        color, L = ((255, 210, 60), 4 * frustum) if newest else ((110, 130, 170), frustum)
        for C, Rc, cam in cams[m]:
            fl = cam.focal_length
            corners = [np.array([sx * cam.width / 2 / fl, sy * cam.height / 2 / fl, 1.0]) * L for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            pc = np.array([C] + [C + Rc @ q for q in corners]) @ R.T + t
            if (pc[:, 2] < 1e-6).any():
                continue
            px = [(int(f * q[0] / q[2] + W / 2), int(f * q[1] / q[2] + H / 2)) for q in pc]
            for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
                cv2.line(img, px[a], px[b], color, 1, cv2.LINE_AA)
    return img


def buildup(rec, checkpoints, out_dir, n_sparse=120, n_splat=150, hold=10, width=None, height=None, name="buildup",
            fps=15, progress=None, res="720p", crf=DEFAULT_CRF, target_mb=None, bitrate=None, caption=None):
    """Build-up video. ``rec`` = the camera solution, ``checkpoints`` = splat files from early to finished
    (the last one is the finished splat). Writes ``<name>.mp4`` and ``<name>.gif``."""
    W, H = frame_size(res, width, height)
    frames, _ = _buildup_frames(rec, checkpoints, n_sparse, n_splat, hold, W, H, progress)
    return save_video(frames, out_dir, name, fps, crf=crf, target_mb=target_mb, bitrate=bitrate, caption=caption)


def _buildup_frames(rec, checkpoints, n_sparse, n_splat, hold, W, H, progress=None):
    """Frames of the build-up and its camera plan (``poses`` plus ``xyz`` and ``up``)."""
    cams, xyz, rgb, first = reveal_data(rec)
    C, up, _ = scene_from_rec(rec)
    n = n_sparse + n_splat + hold
    poses = godseye_poses(xyz, C, up, n, focus_pct=75, dist_mult=1.4)
    frustum = 0.003 * poses["radius"]
    f_of = lambda i: W / 2 / np.tan(np.radians(poses["hfov"][i]) / 2)
    M = len(cams)

    def sparse(i, now):
        R, t = _look_at(poses["pos"][i], poses["dirs"][i], up)
        return _sparse_frame(R, t, f_of(i), W, H, xyz, rgb, first, cams, now, frustum)

    say = (lambda text, f: progress(text, f)) if progress else (lambda *a: None)
    frames = [None] * n
    for i in range(n_sparse):                                  # part 1: cameras and points appear in capture order
        frames[i] = sparse(i, int(np.floor(_ease(i / max(1, n_sparse - 1) * 1.04) * (M - 1) + 1e-6)))
        say("drawing build-up", 0.3 * (i + 1) / n_sparse)
    K = len(checkpoints)                                       # part 2: sparse -> checkpoint 1 -> ... -> finished splat
    plan = []
    for j in range(n_splat + hold):
        x = min(j / max(1, n_splat - 1), 1.0) * K
        a = min(int(np.floor(x)), K)
        if a >= K:
            plan.append((n_sparse + j, K, K, 0.0))
        else:
            plan.append((n_sparse + j, a, a + 1, float(_ease((x - a - 0.55) / 0.45))))
    need = {}
    for i, a, b, w in plan:
        for k in ({a, b} if w > 0 else {a}):
            need.setdefault(k, set()).add(i)
    made = {(0, i): sparse(i, M + 1) for i in need.get(0, [])}
    for k in range(1, K + 1):                                  # one checkpoint in memory at a time
        if k in need:
            G = _prepare_outside(sp.load(checkpoints[k - 1]), poses["radius"], points=xyz)
            for i in sorted(need[k]):
                made[(k, i)] = _draw(G, poses["pos"][i], poses["dirs"][i], poses["hfov"][i], up, W, H, norm=True)
            del G
        say("drawing build-up", 0.3 + 0.7 * k / K)
    for i, a, b, w in plan:
        frames[i] = made[(a, i)] if w <= 0 else ((1 - w) * made[(a, i)] + w * made[(b, i)]).astype(np.uint8)
    return frames, dict(poses, xyz=xyz, up=up)


# ---------- one combined video ----------
COMBINED = dict(sparse=240, splat=150, hold=20, fly=135, track=240, out=90, orbit=240)   # 1115 frames, about 37 s at 30 fps


def _camera_track(rec, n, video360, frame_aspect=None):
    """Positions, view directions and field of view along the capture, resampled to ``n`` even steps."""
    C, up, P = scene_from_rec(rec)
    if video360:                       # a 360 camera looks everywhere: look ahead along the path
        sp_ = showcase_poses(C, up, P, n_frames=n + 14, split=(2, 2, 2, 2, n, 2, 2, 2), yaw_amp=0.0, pitch_amp=0.0)
        ix = [i for i, ph in enumerate(sp_["phase"]) if ph == "path"]
        return [(sp_["pos"][i], sp_["dirs"][i], float(sp_["hfov"][i])) for i in ix]
    ims = sorted(rec.images.values(), key=lambda im: im.name)
    Pc = np.array([im.projection_center() for im in ims])
    Fz = _unit(np.array([im.cam_from_world().rotation.matrix().T @ np.array([0.0, 0.0, 1.0]) for im in ims]))
    cam = rec.cameras[ims[0].camera_id]
    hf = float(np.degrees(2 * np.arctan(cam.width / 2 / float(cam.focal_length_x))))
    if frame_aspect:                   # same height of view as the capture, in the wider output frame
        vf = 2 * np.arctan(cam.height / 2 / float(cam.focal_length_x))
        hf = float(np.degrees(2 * np.arctan(np.tan(vf / 2) * frame_aspect)))
    u, ix = np.linspace(0, len(ims) - 1, n), np.arange(len(ims))
    Ps, Fs = _smooth(Pc, 1.5), _smooth(Fz, 1.5)
    pos = np.stack([np.interp(u, ix, Ps[:, j]) for j in range(3)], 1)
    dirs = _unit(np.stack([np.interp(u, ix, Fs[:, j]) for j in range(3)], 1))
    return [(pos[i], dirs[i], hf) for i in range(n)]


def _fly(pa, pb, n):
    """Smooth flight between two poses: a curve that leaves and arrives along each view direction."""
    (p0, d0, h0), (p1, d1, h1) = pa, pb
    L = float(np.linalg.norm(p1 - p0))
    curve = _hermite(p0, d0 * L * 0.8, p1, d1 * L * 0.8, 400)
    u = _ease(np.linspace(0, 1, n))
    idx = u * 399
    i0 = np.floor(idx).astype(int).clip(0, 398)
    w = (idx - i0)[:, None]
    pos = curve[i0] * (1 - w) + curve[i0 + 1] * w
    dirs = _slerp(np.broadcast_to(d0, (n, 3)), np.broadcast_to(d1, (n, 3)), u[:, None])
    return [(pos[i], dirs[i], h0 + (h1 - h0) * u[i]) for i in range(n)]


def combined(rec, checkpoints, out_dir, video360=False, n_frames=None, width=None, height=None, name="combined", fps=DEFAULT_FPS,
             progress=None, res="720p", crf=DEFAULT_CRF, target_mb=None, bitrate=None, caption=None):
    """One video: the build-up, a flight to the first camera, the whole camera track, a flight out, then one orbit.
    ``checkpoints`` = splat files from early to finished. Always a wide frame (16:9 by default); for upright phone footage the
    camera-track part dims everything outside the phone's own narrow view.
    ``n_frames`` scales every part (default about 1115 frames, 37 s at 30 fps)."""
    k = (n_frames / sum(COMBINED.values())) if n_frames else 1.0
    N = {key: max(2, int(round(v * k))) for key, v in COMBINED.items()}
    W, H = frame_size(res, width, height)
    cam0 = next(iter(rec.cameras.values()))
    cam_aspect = cam0.width / cam0.height
    phone = (not video360) and cam_aspect < 0.9 * W / H     # upright phone footage: only the camera-track part shows its narrow frame
    say = (lambda text, f: progress(text, f)) if progress else (lambda *a: None)
    frames_b, bp = _buildup_frames(rec, checkpoints, N["sparse"], N["splat"], N["hold"], W, H,
                                   lambda text, f: say("drawing build-up", 0.35 * f))
    up, cc, Rb = bp["up"], bp["centre"], float(bp["radius"])
    C, _, P = scene_from_rec(rec)
    R0 = float(_orbit_frame(P, C, up)[3])
    G = sp.load(checkpoints[-1])
    full = _cull(G, 0.03)
    clean = _keep(full, near_points(full["xyz"], P, NEAR_CELL * R0, NEAR_DILATE))        # floaters out
    outside = _prepare_outside(G, Rb, points=bp["xyz"])                                     # the build-up's last look
    del G
    pose_b = (bp["pos"][-1], bp["dirs"][-1], float(bp["hfov"][-1]))
    track = _camera_track(rec, N["track"], video360, W / H if phone else None)
    fly = _fly(pose_b, track[0], N["fly"])
    e1 = _unit(np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0]))
    e2 = np.cross(up, e1)
    rb = bp["pos"][-1] - cc
    D, el = 1.3 * float(np.linalg.norm(rb)), np.radians(62.0)
    az_b = float(np.arctan2(rb @ e2, rb @ e1))
    orb_pos = lambda a: cc + D * (np.cos(el) * (np.cos(a) * e1 + np.sin(a) * e2) + np.sin(el) * up)
    hfo = float(bp["hfov"][-1])
    orbit = [(orb_pos(az_b + 2 * np.pi * i / N["orbit"]), _unit(cc - orb_pos(az_b + 2 * np.pi * i / N["orbit"])), hfo)
             for i in range(N["orbit"])]
    p_end, d_end, h_end = track[-1]
    L = float(np.linalg.norm(orbit[0][0] - p_end))
    curve = _hermite(p_end, -d_end * L * 0.7, orbit[0][0], _unit(np.cross(up, orbit[0][0] - cc)) * L * 0.5, 400)
    uu = _ease(np.linspace(0, 1, N["out"]))
    ii = uu * 399
    i0 = np.floor(ii).astype(int).clip(0, 398)
    ww = (ii - i0)[:, None]
    opos = curve[i0] * (1 - ww) + curve[i0 + 1] * ww
    odir = _slerp(np.broadcast_to(d_end, (N["out"], 3)), _unit(cc - opos),
                  _ease(np.clip((np.linspace(0, 1, N["out"]) - 0.05) / 0.75, 0, 1))[:, None])
    out_ = [(opos[i], odir[i], h_end + (hfo - h_end) * uu[i]) for i in range(N["out"])]

    def draw(G_, pose, norm, cut):
        p, d, h = pose
        return _draw(G_, p, d, h, up, W, H, norm=norm, lens_cut=R0 if cut else None).astype(np.float32)

    def phone_window(fr, s):
        """The area the phone saw stays bright; the rest of the wide frame is dimmed (``s`` 0 to 1) and the phone's edge is drawn."""
        if not phone or s <= 0:
            return fr
        w = int(round(H * cam_aspect)); x0 = (W - w) // 2
        out = fr * (1 - 0.7 * s)
        out[:, x0:x0 + w] = fr[:, x0:x0 + w]
        edge = max(2, H // 240)
        for x in (x0, x0 + w - edge):
            out[:, x:x + edge] = (1 - s) * fr[:, x:x + edge] + s * 255.0
        return out

    def mix(a, b, w):
        return a if w <= 0 else b if w >= 1 else (1 - w) * a + w * b

    plan = [("fly", i, q) for i, q in enumerate(fly)] + [("track", i, q) for i, q in enumerate(track)] + \
           [("out", i, q) for i, q in enumerate(out_)] + [("orbit", i, q) for i, q in enumerate(orbit)]

    def frames():
        yield from frames_b
        for n_, (kind, i, pose) in enumerate(plan):
            if kind == "fly":                               # build-up look -> floater-free splat -> full splat at the camera
                s = (i + 1) / len(fly)
                if s < 0.45:
                    fr = draw(outside, pose, True, True)
                elif s < 0.8:
                    fr = mix(draw(outside, pose, True, True), draw(clean, pose, True, True), float(_ease((s - 0.45) / 0.35)))
                else:
                    fr = mix(draw(clean, pose, True, True), draw(full, pose, False, False), float(_ease((s - 0.8) / 0.2)))
                fr = phone_window(fr, float(_ease(max(0.0, (s - 0.6) / 0.4))))
            elif kind == "track":
                fr = phone_window(draw(full, pose, False, False), 1.0)
            elif kind == "out":
                s = (i + 1) / len(out_)
                w = float(_ease(min(1.0, s / 0.7)))
                fr = mix(draw(full, pose, False, s > 0.1), draw(clean, pose, True, True), w) if w > 1e-3 else draw(full, pose, False, False)
                fr = phone_window(fr, float(1 - _ease(min(1.0, s / 0.35))))
            else:
                fr = draw(clean, pose, True, True)
            say("drawing the flight", 0.35 + 0.65 * (n_ + 1) / len(plan))
            yield np.clip(fr, 0, 255).astype(np.uint8)
    return save_video(frames(), out_dir, name, fps, crf=crf, target_mb=target_mb, bitrate=bitrate, caption=caption,
                      n_frames=len(frames_b) + len(plan))


def turntable(rec, splat_file, out_dir, n_frames=150, width=None, height=None, name="turntable", fps=DEFAULT_FPS,
              res="720p", crf=DEFAULT_CRF, target_mb=None, bitrate=None, caption=None, progress=None, distance=1.0, hfov=50.0, elev=55.0):
    """One slow turn around the finished model, seen from above at an angle, with the model centred in the frame.
    Loops cleanly: the last frame is one step before the first. ``distance`` > 1 moves the camera back."""
    W, H = frame_size(res, width, height)
    C, up, P = scene_from_rec(rec)
    R0 = float(_orbit_frame(P, C, up)[3])
    G = sp.load(splat_file)
    full = _cull(G, 0.03)
    clean = _keep(full, near_points(full["xyz"], P, NEAR_CELL * R0, NEAR_DILATE))
    del G
    e1 = _unit(np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0]))
    e2 = np.cross(up, e1)
    xyz = clean["xyz"]
    cc = np.median(xyz, axis=0)
    rel = xyz - cc
    R = float(np.percentile(np.hypot(rel @ e1, rel @ e2), 92))
    D = distance * 0.95 * R / np.tan(np.arctan(np.tan(np.radians(hfov) / 2) * H / W))      # the model fills the frame's height
    el = np.radians(elev)
    say = (lambda text, f: progress(text, f)) if progress else (lambda *a: None)

    def frames():
        for i in range(n_frames):
            a = 2 * np.pi * i / n_frames
            pos = cc + D * (np.cos(el) * (np.cos(a) * e1 + np.sin(a) * e2) + np.sin(el) * up)
            say("drawing the turn", (i + 1) / n_frames)
            yield _draw(clean, pos, _unit(cc - pos), hfov, up, W, H, norm=True, lens_cut=R0)
    return save_video(frames(), out_dir, name, fps, crf=crf, target_mb=target_mb, bitrate=bitrate, caption=caption, n_frames=n_frames)


# ---------- saving ----------
def _caption_font(H):
    from PIL import ImageFont
    size = max(12, int(H * 0.045))
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _caption(fr, i, text, fps, font, seconds=2.5):
    """Frame ``i`` with the caption drawn on it (only in the first ``seconds``, fading out at the end)."""
    from PIL import Image, ImageDraw
    n_on = max(1, int(round(seconds * fps)))
    if not text or i >= n_on:
        return fr
    H, W = fr.shape[:2]
    fade_from = int(n_on * 0.7)
    alpha = 1.0 if i <= fade_from else max(0.0, 1.0 - (i - fade_from) / max(1, n_on - fade_from))
    im = Image.fromarray(fr).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    box = d.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    x, y = (W - tw) // 2, H - th - max(8, H // 28)
    fill = (255, 255, 255, int(255 * alpha))
    shadow = (0, 0, 0, int(180 * alpha))
    for dx, dy in ((1, 1), (1, 0), (0, 1), (-1, 1)):
        d.text((x + dx, y + dy), text, font=font, fill=shadow)
    d.text((x, y), text, font=font, fill=fill)
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def buildup_points(points, out_dir, n_frames=180, hold=12, width=None, height=None, name="buildup", fps=15,
                   progress=None, res="720p", crf=DEFAULT_CRF, target_mb=None, bitrate=None, caption=None, max_points=300_000):
    """Build-up video for one-view projects (photo, panorama, 360 photo): the viewer, then its depth points from near to
    far (a sparse first pass), then the rest fill in, seen from the same god's-eye sweep as ``buildup``.
    ``points`` = a points.ply in viewer coordinates (y up, viewer at the origin looking down -z)."""
    import trimesh
    from types import SimpleNamespace
    pc = trimesh.load(str(points))
    xyz = np.asarray(pc.vertices, float); rgb = np.asarray(pc.colors)[:, :3].astype(np.uint8)
    if len(xyz) > max_points:
        keep = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    up = np.array([0.0, 1.0, 0.0])
    W, H = frame_size(res, width, height)
    n = n_frames + hold
    dist = np.linalg.norm(xyz, axis=1)
    frame_pts = np.vstack([xyz[dist <= np.percentile(dist, 70)], np.zeros((1, 3))])   # depth is heavy-tailed: frame the near 70%
    poses = godseye_poses(frame_pts, np.zeros((2, 3)), up, n)
    rank = np.argsort(np.argsort(dist)) / max(1, len(dist) - 1)               # 0 = nearest, 1 = farthest
    first_pass = np.random.default_rng(1).random(len(xyz)) < 0.2
    M1, M2 = 100, 60                                                           # moments: sparse sweep, then fill-in
    first = np.where(first_pass, np.floor(rank * (M1 - 1)), M1 + np.floor(rank * (M2 - 1))).astype(int)
    cam = SimpleNamespace(focal_length=1.0, width=1.2, height=0.9)
    viewer = [[(np.zeros(3), np.diag([1.0, -1.0, -1.0]), cam)]]                # camera looking down -z, image y down
    frustum = 0.05 * poses["radius"]
    f_of = lambda i: W / 2 / np.tan(np.radians(poses["hfov"][i]) / 2)
    frames = []
    for i in range(n):
        now = int(round(_ease(min(i / max(1, n_frames - 1), 1.0)) * (M1 + M2)))
        R, t = _look_at(poses["pos"][i], poses["dirs"][i], up)
        frames.append(_sparse_frame(R, t, f_of(i), W, H, xyz, rgb, first, viewer, now if now < M1 + M2 else M1 + M2 + 1, frustum))
        if progress:
            progress("drawing build-up", (i + 1) / n)
    return save_video(frames, out_dir, name, fps, crf=crf, target_mb=target_mb, bitrate=bitrate, caption=caption)

def save_video(frames, out_dir, name, fps=15, max_gif_mb=7.5, crf=DEFAULT_CRF, target_mb=None, bitrate=None, caption=None,
               n_frames=None):
    """Write ``<name>.mp4`` (H.264 when ffmpeg is installed, yuv420p, +faststart) and a small ``<name>.gif``.
    ``frames`` can be a list or a generator (then give ``n_frames`` when using ``target_mb``): each frame goes to
    the encoder as soon as it exists."""
    from PIL import Image
    total = len(frames) if hasattr(frames, "__len__") else (n_frames or 1)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mp4, gif = out / f"{name}.mp4", out / f"{name}.gif"
    it = iter(frames)
    fr = np.ascontiguousarray(next(it), dtype=np.uint8)
    H, W = fr.shape[:2]
    font = _caption_font(H) if caption else None
    n = 0
    if shutil.which("ffmpeg"):
        # nothing is kept in memory: the GIF is made from the MP4
        p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                              *h264_args(fps, total, crf, target_mb, bitrate), str(mp4)], stdin=subprocess.PIPE)
        while fr is not None:
            p.stdin.write(np.ascontiguousarray(_caption(fr, n, caption, fps, font), dtype=np.uint8).tobytes())
            n += 1
            fr = next(it, None)
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed to write " + str(mp4))
        for every, colors in ((1, 128), (1, 64), (2, 96), (2, 64), (3, 64)):
            vf = (f"fps={fps}/{every},scale='min(854,iw)':-2:flags=bilinear,split[a][b];"
                  f"[a]palettegen=max_colors={colors}[p];[b][p]paletteuse")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp4), "-vf", vf, "-loop", "0", str(gif)], check=True)
            if gif.stat().st_size < max_gif_mb * 1e6:
                break
        return dict(mp4=str(mp4), gif=str(gif), frames=n)
    import cv2
    kept = []
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    while fr is not None:
        fr = np.ascontiguousarray(_caption(fr, n, caption, fps, font), dtype=np.uint8)
        vw.write(fr[:, :, ::-1])
        kept.append(fr)
        n += 1
        fr = next(it, None)
    vw.release()

    def gif_im(fr):
        im = Image.fromarray(fr)
        if im.width > 854:
            im = im.resize((854, max(1, int(im.height * 854 / im.width))), Image.BILINEAR)
        return im
    for every, colors in ((1, 128), (1, 64), (2, 96), (2, 64), (3, 64)):
        ims = [gif_im(fr).convert("P", palette=Image.ADAPTIVE, colors=colors) for fr in kept[::every]]
        ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / fps) * every, loop=0)
        if gif.stat().st_size < max_gif_mb * 1e6:
            break
    return dict(mp4=str(mp4), gif=str(gif), frames=n)
