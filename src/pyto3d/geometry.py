# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Camera and panorama geometry: back-projection, pinhole views cut out of panoramas, and
joining per-view depth back into one panorama depth map.

Coordinates: x right, y up, the camera looks down -z (the usual 3D-viewer convention).
"""
from __future__ import annotations
import numpy as np
import cv2


def unproject(depth, f_px):
    """Pinhole depth (HxW, distance along the view axis) -> points HxWx3."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x = (u - w / 2) / f_px * depth
    y = -(v - h / 2) / f_px * depth
    return np.stack([x, y, -depth], -1).astype(np.float32)


def grid_mesh(P, rgb, valid=None, max_jump=0.05, wrap=False):
    """Triangulate a grid of points (HxWx3). A triangle is dropped when a vertex is invalid or it
    spans a depth jump larger than ``max_jump`` (relative), which keeps object edges from
    being joined to the background. ``wrap`` closes the seam of a 360 panorama.
    Returns vertices, colors, faces, stats."""
    h, w, _ = P.shape
    idx = np.arange(h * w).reshape(h, w)
    r = np.linalg.norm(P, axis=-1).ravel()
    ok = np.ones(h * w, bool) if valid is None else valid.ravel()
    if wrap:
        right = np.roll(idx, -1, axis=1)
        a, b, c, d = idx[:-1], right[:-1], idx[1:], right[1:]
    else:
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    T = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    rt = r[T]
    keep = ok[T].all(1) & ((rt.max(1) - rt.min(1)) / np.maximum(rt.min(1), 1e-9) <= max_jump)
    T = T[keep]
    used = np.unique(T)
    remap = -np.ones(h * w, np.int64)
    remap[used] = np.arange(len(used))
    stats = dict(vertices=len(used), triangles=len(T), dropped_at_edges=int((~keep).sum()))
    return P.reshape(-1, 3)[used], rgb.reshape(-1, 3)[used], remap[T], stats


# ---------- panoramas ----------
class Pano:
    """'cyl' (cylindrical, f = focal in px) or 'equi' (equirectangular 360) panorama grid."""
    def __init__(self, kind, w, h, f=None):
        self.kind, self.w, self.h, self.f = kind, w, h, f

    def dirs(self):
        """Unit ray direction per pixel (HxWx3, x right, y up, z forward)."""
        u, v = np.meshgrid(np.arange(self.w) + 0.5, np.arange(self.h) + 0.5)
        if self.kind == "cyl":
            az = (u - self.w / 2) / self.f
            d = np.stack([np.sin(az), (self.h / 2 - v) / self.f, np.cos(az)], -1)
        else:
            az = (u / self.w - 0.5) * 2 * np.pi
            el = (0.5 - v / self.h) * np.pi
            d = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], -1)
        return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)

    def to_pix(self, d):
        az = np.arctan2(d[..., 0], d[..., 2])
        if self.kind == "cyl":
            hh = d[..., 1] / np.maximum(np.hypot(d[..., 0], d[..., 2]), 1e-9)
            return self.w / 2 + self.f * az, self.h / 2 - self.f * hh
        el = np.arcsin(np.clip(d[..., 1], -1, 1))
        return (az / (2 * np.pi) + 0.5) * self.w, (0.5 - el / np.pi) * self.h


def rot(yaw=0.0, pitch=0.0):
    """World direction = R @ view direction. Yaw turns right, pitch turns up (radians)."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Ry @ Rx


class View:
    """A pinhole camera at the panorama center (rotation R, focal f, size w x h)."""
    def __init__(self, R, f, w, h):
        self.R, self.f, self.w, self.h = R, f, w, h

    def ray_dirs(self):
        u, v = np.meshgrid(np.arange(self.w) + 0.5, np.arange(self.h) + 0.5)
        r = np.stack([(u - self.w / 2) / self.f, (self.h / 2 - v) / self.f, np.ones_like(u)], -1)
        n = np.linalg.norm(r, axis=-1)
        self.z_to_range = n.astype(np.float32)            # distance = z-depth * this
        return (r @ self.R.T / n[..., None]).astype(np.float32)

    def project(self, d):
        loc = d @ self.R
        ok = loc[..., 2] > 1e-3
        z = np.where(ok, loc[..., 2], 1)
        u = self.w / 2 + self.f * loc[..., 0] / z
        v = self.h / 2 - self.f * loc[..., 1] / z
        return u, v, ok & (u >= 0) & (u <= self.w - 1) & (v >= 0) & (v <= self.h - 1)


def sample_view(img, pano, view):
    """Cut a pinhole view out of a panorama image."""
    u, v = pano.to_pix(view.ray_dirs())
    border = cv2.BORDER_WRAP if pano.kind == "equi" else cv2.BORDER_REPLICATE
    return cv2.remap(img, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=border)


def cube_views(face_px, fov_deg=100.0):
    """Six overlapping views (front, right, back, left, up, down) covering a 360 photo."""
    f = face_px / 2 / np.tan(np.radians(fov_deg / 2))
    rs = [rot(0), rot(np.pi / 2), rot(np.pi), rot(-np.pi / 2), rot(0, -np.pi / 2), rot(0, np.pi / 2)]
    return [View(R, f, face_px, face_px) for R in rs]


def strip_views(pano, tile_h, tile_hfov_deg=48.0, overlap=0.5):
    """Overlapping views along a cylindrical panorama."""
    span = np.degrees(pano.w / pano.f)
    tw = max(14, round(2 * pano.f * np.tan(np.radians(tile_hfov_deg / 2)) / 14) * 14)
    n = max(1, int(np.ceil((span - tile_hfov_deg) / (tile_hfov_deg * (1 - overlap)))) + 1)
    centers = np.radians(np.linspace(-span / 2 + tile_hfov_deg / 2, span / 2 - tile_hfov_deg / 2, n))
    return [View(rot(yaw=a), pano.f, tw, pano.h) for a in centers]


def _to_pano(view, pano, maps, pano_dirs):
    u, v, ok = view.project(pano_dirs)
    out = [cv2.remap(m.astype(np.float32), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR) for m in maps]
    wx = np.minimum(u, view.w - 1 - u) / (view.w / 2)
    wy = np.minimum(v, view.h - 1 - v) / (view.h / 2)
    wt = np.clip(np.minimum(wx, wy), 0, 1) ** 0.5 * ok        # trust view centers more than edges
    return out, wt.astype(np.float32)


def _align(ranges, valid, n_samples=20000, seed=0):
    """One log-scale offset per view so views agree where they overlap (view 0 fixed)."""
    rng = np.random.default_rng(seed)
    n = len(ranges)
    rows, rhs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            idx = np.flatnonzero((valid[i] & valid[j]).ravel())
            if len(idx) < 500:
                continue
            idx = rng.choice(idx, min(n_samples, len(idx)), replace=False)
            dm = np.median(np.log(ranges[i].ravel()[idx]) - np.log(ranges[j].ravel()[idx]))
            row = np.zeros(n)
            row[j], row[i] = 1, -1
            rows.append(row * np.sqrt(len(idx)))
            rhs.append(dm * np.sqrt(len(idx)))
    fix = np.zeros(n)
    fix[0] = 1e3
    rows.append(fix)
    rhs.append(0.0)
    return np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]


def _overlap_error(ranges, valid, c):
    res = [np.abs(np.log(ranges[i][m]) + c[i] - np.log(ranges[j][m]) - c[j])
           for i in range(len(ranges)) for j in range(i + 1, len(ranges))
           for m in [valid[i] & valid[j]] if m.sum() >= 500]
    return float(np.median(np.concatenate(res))) if res else float("nan")


def stitch(views, pano, depths, skies=None, min_w=0.05):
    """Join per-view z-depth maps into one distance map on the panorama grid.
    Returns (distance HxW, sky mask HxW, info)."""
    dirs = pano.dirs()
    skies = skies or [None] * len(views)
    ranges, sky_w, wts, valid = [], [], [], []
    for v, z, s in zip(views, depths, skies):
        v.ray_dirs()
        (r, sk), wt = _to_pano(v, pano, [z * v.z_to_range, np.zeros_like(z) if s is None else s.astype(np.float32)], dirs)
        ranges.append(np.maximum(r, 1e-4))
        sky_w.append(sk)
        wts.append(wt)
        valid.append((wt > min_w) & (sk < 0.5))
    c = _align(ranges, valid)
    info = dict(log_scales=np.round(c, 3).tolist(),
                overlap_error_before=round(_overlap_error(ranges, valid, np.zeros_like(c)), 4),
                overlap_error_after=round(_overlap_error(ranges, valid, c), 4))
    w_use = [w * (sk < 0.5) for w, sk in zip(wts, sky_w)]
    num = sum(w * (np.log(r) + ci) for r, w, ci in zip(ranges, w_use, c))
    den = sum(w_use)
    R = np.where(den > 1e-6, np.exp(num / np.maximum(den, 1e-6)), np.nan).astype(np.float32)
    sky = sum(w * sk for w, sk in zip(wts, sky_w)) / np.maximum(sum(wts), 1e-6) >= 0.5
    hole = ~np.isfinite(R)
    if hole.any() and (~hole).any():
        from scipy.ndimage import distance_transform_edt
        R = R[tuple(distance_transform_edt(hole, return_distances=False, return_indices=True))]
    info["filled_px"] = int(hole.sum())
    return R, sky, info


def pano_points(pano, distance):
    """Panorama distance map -> points HxWx3 in viewer coordinates."""
    P = pano.dirs() * distance[..., None]
    P[..., 2] *= -1
    return P
