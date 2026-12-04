# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Saving point clouds and meshes, and preparing models for 3D printing (relief, tiny planet,
solid, flat base, STL/3MF)."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import cv2


def save_points(path, P, rgb, every=1):
    """Colored point cloud as PLY. ``P`` Nx3 or HxWx3, ``rgb`` uint8 with the same shape. Returns the number of points written."""
    return write_points_ply(path, np.asarray(P).reshape(-1, 3)[::every], np.asarray(rgb).reshape(-1, 3)[::every])


def write_points_ply(path, P, rgb=None):
    """Point cloud as a binary PLY with float xyz and 8-bit colors: the plain layout Blender and most apps open."""
    P = np.asarray(P, np.float32).reshape(-1, 3)
    ok = np.isfinite(P).all(1)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("red", "u1"), ("green", "u1"), ("blue", "u1")] if rgb is not None else [])
    a = np.zeros(int(ok.sum()), fields)
    a["x"], a["y"], a["z"] = P[ok].T
    if rgb is not None:
        C = np.asarray(rgb, np.uint8).reshape(-1, 3)[ok]
        a["red"], a["green"], a["blue"] = C.T
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(a)}"]
    head += [f"property float {k}" for k in "xyz"] + ([f"property uchar {k}" for k in ("red", "green", "blue")] if rgb is not None else [])
    with open(path, "wb") as f:
        f.write(("\n".join(head + ["end_header"]) + "\n").encode())
        f.write(a.tobytes())
    return len(a)


def to_trimesh(V, F, C=None):
    import trimesh
    vc = None if C is None else np.c_[C, np.full(len(C), 255)].astype(np.uint8)
    return trimesh.Trimesh(V, F, vertex_colors=vc, process=False)


def save_mesh(tm, folder, name="mesh", formats=("ply", "glb")):
    """Write a trimesh to each format; returns the paths."""
    out = {}
    for f in formats:
        p = Path(folder) / f"{name}.{f}"
        tm.export(p)
        out[f] = str(p)
    return out


# ---------- relief (bas-relief plaque from a depth map) ----------
def relief_height(depth, clip=(2, 98), gamma=0.7, flatten=True, log=False):
    """Depth -> height 0..1 (near = high). ``flatten`` removes a tilted background plane,
    ``log`` compresses big depth ranges (landscapes)."""
    d = np.log(np.maximum(depth, 1e-6)) if log else depth.astype(np.float32)
    d = cv2.bilateralFilter(d.astype(np.float32), 9, float(np.ptp(d)) * 0.05, 5)
    if flatten:
        h, w = d.shape
        yy, xx = np.mgrid[:h, :w]
        A = np.c_[np.ones(d.size), xx.ravel() / w, yy.ravel() / h]
        b = d.ravel()
        use = np.ones(d.size, bool)
        for _ in range(4):                       # trimmed fit so the subject doesn't pull the plane
            coef = np.linalg.lstsq(A[use], b[use], rcond=None)[0]
            res = np.abs(b - A @ coef)
            use = res <= np.percentile(res, 50)
        d = (b - A @ coef).reshape(h, w) + float(coef[0])
    lo, hi = np.percentile(d, clip)
    return np.clip((hi - d) / max(hi - lo, 1e-9), 0, 1) ** gamma


def relief_solid(t, width_mm=100.0, relief_mm=10.0, base_mm=3.0):
    """Closed solid: height-field top, flat bottom, side walls (watertight by construction)."""
    h, w = t.shape
    px = width_mm / (w - 1)
    X, Y = np.meshgrid(np.arange(w) * px, (h - 1 - np.arange(h)) * px)
    top = np.stack([X, Y, base_mm + t * relief_mm], -1).reshape(-1, 3)
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = [np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)]
    ring = np.concatenate([idx[0, :-1], idx[:-1, -1], idx[-1, :0:-1], idx[:0:-1, 0]])
    bot = top[ring].copy()
    bot[:, 2] = 0
    n, nr = len(top), len(ring)
    V = np.concatenate([top, bot, [[width_mm / 2, (h - 1) * px / 2, 0]]])
    bi = n + np.arange(nr)
    nxt = np.roll(np.arange(nr), -1)
    F += [np.stack([ring, bi[nxt], bi], -1), np.stack([ring, ring[nxt], bi[nxt]], -1),
          np.stack([np.full(nr, n + nr), bi, bi[nxt]], -1)]
    return V.astype(np.float64), np.concatenate(F)


def relief_surface(t, width_mm=100.0, relief_mm=10.0):
    """Only the top surface of the relief (an open mesh, for 'solidify off')."""
    h, w = t.shape
    px = width_mm / (w - 1)
    X, Y = np.meshgrid(np.arange(w) * px, (h - 1 - np.arange(h)) * px)
    V = np.stack([X, Y, t * relief_mm], -1).reshape(-1, 3)
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    return V, np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])


def tiny_planet(rgb, distance, sky=None, size=400, theta_max_deg=115.0):
    """Stereographic 'little planet' view of a 360 photo looking down from the sky.
    Returns (color image, height 0..1 for a relief)."""
    from .geometry import Pano
    H, W = distance.shape
    pano = Pano("equi", W, H)
    rho_max = np.tan(np.radians(theta_max_deg) / 2)
    x, y = np.meshgrid(np.linspace(-1, 1, size), np.linspace(1, -1, size))
    th = 2 * np.arctan(np.hypot(x, y) * rho_max)
    az = np.arctan2(x, y)
    d = np.stack([np.sin(th) * np.sin(az), -np.cos(th), np.sin(th) * np.cos(az)], -1).astype(np.float32)
    u, v = [a.astype(np.float32) for a in pano.to_pix(d)]
    col = cv2.remap(cv2.resize(rgb, (W, H)), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    R = cv2.remap(distance.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    good = np.ones_like(distance, bool) if sky is None else ~sky
    cap = float(np.percentile(distance[good], 99))
    lo = float(np.percentile(distance[good], 1))
    t = np.clip((np.log(cap) - np.log(np.minimum(R, cap))) / (np.log(cap) - np.log(lo)), 0, 1) ** 0.6
    t = cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.2)
    if sky is not None:
        t[cv2.remap(sky.astype(np.float32), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) > 0.5] = 0
    disk = np.hypot(x, y) <= 1
    t[~disk] = 0
    return col, t


# ---------- printing ----------
def repair(V, F, target_faces=200_000):
    """PyMeshLab clean-up: duplicates, non-manifold edges, consistent outward faces, decimation."""
    import pymeshlab
    import trimesh
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.ascontiguousarray(V, np.float64), np.ascontiguousarray(F, np.int32)))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_re_orient_faces_coherently()
    if ms.current_mesh().face_number() > target_faces:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=target_faces, preserveboundary=True,
                                                    preservetopology=True, planarquadric=True)
    m = ms.current_mesh()
    V2, F2 = m.vertex_matrix(), m.face_matrix()
    tm = trimesh.Trimesh(V2, F2, process=False)
    if tm.is_watertight and tm.volume < 0:
        tm = trimesh.Trimesh(V2, F2[:, ::-1], process=False)
    return tm


def solidify(tm, depth=None, cells=128, thicken=2):
    """Make a closed, printable solid that keeps the visible model.

    The mesh is voxelized, enclosed pockets are filled, small gaps are closed,
    and a watertight surface is extracted (marching cubes). A thin open sheet is
    thickened so it can be printed. Tiny leftover pieces are dropped only when a
    much larger piece exists. ``depth`` is accepted for older callers and ignored.
    """
    import trimesh
    from scipy.ndimage import binary_dilation, binary_fill_holes, binary_propagation
    from trimesh.voxel.ops import matrix_to_marching_cubes

    if tm is None or not len(getattr(tm, "faces", [])):
        raise ValueError("No mesh to solidify.")
    pitch = float(np.max(tm.extents) / max(16, int(cells)))
    pad = max(int(thicken) + 2, 4)
    vg = tm.voxelized(pitch)
    surf = np.pad(np.asarray(vg.matrix, bool), pad)
    if not surf.any():
        raise ValueError("The mesh is too thin or sparse to turn into a printable solid.")
    T = vg.transform.copy()
    T[:3, 3] -= T[:3, :3] @ np.array([pad, pad, pad], float)
    seed = np.zeros_like(surf)
    seed[0] = seed[-1] = seed[:, 0] = seed[:, -1] = seed[:, :, 0] = seed[:, :, -1] = True
    seed &= ~surf
    exterior = binary_propagation(seed, mask=~surf)
    enclosed = (~exterior) & (~surf)
    if enclosed.sum() >= 0.25 * max(1, int(surf.sum())):
        solid = ~exterior                                    # closed or nearly closed: keep the inside
    else:
        solid = binary_dilation(surf, iterations=int(thicken))  # open sheet: thicken the surface
        solid = binary_fill_holes(solid)
    out = matrix_to_marching_cubes(solid)
    out.apply_transform(T)
    if not out.is_watertight:
        trimesh.repair.fill_holes(out)
        trimesh.repair.fix_normals(out)
    if not out.is_watertight:
        import pymeshlab
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(np.ascontiguousarray(out.vertices, np.float64),
                                   np.ascontiguousarray(out.faces, np.int32)))
        try:
            ms.meshing_close_holes(maxholesize=10_000)
        except pymeshlab.PyMeshLabException:
            pass
        m = ms.current_mesh()
        out = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=True)
        trimesh.repair.fix_normals(out)
    if not len(out.faces):
        raise ValueError("The mesh is too thin or sparse to turn into a printable solid.")
    parts = out.split(only_watertight=False)
    if len(parts) > 1:
        biggest = max(len(p.faces) for p in parts)
        keep = [p for p in parts if len(p.faces) >= max(50, 0.02 * len(out.faces), 0.1 * biggest)]
        if keep:
            out = trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]
    trimesh.repair.fix_normals(out)
    return out


def add_base(tm, thickness=3.0, margin=2.0):
    """Flat plate under the model (z up, same units as the model). Overlapping shells are
    merged by slicers, so the plate is simply added."""
    import trimesh
    lo, hi = tm.bounds
    ext = [hi[0] - lo[0] + 2 * margin, hi[1] - lo[1] + 2 * margin, thickness]
    plate = trimesh.creation.box(extents=ext)
    plate.apply_translation([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] - thickness / 2 + 0.2])
    return trimesh.util.concatenate([tm, plate])


def export_print(tm, folder, name="print", formats=("3mf",)):
    """3MF (default) and/or STL in millimeters. Returns paths and a short check report."""
    out = {f: str(Path(folder) / f"{name}.{f}") for f in formats}
    for f, p in out.items():
        tm.export(p)
    check = dict(watertight=bool(tm.is_watertight), faces=int(len(tm.faces)),
                 size_mm=np.round(tm.extents, 1).tolist(), warnings=[])
    if not tm.is_watertight:
        check["warnings"].append("Open surface: most slicers need a closed solid.")
    out["check"] = check
    return out
