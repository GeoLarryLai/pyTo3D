# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Model tools: repair a mesh or point cloud, and turn a point cloud or splat into a mesh.

All steps are optional and report simple before / after numbers.
"""
from __future__ import annotations
import numpy as np


def mesh_stats(tm):
    """Faces, vertices, open edges (holes) and separate pieces of a mesh."""
    import trimesh
    if not len(tm.faces):
        return dict(faces=0, vertices=len(tm.vertices), open_edges=0, pieces=0)
    open_edges = len(trimesh.grouping.group_rows(tm.edges_sorted, require_count=1))
    labels = trimesh.graph.connected_component_labels(tm.face_adjacency, node_count=len(tm.faces))
    return dict(faces=int(len(tm.faces)), vertices=int(len(tm.vertices)), open_edges=int(open_edges),
                pieces=int(labels.max() + 1))


def drop_small_pieces(tm, min_frac=0.02):
    """Remove pieces that hold less than ``min_frac`` of the faces (floating crumbs). Keeps colors."""
    import trimesh
    if not len(tm.faces):
        return tm
    labels = trimesh.graph.connected_component_labels(tm.face_adjacency, node_count=len(tm.faces))
    count = np.bincount(labels)
    keep = count[labels] >= min_frac * len(tm.faces)
    if keep.all() or not keep.any():
        return tm
    out = tm.copy()
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    return out


def _meshlab(tm, fn):
    import pymeshlab, trimesh
    ms = pymeshlab.MeshSet()
    vc = None
    if getattr(tm.visual, "kind", None) == "vertex":
        vc = np.ascontiguousarray(np.asarray(tm.visual.vertex_colors, np.float64) / 255.0)
    ms.add_mesh(pymeshlab.Mesh(np.ascontiguousarray(tm.vertices, np.float64), np.ascontiguousarray(tm.faces, np.int32),
                               v_color_matrix=vc) if vc is not None else
                pymeshlab.Mesh(np.ascontiguousarray(tm.vertices, np.float64), np.ascontiguousarray(tm.faces, np.int32)))
    fn(ms)
    m = ms.current_mesh()
    cols = None
    if m.has_vertex_color():
        cols = (np.clip(m.vertex_color_matrix(), 0, 1) * 255).astype(np.uint8)
    return trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), vertex_colors=cols, process=False)


def repair_mesh(tm, fill_holes=False, small_pieces=False, simplify=None):
    """Optional clean-ups; ``simplify`` is the share of faces to keep (0 to 1). Returns (mesh, before, after)."""
    before = mesh_stats(tm)
    if small_pieces:
        tm = drop_small_pieces(tm)
    if fill_holes:
        def close(ms):
            ms.meshing_remove_duplicate_vertices()
            ms.meshing_close_holes(maxholesize=60)
        tm = _meshlab(tm, close)
    if simplify and 0 < simplify < 1:
        target = max(100, int(len(tm.faces) * simplify))
        tm = _meshlab(tm, lambda ms: ms.meshing_decimation_quadric_edge_collapse(
            targetfacenum=target, preservetopology=True, preserveboundary=True))
    return tm, before, mesh_stats(tm)


def floater_mask(P, k=8, sigma=2.5):
    """True for points that sit with others; False for isolated floaters (far from their neighbors)."""
    from scipy.spatial import cKDTree
    if len(P) < 50:
        return np.ones(len(P), bool)
    d = cKDTree(P).query(P, k=min(k + 1, len(P)))[0][:, 1:].mean(1)
    return d <= d.mean() + sigma * d.std()


def cloud_to_mesh(P, rgb, depth=8, max_points=300_000):
    """Screened Poisson surface from a point cloud, trimmed to where there were points, with colors
    from the nearest points. Quality varies: thin or noisy clouds give lumpy surfaces."""
    import pymeshlab, trimesh
    from scipy.spatial import cKDTree
    if len(P) > max_points:
        keep = np.random.default_rng(0).choice(len(P), max_points, replace=False)
        P, rgb = P[keep], rgb[keep]
    tree = cKDTree(P)
    spacing = float(np.median(tree.query(P, k=2)[0][:, 1]))
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.ascontiguousarray(P, np.float64)))
    ms.compute_normal_for_point_clouds(k=12, smoothiter=2)
    ms.generate_surface_reconstruction_screened_poisson(depth=depth, preclean=True)
    m = ms.current_mesh()
    V, F = m.vertex_matrix(), m.face_matrix()
    dist, idx = tree.query(V)
    ok = dist <= 4 * spacing                                  # Poisson fills gaps; drop what has no points near it
    F = F[ok[F].all(1)]
    tm = trimesh.Trimesh(V, F, vertex_colors=np.c_[rgb[idx], np.full(len(V), 255)].astype(np.uint8), process=False)
    tm.remove_unreferenced_vertices()
    if not len(tm.faces):
        raise ValueError("No surface could be made from these points.")
    return drop_small_pieces(tm)


def filter_splat(src, dst, keep):
    """Copy a splat PLY keeping only the rows where ``keep`` is True."""
    with open(src, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            hdr += f.readline()
        body = f.read()
    lines = hdr.decode().splitlines()
    n_props = sum(1 for l in lines if l.startswith("property"))
    n = int([l for l in lines if l.startswith("element vertex")][0].split()[2])
    a = np.frombuffer(body[: n * 4 * n_props], "<f4").reshape(n, n_props)[keep]
    hdr = hdr.decode().replace(f"element vertex {n}", f"element vertex {len(a)}").encode()
    with open(dst, "wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(a).tobytes())
