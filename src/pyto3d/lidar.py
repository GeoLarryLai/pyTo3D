# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Phone LiDAR and 3D-scan apps: Stray Scanner folders, and OBJ/GLB/PLY/STL exports from apps
such as Polycam or Scaniverse. These are already in meters, so their scale counts as calibrated."""
from __future__ import annotations
from pathlib import Path

import numpy as np


def read_scan(path):
    """A mesh or point cloud file -> trimesh object (scene files are merged into one mesh)."""
    import trimesh
    obj = trimesh.load(str(path), process=False)
    if isinstance(obj, trimesh.Scene):
        obj = obj.to_geometry() if hasattr(obj, "to_geometry") else obj.dump(concatenate=True)
    return obj


def read_stray_scanner(folder, every=10, max_depth_m=5.0, min_confidence=2):
    """Stray Scanner folder (rgb.mp4, depth/*.png in mm, confidence/*.png, odometry.csv,
    camera_matrix.csv) -> colored points in meters (Nx3, Nx3 uint8). Uses every ``every``-th frame."""
    import cv2
    from scipy.spatial.transform import Rotation
    folder = Path(folder)
    K = np.loadtxt(folder / "camera_matrix.csv", delimiter=",")
    odo = np.loadtxt(folder / "odometry.csv", delimiter=",", skiprows=1)    # timestamp, frame, x, y, z, qx, qy, qz, qw
    cap = cv2.VideoCapture(str(folder / "rgb.mp4"))
    pts, cols = [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(odo):
            break
        if i % every == 0:
            dpath = folder / "depth" / f"{i:06d}.png"
            if dpath.exists():
                d = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
                h, w = d.shape
                ok_m = (d > 0) & (d < max_depth_m)
                cpath = folder / "confidence" / f"{i:06d}.png"
                if cpath.exists():
                    ok_m &= cv2.imread(str(cpath), cv2.IMREAD_UNCHANGED) >= min_confidence
                sx, sy = w / frame.shape[1], h / frame.shape[0]
                fx, fy, cx, cy = K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy
                v, u = np.nonzero(ok_m)
                z = d[v, u]
                P = np.stack([(u + 0.5 - cx) / fx * z, (v + 0.5 - cy) / fy * z, z], 1)
                T = np.eye(4)
                T[:3, :3] = Rotation.from_quat(odo[i, 5:9]).as_matrix()
                T[:3, 3] = odo[i, 2:5]
                # ARKit camera looks down -Z with Y up: flip y and z of the OpenCV-style points
                P = P * [1, -1, -1]
                pts.append(P @ T[:3, :3].T + T[:3, 3])
                small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                cols.append(small[v, u][:, ::-1])
        i += 1
    cap.release()
    if not pts:
        raise ValueError("no depth frames found in the Stray Scanner folder")
    return np.concatenate(pts).astype(np.float32), np.concatenate(cols).astype(np.uint8)
