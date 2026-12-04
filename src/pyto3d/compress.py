# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Compressed export helpers.

Splats are written as Niantic SPZ v2 (the whole file is gzip-compressed; typically much
smaller than a raw PLY). The layout follows the public SPZ v2 specification
(https://github.com/nianticlabs/spz, MIT). Meshes are written as a Draco-compressed GLB
with DracoPy (Apache-2.0), installed on its own (see the README); a plain GLB is written if it is missing.
If a compressor is missing, a plain file is written and the return dict says so.
"""
from __future__ import annotations
from pathlib import Path
import gzip, struct

import numpy as np

MAGIC = 0x5053474E          # "NGSP"
SPZ_VERSION = 2             # gzip, 3-byte "first three" quaternions (widely readable)
FRAC_BITS = 12
COLOR_SCALE = 0.15          # official SPZ color packing

def draco_available():
    try:
        import DracoPy  # noqa: F401
        return True
    except ImportError:
        return False


def write_glb(tm, path, compress=True):
    """Write a mesh as GLB. ``compress=True`` uses Draco when DracoPy is installed.

    Returns ``(path, used_draco)``.
    """
    import trimesh
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    used = False
    if compress and draco_available():
        try:
            scene = tm.scene() if hasattr(tm, "scene") else trimesh.Scene(tm)
            data = trimesh.exchange.gltf.export_glb(scene, extension_draco=True)
            path.write_bytes(data)
            used = True
        except Exception:
            used = False
    if not used:
        tm.export(path)
    return str(path), used


def write_spz(ply_or_path, path, scale=1.0):
    """Write a Niantic SPZ v2 file from a Gaussian splat PLY (positions times ``scale``)."""
    path = Path(path)
    xyz, scales, quats, alpha, color, sh, degree = _fields_from_ply(ply_or_path, scale)
    # PLY / 3DGS is RDF; official SPZ default storage is RUB (three.js): flip Y and Z.
    xyz = xyz * np.array([1.0, -1.0, -1.0], np.float32)
    # quats in xyzw; flip y and z components to match the axis flips, keep w sign consistent
    q = quats.copy()
    q[:, 1] *= -1
    q[:, 2] *= -1
    body = _pack_v2(xyz, scales, q, alpha, color, sh, degree)
    header = struct.pack("<III4B", MAGIC, SPZ_VERSION, len(xyz), degree, FRAC_BITS, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(header + body, compresslevel=9, mtime=0))
    return str(path)


def read_spz(path):
    """Unpack an SPZ v2 file to a dict of arrays in PLY/RDF coordinates (Y/Z flipped back)."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        data = gzip.decompress(raw)
    else:
        data = raw  # already inflated (unusual)
    magic, ver, n, degree, frac, flags, _ = struct.unpack_from("<III4B", data, 0)
    if magic != MAGIC:
        raise ValueError("not an SPZ file")
    if ver != 2:
        raise ValueError(f"this reader supports SPZ v2, not version {ver}")
    p = 16
    def take(k):
        nonlocal p
        b = data[p:p + k]
        p += k
        return b
    pos_b = take(n * 9)
    xyz = np.zeros((n, 3), np.float32)
    scale_pos = 1.0 / (1 << frac)
    for i in range(n):
        for c in range(3):
            o = (i * 3 + c) * 3
            v = pos_b[o] | (pos_b[o + 1] << 8) | (pos_b[o + 2] << 16)
            if v & 0x800000:
                v -= 0x1000000
            xyz[i, c] = v * scale_pos
    alpha_u = np.frombuffer(take(n), np.uint8).astype(np.float32) / 255.0
    # inverse sigmoid
    alpha_u = np.clip(alpha_u, 1e-6, 1 - 1e-6)
    alpha = np.log(alpha_u / (1 - alpha_u))
    color = (np.frombuffer(take(n * 3), np.uint8).astype(np.float32).reshape(n, 3) / 255.0 - 0.5) / COLOR_SCALE
    scales = np.frombuffer(take(n * 3), np.uint8).astype(np.float32).reshape(n, 3) / 16.0 - 10.0
    qr = np.frombuffer(take(n * 3), np.uint8).astype(np.float32).reshape(n, 3)
    xyz_q = qr / 127.5 - 1.0
    w = np.sqrt(np.maximum(0, 1.0 - np.sum(xyz_q ** 2, axis=1)))
    quats = np.column_stack([xyz_q, w])  # xyzw
    sh = None
    dim = {0: 0, 1: 3, 2: 8, 3: 15}.get(int(degree), 0)
    if dim:
        sh_u = np.frombuffer(take(n * dim * 3), np.uint8).astype(np.float32).reshape(n, dim, 3)
        sh = (sh_u - 128.0) / 128.0
    # RUB -> RDF
    xyz = xyz * np.array([1.0, -1.0, -1.0], np.float32)
    quats[:, 1] *= -1
    quats[:, 2] *= -1
    return dict(xyz=xyz, scales=scales, quats=quats, opacity=alpha, color=color, sh=sh, degree=int(degree))


def spz_to_ply(src, dst):
    """Write a Gaussian splat PLY (3DGS layout) from an SPZ file. Returns ``dst``."""
    G = read_spz(src)
    n = len(G["xyz"])
    names = ["x", "y", "z", "nx", "ny", "nz",
             "f_dc_0", "f_dc_1", "f_dc_2"]
    sh, degree = G["sh"], G["degree"]
    dim = 0 if sh is None else sh.shape[1]
    # PLY stores [N,C,S]: all R, then G, then B
    rest = []
    if dim:
        rest = [f"f_rest_{i}" for i in range(dim * 3)]
        names += rest
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rows = np.zeros((n, len(names)), np.float32)
    rows[:, 0:3] = G["xyz"]
    rows[:, 6:9] = G["color"]
    col = 9
    if dim:
        # sh is (N, dim, 3) -> f_rest channel-major
        flat = np.transpose(G["sh"], (0, 2, 1)).reshape(n, dim * 3)
        rows[:, col:col + dim * 3] = flat
        col += dim * 3
    rows[:, col] = G["opacity"]; col += 1
    rows[:, col:col + 3] = G["scales"]; col += 3
    q = G["quats"]  # xyzw
    rows[:, col] = q[:, 3]          # rot_0 = w
    rows[:, col + 1:col + 4] = q[:, 0:3]
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    hdr += "".join(f"property float {nm}\n" for nm in names)
    hdr += "end_header\n"
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(hdr.encode())
        f.write(rows.tobytes())
    return str(dst)


def _pack_v2(xyz, scales, quats_xyzw, alpha, color, sh, degree):
    n = len(xyz)
    buf = bytearray()
    # positions: 24-bit little-endian, value = round(x * 2^frac), sign-extended
    qpos = np.clip(np.round(xyz * (1 << FRAC_BITS)), -2 ** 23, 2 ** 23 - 1).astype(np.int32)
    pos = np.empty(n * 9, np.uint8)
    for i in range(n):
        for c in range(3):
            v = int(qpos[i, c]) & 0xFFFFFF
            o = (i * 3 + c) * 3
            pos[o] = v & 0xFF
            pos[o + 1] = (v >> 8) & 0xFF
            pos[o + 2] = (v >> 16) & 0xFF
    buf += pos.tobytes()
    # alphas
    sig = 1.0 / (1.0 + np.exp(-alpha.astype(np.float64)))
    buf += np.clip(np.round(sig * 255), 0, 255).astype(np.uint8).tobytes()
    # colors: f_dc * colorScale, then 0.5 offset
    buf += np.clip(np.round(color * (COLOR_SCALE * 255.0) + 127.5), 0, 255).astype(np.uint8).tobytes()
    # scales: uint8((log_scale + 10) * 16)
    buf += np.clip(np.round((scales + 10.0) * 16.0), 0, 255).astype(np.uint8).tobytes()
    # rotations: first-three, xyzw, make w >= 0, store xyz as uint8
    q = quats_xyzw.astype(np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    flip = q[:, 3] < 0
    q = np.where(flip[:, None], -q, q)
    qr = np.clip(np.round(q[:, 0:3] * 127.5 + 127.5), 0, 255).astype(np.uint8)
    buf += qr.tobytes()
    if degree > 0 and sh is not None and sh.size:
        # sh is (N, dim, 3); pack as (point, coeff, channel) with 8-bit quantize
        flat = np.clip(np.round(sh * 128.0 + 128.0), 0, 255).astype(np.uint8)
        buf += flat.tobytes()
    return bytes(buf)


def _fields_from_ply(path, scale=1.0):
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("not a PLY file")
            hdr += line
        lines = hdr.decode("ascii", "replace").splitlines()
        names = [l.split()[2] for l in lines if l.startswith("property")]
        n = int([l for l in lines if l.startswith("element vertex")][0].split()[2])
        a = np.frombuffer(f.read(n * 4 * len(names)), dtype="<f4").reshape(n, len(names)).copy()
    g = lambda k: a[:, names.index(k)]
    xyz = np.stack([g("x"), g("y"), g("z")], 1) * scale
    scales = np.stack([g(f"scale_{i}") for i in range(3)], 1)
    if scale != 1.0:
        scales = scales + np.log(scale)
    # rot_0 is w; SPZ wants xyzw
    quats = np.stack([g("rot_1"), g("rot_2"), g("rot_3"), g("rot_0")], 1)
    alpha = g("opacity")
    color = np.stack([g(f"f_dc_{i}") for i in range(3)], 1)
    rest = sorted((k for k in names if k.startswith("f_rest_")), key=lambda k: int(k[7:]))
    if rest:
        raw = np.stack([g(k) for k in rest], 1)  # (N, 3*dim) channel-major in PLY
        dim = len(rest) // 3
        degree = 1 if dim <= 3 else (2 if dim <= 8 else 3)
        dim = {1: 3, 2: 8, 3: 15}[degree]
        # [N,C,S] -> [N,S,C]
        sh = raw[:, : dim * 3].reshape(n, 3, dim).transpose(0, 2, 1).copy()
    else:
        sh, degree = None, 0
    return xyz.astype(np.float32), scales.astype(np.float32), quats.astype(np.float32), alpha.astype(np.float32), color.astype(np.float32), sh, degree


def is_splat_ply(path):
    """True when a PLY looks like a Gaussian splat (has scale and spherical-harmonics fields)."""
    try:
        with open(path, "rb") as f:
            hdr = b""
            for _ in range(80):
                line = f.readline()
                if not line:
                    break
                hdr += line
                if line.strip() == b"end_header":
                    break
        t = hdr.decode("ascii", "replace")
        return "scale_0" in t and "f_dc_0" in t and "opacity" in t and "rot_0" in t
    except OSError:
        return False
