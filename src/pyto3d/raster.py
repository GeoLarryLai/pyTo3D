# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Drawing a Gaussian splat from one camera, as fast as the computer allows.

Four ways, same picture:

* ``mps``: the Apple GPU (PyTorch MPS plus one small Metal kernel). Tiles of 16 x 16 pixels, one GPU thread per pixel.
* ``cuda`` / ``xpu``: a plain PyTorch path on the graphics card (or on CPU tensors in the tests). Tiles of 16 x 16 pixels.
* ``cpu``: all CPU cores (Numba, optional). The picture is cut into bands of rows and each core blends its own bands.
* ``simple``: the original one-core loop (the reference in the tests, and the fallback when Numba is missing).

Colour uses the splat's spherical harmonics up to degree 3 (all that Brush stores). Every pixel blends its
splats front to back in the same order with the same cut-offs, so the paths agree:
``cpu`` matches ``simple`` to within rounding, ``mps`` and the PyTorch path to within GPU float rounding.
"""
from __future__ import annotations
import os, sys, weakref

import numpy as np

BAND = 16           # CPU: rows per band
TILE = 16           # GPU: tile size in pixels
_DEVICE = None


def _available():
    """Which named renderers can actually run: ``mps``, ``cuda``, ``xpu``, and ``cpu`` (Numba)."""
    have = set()
    try:
        import numba  # noqa: F401
        have.add("cpu")
    except ImportError:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            have.add("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            have.add("xpu")
        if (sys.platform == "darwin" and getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
            have.add("mps")
    except Exception:
        pass
    return have


def default_device():
    """'mps', then 'cuda' or 'xpu', then 'cpu' with Numba, else 'simple'. Set PYTO3D_RENDER to force one."""
    global _DEVICE
    if _DEVICE is None:
        want = os.environ.get("PYTO3D_RENDER", "").lower()
        if want in ("mps", "cuda", "xpu", "cpu", "simple"):
            _DEVICE = want
        else:
            have = _available()
            _DEVICE = next((d for d in ("mps", "cuda", "xpu", "cpu") if d in have), "simple")
    return _DEVICE


def sizes(G):
    """Rough world size of every splat (3 sigma). Stored as G["size"] by ``splat.load``."""
    s = G.get("size")
    return s if s is not None else (3 * np.sqrt(np.einsum("nii->n", G["cov"]) / 3)).astype(np.float32)


def render(G, R, t, f, cx, cy, H, W, k=0.0, max_rad=240.0, near=None, max_px=None, device=None):
    """Returns (rgb 0..1, depth, alpha) as float32 arrays. ``near`` / ``max_px``: skip splats closer than ``near``
    to the camera or wider than ``max_px`` pixels on screen (the lens cut for views from outside)."""
    dev = device or default_device()
    if dev == "mps":
        try:
            return _render_mps(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px)
        except Exception as e:                      # no usable GPU after all: use the CPU from now on
            global _DEVICE
            print(f"GPU drawing failed ({type(e).__name__}: {e}); using the CPU", file=sys.stderr)
            _DEVICE = dev = "cpu"
    if dev in ("cuda", "xpu"):
        try:
            return _render_torch(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px, dev)
        except Exception as e:
            print(f"GPU drawing failed ({type(e).__name__}: {e}); using the CPU", file=sys.stderr)
            _DEVICE = dev = "cpu"
    if dev == "cpu":
        try:
            import numba  # noqa: F401
        except ImportError:
            dev = "simple"
    if dev == "cpu":
        u, v, conic, rr, z, col, order = _project_cpu(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px)
        img, dep, acc = _bands()(u, v, conic, rr, G["op"], col, z, order, H, W, BAND)
    else:
        u, v, conic, rr, z, col, order = _project_np(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px)
        img, dep, acc = _one_core()(u, v, conic, rr, G["op"], col, z, order, H, W, float(max_rad))
    depth = np.where(acc > 1e-3, dep / np.maximum(acc, 1e-6), 0)
    return np.clip(img, 0, 1), depth.astype(np.float32), acc


# ---------- projection (camera space, 2D shape, colour) ----------
def _project_np(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px):
    """The original numpy projection."""
    R = np.asarray(R, np.float32)
    t = np.asarray(t, np.float32)
    pc = G["xyz"] @ R.T + t
    z = pc[:, 2]
    vis = z > 0.05
    zs = np.clip(z, 0.05, None)
    xn, yn = pc[:, 0] / zs, pc[:, 1] / zs
    dist = 1.0 + k * (xn * xn + yn * yn)
    u, v = f * xn * dist + cx, f * yn * dist + cy
    J = np.zeros((len(z), 2, 3), np.float32)
    J[:, 0, 0] = f / zs
    J[:, 0, 2] = -f * pc[:, 0] / (zs * zs)
    J[:, 1, 1] = f / zs
    J[:, 1, 2] = -f * pc[:, 1] / (zs * zs)
    T = J @ R
    c2 = T @ G["cov"] @ np.transpose(T, (0, 2, 1))
    a, b, c = c2[:, 0, 0] + 0.3, c2[:, 0, 1], c2[:, 1, 1] + 0.3
    det = a * c - b * b
    with np.errstate(divide="ignore", invalid="ignore"):          # flat splats have det 0; they are dropped below
        conic = np.stack([c / det, -b / det, a / det], 1).astype(np.float32)
    mid = 0.5 * (a + c)
    rad = 3.0 * np.sqrt(np.clip(mid + np.sqrt(np.clip(mid * mid - det, 0, None)), 0, None))
    vis &= (det > 1e-8) & np.isfinite(det) & np.isfinite(rad)
    if near is not None:
        vis &= (z > near) & (f * sizes(G) / np.maximum(z, 1e-6) < max_px)
    d = G["xyz"] - (-R.T @ t)
    d = d / np.clip(np.linalg.norm(d, axis=1, keepdims=True), 1e-6, None)
    col = np.clip(_sh_color(G["dc"], _sh(G), d[:, 0:1], d[:, 1:2], d[:, 2:3]) + 0.5, 0, 1).astype(np.float32)
    order = np.argsort(z)
    order = order[vis[order]]
    rr = np.minimum(rad, max_rad).astype(np.float32)
    return u.astype(np.float32), v.astype(np.float32), conic, rr, z.astype(np.float32), col, order


def _sh(G):
    """Colour terms up to degree 3 (15 per channel), as stored by Brush."""
    r = G["rest"]
    k = 15 if r.shape[2] >= 15 else 8 if r.shape[2] >= 8 else 3 if r.shape[2] >= 3 else 0
    return np.ascontiguousarray(r[:, :, :k], dtype=np.float32)


def _sh_color(dc, r, x, y, z):
    """Colour seen from view direction (x, y, z) (each N x 1), spherical harmonics up to degree 3.
    Works on numpy arrays and torch tensors alike."""
    col = 0.28209479 * dc
    if r.shape[2] >= 3:
        col = col - 0.48860251 * y * r[:, :, 0] + 0.48860251 * z * r[:, :, 1] - 0.48860251 * x * r[:, :, 2]
    if r.shape[2] >= 8:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        col = (col + 1.09254843 * xy * r[:, :, 3] - 1.09254843 * yz * r[:, :, 4]
               + 0.31539157 * (2 * zz - xx - yy) * r[:, :, 5] - 1.09254843 * xz * r[:, :, 6]
               + 0.54627422 * (xx - yy) * r[:, :, 7])
    if r.shape[2] >= 15:
        col = (col - 0.59004359 * y * (3 * xx - yy) * r[:, :, 8] + 2.89061144 * xy * z * r[:, :, 9]
               - 0.45704580 * y * (4 * zz - xx - yy) * r[:, :, 10]
               + 0.37317633 * z * (2 * zz - 3 * xx - 3 * yy) * r[:, :, 11]
               - 0.45704580 * x * (4 * zz - xx - yy) * r[:, :, 12]
               + 1.44530572 * z * (xx - yy) * r[:, :, 13] - 0.59004359 * x * (xx - 3 * yy) * r[:, :, 14])
    return col


def _project_cpu(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px):
    """Same maths as ``_project_np``, one pass per splat on all cores, no big temporary arrays."""
    R = np.ascontiguousarray(R, np.float32)
    t = np.ascontiguousarray(t, np.float32)
    cam = (-R.T @ t).astype(np.float32)
    cut = near is not None
    size = sizes(G) if cut else np.zeros(1, np.float32)
    f32 = np.float32
    u, v, conic, rr, z, col, keep = _project_kernel()(
        G["xyz"], G["cov"], G["dc"], _sh(G), size, R, t, cam, f32(f), f32(cx), f32(cy), f32(k),
        f32(near if cut else 0), f32(max_px if cut else 0), cut, W, H, f32(max_rad))
    idx = np.flatnonzero(keep)
    order = idx[np.argsort(z[idx], kind="stable")]
    return u, v, conic, rr, z, col, order


_KERNELS = {}


def _project_kernel():
    if "project" not in _KERNELS:
        import numba

        @numba.njit(parallel=True, cache=True)
        def project(xyz, cov, dc, sh, size, R, t, cam, f, cx, cy, k, near, max_px, cut, W, H, max_rad):
            n = xyz.shape[0]
            u = np.empty(n, np.float32)
            v = np.empty(n, np.float32)
            conic = np.empty((n, 3), np.float32)
            rr = np.empty(n, np.float32)
            z = np.empty(n, np.float32)
            col = np.empty((n, 3), np.float32)
            keep = np.zeros(n, np.bool_)
            zero, one, three = np.float32(0), np.float32(1), np.float32(3)
            for i in numba.prange(n):
                x0, y0, z0 = xyz[i, 0], xyz[i, 1], xyz[i, 2]
                px = R[0, 0] * x0 + R[0, 1] * y0 + R[0, 2] * z0 + t[0]
                py = R[1, 0] * x0 + R[1, 1] * y0 + R[1, 2] * z0 + t[1]
                pz = R[2, 0] * x0 + R[2, 1] * y0 + R[2, 2] * z0 + t[2]
                z[i] = pz
                if not pz > np.float32(0.05):
                    continue
                if cut and not (pz > near and f * size[i] / max(pz, np.float32(1e-6)) < max_px):
                    continue
                xn, yn = px / pz, py / pz
                dist = one + k * (xn * xn + yn * yn)
                ui, vi = f * xn * dist + cx, f * yn * dist + cy
                j00, j02, j11, j12 = f / pz, -f * px / (pz * pz), f / pz, -f * py / (pz * pz)
                a0 = j00 * R[0, 0] + j02 * R[2, 0]                # T = J @ R
                a1 = j00 * R[0, 1] + j02 * R[2, 1]
                a2 = j00 * R[0, 2] + j02 * R[2, 2]
                b0 = j11 * R[1, 0] + j12 * R[2, 0]
                b1 = j11 * R[1, 1] + j12 * R[2, 1]
                b2 = j11 * R[1, 2] + j12 * R[2, 2]
                s = cov[i]
                sa0 = s[0, 0] * a0 + s[0, 1] * a1 + s[0, 2] * a2
                sa1 = s[1, 0] * a0 + s[1, 1] * a1 + s[1, 2] * a2
                sa2 = s[2, 0] * a0 + s[2, 1] * a1 + s[2, 2] * a2
                sb0 = s[0, 0] * b0 + s[0, 1] * b1 + s[0, 2] * b2
                sb1 = s[1, 0] * b0 + s[1, 1] * b1 + s[1, 2] * b2
                sb2 = s[2, 0] * b0 + s[2, 1] * b1 + s[2, 2] * b2
                a = a0 * sa0 + a1 * sa1 + a2 * sa2 + np.float32(0.3)
                b = a0 * sb0 + a1 * sb1 + a2 * sb2
                c = b0 * sb0 + b1 * sb1 + b2 * sb2 + np.float32(0.3)
                det = a * c - b * b
                if not (det > np.float32(1e-8) and np.isfinite(det)):
                    continue
                mid = np.float32(0.5) * (a + c)
                rad = three * np.sqrt(max(mid + np.sqrt(max(mid * mid - det, zero)), zero))
                if not np.isfinite(rad):
                    continue
                r_ = min(rad, max_rad)
                rd = np.float64(r_)                             # bounding box exactly as the blending loop does it
                if r_ < 0.4 or min(int(np.ceil(ui + rd)), W) <= 0 or min(int(np.ceil(vi + rd)), H) <= 0 \
                        or max(int(np.floor(ui - rd)), 0) >= W or max(int(np.floor(vi - rd)), 0) >= H:
                    continue
                u[i], v[i], rr[i] = ui, vi, r_
                conic[i, 0], conic[i, 1], conic[i, 2] = c / det, -b / det, a / det
                dx, dy, dz = x0 - cam[0], y0 - cam[1], z0 - cam[2]
                nrm = max(np.sqrt(dx * dx + dy * dy + dz * dz), np.float32(1e-6))
                dx, dy, dz = dx / nrm, dy / nrm, dz / nrm
                x, y, zz_ = dx, dy, dz                            # same terms as _sh_color
                xx, yy, zz, xy, yz, xz = x * x, y * y, zz_ * zz_, x * y, y * zz_, x * zz_
                K = sh.shape[2]
                for ch in range(3):
                    r = sh[i, ch]
                    cc = np.float32(0.28209479) * dc[i, ch]
                    if K >= 3:
                        cc = cc - np.float32(0.48860251) * y * r[0] + np.float32(0.48860251) * zz_ * r[1] \
                            - np.float32(0.48860251) * x * r[2]
                    if K >= 8:
                        cc = (cc + np.float32(1.09254843) * xy * r[3] - np.float32(1.09254843) * yz * r[4]
                              + np.float32(0.31539157) * (2 * zz - xx - yy) * r[5] - np.float32(1.09254843) * xz * r[6]
                              + np.float32(0.54627422) * (xx - yy) * r[7])
                    if K >= 15:
                        cc = (cc - np.float32(0.59004359) * y * (3 * xx - yy) * r[8] + np.float32(2.89061144) * xy * zz_ * r[9]
                              - np.float32(0.45704580) * y * (4 * zz - xx - yy) * r[10]
                              + np.float32(0.37317633) * zz_ * (2 * zz - 3 * xx - 3 * yy) * r[11]
                              - np.float32(0.45704580) * x * (4 * zz - xx - yy) * r[12]
                              + np.float32(1.44530572) * zz_ * (xx - yy) * r[13] - np.float32(0.59004359) * x * (xx - 3 * yy) * r[14])
                    col[i, ch] = min(max(cc + np.float32(0.5), zero), one)
                keep[i] = True
            return u, v, conic, rr, z, col, keep

        _KERNELS["project"] = project
    return _KERNELS["project"]


# ---------- blending on the CPU ----------
def _raster_py(u, v, conic, rad, op, col, z, order, H, W, max_rad):
    img = np.zeros((H, W, 3), np.float32)
    dep = np.zeros((H, W), np.float32)
    acc = np.zeros((H, W), np.float32)
    transm = np.ones((H, W), np.float32)
    for t in range(order.shape[0]):
        i = order[t]
        rr = min(rad[i], max_rad)
        if rr < 0.4:
            continue
        x0, x1 = max(int(np.floor(u[i] - rr)), 0), min(int(np.ceil(u[i] + rr)), W)
        y0, y1 = max(int(np.floor(v[i] - rr)), 0), min(int(np.ceil(v[i] + rr)), H)
        if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
            continue
        for y in range(y0, y1):
            dy = (y + 0.5) - v[i]
            for x in range(x0, x1):
                T = transm[y, x]
                if T < 1e-3:
                    continue
                dx = (x + 0.5) - u[i]
                al = op[i] * np.exp(-0.5 * (conic[i, 0] * dx * dx + 2 * conic[i, 1] * dx * dy + conic[i, 2] * dy * dy))
                if al < 1 / 255.0:
                    continue
                al = min(al, 0.99)
                img[y, x, 0] += T * al * col[i, 0]
                img[y, x, 1] += T * al * col[i, 1]
                img[y, x, 2] += T * al * col[i, 2]
                dep[y, x] += T * al * z[i]
                acc[y, x] += T * al
                transm[y, x] = T * (1.0 - al)
    return img, dep, acc


def _one_core():
    if "one" not in _KERNELS:
        try:
            import numba
            _KERNELS["one"] = numba.njit(cache=True)(_raster_py)
        except ImportError:
            _KERNELS["one"] = _raster_py
    return _KERNELS["one"]


def _bands():
    """The blending loop of ``_raster_py``, split into bands of rows that run on all cores. A band stops early
    once all its pixels are fully covered."""
    if "bands" not in _KERNELS:
        import numba

        @numba.njit(cache=True)
        def boxes(u, v, rr, order, H, W, band):
            m = order.shape[0]
            bx = np.empty((m, 4), np.int32)
            nb = (H + band - 1) // band
            start = np.zeros(nb + 1, np.int64)
            for j in range(m):
                i = order[j]
                r = np.float64(rr[i])
                x0, x1 = max(int(np.floor(u[i] - r)), 0), min(int(np.ceil(u[i] + r)), W)
                y0, y1 = max(int(np.floor(v[i] - r)), 0), min(int(np.ceil(v[i] + r)), H)
                bx[j, 0], bx[j, 1], bx[j, 2], bx[j, 3] = x0, x1, y0, y1
                if x1 > x0 and y1 > y0:
                    for b in range(y0 // band, (y1 - 1) // band + 1):
                        start[b + 1] += 1
            for b in range(nb):
                start[b + 1] += start[b]
            ids = np.empty(start[nb], np.int32)
            fill = start[:-1].copy()
            for j in range(m):
                x0, x1, y0, y1 = bx[j, 0], bx[j, 1], bx[j, 2], bx[j, 3]
                if x1 > x0 and y1 > y0:
                    for b in range(y0 // band, (y1 - 1) // band + 1):
                        ids[fill[b]] = j
                        fill[b] += 1
            return bx, start, ids

        @numba.njit(parallel=True, cache=True)
        def blend(u, v, conic, op, col, z, order, H, W, band, bx, start, ids, spread):
            img = np.zeros((H, W, 3), np.float32)
            dep = np.zeros((H, W), np.float32)
            acc = np.zeros((H, W), np.float32)
            transm = np.ones((H, W), np.float32)
            for q in numba.prange(spread.shape[0]):
                b = spread[q]
                ylo, yhi = b * band, min((b + 1) * band, H)
                left = (yhi - ylo) * W
                for e in range(start[b], start[b + 1]):
                    j = ids[e]
                    i = order[j]
                    x0, x1 = bx[j, 0], bx[j, 1]
                    for y in range(max(bx[j, 2], ylo), min(bx[j, 3], yhi)):
                        dy = (y + 0.5) - v[i]
                        for x in range(x0, x1):
                            T = transm[y, x]
                            if T < 1e-3:
                                continue
                            dx = (x + 0.5) - u[i]
                            al = op[i] * np.exp(-0.5 * (conic[i, 0] * dx * dx + 2 * conic[i, 1] * dx * dy + conic[i, 2] * dy * dy))
                            if al < 1 / 255.0:
                                continue
                            al = min(al, 0.99)
                            img[y, x, 0] += T * al * col[i, 0]
                            img[y, x, 1] += T * al * col[i, 1]
                            img[y, x, 2] += T * al * col[i, 2]
                            dep[y, x] += T * al * z[i]
                            acc[y, x] += T * al
                            transm[y, x] = T * (1.0 - al)
                            if transm[y, x] < 1e-3:
                                left -= 1
                    if left == 0:
                        break
            return img, dep, acc

        def run(u, v, conic, rr, op, col, z, order, H, W, band):
            bx, start, ids = boxes(u, v, rr, order, H, W, band)
            nb = (H + band - 1) // band                       # each core gets bands from all over the picture
            step = -(-nb // numba.get_num_threads())          # (busy sky and ground rows are shared out evenly)
            spread = np.concatenate([np.arange(s, nb, step) for s in range(step)]).astype(np.int64)
            return blend(u, v, conic, op, col, z, order, H, W, band, bx, start, ids, spread)

        _KERNELS["bands"] = run
    return _KERNELS["bands"]


# ---------- the Apple GPU ----------
_METAL = r"""
#include <metal_stdlib>
using namespace metal;
// One thread per pixel, the pixel's 16x16 tile lists its splats front to back (same blending as the CPU loop).
kernel void blend(device const float* P [[buffer(0)]],      // per splat: u v conic0 conic1 conic2 op r g b z
                  device const int4* box [[buffer(1)]],     // per splat: x0 x1 y0 y1 (pixels, clipped)
                  device const int* ids [[buffer(2)]],      // splat ids, tile by tile
                  device const int* start [[buffer(3)]],    // first id of each tile (+1 at the end)
                  device float* img [[buffer(4)]],          // H x W x 3
                  device float* dep [[buffer(5)]],
                  device float* acc [[buffer(6)]],
                  device const int* dims [[buffer(7)]],     // W, H, tiles across
                  uint2 g [[thread_position_in_grid]]) {
    int W = dims[0], H = dims[1], TX = dims[2];
    int x = g.x, y = g.y;
    if (x >= W || y >= H) return;
    int tile = (y / 16) * TX + (x / 16);
    float T = 1.0f, r = 0.0f, gg = 0.0f, b = 0.0f, d = 0.0f, a = 0.0f;
    float px = x + 0.5f, py = y + 0.5f;
    for (int k = start[tile]; k < start[tile + 1]; ++k) {
        int i = ids[k];
        int4 bb = box[i];
        if (x < bb.x || x >= bb.y || y < bb.z || y >= bb.w) continue;
        device const float* p = P + 10 * i;
        float dx = px - p[0], dy = py - p[1];
        float al = p[5] * exp(-0.5f * (p[2] * dx * dx + 2.0f * p[3] * dx * dy + p[4] * dy * dy));
        if (al < 1.0f / 255.0f) continue;
        al = min(al, 0.99f);
        r += T * al * p[6]; gg += T * al * p[7]; b += T * al * p[8];
        d += T * al * p[9]; a += T * al;
        T = T * (1.0f - al);
        if (T < 1e-3f) break;
    }
    int o = y * W + x;
    img[3 * o] = r; img[3 * o + 1] = gg; img[3 * o + 2] = b;
    dep[o] = d; acc[o] = a;
}
"""
_GPU = {}


def _on_gpu(G):
    """The splat's arrays on the GPU, kept for the few splats in use (keyed by the position array)."""
    import torch
    key = id(G["xyz"])
    hit = _GPU.get(key)
    if hit is not None and hit[0]() is G["xyz"]:
        return hit[1]
    while len(_GPU) >= 4:
        _GPU.pop(next(iter(_GPU)))
    dev = torch.device("mps")
    cov = G["cov"]
    T = dict(xyz=torch.from_numpy(np.ascontiguousarray(G["xyz"], np.float32)).to(dev),
             cov=torch.from_numpy(np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2],
                                            cov[:, 2, 2]], 1).astype(np.float32)).to(dev),
             dc=torch.from_numpy(np.ascontiguousarray(G["dc"], np.float32)).to(dev),
             sh=torch.from_numpy(_sh(G)).to(dev),
             op=torch.from_numpy(np.ascontiguousarray(G["op"], np.float32)).to(dev),
             size=torch.from_numpy(sizes(G).astype(np.float32)).to(dev))
    _GPU[key] = (weakref.ref(G["xyz"]), T)
    return T


def _render_mps(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px):
    import torch
    if "lib" not in _GPU:
        _GPU["lib"] = torch.mps.compile_shader(_METAL)
    lib = _GPU["lib"]
    D = _on_gpu(G)
    dev = D["xyz"].device
    R_ = torch.from_numpy(np.asarray(R, np.float32)).to(dev)
    t_ = torch.from_numpy(np.asarray(t, np.float32)).to(dev)
    with torch.no_grad():
        pc = D["xyz"] @ R_.T + t_
        px, py, z = pc.unbind(1)
        zs = z.clamp_min(0.05)
        xn, yn = px / zs, py / zs
        dist = 1.0 + k * (xn * xn + yn * yn)
        u, v = f * xn * dist + cx, f * yn * dist + cy
        j00, j02, j12 = f / zs, -f * px / (zs * zs), -f * py / (zs * zs)
        A = j00[:, None] * R_[0] + j02[:, None] * R_[2]          # rows of J @ R
        B = j00[:, None] * R_[1] + j12[:, None] * R_[2]
        s = D["cov"]

        def sig(w):                                              # cov @ w for the 6 stored covariance terms
            return torch.stack([s[:, 0] * w[:, 0] + s[:, 1] * w[:, 1] + s[:, 2] * w[:, 2],
                                s[:, 1] * w[:, 0] + s[:, 3] * w[:, 1] + s[:, 4] * w[:, 2],
                                s[:, 2] * w[:, 0] + s[:, 4] * w[:, 1] + s[:, 5] * w[:, 2]], 1)
        SA, SB = sig(A), sig(B)
        a = (A * SA).sum(1) + 0.3
        b = (A * SB).sum(1)
        c = (B * SB).sum(1) + 0.3
        det = a * c - b * b
        mid = 0.5 * (a + c)
        rad = 3.0 * torch.sqrt((mid + torch.sqrt((mid * mid - det).clamp_min(0))).clamp_min(0))
        rr = rad.clamp_max(max_rad)
        x0 = torch.floor(u - rr).clamp_min(0)
        x1 = torch.ceil(u + rr).clamp_max(W)
        y0 = torch.floor(v - rr).clamp_min(0)
        y1 = torch.ceil(v + rr).clamp_max(H)
        ok = (z > 0.05) & (det > 1e-8) & torch.isfinite(det) & torch.isfinite(rad) & (rr >= 0.4)
        ok &= (x1 > 0) & (y1 > 0) & (x0 < W) & (y0 < H) & (x1 > x0) & (y1 > y0)
        if near is not None:
            ok &= (z > near) & (f * D["size"] / z.clamp_min(1e-6) < max_px)
        idx = torch.nonzero(ok).squeeze(1)
        idx = idx[torch.argsort(z[idx], stable=True)]           # front to back
        m = idx.numel()
        TX, TY = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
        img = torch.zeros(H * W * 3, device=dev)
        dep = torch.zeros(H * W, device=dev)
        acc = torch.zeros(H * W, device=dev)
        if m:
            bx = torch.stack([x0[idx], x1[idx], y0[idx], y1[idx]], 1).to(torch.int32)
            dd = D["xyz"][idx] - (-R_.T @ t_)
            dd = dd / dd.norm(dim=1, keepdim=True).clamp_min(1e-6)
            col = (_sh_color(D["dc"][idx], D["sh"][idx], dd[:, 0:1], dd[:, 1:2], dd[:, 2:3]) + 0.5).clamp(0, 1)
            ai, bi, ci, di = a[idx], b[idx], c[idx], det[idx]
            P = torch.cat([u[idx, None], v[idx, None], (ci / di)[:, None], (-bi / di)[:, None], (ai / di)[:, None],
                           D["op"][idx, None], col, z[idx, None]], 1).contiguous()
            tx0, tx1 = bx[:, 0] // TILE, (bx[:, 1] - 1) // TILE
            ty0, ty1 = bx[:, 2] // TILE, (bx[:, 3] - 1) // TILE
            wt = tx1 - tx0 + 1
            cnt = (wt * (ty1 - ty0 + 1)).to(torch.int64)
            rank = torch.repeat_interleave(torch.arange(m, device=dev, dtype=torch.int32), cnt)
            first = (torch.cumsum(cnt, 0) - cnt).to(torch.int32)            # int32 keeps the per-tile lists small
            local = torch.arange(rank.numel(), device=dev, dtype=torch.int32) - first[rank]
            tile = (ty0[rank] + local // wt[rank]) * TX + tx0[rank] + local % wt[rank]
            tile, perm = torch.sort(tile, stable=True)            # stays front to back inside each tile
            ids = rank[perm].contiguous()
            start = torch.searchsorted(tile, torch.arange(TX * TY + 1, device=dev, dtype=tile.dtype)).to(torch.int32)
            dims = torch.tensor([W, H, TX], device=dev, dtype=torch.int32)
            lib.blend(P, bx.contiguous(), ids, start, img, dep, acc, dims, threads=(TX * TILE, TY * TILE),
                      group_size=(TILE, TILE))
        img = img.view(H, W, 3).cpu().numpy()
        dep = dep.view(H, W).cpu().numpy()
        acc = acc.view(H, W).cpu().numpy()
    if torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > 2e9:
        torch.mps.empty_cache()                                  # give back per-frame scratch so long runs stay small
    depth = np.where(acc > 1e-3, dep / np.maximum(acc, 1e-6), 0)
    return np.clip(img, 0, 1), depth.astype(np.float32), acc



# ---------- plain PyTorch (cuda, xpu, or CPU tensors) ----------
def _splat_tensors(G, dev):
    """The splat's arrays on ``dev``, kept for the few models in use (keyed by the position array and device)."""
    import torch
    key = (id(G["xyz"]), str(dev))
    hit = _GPU.get(key)
    if hit is not None and hit[0]() is G["xyz"]:
        return hit[1]
    reserved = {"lib"}
    while len([k for k in _GPU if k not in reserved]) >= 4:
        _GPU.pop(next(k for k in list(_GPU) if k not in reserved))
    cov = G["cov"]
    T = dict(xyz=torch.from_numpy(np.ascontiguousarray(G["xyz"], np.float32)).to(dev),
             cov=torch.from_numpy(np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2],
                                            cov[:, 2, 2]], 1).astype(np.float32)).to(dev),
             dc=torch.from_numpy(np.ascontiguousarray(G["dc"], np.float32)).to(dev),
             sh=torch.from_numpy(_sh(G)).to(dev),
             op=torch.from_numpy(np.ascontiguousarray(G["op"], np.float32)).to(dev),
             size=torch.from_numpy(sizes(G).astype(np.float32)).to(dev))
    _GPU[key] = (weakref.ref(G["xyz"]), T)
    return T


def _empty_cache(dev):
    import torch
    kind = dev.type if hasattr(dev, "type") else str(dev)
    try:
        if kind == "cuda" and torch.cuda.is_available():
            if torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev) > 2e9:
                torch.cuda.empty_cache()
        elif kind == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            reserved = torch.xpu.memory_reserved(dev) if hasattr(torch.xpu, "memory_reserved") else 0
            allocated = torch.xpu.memory_allocated(dev) if hasattr(torch.xpu, "memory_allocated") else 0
            if reserved - allocated > 2e9:
                torch.xpu.empty_cache()
        elif kind == "mps" and hasattr(torch, "mps"):
            if torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > 2e9:
                torch.mps.empty_cache()
    except Exception:
        pass


def _blend_torch(P, bx, ids, start, H, W, dev):
    """Front-to-back blend, one row of 16-pixel tiles at a time, so memory stays bounded."""
    import torch
    TX = (W + TILE - 1) // TILE
    TY = (H + TILE - 1) // TILE
    img = torch.zeros((H, W, 3), device=dev, dtype=torch.float32)
    dep = torch.zeros((H, W), device=dev, dtype=torch.float32)
    acc = torch.zeros((H, W), device=dev, dtype=torch.float32)
    n_ids = ids.numel()
    if n_ids == 0:
        return img, dep, acc
    for ty in range(TY):
        y0 = ty * TILE
        y1 = min(y0 + TILE, H)
        h = y1 - y0
        t0 = ty * TX
        counts = start[t0 + 1:t0 + TX + 1] - start[t0:t0 + TX]
        maxk = int(counts.max().item()) if counts.numel() else 0
        if maxk <= 0:
            continue
        T = torch.ones((h, W), device=dev, dtype=torch.float32)
        im = torch.zeros((h, W, 3), device=dev, dtype=torch.float32)
        dp = torch.zeros((h, W), device=dev, dtype=torch.float32)
        ac = torch.zeros((h, W), device=dev, dtype=torch.float32)
        ys = torch.arange(y0, y1, device=dev)
        xs = torch.arange(W, device=dev)
        col = (xs // TILE).clamp(max=TX - 1)
        py = ys.to(torch.float32)[:, None] + 0.5
        px = xs.to(torch.float32)[None, :] + 0.5
        for k in range(maxk):
            live_x = counts[col] > k
            if not bool(live_x.any()):
                continue
            sid = ids[(start[t0 + col] + k).clamp(0, n_ids - 1)]
            p = P[sid]
            bb = bx[sid]
            dx = px - p[None, :, 0]
            dy = py - p[None, :, 1]
            al = p[None, :, 5] * torch.exp(-0.5 * (
                p[None, :, 2] * dx * dx + 2 * p[None, :, 3] * dx * dy + p[None, :, 4] * dy * dy))
            inb = ((xs[None, :] >= bb[None, :, 0]) & (xs[None, :] < bb[None, :, 1])
                   & (ys[:, None] >= bb[None, :, 2]) & (ys[:, None] < bb[None, :, 3]))
            use = live_x[None, :] & inb & (T >= 1e-3) & (al >= (1.0 / 255.0))
            al = torch.where(use, al.clamp(max=0.99), torch.zeros_like(al))
            contrib = T * al
            im = im + contrib[..., None] * p[None, :, 6:9]
            dp = dp + contrib * p[None, :, 9]
            ac = ac + contrib
            T = T * (1.0 - al)
            if float(T.max()) < 1e-3:
                break
        img[y0:y1] = im
        dep[y0:y1] = dp
        acc[y0:y1] = ac
    return img, dep, acc


def _render_torch(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px, device):
    """Same projection as the Apple GPU path, blended with plain PyTorch on ``device`` (cuda, xpu, or cpu)."""
    import torch
    dev = torch.device(device)
    D = _splat_tensors(G, dev)
    R_ = torch.from_numpy(np.asarray(R, np.float32)).to(dev)
    t_ = torch.from_numpy(np.asarray(t, np.float32)).to(dev)
    with torch.no_grad():
        pc = D["xyz"] @ R_.T + t_
        px, py, z = pc.unbind(1)
        zs = z.clamp_min(0.05)
        xn, yn = px / zs, py / zs
        dist = 1.0 + k * (xn * xn + yn * yn)
        u, v = f * xn * dist + cx, f * yn * dist + cy
        j00, j02, j12 = f / zs, -f * px / (zs * zs), -f * py / (zs * zs)
        A = j00[:, None] * R_[0] + j02[:, None] * R_[2]
        B = j00[:, None] * R_[1] + j12[:, None] * R_[2]
        s = D["cov"]

        def sig(w):
            return torch.stack([s[:, 0] * w[:, 0] + s[:, 1] * w[:, 1] + s[:, 2] * w[:, 2],
                                s[:, 1] * w[:, 0] + s[:, 3] * w[:, 1] + s[:, 4] * w[:, 2],
                                s[:, 2] * w[:, 0] + s[:, 4] * w[:, 1] + s[:, 5] * w[:, 2]], 1)
        SA, SB = sig(A), sig(B)
        a = (A * SA).sum(1) + 0.3
        b = (A * SB).sum(1)
        c = (B * SB).sum(1) + 0.3
        det = a * c - b * b
        mid = 0.5 * (a + c)
        rad = 3.0 * torch.sqrt((mid + torch.sqrt((mid * mid - det).clamp_min(0))).clamp_min(0))
        rr = rad.clamp_max(max_rad)
        x0 = torch.floor(u - rr).clamp_min(0)
        x1 = torch.ceil(u + rr).clamp_max(W)
        y0 = torch.floor(v - rr).clamp_min(0)
        y1 = torch.ceil(v + rr).clamp_max(H)
        ok = (z > 0.05) & (det > 1e-8) & torch.isfinite(det) & torch.isfinite(rad) & (rr >= 0.4)
        ok &= (x1 > 0) & (y1 > 0) & (x0 < W) & (y0 < H) & (x1 > x0) & (y1 > y0)
        if near is not None:
            ok &= (z > near) & (f * D["size"] / z.clamp_min(1e-6) < max_px)
        idx = torch.nonzero(ok).squeeze(1)
        idx = idx[torch.argsort(z[idx], stable=True)]
        m = idx.numel()
        TX, TY = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
        if m:
            bx = torch.stack([x0[idx], x1[idx], y0[idx], y1[idx]], 1).to(torch.int32)
            dd = D["xyz"][idx] - (-R_.T @ t_)
            dd = dd / dd.norm(dim=1, keepdim=True).clamp_min(1e-6)
            col = (_sh_color(D["dc"][idx], D["sh"][idx], dd[:, 0:1], dd[:, 1:2], dd[:, 2:3]) + 0.5).clamp(0, 1)
            ai, bi, ci, di = a[idx], b[idx], c[idx], det[idx]
            P = torch.cat([u[idx, None], v[idx, None], (ci / di)[:, None], (-bi / di)[:, None], (ai / di)[:, None],
                           D["op"][idx, None], col, z[idx, None]], 1).contiguous()
            tx0, tx1 = bx[:, 0] // TILE, (bx[:, 1] - 1) // TILE
            ty0, ty1 = bx[:, 2] // TILE, (bx[:, 3] - 1) // TILE
            wt = tx1 - tx0 + 1
            cnt = (wt * (ty1 - ty0 + 1)).to(torch.int64)
            rank = torch.repeat_interleave(torch.arange(m, device=dev, dtype=torch.int32), cnt)
            first = (torch.cumsum(cnt, 0) - cnt).to(torch.int32)
            local = torch.arange(rank.numel(), device=dev, dtype=torch.int32) - first[rank]
            tile = (ty0[rank] + local // wt[rank]) * TX + tx0[rank] + local % wt[rank]
            tile, perm = torch.sort(tile, stable=True)
            ids = rank[perm].contiguous()
            start = torch.searchsorted(tile, torch.arange(TX * TY + 1, device=dev, dtype=tile.dtype)).to(torch.int32)
            img, dep, acc = _blend_torch(P, bx.contiguous(), ids, start, H, W, dev)
        else:
            img = torch.zeros((H, W, 3), device=dev, dtype=torch.float32)
            dep = torch.zeros((H, W), device=dev, dtype=torch.float32)
            acc = torch.zeros((H, W), device=dev, dtype=torch.float32)
        img = img.cpu().numpy()
        dep = dep.cpu().numpy()
        acc = acc.cpu().numpy()
    _empty_cache(dev)
    depth = np.where(acc > 1e-3, dep / np.maximum(acc, 1e-6), 0)
    return np.clip(img, 0, 1), depth.astype(np.float32), acc
