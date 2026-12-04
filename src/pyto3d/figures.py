# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Small preview pictures (matplotlib only, so they work on any computer without a GPU)."""
from __future__ import annotations
import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def depth_preview(rgb, depth, path, title="depth", sky=None, log=False):
    """Photo next to (or above, for wide images) its depth map; near = warm colors."""
    plt = _plt()
    d = np.log10(np.maximum(depth, 1e-6)) if log else depth.astype(float)
    if sky is not None:
        d = np.where(sky, np.nan, d)
    wide = rgb.shape[1] > 1.6 * rgb.shape[0]
    fig, ax = plt.subplots(2 if wide else 1, 1 if wide else 2, figsize=(11, 7) if wide else (11, 6.5))
    ax[0].imshow(rgb)
    ax[0].set_title("photo")
    im = ax[1].imshow(d, cmap="turbo_r")
    ax[1].set_title(title + (" (log scale)" if log else "") + ("; sky masked" if sky is not None and sky.any() else ""))
    for a in ax:
        a.axis("off")
    fig.colorbar(im, ax=ax[1], fraction=0.03, pad=0.01, label="distance (near = red)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return str(path)


def contact_sheet(image_paths, path, cols=8, cell=160):
    """Thumbnails of the picked video frames."""
    from PIL import Image
    ims = [Image.open(p) for p in image_paths]
    if not ims:
        return None
    w, h = ims[0].size
    cw, ch = (cell, round(cell * h / w)) if w >= h else (round(cell * w / h), cell)
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cw, rows * ch), (247, 247, 245))
    for i, im in enumerate(ims):
        sheet.paste(im.convert("RGB").resize((cw, ch)), ((i % cols) * cw, (i // cols) * ch))
    sheet.save(path, quality=88)
    return str(path)


def camera_path(points, colors, centers, path, title=""):
    """Top and side views of sparse points with the camera path in red."""
    plt = _plt()
    sel = np.random.default_rng(0).choice(len(points), min(30000, len(points)), replace=False)
    P, C = points[sel], colors[sel] / 255.0
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
    for a, (i, j, name) in zip(ax, [(0, 2, "top view"), (0, 1, "front view")]):
        a.scatter(P[:, i], -P[:, j] if j == 1 else P[:, j], c=C, s=0.6, linewidths=0)
        a.plot(centers[:, i], -centers[:, j] if j == 1 else centers[:, j], "r-", lw=1.5)
        a.plot(centers[:1, i], (-centers[:1, j] if j == 1 else centers[:1, j]), "ro", ms=5)
        a.set_aspect("equal")
        a.set_title(name)
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return str(path)


def points_3d(points, colors, path, title="", n=40000, views=((20, -60), (10, 30))):
    """Matplotlib 3D scatter from two angles (a quick look without a 3D viewer)."""
    plt = _plt()
    sel = np.random.default_rng(0).choice(len(points), min(n, len(points)), replace=False)
    P, C = points[sel], colors[sel] / 255.0
    fig = plt.figure(figsize=(12, 5.5))
    lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
    ctr, r = (lo + hi) / 2, (hi - lo).max() / 2
    for k, (e, a) in enumerate(views):
        ax = fig.add_subplot(1, len(views), k + 1, projection="3d")
        ax.scatter(P[:, 0], -P[:, 2], P[:, 1], c=C, s=0.5, linewidths=0, depthshade=False)
        ax.set_xlim(ctr[0] - r, ctr[0] + r)
        ax.set_ylim(-ctr[2] - r, -ctr[2] + r)
        ax.set_zlim(ctr[1] - r, ctr[1] + r)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(e, a)
        ax.set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return str(path)
