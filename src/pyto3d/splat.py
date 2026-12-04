# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Gaussian splats: train with Brush (official binary, downloaded on first use and run as a
separate program), read the result, draw it (GPU or all CPU cores), and turn it into a mesh."""
from __future__ import annotations
from pathlib import Path
import hashlib, os, platform, shutil, subprocess, tarfile, urllib.request, zipfile

import numpy as np

BRUSH_VERSION = "v0.3.0"
_BASE = f"https://github.com/ArthurBrussee/brush/releases/download/{BRUSH_VERSION}/"
# official release files and their SHA-256 sums (from the release's sha256.sum)
BRUSH_FILES = {
    ("Darwin", "arm64"): ("brush-app-aarch64-apple-darwin.tar.xz", "65b2631398c839be3c1d4d7160fe2326389dec87830aac0710985e6690a1048c"),
    ("Linux", "x86_64"): ("brush-app-x86_64-unknown-linux-gnu.tar.xz", "4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20"),
    ("Windows", "AMD64"): ("brush-app-x86_64-pc-windows-msvc.zip", "b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6"),
}


def brush_path(download=True, progress=None) -> Path:
    """Path to the Brush program, downloading the official build for this computer once.
    Set PYTO3D_BRUSH to use your own copy."""
    if os.environ.get("PYTO3D_BRUSH"):
        return Path(os.environ["PYTO3D_BRUSH"])
    from .models import cache_dir
    key = (platform.system(), platform.machine())
    if key not in BRUSH_FILES:
        raise RuntimeError(f"No official Brush build for {key[0]} {key[1]}. Install Brush yourself and set PYTO3D_BRUSH.")
    fname, sha = BRUSH_FILES[key]
    root = cache_dir() / "brush" / BRUSH_VERSION
    exe = next(iter(root.rglob("brush_app.exe" if key[0] == "Windows" else "brush_app")), None) if root.exists() else None
    if exe:
        return exe
    if not download:
        raise FileNotFoundError("Brush is not downloaded yet")
    from .models import offline
    if offline():
        raise RuntimeError("Offline mode is on and Brush is not downloaded yet. Turn offline mode off once, "
                           "or set PYTO3D_BRUSH to a Brush program you already have.")
    root.mkdir(parents=True, exist_ok=True)
    arc = root / fname
    urllib.request.urlretrieve(_BASE + fname, arc, (lambda b, bs, t: progress(b * bs / max(t, 1))) if progress else None)
    if hashlib.sha256(arc.read_bytes()).hexdigest() != sha:
        arc.unlink()
        raise RuntimeError("Brush download failed its checksum; try again.")
    if fname.endswith(".zip"):
        zipfile.ZipFile(arc).extractall(root)
    else:
        with tarfile.open(arc) as t:
            t.extractall(root, filter="data")
    arc.unlink()
    exe = next(root.rglob("brush_app.exe" if key[0] == "Windows" else "brush_app"))
    exe.chmod(0o755)
    return exe


def train(dataset, out_dir, steps=3000, max_resolution=640, sh_degree=1, max_splats=150_000, eval_every=8,
          name="splat.ply", log=None, extra=(), checkpoints=0, growth_grad=None, growth_select=None, growth_stop=None):
    """Train a splat from a COLMAP folder (images/, sparse/0, optional masks/). Returns the PLY path.
    ``checkpoints`` > 0 also keeps that many early copies (``checkpoint_files()`` lists them, for the build-up video).
    ``growth_grad`` / ``growth_select`` / ``growth_stop``: Brush's splat-growth settings (None = Brush's own default)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    every = steps if checkpoints < 2 else max(1, steps // checkpoints)
    steps = steps if checkpoints < 2 else every * checkpoints
    cmd = [str(brush_path()), str(dataset), "--total-steps", str(steps), "--max-resolution", str(max_resolution),
           "--sh-degree", str(sh_degree), "--max-splats", str(max_splats), "--eval-split-every", str(eval_every),
           "--export-every", str(every), "--export-path", str(out), "--export-name", name if checkpoints < 2 else "ckpt_{iter}.ply",
           *growth_args(growth_grad, growth_select, growth_stop), *map(str, extra)]
    env = dict(os.environ)
    lvp = Path("/usr/share/vulkan/icd.d/lvp_icd.json")      # Linux with no GPU: software Vulkan (slow but works)
    if platform.system() == "Linux" and "VK_ICD_FILENAMES" not in env and lvp.exists() and not Path("/dev/dri").exists():
        env["VK_ICD_FILENAMES"] = str(lvp)
    with open(log or out / "brush.log", "w") as fp:
        subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, check=True, env=env)
    if checkpoints >= 2:
        shutil.copy(checkpoint_files(out)[-1], out / name)
    return str(out / name)


def growth_args(grad=None, select=None, stop=None):
    """Brush command-line flags for how fast splats grow (lower threshold, larger fraction = denser)."""
    out = []
    for flag, v in (("--growth-grad-threshold", grad), ("--growth-select-fraction", select), ("--growth-stop-iter", stop)):
        if v is not None:
            out += [flag, str(v)]
    return out


def checkpoint_files(folder):
    """Early copies kept by ``train(checkpoints=N)``, oldest first (the last one is the finished splat)."""
    return sorted(Path(folder).glob("ckpt_*.ply"), key=lambda p: int(p.stem.split("_")[1]))


# ---------- reading and rendering ----------
def load(path):
    """Read a splat PLY (Brush / 3DGS layout): centers, colors (SH), opacity, 3D covariances, rough sizes."""
    with open(path, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("not a PLY file")
            hdr += line
        lines = hdr.decode().splitlines()
        names = [l.split()[2] for l in lines if l.startswith("property")]
        n = int([l for l in lines if l.startswith("element vertex")][0].split()[2])
        a = np.frombuffer(f.read(n * 4 * len(names)), dtype="<f4").reshape(n, len(names))
    g = lambda k: a[:, names.index(k)]
    rest = sorted([k for k in names if k.startswith("f_rest_")], key=lambda k: int(k[7:]))
    rest = np.stack([g(k) for k in rest], 1).reshape(n, 3, -1) if rest else np.zeros((n, 3, 0), "f4")
    q = np.stack([g(f"rot_{i}") for i in range(4)], 1)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    M = R * np.exp(np.stack([g(f"scale_{i}") for i in range(3)], 1))[:, None, :]
    cov = (M @ np.transpose(M, (0, 2, 1))).astype(np.float32)
    return dict(xyz=np.stack([g("x"), g("y"), g("z")], 1).astype(np.float32),
                dc=np.stack([g(f"f_dc_{i}") for i in range(3)], 1).astype(np.float32),
                rest=rest.astype(np.float32), cov=cov, op=(1 / (1 + np.exp(-g("opacity")))).astype(np.float32),
                size=(3 * np.sqrt(np.einsum("nii->n", cov) / 3)).astype(np.float32))


def base_colors(G):
    """Plain RGB (0-255) per splat from the first color term, for point-cloud previews."""
    return (np.clip(0.28209479 * G["dc"] + 0.5, 0, 1) * 255).astype(np.uint8)


def preview_cloud(G, max_n=500_000, min_opacity=0.1, max_size=0.03):
    """Centers and colors for the viewer: faint and oversized splats dropped (the same clean look as the
    build-up animation's last frame), then thinned to ``max_n`` keeping the most opaque."""
    P = G["xyz"]
    lo, hi = np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)
    radius = 0.5 * float(np.linalg.norm(hi - lo)) or 1.0
    size = 3 * np.sqrt(np.einsum("nii->n", G["cov"]) / 3)
    keep = (G["op"] > min_opacity) & (size < max_size * radius)
    if keep.sum() < 1000:
        keep = np.ones(len(P), bool)
    idx = np.flatnonzero(keep)
    if len(idx) > max_n:
        idx = idx[np.argsort(-G["op"][idx])[:max_n]]
    return P[idx], base_colors(G)[idx]


def render(G, R, t, f, cx, cy, H, W, k=0.0, max_rad=240.0, near=None, max_px=None, device=None):
    """Draw from a COLMAP pose (world -> camera R, t). Returns (rgb 0..1, depth, alpha).
    Uses the graphics card when PyTorch supports it, else all CPU cores (see ``pyto3d.raster``)."""
    from .raster import render as draw
    return draw(G, R, t, f, cx, cy, H, W, k, max_rad, near, max_px, device)


def to_mesh(G, rec, long_side=320, voxels=256, min_alpha=0.7, progress=None, max_views=None):
    """Splat -> mesh: render depth at each camera, fuse into a TSDF grid, marching cubes, keep the main part.
    Returns a trimesh with vertex colors (same units as the splat). ``max_views`` limits the cameras used."""
    import trimesh
    from skimage.measure import marching_cubes
    ims = sorted(rec.images.values(), key=lambda i: i.name)
    if max_views and len(ims) > max_views:                 # many cameras (360 rigs): use an even spread
        ims = [ims[k] for k in np.linspace(0, len(ims) - 1, max_views).astype(int)]
    lo, hi = np.percentile(G["xyz"], 1, axis=0), np.percentile(G["xyz"], 99, axis=0)
    pad = 0.05 * float(np.max(hi - lo))
    lo, hi = lo - pad, hi + pad
    vox = float(np.max(hi - lo)) / voxels
    shape = tuple(int(np.ceil(v)) + 1 for v in (hi - lo) / vox)
    trunc = 3 * vox
    axes = [lo[i] + vox * np.arange(shape[i], dtype=np.float32) for i in range(3)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    tsdf = np.ones(len(X), np.float32)
    wsum = np.zeros(len(X), np.float32)
    col = np.zeros((len(X), 3), np.float32)
    for n, im in enumerate(ims):
        cam = rec.cameras[im.camera_id]
        s = long_side / max(cam.width, cam.height)
        W, H = round(cam.width * s), round(cam.height * s)
        p = cam.params
        f, cx, cy = p[0] * s, p[1] * s, p[2] * s
        k = float(p[3]) if len(p) > 3 else 0.0
        M = im.cam_from_world().matrix()
        rgb, dep, acc = render(G, M[:, :3], M[:, 3], f, cx, cy, H, W, k)
        dep[acc < min_alpha] = 0
        Xc = X @ M[:, :3].T.astype(np.float32) + M[:, 3].astype(np.float32)
        z = Xc[:, 2]
        front = z > 1e-6
        x, y = Xc[:, 0] / np.where(front, z, 1), Xc[:, 1] / np.where(front, z, 1)
        d = 1 + k * (x * x + y * y)
        u = np.round(f * x * d + cx).astype(np.int64)
        v = np.round(f * y * d + cy).astype(np.int64)
        ok = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.flatnonzero(ok)
        dd = dep[v[idx], u[idx]]
        sdf = dd - z[idx]
        good = (dd > 0) & (sdf > -trunc)
        idx, sdf = idx[good], np.minimum(sdf[good] / trunc, 1.0)
        w = wsum[idx]
        tsdf[idx] = np.where(w > 0, (tsdf[idx] * w + sdf) / (w + 1), sdf)
        near = sdf < 1.0
        c = rgb[v[idx], u[idx]]
        col[idx[near]] = (col[idx[near]] * w[near, None] + c[near]) / (w[near, None] + 1)
        wsum[idx] = w + 1
        if progress:
            progress((n + 1) / len(ims))
    del X
    T, Wt, C = tsdf.reshape(shape), wsum.reshape(shape), col.reshape(shape + (3,))
    if not (T[Wt > 0] < 0).any():
        raise ValueError("The splat gave no surface from these cameras.")
    verts, faces, _, _ = marching_cubes(T, 0.0, mask=Wt > 0)
    seen = Wt > 0                                       # drop faces touching voxels no camera saw
    fl = np.clip(np.floor(verts).astype(int), 0, np.array(shape) - 1)
    ce = np.clip(np.ceil(verts).astype(int), 0, np.array(shape) - 1)
    vok = seen[fl[:, 0], fl[:, 1], fl[:, 2]] & seen[ce[:, 0], ce[:, 1], ce[:, 2]]
    faces = faces[vok[faces].all(1)]
    ni = np.round(verts).astype(int).clip(0, np.array(shape) - 1)
    vc = (C[ni[:, 0], ni[:, 1], ni[:, 2]] * 255).clip(0, 255).astype(np.uint8)
    tm = trimesh.Trimesh(lo + verts * vox, faces[:, ::-1], vertex_colors=vc, process=True)
    tm.remove_unreferenced_vertices()
    parts = tm.split(only_watertight=False)
    if len(parts) > 1:                        # drop floating crumbs, keep pieces with >= 2% of faces
        keep = [q for q in parts if len(q.faces) >= 0.02 * len(tm.faces)]
        tm = trimesh.util.concatenate(keep) if keep else tm
    return tm
