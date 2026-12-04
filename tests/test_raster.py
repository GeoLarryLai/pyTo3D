import numpy as np
import pytest
from pyto3d import raster, animate


def random_splat(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    M = R * np.exp(rng.uniform(-4.5, -2.0, (n, 3)))[:, None, :]
    G = dict(xyz=rng.uniform(-1, 1, (n, 3)).astype(np.float32) + np.float32([0, 0, 3]),
             dc=rng.normal(0, 1, (n, 3)).astype(np.float32), rest=rng.normal(0, 0.2, (n, 3, 15)).astype(np.float32),
             cov=(M @ np.transpose(M, (0, 2, 1))).astype(np.float32), op=rng.uniform(0.05, 1, n).astype(np.float32))
    G["size"] = raster.sizes(G)
    return G


ARGS = (np.eye(3, dtype=np.float32), np.zeros(3, np.float32), 90.0, 48.0, 40.0, 80, 96)


def test_all_cores_match_the_one_core_loop():
    pytest.importorskip("numba")
    G = random_splat()
    a = raster.render(G, *ARGS, device="simple")
    b = raster.render(G, *ARGS, device="cpu")
    assert a[2].max() > 0.5                                   # something was drawn
    for x, y in zip(a, b):
        assert np.abs(x - y).max() < 2 / 255


def test_lens_cut_inside_the_renderer_matches_cutting_the_splat_first():
    pytest.importorskip("numba")
    G = random_splat(seed=1)
    near, max_px = 2.6, 8.0
    z = G["xyz"][:, 2]
    keep = (z > near) & (90.0 * G["size"] / np.maximum(z, 1e-6) < max_px)
    cut = {k: v[keep] for k, v in G.items()}
    a = raster.render(cut, *ARGS, device="cpu")
    b = raster.render(G, *ARGS, near=near, max_px=max_px, device="cpu")
    assert 0 < keep.sum() < len(keep)
    assert np.abs(a[0] - b[0]).max() < 2 / 255


def test_gpu_nearly_matches_the_cpu():
    torch = pytest.importorskip("torch")
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        pytest.skip("no Apple GPU")
    G = random_splat(seed=2)
    a = raster.render(G, *ARGS, device="cpu")
    b = raster.render(G, *ARGS, device="mps")
    assert np.mean(np.abs(a[0] - b[0])) < 1 / 255 and np.abs(a[0] - b[0]).max() < 8 / 255
    assert np.abs(a[2] - b[2]).max() < 8 / 255


def test_save_video_takes_frames_as_they_come(tmp_path):
    frames = ((np.zeros((48, 84, 3), np.uint8) + np.array([i * 3, 40, 80], np.uint8)) for i in range(12))
    r = animate.save_video(frames, tmp_path, "gen", fps=8, caption="hi", n_frames=12)
    assert r["frames"] == 12 and (tmp_path / "gen.mp4").stat().st_size > 0 and (tmp_path / "gen.gif").exists()



def test_torch_on_cpu_nearly_matches_the_reference():
    torch = pytest.importorskip("torch")
    G = random_splat(seed=3)
    a = raster.render(G, *ARGS, device="simple")
    b = raster._render_torch(G, *ARGS, 0.0, 240.0, None, None, "cpu")
    assert a[2].max() > 0.5
    assert np.mean(np.abs(a[0] - b[0])) < 1 / 255 and np.abs(a[0] - b[0]).max() < 8 / 255
    assert np.abs(a[2] - b[2]).max() < 8 / 255


def test_cuda_nearly_matches_the_reference():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    G = random_splat(seed=4)
    a = raster.render(G, *ARGS, device="simple")
    b = raster.render(G, *ARGS, device="cuda")
    assert np.mean(np.abs(a[0] - b[0])) < 1 / 255 and np.abs(a[0] - b[0]).max() < 8 / 255
    assert np.abs(a[2] - b[2]).max() < 8 / 255


def test_xpu_nearly_matches_the_reference():
    torch = pytest.importorskip("torch")
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("no XPU")
    G = random_splat(seed=5)
    a = raster.render(G, *ARGS, device="simple")
    b = raster.render(G, *ARGS, device="xpu")
    assert np.mean(np.abs(a[0] - b[0])) < 1 / 255 and np.abs(a[0] - b[0]).max() < 8 / 255
    assert np.abs(a[2] - b[2]).max() < 8 / 255


def test_PYTO3D_RENDER_accepts_all_names(monkeypatch):
    for name in ("mps", "cuda", "xpu", "cpu", "simple"):
        monkeypatch.setenv("PYTO3D_RENDER", name)
        raster._DEVICE = None
        assert raster.default_device() == name
    monkeypatch.delenv("PYTO3D_RENDER", raising=False)
    raster._DEVICE = None


def test_default_device_prefers_mps_then_cuda_then_xpu_then_cpu(monkeypatch):
    monkeypatch.delenv("PYTO3D_RENDER", raising=False)
    cases = [
        ({"mps", "cuda", "xpu", "cpu"}, "mps"),
        ({"cuda", "xpu", "cpu"}, "cuda"),
        ({"xpu", "cpu"}, "xpu"),
        ({"cpu"}, "cpu"),
        (set(), "simple"),
    ]
    for have, want in cases:
        raster._DEVICE = None
        monkeypatch.setattr(raster, "_available", lambda have=have: have)
        assert raster.default_device() == want
    raster._DEVICE = None
