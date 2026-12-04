import numpy as np
import pytest
from pyto3d import splat
from pyto3d.pipeline import scale_splat

NAMES = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


def write_ply(path, rows):
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(rows)
    hdr += "".join(f"property float {n}\n" for n in NAMES) + "end_header\n"
    path.write_bytes(hdr.encode() + np.asarray(rows, "<f4").tobytes())


def test_one_splat_renders_where_it_projects(tmp_path):
    p = tmp_path / "s.ply"
    write_ply(p, [[0, 0, 2, 1, 1, 1, 5, -3, -3, -3, 1, 0, 0, 0]])
    G = splat.load(p)
    rgb, depth, alpha = splat.render(G, np.eye(3), np.zeros(3), 50, 32, 32, 64, 64)
    assert alpha[32, 32] > 0.5 and depth[32, 32] == pytest.approx(2.0, rel=1e-3)
    assert alpha[0, 0] < 1e-3


def test_scaling_a_splat_grows_positions_and_sizes(tmp_path):
    src, dst = tmp_path / "a.ply", tmp_path / "b.ply"
    write_ply(src, [[1, 2, 3, 0, 0, 0, 0, -2, -2, -2, 1, 0, 0, 0]])
    scale_splat(src, dst, 10.0)
    a, b = splat.load(src), splat.load(dst)
    assert np.allclose(b["xyz"], a["xyz"] * 10)
    assert np.allclose(b["cov"], a["cov"] * 100, rtol=1e-4)


class _Cam:
    width, height, camera_id = 64, 64, 1
    params = np.array([60.0, 32, 32, 0.0])


class _Im:
    def __init__(self, name, t):
        self.name, self.camera_id, self._t = name, 1, t

    def cam_from_world(self):
        M = np.hstack([np.eye(3), np.array(self._t, float)[:, None]])
        return type("P", (), {"matrix": lambda s: M})()


def test_a_wall_of_splats_becomes_a_flat_mesh(tmp_path):
    g = np.linspace(-1, 1, 41)
    rows = [[x, y, 3, 1, 1, 1, 5, -3.5, -3.5, -6, 1, 0, 0, 0] for x in g for y in g]
    p = tmp_path / "wall.ply"
    write_ply(p, rows)
    rec = type("R", (), {"cameras": {1: _Cam()}, "images": {i: _Im(f"{i}", (0.2 * i, 0, 0)) for i in range(-1, 2)}})()
    tm = splat.to_mesh(splat.load(p), rec, long_side=64, voxels=64)
    assert len(tm.faces) > 100
    assert abs(np.median(tm.vertices[:, 2]) - 3) < 0.1      # the surface sits on the wall


def test_preview_cloud_drops_faint_and_oversized_splats():
    rng = np.random.default_rng(0)
    n = 3000
    G = dict(xyz=rng.uniform(-1, 1, (n, 3)).astype("f4"), dc=np.zeros((n, 3), "f4"),
             cov=np.tile(np.eye(3, dtype="f4") * 1e-5, (n, 1, 1)), op=np.full(n, 0.9, "f4"))
    G["op"][:500] = 0.05                                  # faint
    G["cov"][500:800] = np.eye(3, dtype="f4") * 0.5       # huge
    P, rgb = splat.preview_cloud(G)
    assert len(P) == n - 800 and len(rgb) == len(P)
    assert len(splat.preview_cloud(G, max_n=1000)[0]) == 1000
