import numpy as np
import pytest
from pyto3d import geometry as g


def test_center_pixel_lies_on_the_view_axis():
    P = g.unproject(np.full((4, 4), 2.0, np.float32), f_px=10)
    assert P[2, 2, 2] == pytest.approx(-2.0)
    assert abs(P[2, 2, 0]) < 0.2 and abs(P[2, 2, 1]) < 0.2


def test_mesh_is_not_stretched_across_depth_jumps():
    d = np.ones((10, 10), np.float32)
    d[:, 5:] = 3.0
    P = g.unproject(d, 10)
    _, _, F, st = g.grid_mesh(P, np.zeros((10, 10, 3), np.uint8), max_jump=0.05)
    assert st["dropped_at_edges"] > 0 and len(F) == st["triangles"]


@pytest.mark.parametrize("kind", ["equi", "cyl"])
def test_pano_directions_map_back_to_their_pixels(kind):
    p = g.Pano(kind, 64, 32, f=20.0 if kind == "cyl" else None)
    u, v = p.to_pix(p.dirs())
    uu, vv = np.meshgrid(np.arange(64) + 0.5, np.arange(32) + 0.5)
    assert np.allclose(u, uu, atol=1e-3) and np.allclose(v, vv, atol=1e-3)


def test_stitch_undoes_a_scale_difference_between_views():
    pano = g.Pano("equi", 1024, 512)
    views = g.cube_views(160, 110.0)[:4]
    depths = []
    for k, v in enumerate(views):
        v.ray_dirs()
        z = 5.0 / v.z_to_range                     # a sphere of radius 5 around the camera
        depths.append((z * (2.0 if k == 1 else 1.0)).astype(np.float32))   # view 1 is off by 2x
    R, sky, info = g.stitch(views, pano, depths)
    assert info["overlap_error_after"] < info["overlap_error_before"]
    level = R[200:312]
    assert np.median(level) == pytest.approx(5.0, rel=0.05)
