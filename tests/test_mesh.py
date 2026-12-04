import numpy as np
import trimesh
from pyto3d import mesh


def test_relief_is_a_closed_solid_of_the_requested_size():
    t = np.random.default_rng(0).random((40, 60)).astype(np.float32)
    V, F = mesh.relief_solid(t, width_mm=120, relief_mm=10, base_mm=3)
    tm = mesh.repair(V, F)
    assert tm.is_watertight and tm.volume > 0
    assert tm.extents[0] == np.float64(120) or abs(tm.extents[0] - 120) < 1e-6
    assert tm.extents[2] <= 13.0 + 1e-6


def test_solidify_closes_an_open_surface():
    open_box = trimesh.creation.box(extents=[10, 10, 10])
    open_box.update_faces(np.arange(len(open_box.faces)) > 1)          # remove one side
    assert not open_box.is_watertight
    assert mesh.solidify(open_box).is_watertight


def test_base_plate_goes_under_the_model():
    m = trimesh.creation.box(extents=[10, 10, 10])
    b = mesh.add_base(m, thickness=3)
    assert b.bounds[0][2] < m.bounds[0][2] and b.extents[0] > m.extents[0]


def test_print_export_defaults_to_3mf(tmp_path):
    r = mesh.export_print(trimesh.creation.box(extents=[20, 20, 5]), tmp_path)
    assert (tmp_path / "print.3mf").exists() and not (tmp_path / "print.stl").exists()
    assert r["check"]["watertight"] and r["check"]["size_mm"] == [20, 20, 5]
    r2 = mesh.export_print(trimesh.creation.box(extents=[20, 20, 5]), tmp_path, formats=("stl", "3mf"))
    assert (tmp_path / "print.stl").exists() and (tmp_path / "print.3mf").exists()


def test_tiny_planet_height_is_zero_outside_the_disk():
    rgb = np.zeros((64, 128, 3), np.uint8)
    dist = np.random.default_rng(0).uniform(1, 10, (64, 128)).astype(np.float32)
    col, t = mesh.tiny_planet(rgb, dist, size=50)
    assert t.shape == (50, 50) and t[0, 0] == 0 and 0 <= t.min() and t.max() <= 1


def test_a_photo_print_defaults_to_the_estimated_real_width():
    from pyto3d.pipeline import print_width_mm
    scale = {"source": "estimated", "meters_per_unit": 1.0}
    assert print_width_mm("photo", scale, [914.0, 1236.0, 80.0]) == 914.0
    assert print_width_mm("photo", scale, [914.0, 1236.0, 80.0], width_mm=100) == 100.0
    assert print_width_mm("pano360", scale, [20000.0, 5000.0, 8000.0]) == 100.0
    assert print_width_mm("photo", {"source": "none", "meters_per_unit": 1.0}, [1.0, 1.0, 1.0]) == 100.0


def test_solidify_keeps_most_of_the_bounding_volume():
    """A print solid must stay a closed object of the same overall size, not a few leftover slivers."""
    # an open box (one face missing) and a thin open sheet (like a photo relief)
    box = trimesh.creation.box(extents=[20, 10, 8])
    box.update_faces(np.arange(len(box.faces)) > 1)
    sheet = trimesh.creation.box(extents=[40, 30, 1])
    sheet.update_faces(sheet.faces[:, 0] >= 0)          # keep all; then drop the +z and -z? simpler: a grid plane
    plane = trimesh.creation.box(extents=[40, 30, 0.4])
    plane.update_faces(np.arange(len(plane.faces)) > 1)
    for src in (box, plane):
        solid = mesh.solidify(src)
        assert solid.is_watertight and len(solid.faces) > 0
        lo = np.maximum(src.bounds[0], solid.bounds[0])
        hi = np.minimum(src.bounds[1], solid.bounds[1])
        overlap = float(np.prod(np.maximum(hi - lo, 0)))
        assert overlap / float(np.prod(src.extents)) >= 0.5
        assert (solid.extents / src.extents).min() >= 0.8


def test_print_model_warns_when_the_source_is_thin(tmp_path):
    from pyto3d.pipeline import open_model
    src = tmp_path / "thin.glb"
    trimesh.creation.box(extents=[0.1, 0.08, 0.006]).export(src)   # very flat, in meters
    p = open_model(src, tmp_path / "w")
    r = p.print_model(shape="model", width_mm=100, solid=True, base=True, formats=("stl", "3mf"))
    assert r["check"]["watertight"]
    assert any("thin" in w.lower() for w in r["check"]["warnings"])
    # the solid still fills most of the scaled model's footprint
    tm = trimesh.load(r["stl"], force="mesh", process=True)
    wide = sorted(tm.extents)[1:]
    assert wide[0] > 60 and wide[1] > 80
