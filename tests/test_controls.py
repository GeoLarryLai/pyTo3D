import numpy as np
import trimesh
from pyto3d import pipeline, splat, cli, catalog
from pyto3d.mesh import write_points_ply
from pyto3d.pipeline import Project, open_model, DEFAULTS
from test_splat import write_ply


def test_video_defaults_are_the_tuned_training_settings():
    v, v360 = DEFAULTS["video"], DEFAULTS["video360"]
    assert (v["splat_steps"], v["splat_px"]) == (40_000, 1600)
    assert (v360["splat_steps"], v360["splat_px"]) == (40_000, 800)
    for d in (v, v360):
        assert (d["growth_grad"], d["growth_select"], d["growth_stop"]) == (3e-5, 0.15, 20_000)


def test_growth_flags_reach_brush():
    args = splat.growth_args(3e-5, 0.15, 20_000)
    assert args[args.index("--growth-grad-threshold") + 1] == "3e-05"
    assert args[args.index("--growth-stop-iter") + 1] == "20000"
    assert splat.growth_args(None, None, None) == []


def test_user_steps_and_pixels_go_to_training(monkeypatch, tmp_path, make_image):
    seen = {}
    monkeypatch.setattr(splat, "train", lambda ds, out, steps, px, **k: seen.update(steps=steps, px=px, **k))
    img = make_image(32, 24, "a.jpg")
    p = Project(img, tmp_path / "w", kind="video", splat_steps=3000, splat_px=800)
    p._train_splat(tmp_path / "ds", tmp_path / "splat")
    assert (seen["steps"], seen["px"]) == (3000, 800)
    assert seen["growth_stop"] == 1500            # a short run grows for its first half
    p = Project(img, tmp_path / "w2", kind="video")
    p._train_splat(tmp_path / "ds", tmp_path / "splat")
    assert (seen["steps"], seen["px"], seen["growth_stop"]) == (40_000, 1600, 20_000)


def test_cli_passes_steps_pixels_and_printable(monkeypatch, tmp_path):
    seen = {}
    class P:
        kind, scale = "video", {}
        timer = type("T", (), {"total": lambda s: 0, "rows": []})()
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: (seen.update(k), P())[1])
    assert cli.main([str(tmp_path / "a.mp4"), "--splat-steps", "5000", "--splat-px", "1080", "--printable"]) == 0
    assert seen["splat_steps"] == 5000 and seen["splat_px"] == 1080 and seen["printable"] is True


def test_estimate_grows_with_steps_and_pixels():
    t = lambda **o: catalog.estimate("video", "standard", dict(frames=60, **o))["seconds"]
    assert t(splat_steps=40_000, splat_px=1600) > t(splat_steps=10_000, splat_px=1600) > t(splat_steps=10_000, splat_px=540)


def test_points_ply_is_float_xyz_with_colors(tmp_path):
    P = np.random.default_rng(0).uniform(-1, 1, (50, 3))
    rgb = np.full((50, 3), 200, np.uint8)
    assert write_points_ply(tmp_path / "p.ply", P, rgb) == 50
    head = (tmp_path / "p.ply").read_bytes()[:300].decode("latin1")
    assert "property float x" in head and "property uchar red" in head and "double" not in head
    pc = trimesh.load(tmp_path / "p.ply")
    assert np.allclose(pc.vertices, P, atol=1e-6) and (np.asarray(pc.colors)[:, 0] == 200).all()


def test_splat_exports_as_standard_ply_and_spz(tmp_path):
    rng = np.random.default_rng(0)
    write_ply(tmp_path / "s.ply", [[*rng.uniform(-1, 1, 3), 0.2, 0.1, 0.0, 3.0, -3, -3, -3, 1, 0, 0, 0] for _ in range(60)])
    p = open_model(tmp_path / "s.ply", tmp_path / "proj")
    out = p.export(tmp_path / "ex", formats=("splat_ply", "spz"))
    assert out["splat_ply"].endswith("splat.ply") and out["spz"].endswith("splat.spz")
    assert "f_dc_0" in (tmp_path / "ex" / "splat.ply").read_bytes()[:2000].decode("latin1")


def test_printable_mesh_closes_an_open_surface(tmp_path):
    open_box = trimesh.creation.box(extents=[2, 1, 1])
    open_box.update_faces(np.arange(len(open_box.faces)) > 1)       # cut a hole in one side
    open_box.remove_unreferenced_vertices()
    open_box.export(tmp_path / "m.glb")
    p = open_model(tmp_path / "m.glb", tmp_path / "proj")
    r = p.printable(width_mm=60, base=True)
    assert r["check"]["watertight"]
    for f in ("stl", "3mf", "obj", "glb"):
        assert (tmp_path / "proj" / "printable" / f"printable.{f}").stat().st_size > 0
    assert abs(r["check"]["size_mm"][0] - 60) < 6
    blender = trimesh.load(r["glb"], force="mesh")
    assert blender.extents.max() < 1.0                   # meters for Blender, not millimeters
