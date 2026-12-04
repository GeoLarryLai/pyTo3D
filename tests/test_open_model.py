import json
import numpy as np
import trimesh
from pyto3d.pipeline import Project, open_model
from test_splat import write_ply


def test_open_model_loads_a_glb_into_the_viewer_without_building(tmp_path):
    src = tmp_path / "box.glb"
    trimesh.creation.box(extents=[2, 1, 1]).export(src)
    p = open_model(src, tmp_path / "view")
    assert "build" in p.done and "preview" in p.done
    assert (tmp_path / "view" / "mesh.glb").exists()
    lo, hi = p.bbox()
    assert hi[0] - lo[0] == 2 or abs((hi[0] - lo[0]) - 2) < 1e-5


def test_open_model_reopens_a_project_folder(tmp_path):
    src = tmp_path / "box.glb"
    trimesh.creation.box(extents=[2, 1, 1]).export(src)
    first = open_model(src, tmp_path / "view")
    again = open_model(tmp_path / "view")
    assert "build" in again.done and again.files.get("glb")


def test_export_default_writes_spz_for_a_splat(tmp_path):
    from pyto3d.pipeline import Project
    # Build a minimal project-like object by opening a splat
    ply = tmp_path / "splat.ply"
    rng = np.random.default_rng(0)
    rows = [[*rng.uniform(-1, 1, 3), 0.2, 0.1, 0.0, 3.0, -3, -3, -3, 1, 0, 0, 0] for _ in range(60)]
    write_ply(ply, rows)
    p = open_model(ply, tmp_path / "s")
    out = p.export(tmp_path / "export", formats=("splat",), compress=True)
    assert out["splat_format"] == "spz" and out["splat"].endswith(".spz")
    raw = p.export(tmp_path / "export_raw", formats=("splat",), compress=False)
    assert raw["splat_format"] == "ply" and raw["splat"].endswith(".ply")
    assert (tmp_path / "export" / "splat.spz").stat().st_size < (tmp_path / "export_raw" / "splat.ply").stat().st_size


def test_from_folder_skips_a_finished_preview(tmp_path, make_image):
    img = make_image(32, 24, "tiny.jpg")
    folder = tmp_path / "work"
    p = Project(img, folder, kind="photo")
    # pretend preview already finished
    prev = folder / "preview_depth.png"
    prev.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 8)
    p.files["preview"] = str(prev)
    p.done.add("preview")
    p.data["frames"] = {"count": 1}
    p._save()
    q = Project.from_folder(folder)
    assert "preview" in q.done
    q.preview()  # should resume, not crash
    assert q.files["preview"] == str(prev)
