import time
import numpy as np
import trimesh
from fastapi.testclient import TestClient
from pyto3d import tools
from pyto3d.app import create_app
from pyto3d.pipeline import open_model
from test_splat import write_ply


def holey_sphere():
    tm = trimesh.creation.icosphere(subdivisions=3)
    tm.visual.vertex_colors = np.tile([200, 100, 50, 255], (len(tm.vertices), 1))
    tm.update_faces(np.arange(len(tm.faces)) > 20)         # a hole
    tm.remove_unreferenced_vertices()
    crumb = trimesh.creation.box(extents=[0.03] * 3)
    crumb.apply_translation([3, 0, 0])
    return trimesh.util.concatenate([tm, crumb])


def test_repair_fills_holes_drops_crumbs_and_simplifies_with_before_after():
    tm = holey_sphere()
    out, before, after = tools.repair_mesh(tm, fill_holes=True, small_pieces=True, simplify=0.5)
    assert before["open_edges"] > 0 and before["pieces"] == 2
    assert after["open_edges"] == 0 and after["pieces"] == 1
    assert after["faces"] < before["faces"] * 0.7
    assert out.visual.kind == "vertex"


def test_repair_options_are_each_optional():
    tm = holey_sphere()
    out, before, after = tools.repair_mesh(tm)
    assert before == after


def test_floaters_are_found_in_a_point_cloud():
    rng = np.random.default_rng(1)
    P = np.vstack([rng.normal(size=(500, 3)) * 0.1, [[5, 5, 5], [-6, 4, 2]]])
    keep = tools.floater_mask(P)
    assert keep[:500].mean() > 0.9 and not keep[500:].any()


def test_cloud_to_mesh_makes_a_colored_surface():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(8000, 3))
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    tm = tools.cloud_to_mesh(P, np.full((8000, 3), 90, np.uint8), depth=6)
    assert len(tm.faces) > 100 and tm.visual.kind == "vertex"


def test_project_repair_and_convert_for_a_splat(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(3000, 3)); pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    rows = [[*p, 0.05, 0.05, 0.05, 3.0, -3, -3, -3, 1, 0, 0, 0] for p in pts] + [[9, 9, 9, 0.05, 0.05, 0.05, 3.0, -3, -3, -3, 1, 0, 0, 0]]
    ply = tmp_path / "s.ply"
    write_ply(ply, rows)
    p = open_model(ply, tmp_path / "w")
    r = p.repair(floaters=True)
    assert r["kind"] == "points" and r["after"]["points"] < r["before"]["points"]
    c = p.convert(depth=6)
    assert not c["skipped"] and p.files["glb"] and "convert" in p.done
    assert p.convert()["skipped"]                               # already a mesh
    out = p.export(tmp_path / "e", formats=("glb", "obj", "ply"), compress=False)
    assert out["obj"].endswith(".obj") and (tmp_path / "e" / "model.obj").exists()


def test_app_repair_convert_estimate_and_print_routes(tmp_path):
    c = TestClient(create_app(str(tmp_path / "p"), allowed_hosts=["testserver"]))
    src = tmp_path / "h.glb"
    holey_sphere().export(src)
    j = c.post("/api/open_model", files={"file": ("h.glb", src.read_bytes(), "model/gltf-binary")}).json()
    assert j["has_mesh"] and j["repair"] is None

    def wait(job):
        while job["state"] == "running":
            time.sleep(0.1)
            job = c.get(f"/api/jobs/{job['id']}").json()
        assert job["state"] == "done", job["error"]
        return job["result"]

    r = wait(c.post(f"/api/{j['id']}/repair", json={"fill_holes": True, "floaters": True, "simplify": 0.5}).json())
    assert r["repair"]["after"]["open_edges"] == 0 and "repair" in r["done"]
    e = c.post("/api/estimate", json={"kind": "convert", "options": {"points": 200000}}).json()
    assert e["seconds"] > 0 and "Quality varies" in e["note"]
    pr = wait(c.post(f"/api/{j['id']}/print", json={"shape": "model", "width_mm": 60, "formats": ["3mf", "stl"]}).json())
    assert pr["print"]["3mf"] and pr["print"]["check"]["size_mm"]


def test_landing_and_flow_use_model_tools(tmp_path):
    c = TestClient(create_app(str(tmp_path / "p"), allowed_hosts=["testserver"]))
    html = c.get("/").text
    assert "Model tools" in html and "Repair · convert · export" in html and "Open model" not in html
    js = c.get("/static/app.js").text
    for s in ("Continue in Model tools", "For Blender / 3D apps", "For 3D printing", "stepRepair", "stepConvert", "Quality varies"):
        assert s in js
    assert "stepPrint" not in js


def test_animation_estimate_grows_with_size_and_the_app_exposes_start_camera_and_animations(tmp_path):
    from pyto3d import catalog
    small = catalog.estimate("animate", options={"res": "360p", "frames": 120})
    big = catalog.estimate("animate", options={"res": "4k", "frames": 1446})
    assert 0 < small["seconds"] < big["seconds"] and big["ram_gb"] >= small["ram_gb"]
    c = TestClient(create_app(str(tmp_path / "p"), allowed_hosts=["testserver"]))
    assert 'id="camStart"' in c.get("/").text
    js = c.get("/static/app.js").text
    assert "<h3>Animations</h3>" in js and "vidFrames" in js and "toStartCamera" in js
    assert "S.layer === 'mesh' ? (V.objs.mesh" in js          # walking in splat view needs no mesh


def test_start_camera_is_none_without_cameras(tmp_path):
    ply = tmp_path / "s.ply"
    rows = [[0, 0, 0, 0.1, 0.1, 0.1, 3.0, -3, -3, -3, 1, 0, 0, 0] for _ in range(60)]
    write_ply(ply, rows)
    p = open_model(ply, tmp_path / "w")
    assert p.start_camera() is None
