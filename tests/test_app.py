import pytest
from fastapi.testclient import TestClient
from pyto3d.app import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(str(tmp_path / "projects"), allowed_hosts=["testserver"])
    app.state.testing = True
    return TestClient(app)


def test_start_page_has_logo_cards_drop_zone_and_credits(client):
    html = client.get("/").text
    for s in ('src="/static/logo.png"', "Photo types", "Video types", "Model tools", 'id="drop"',
              'id="cardModel"', 'id="navPanel"', "Enter VR", "Models",
              "Project by Larry Syu-Heng Lai, PhD.", "AGPL-3.0 or later license"):
        assert s in html


def test_opening_a_file_detects_its_type(client, make_image):
    p = make_image(1000, 500, "room.jpg")
    r = client.post("/api/open", files={"file": ("room.jpg", p.read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    j = r.json()
    assert j["kind"] == "pano360" and j["done"] == ["open"]
    assert client.get(j["files"]["source"]).status_code == 200
    j2 = client.post(f"/api/{j['id']}/kind", json={"kind": "panorama"}).json()
    assert j2["kind"] == "panorama"


def test_files_outside_a_project_are_not_served(client):
    assert client.get("/files/abc/../../etc/passwd").status_code == 404


def test_other_hosts_are_refused(tmp_path):
    c = TestClient(create_app(str(tmp_path / "p")), base_url="http://evil.example")
    assert c.get("/api/info").status_code == 400


def test_360_video_is_a_normal_choice_and_videos_need_a_splat(client, make_video):
    info = client.get("/api/info").json()
    assert "kp512_self_wide" in info["matching360"]
    p = make_video(320, 160, name="tour.mp4")
    j = client.post("/api/open", files={"file": ("tour.mp4", p.read_bytes(), "video/mp4")}).json()
    assert j["kind"] == "video360" and j["options"]["matching"] == "kp512_self_wide"
    r = client.post(f"/api/{j['id']}/animate", json={"kind": "showcase"})
    assert r.status_code == 400 and "splat" in r.json()["detail"]
    assert client.post(f"/api/{j['id']}/animate", json={"kind": "nope"}).status_code == 400
    js = client.get("/static/app.js").text
    assert "coming later" not in js and "data-anim" in js
    assert "720p" in js and "vidRes" in js
    assert "720p" in client.get("/api/info").json()["video_res"]


def test_favicon_and_header_icon_are_the_app_mark(client):
    r = client.get("/favicon.ico")
    assert r.status_code == 200 and r.content[:4] == b"\x00\x00\x01\x00"
    assert client.get("/static/favicon-32.png").status_code == 200
    assert client.get("/static/icon.png").status_code == 200
    html = client.get("/").text
    assert 'href="/favicon.ico"' in html and 'href="/static/favicon-32.png"' in html
    assert 'src="/static/icon.png"' in html


def test_info_includes_models_and_recommendations(client):
    j = client.get("/api/info").json()
    assert j["models"] and j["recommend"]["photo"]["model"] in {"small", "base"}
    assert "offline" in j and "models_dir" in j
    ids = {m["id"] for m in j["models"]}
    assert "sam2-tiny" in ids and "da3-small" in ids


def test_app_js_has_navigate_compress_and_keeps_video_size_controls(client):
    js = client.get("/static/app.js").text
    html = client.get("/").text
    assert "data-nav=\"orbit\"" in html and "data-nav=\"walk\"" in html
    assert "id=\"enterVR\"" in html and "hidden" in html.split("id=\"enterVR\"")[1][:20]
    assert "isSessionSupported" in js and "immersive-vr" in js
    assert "expCompress" in js and "vidRes" in js  # model compress toggle, plus existing video size
    assert "Capture tips" in js


def test_heic_and_draco_options_are_enabled(client):
    j = client.get("/api/info").json()
    assert j["heic"] is True and j["draco"] is True
    js = client.get("/static/app.js").text
    html = client.get("/").text
    assert 'data-accept="image/*,.heic,.heif"' in html
    assert "pip install pi-heif" not in js
    assert "pip install DracoPy" not in js
    assert "Meshes are Draco-compressed GLB." in js
    assert "S.info?.draco === false" not in js
    assert "S.info.heic === false" not in js


def test_open_model_route_loads_a_glb(client, tmp_path):
    import trimesh
    src = tmp_path / "box.glb"
    trimesh.creation.box(extents=[1, 1, 1]).export(src)
    r = client.post("/api/open_model", files={"file": ("box.glb", src.read_bytes(), "model/gltf-binary")})
    assert r.status_code == 200
    j = r.json()
    assert "build" in j["done"] and j["files"].get("glb")


def test_files_of_a_project_folder_opened_from_elsewhere_are_served(tmp_path):
    import numpy as np
    from fastapi.testclient import TestClient
    from pyto3d.app import create_app
    from pyto3d import mesh
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    mesh.save_points(folder / "points.ply", np.random.rand(50, 3), np.full((50, 3), 200, np.uint8))
    (folder / "project.json").write_text('{"source": "x.png", "kind": "photo", "done": ["open", "preview", "build"], '
                                         f'"files": {{"points": "{folder / "points.ply"}", "splat": "{folder / "points.ply"}"}}}}')
    import cv2
    cv2.imwrite(str(folder / "x.png"), np.zeros((20, 20, 3), np.uint8))
    c = TestClient(create_app(str(tmp_path / "proj")), base_url="http://127.0.0.1")
    j = c.post("/api/open_path", json={"path": str(folder)}).json()
    assert "files" in j, j
    assert c.get(j["files"]["points"]).status_code == 200


def test_info_tells_the_page_whether_video_types_can_run(client, monkeypatch):
    assert isinstance(client.get("/api/info").json()["colmap"], bool)
    monkeypatch.setattr("pyto3d.inputs.colmap_ok", lambda: False)
    assert client.get("/api/info").json()["colmap"] is False
    js = client.get("/static/app.js").text
    assert "S.info.colmap === false" in js and "conda install -c conda-forge pycolmap" in js
