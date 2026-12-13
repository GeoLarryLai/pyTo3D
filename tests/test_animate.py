import numpy as np
from pathlib import Path
import pytest
pycolmap = pytest.importorskip('pycolmap')
from pyto3d import animate, splat
from test_splat import write_ply


def small_scene():
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(pycolmap.Camera.create_from_model_id(1, pycolmap.CameraModelId.SIMPLE_PINHOLE, 60.0, 64, 64))
    for k in range(8):
        a = 2 * np.pi * k / 8
        C = np.array([3 * np.cos(a), 0, 3 * np.sin(a)])
        fwd = -C / 3
        right = np.cross([0, -1, 0], fwd)
        R = np.stack([right / np.linalg.norm(right), np.cross(fwd, right / np.linalg.norm(right)), fwd])
        im = pycolmap.Image(name=f"c4_frame_{k:04d}.jpg", camera_id=1)
        im.image_id = k + 1
        im.points2D = [pycolmap.Point2D([10.0, 10.0]) for _ in range(6)]
        rec.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ C))
    rng = np.random.default_rng(0)
    for i in range(6):
        pid = rec.add_point3D(rng.uniform(-1, 1, 3), pycolmap.Track(), np.array([200, 120, 60], np.uint8))
        for j in (1, 2, 3):
            rec.add_observation(pid, pycolmap.TrackElement(j + i % 3, i))
    return rec


def splat_file(path, seed=0):
    rng = np.random.default_rng(seed)
    rows = [[*rng.uniform(-1, 1, 3), 1.0, 0.5, 0.2, 3.0, -3.0, -3.0, -3.0, 1, 0, 0, 0] for _ in range(300)]
    write_ply(path, rows)
    return path


def test_flight_has_all_phases_and_gentle_speed():
    rec = small_scene()
    C, up, P = animate.scene_from_rec(rec)
    fl = animate.showcase_poses(C, up, P, n_frames=100)
    assert len(fl["pos"]) == len(fl["phase"]) == 100 or abs(len(fl["pos"]) - 100) <= 10
    assert list(dict.fromkeys(fl["phase"])) == list(animate.PHASES)
    assert np.allclose(np.linalg.norm(fl["dirs"], axis=1), 1)
    step = np.linalg.norm(np.diff(fl["pos"], axis=0), axis=1)
    moving = step[step > 1e-4 * fl["radius"]]
    assert len(moving) > 10 and moving.max() < 6 * np.median(moving)      # no jumps while moving


def test_showcase_and_buildup_write_videos(tmp_path):
    rec = small_scene()
    a, b = splat_file(tmp_path / "a.ply", 1), splat_file(tmp_path / "b.ply", 2)
    r = animate.showcase(b, rec, tmp_path / "out", n_frames=14, res="480p")
    assert (tmp_path / "out" / "showcase.mp4").stat().st_size > 0 and (tmp_path / "out" / "showcase.gif").exists()
    r2 = animate.buildup(rec, [a, b], tmp_path / "out", n_sparse=6, n_splat=6, hold=2, res="480p")
    assert r2["frames"] == 14 and (tmp_path / "out" / "buildup.mp4").exists()


def test_combined_video_is_buildup_then_flight_in_one_file(tmp_path):
    rec = small_scene()
    a, b = splat_file(tmp_path / "a.ply", 1), splat_file(tmp_path / "b.ply", 2)
    r = animate.combined(rec, [a, b], tmp_path / "out", n_frames=60, res="360p")
    k = 60 / sum(animate.COMBINED.values())
    assert r["frames"] == sum(max(2, round(v * k)) for v in animate.COMBINED.values())
    assert (tmp_path / "out" / "combined.mp4").stat().st_size > 0 and (tmp_path / "out" / "combined.gif").exists()


def video_size(path):
    import subprocess
    w, h = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
                          capture_output=True, text=True).stdout.strip().split(",")
    return int(w), int(h)


def test_upright_phone_footage_still_gives_a_wide_combined_video(tmp_path):
    rec = small_scene()
    cam = next(iter(rec.cameras.values()))
    cam.width, cam.height = 48, 96                       # an upright phone
    a, b = splat_file(tmp_path / "a.ply", 1), splat_file(tmp_path / "b.ply", 2)
    animate.combined(rec, [a, b], tmp_path / "out", n_frames=60, res="360p")
    assert video_size(tmp_path / "out" / "combined.mp4") == (640, 360)


def test_turntable_writes_a_wide_loop(tmp_path):
    rec = small_scene()
    r = animate.turntable(rec, splat_file(tmp_path / "a.ply", 1), tmp_path / "out", n_frames=6, res="360p")
    assert r["frames"] == 6 and video_size(tmp_path / "out" / "turntable.mp4") == (640, 360)


def test_checkpoint_files_are_listed_oldest_first(tmp_path):
    for n in (1500, 500, 1000):
        (tmp_path / f"ckpt_{n}.ply").write_bytes(b"x")
    assert [p.name for p in splat.checkpoint_files(tmp_path)] == ["ckpt_500.ply", "ckpt_1000.ply", "ckpt_1500.ply"]


def test_resolutions_and_h264_flags():
    assert animate.frame_size("720p") == (1280, 720)
    assert animate.frame_size("480p") == (854, 480)
    assert animate.frame_size("4K") == (3840, 2160)
    assert animate.frame_size("360p", width=48, height=27) == (48, 27)
    with pytest.raises(ValueError):
        animate.frame_size("240p")
    flags = animate.h264_args(14, 300)
    assert flags[:6] == ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    assert flags[-2:] == ["-crf", "26"]
    bit = animate.h264_args(14, 300, target_mb=4)
    assert "-crf" not in bit and "-b:v" in bit
    assert "800k" in animate.h264_args(14, 300, bitrate=800) and "-crf" not in animate.h264_args(14, 300, bitrate=800)


def test_save_video_is_compressed_h264(tmp_path):
    frames = [(np.zeros((48, 84, 3), np.uint8) + np.array([i * 3, 40, 80], np.uint8)) for i in range(16)]
    r = animate.save_video(frames, tmp_path, "clip", fps=8, crf=26)
    mp4 = Path(r["mp4"])
    data = mp4.read_bytes()
    assert b"avc1" in data or b"h264" in data or data.find(b"moov") > 0
    assert data.find(b"moov") < data.find(b"mdat")          # faststart
    r2 = animate.save_video(frames, tmp_path, "small", fps=8, target_mb=0.08)
    assert Path(r2["mp4"]).stat().st_size < 0.2 * 1e6


def test_default_flight_is_slower_and_buildup_is_topdown():
    rec = small_scene()
    C, up, P = animate.scene_from_rec(rec)
    assert animate.showcase_poses.__defaults__[0] == 1086
    assert animate.DEFAULT_FPS == 30
    assert animate.godseye_poses.__defaults__[1] >= 70
    assert animate.godseye_poses.__defaults__[2] <= 0.15
    g = animate.godseye_poses(P, C, up, 40)
    # 45-degree default sweep: positions stay in a tight arc, looking inward
    d0 = g["pos"][-1] - g["pos"][0]
    radial = np.linalg.norm(g["pos"][0] - g["centre"])
    assert np.linalg.norm(d0) < radial                      # not a full trip around
    assert np.allclose(np.linalg.norm(g["dirs"], axis=1), 1)


def test_showcase_accepts_480p_and_caption(tmp_path):
    rec = small_scene()
    b = splat_file(tmp_path / "b.ply", 2)
    r = animate.showcase(b, rec, tmp_path / "out2", n_frames=12, res="480p", fps=8, caption="Test caption")
    # 480p is 854x480; pad may make even dims
    import cv2
    cap = cv2.VideoCapture(r["mp4"])
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    assert (w, h) == (854, 480)


def test_look_around_and_pullback_ending():
    rec = small_scene()
    C, up, P = animate.scene_from_rec(rec)
    fl = animate.showcase_poses(C, up, P, n_frames=220)
    names = list(dict.fromkeys(fl["phase"]))
    assert names == list(animate.PHASES)
    assert "lift" not in names and "fly_out" not in names
    for ph in ("look_start", "look_end"):
        p = fl["pos"][np.array(fl["phase"]) == ph]
        assert np.linalg.norm(p - p[0], axis=1).max() < 0.05 * fl["radius"]
        d = fl["dirs"][np.array(fl["phase"]) == ph]
        # a full turn: some frame looks nearly the opposite way
        assert (d * d[0]).sum(-1).min() < -0.5
    # the start look closes on itself; the end look finishes on the pull-back direction
    d = fl["dirs"][np.array(fl["phase"]) == "look_start"]
    assert (d[-1] * d[0]).sum() > 0.8
    assert "look_mid" not in names and "path2" not in names
    # in-place 360s are pitched up (look_end settles onto the pull-back look at the end)
    d = fl["dirs"][np.array(fl["phase"]) == "look_start"]
    assert float(np.mean(d @ fl["up"])) > 0.35
    end = fl["dirs"][np.array(fl["phase"]) == "look_end"]
    assert float(np.mean((end[: max(2, int(0.8 * len(end)))] @ fl["up"]))) > 0.35
    pull = fl["dirs"][np.array(fl["phase"]) == "pullback"]
    assert (pull * pull[0]).sum(-1).min() > 0.92                      # no rotation on the pull-back
    last = fl["pos"][-1] - fl["centre"]
    elev = np.degrees(np.arctan2(last @ fl["up"], np.linalg.norm(last - (last @ fl["up"]) * fl["up"])))
    assert 42 < elev < 58                                             # less steep than the old 63° look-down
    # orbit2 is one 360 with no zoom-out after it settles
    o2 = fl["pos"][np.array(fl["phase"]) == "orbit2"]
    rel = o2 - fl["centre"]
    dist = np.linalg.norm(rel, axis=1)
    assert dist[int(0.2 * len(dist)):].std() / max(dist[-1], 1e-9) < 0.04
    up = fl["up"]
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.1:
        a = np.cross(up, [0.0, 0.0, 1.0])
    a = a / np.linalg.norm(a)
    b = np.cross(up, a)
    horiz = rel - (rel @ up)[:, None] * up
    ang = np.unwrap(np.arctan2(horiz @ b, horiz @ a))
    assert 0.85 * 2 * np.pi < abs(ang[-1] - ang[0]) < 1.15 * 2 * np.pi


def test_phase_budgets_match_the_split():
    rec = small_scene()
    C, up, P = animate.scene_from_rec(rec)
    fl = animate.showcase_poses(C, up, P, n_frames=1086)
    counts = {k: fl["phase"].count(k) for k in animate.PHASES}
    assert sum(counts.values()) == 1086
    assert "orbit" not in counts                          # no second god's-eye orbit after fly-in
    # the two in-place 360s share a pace (5.5 s at 30 fps = 165 frames)
    assert abs(counts["look_start"] - counts["look_end"]) <= 2
    assert 155 <= counts["look_start"] <= 175
    assert counts["orbit2"] == 240                        # final orbit stays 8 s
    assert counts["path"] == 240                                # 8 s of path travel
    assert 140 <= counts["establish"] <= 160
    assert 40 <= counts["fly_in"] <= 50
    assert 40 <= counts["pullback"] <= 50


def test_outside_views_use_the_buildup_cull():
    # same opacity floor and size cap as the finished build-up splat; mid-opacity fill is dropped
    rng = np.random.default_rng(0)
    n = 400
    xyz = rng.normal(0, 1, (n, 3)).astype(np.float32)
    op = np.concatenate([np.full(200, 0.06), np.full(120, 0.2), np.full(80, 0.02)]).astype(np.float32)
    cov = np.zeros((n, 3, 3), np.float32)
    for i in range(3):
        cov[:, i, i] = 0.001
    G = dict(xyz=xyz, op=op, cov=cov, dc=np.zeros((n, 3), np.float32), rest=np.zeros((n, 3, 0), np.float32))
    built = animate._cull(G, animate.OUTSIDE_OPACITY, animate.OUTSIDE_MAX_SIZE, 10.0)
    solid = animate._prepare_outside(G, 10.0)
    loose = animate._cull(G, 0.035, 0.12, 10.0)
    assert solid["op"].size == built["op"].size
    assert (solid["op"] > 0.1).all()
    assert solid["op"].size == 120          # mid-opacity and faint gaussians are dropped
    assert loose["op"].size > solid["op"].size


def test_cli_and_run_can_make_both_animations(monkeypatch, tmp_path):
    from pyto3d import pipeline, cli
    calls = []

    class Fake:
        kind, scale = "video", {}
        files = {"splat": "x.ply"}
        timer = type("T", (), {"total": lambda s: 0, "rows": []})()
        def __init__(self, *a, **k): pass
        def preview(self): pass
        def build(self): pass
        def export(self): pass
        def animate(self, kind): calls.append(kind)
    monkeypatch.setattr(pipeline, "Project", Fake)
    pipeline.run("a.mp4", tmp_path, animations=("showcase", "buildup"))
    assert calls == ["showcase", "buildup"]
    calls.clear()
    assert cli.main([str(tmp_path / "a.mp4"), "-o", str(tmp_path), "--animations", "all"]) == 0
    assert calls == ["combined", "showcase", "buildup"]
    calls.clear()
    assert cli.main([str(tmp_path / "a.mp4"), "-o", str(tmp_path), "--animations"]) == 0
    assert calls == ["combined"]                       # one combined video is the default output
    calls.clear()
    assert cli.main([str(tmp_path / "a.mp4"), "-o", str(tmp_path), "--animations", "separate"]) == 0
    assert calls == ["showcase", "buildup"]
    pipeline.run("a.mp4", tmp_path)
    assert calls == ["showcase", "buildup"]            # none by default


def test_near_points_drops_floaters():
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 1, (500, 3))
    near = pts[:50] + 0.005
    far = np.array([[5.0, 5.0, 5.0], [-3.0, 0.5, 0.5], [0.5, 0.5, 2.0]])
    keep = animate.near_points(np.vstack([near, far]), pts, cell=0.05, dilate=2)
    assert keep[:50].all() and not keep[50:].any()


def test_buildup_works_for_point_only_projects(tmp_path):
    import trimesh
    rng = np.random.default_rng(0)
    az = rng.uniform(-1.2, 1.2, 4000); r = rng.uniform(2, 8, 4000); h = rng.uniform(-1, 2, 4000)
    xyz = np.stack([r * np.sin(az), h, -r * np.cos(az)], 1)          # viewer coords: y up, looking down -z
    rgb = rng.integers(0, 255, (4000, 3), dtype=np.uint8)
    ply = tmp_path / "points.ply"
    trimesh.PointCloud(xyz, colors=np.c_[rgb, np.full(4000, 255)]).export(str(ply))
    r = animate.buildup_points(ply, tmp_path / "anim", n_frames=12, hold=2, width=160, height=90)
    assert Path(r["mp4"]).stat().st_size > 0 and Path(r["gif"]).exists()


def test_run_makes_only_the_buildup_without_a_splat(monkeypatch, tmp_path):
    from pyto3d import pipeline
    calls = []

    class Fake:
        kind, scale = "panorama", {}
        files = {"points": "points.ply"}
        def __init__(self, *a, **k): pass
        def preview(self): pass
        def build(self): pass
        def export(self): pass
        def animate(self, kind): calls.append(kind)
    monkeypatch.setattr(pipeline, "Project", Fake)
    pipeline.run("p.jpg", tmp_path, animations=("showcase", "buildup"))
    assert calls == ["buildup"]


def test_godseye_frames_the_walked_area_not_far_background():
    rng = np.random.default_rng(0)
    path = np.stack([np.linspace(0, 10, 50), np.zeros(50), np.zeros(50)], 1)
    near = path[rng.integers(0, 50, 3000)] + rng.normal(0, 1, (3000, 3)) * [1, 1, 0.3]
    tower = np.array([60.0, 0, 0]) + rng.normal(0, 3, (3000, 3)) * [1, 1, 8]     # big, far, tall
    pts = np.vstack([near, tower])
    up = np.array([0, 0, 1.0])
    plain = animate.godseye_poses(pts, path, up, 10)
    focused = animate.godseye_poses(pts, path, up, 10, focus_pct=75)
    assert np.linalg.norm(focused["centre"][:2] - [5, 0]) < 3 < np.linalg.norm(plain["centre"][:2] - [5, 0]) or \
        focused["radius"] < 0.5 * plain["radius"]


def test_lens_cut_drops_blobs_at_the_camera_but_keeps_the_scene():
    xyz = np.array([[0, 0, 0.05], [0, 0, 5.0], [0, 0, 3.0]])
    cov = np.stack([np.eye(3) * 1e-4, np.eye(3) * 1e-4, np.eye(3) * 4.0])       # near tiny, far small, mid huge
    G = {"xyz": xyz, "cov": cov, "op": np.ones(3)}
    out = animate._lens_cut(G, np.zeros(3), np.array([0, 0, 1.0]), f=500.0, radius=10.0)
    assert out["xyz"].tolist() == [[0, 0, 5.0]]
