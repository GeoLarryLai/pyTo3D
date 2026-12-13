import cv2
import numpy as np
import pytest
from pyto3d import video360 as v


def test_rig_matches_colmap_panorama_rig():
    pytest = __import__('pytest'); pytest.importorskip('pycolmap'); from pycolmap import panorama
    theirs = panorama.get_virtual_rotations(4, (-35.0, 0.0, 35.0))
    for a, b in zip(theirs, v.rig_rotations()):
        assert np.allclose(np.asarray(a), b)


def test_matching_settings():
    assert v.names()[0] == "kp512_self_wide"
    assert v.resolve("kp512_self_wide").keypoints == 512
    m = v.resolve(dict(preset="kp512_self_wide", keypoints=256, offsets=[1, 2]))
    assert m.keypoints == 256 and m.offsets == (1, 2)
    v.register("mine", lambda feats, pairs, device: {})
    assert callable(v.resolve("mine")) and "mine" in v.names()
    with pytest.raises(ValueError):
        v.resolve("nope")


def test_pairs_use_same_view_offsets_and_loop_across_cuts():
    files = [f"f{i}.jpg" for i in range(12)]
    plain = v.make_pairs(files, (1, 3), [], 2)
    assert ("pano_camera5/f0.jpg", "pano_camera5/f1.jpg") in plain
    assert ("pano_camera5/f0.jpg", "pano_camera5/f3.jpg") in plain
    assert all(a.split("/")[0] == b.split("/")[0] for a, b in plain)
    looped = v.make_pairs(files, (1,), [6], 2)
    cross = [p for p in looped if p not in plain and int(p[0].split("f")[-1][:-4]) < 6 <= int(p[1].split("f")[-1][:-4])]
    assert cross and all(int(p[1].split("f")[-1][:-4]) - int(p[0].split("f")[-1][:-4]) <= 3 for p in cross)
    # same-pitch yaw neighbours only: view 0 pairs with 0, 1 and 3, never with another pitch
    assert ("pano_camera0/f5.jpg", "pano_camera1/f6.jpg") in looped
    assert ("pano_camera0/f5.jpg", "pano_camera4/f6.jpg") not in looped


def test_cuts_are_found_where_the_whole_picture_changes(tmp_path):
    rng = np.random.default_rng(3)
    scenes = [cv2.GaussianBlur(rng.integers(0, 255, (64, 128, 3), dtype=np.uint8), (0, 0), 3) for _ in range(2)]
    files = []
    for i in range(20):
        im = scenes[0 if i < 11 else 1].astype(np.int16) + rng.integers(-3, 3, (64, 128, 3))
        p = tmp_path / f"{i:02d}.png"
        cv2.imwrite(str(p), np.clip(im, 0, 255).astype(np.uint8))
        files.append(p)
    assert v.find_cuts(files) == [11]
    assert v.find_cuts(files[:5]) == []


def test_each_view_owns_its_part_and_the_nadir_is_masked():
    grids, owner, nadir, axes = v.view_layout(48)
    assert grids.shape == (12, 48, 48, 2) and owner.shape == (12, 48, 48)
    assert owner[:, 24, 24].all() and 0.1 < owner.mean() < 0.9            # the centre is always its own; the edges are shared
    assert nadir[:4].any() and not nadir[4:].any()                         # only the downward row sees the tripod


def test_a_failing_gpu_stage_runs_again_on_the_cpu():
    seen = []

    def stage(device):
        seen.append(device)
        if device != "cpu":
            raise RuntimeError("operation not implemented")
        return "ok"
    with pytest.warns(UserWarning, match="CPU"):
        assert v._with_fallback("mps", stage) == "ok"
    assert seen == ["mps", "cpu"]
    with pytest.raises(RuntimeError):
        v._with_fallback("cpu", lambda d: (_ for _ in ()).throw(RuntimeError("real error")))


def test_fast_matching_skips_longer_gaps_after_a_miss(monkeypatch):
    import torch
    from pyto3d import video360 as v
    from pyto3d._vendor import lightglue

    seen = []

    class FakeGlue(torch.nn.Module):                       # matches when both views show the same scene id
        def __init__(self, **kw):
            super().__init__()

        def forward(self, d):
            a, b = d["image0"]["descriptors"][:, 0, 0], d["image1"]["descriptors"][:, 0, 0]
            seen.append(len(a))
            n = d["image0"]["keypoints"].shape[1]
            same = (a == b) & (a > 0)
            return {"matches0": torch.where(same[:, None], torch.arange(n)[None], torch.full((1, n), -1))}

    monkeypatch.setattr(lightglue, "LightGlue", FakeGlue)
    files = [f"f{i}.jpg" for i in range(10)]
    scene = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1]                   # frame 0 is blank (sky): it matches nothing
    feats = {f"pano_camera0/{f}": (np.random.rand(40, 2).astype(np.float32) * 50, np.full((40, 128), s, np.float32))
             for f, s in zip(files, scene)}
    pairs = v.make_pairs(files, (1, 3, 8), [], 2, layout="cube_6")
    pairs = [p for p in pairs if p[0].startswith("pano_camera0/")]
    gaps = {(a, b): files.index(b.split("/")[1]) - files.index(a.split("/")[1]) for a, b in pairs}
    full = v.match_lightglue(feats, pairs, 40, 64, batch=1)
    n_full = len(seen)
    seen.clear()
    fast = v.match_lightglue(feats, pairs, 40, 64, batch=1, gaps=gaps)
    assert set(fast) == set(full)                            # same matched pairs
    assert len(seen) == n_full - 2                           # frame 0's gaps 3 and 8 were skipped
