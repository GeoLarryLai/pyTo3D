import pytest
from pyto3d import inputs


@pytest.mark.parametrize("w,h,kind", [(800, 600, "photo"), (600, 800, "photo"), (1200, 400, "panorama"), (1000, 500, "pano360")])
def test_photo_shapes_are_recognized(make_image, w, h, kind):
    d = inputs.detect(make_image(w, h))
    assert d["kind"] == kind
    assert d["sentence"].endswith("Not right? Pick another.")


def test_360_photo_sentence_names_the_ratio(make_image):
    assert inputs.detect(make_image(1000, 500))["sentence"] == "Looks like a 360 photo (2:1). Not right? Pick another."


@pytest.mark.parametrize("w,h,kind", [(320, 180, "video"), (320, 160, "video360")])
def test_videos_are_recognized(make_video, w, h, kind):
    assert inputs.detect(make_video(w, h))["kind"] == kind


def test_scan_files_and_unknown_files(tmp_path):
    (tmp_path / "room.obj").write_text("v 0 0 0\n")
    assert inputs.detect(tmp_path / "room.obj")["kind"] == "scan"
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ValueError):
        inputs.detect(tmp_path / "notes.txt")


def test_photo_focal_length_falls_back_to_phone_default(make_image):
    im, info = inputs.load_photo(make_image(1400, 1050), long_side=700)
    assert max(im.size) <= 700 and im.width % 14 == 0
    assert info["focal_source"].startswith("assumed")
    assert info["focal_px"] == pytest.approx(26 / 36 * max(im.size))


def test_video_types_report_a_missing_pycolmap_with_the_conda_line(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert inputs.colmap_ok() is False
    with pytest.raises(RuntimeError, match="conda install -c conda-forge pycolmap"):
        inputs.require_colmap()
