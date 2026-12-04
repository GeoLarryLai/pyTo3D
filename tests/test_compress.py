import numpy as np
from pyto3d import compress
from test_splat import write_ply


def _splat(path, n=80):
    rng = np.random.default_rng(2)
    rows = [[*rng.uniform(-2, 2, 3), *rng.normal(0, 0.4, 3), 2.0, -2.5, -2.5, -2.5, 1, 0, 0, 0] for _ in range(n)]
    write_ply(path, rows)
    return path


def test_spz_is_much_smaller_than_raw_ply_and_round_trips(tmp_path):
    ply = _splat(tmp_path / "splat.ply")
    spz = tmp_path / "splat.spz"
    compress.write_spz(ply, spz)
    raw = ply.stat().st_size
    packed = spz.stat().st_size
    assert packed < raw * 0.6 and packed > 16
    back = tmp_path / "back.ply"
    compress.spz_to_ply(spz, back)
    G = compress.read_spz(spz)
    assert len(G["xyz"]) == 80
    # positions survive 24-bit quantisation to a millimetre or so
    import struct
    with open(ply, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            hdr += f.readline()
        names = [l.split()[2] for l in hdr.decode().splitlines() if l.startswith("property")]
        n = 80
        a = np.frombuffer(f.read(), "<f4").reshape(n, len(names))
    orig = np.stack([a[:, names.index(c)] for c in "xyz"], 1)
    assert np.allclose(G["xyz"], orig, atol=2e-3)


def test_is_splat_ply(tmp_path):
    _splat(tmp_path / "s.ply")
    assert compress.is_splat_ply(tmp_path / "s.ply")
    (tmp_path / "empty.ply").write_text("ply\nformat ascii 1.0\nelement vertex 0\nend_header\n")
    assert not compress.is_splat_ply(tmp_path / "empty.ply")


def test_write_glb_uses_draco_when_compress_is_on(tmp_path):
    import trimesh
    tm = trimesh.creation.box(extents=[1, 1, 1])
    path, used = compress.write_glb(tm, tmp_path / "m.glb", compress=True)
    assert (tmp_path / "m.glb").stat().st_size > 0
    assert used is True
    _, plain = compress.write_glb(tm, tmp_path / "plain.glb", compress=False)
    assert plain is False
    assert (tmp_path / "plain.glb").stat().st_size > 0
