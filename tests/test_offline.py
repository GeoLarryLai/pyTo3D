import os, subprocess, sys
import pytest


def test_import_and_basics_work_offline_without_downloads(tmp_path):
    """Importing pyto3d downloads nothing; with PYTO3D_OFFLINE=1 a missing download stops with a clear message."""
    env = dict(os.environ, PYTO3D_OFFLINE="1", PYTO3D_CACHE=str(tmp_path / "cache"), PYTO3D_MODELS=str(tmp_path / "models"),
               HF_HOME=str(tmp_path / "hf"), TORCH_HOME=str(tmp_path / "torch"))
    env.pop("PYTO3D_BRUSH", None)
    code = """
import socket
def no_net(*a, **k):
    raise AssertionError("network used")
socket.socket.connect = no_net
socket.create_connection = no_net
import pyto3d
from pyto3d import models, splat, inputs, resources, catalog
assert models.offline()
resources.machine(); catalog.status()
for fn in (lambda: splat.brush_path(), lambda: models.download_file("https://example.org/x.pth", models.models_dir() / "x.pth")):
    try:
        fn()
    except RuntimeError as e:
        assert "Offline mode is on" in str(e), e
    else:
        raise AssertionError("expected an offline error")
print("ok")
"""
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]
