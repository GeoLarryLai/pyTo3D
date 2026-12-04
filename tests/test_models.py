import pytest
from pyto3d import models


def test_restricted_models_need_explicit_license_acceptance():
    for name in ("da3-large", "da360-large"):
        with pytest.raises(models.LicenseNotAccepted):
            (models.load_da3 if name.startswith("da3") else models.load_da360)(name)


def test_default_models_are_the_open_ones():
    assert set(models.DA3) == {"small", "base", "metric-large", "mono-large"}
    assert list(models.DA360) == ["small"]


def test_cache_folder_can_be_moved(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTO3D_CACHE", str(tmp_path / "c"))
    assert models.cache_dir() == tmp_path / "c" and (tmp_path / "c").is_dir()


def test_models_folder_and_offline_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTO3D_MODELS", str(tmp_path / "m"))
    monkeypatch.delenv("PYTO3D_OFFLINE", raising=False)
    assert models.models_dir() == tmp_path / "m" and (tmp_path / "m").is_dir()
    assert models.offline() is False
    monkeypatch.setenv("PYTO3D_OFFLINE", "1")
    assert models.offline() is True
