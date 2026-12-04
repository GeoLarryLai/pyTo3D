from pyto3d import catalog, models


def test_catalog_lists_known_models_with_licenses():
    ids = {i["id"] for i in catalog.ITEMS}
    assert {"da3-small", "da3-base", "sam2-tiny", "sam2-small", "aliked", "lightglue"}.issubset(ids)
    for i in catalog.ITEMS:
        assert i["mb"] > 0 and i["license"] and i["purpose"]
    st = catalog.status()
    assert len(st) == len(catalog.ITEMS) and "present" in st[0]


def test_recommend_picks_small_on_8gb_and_base_on_24gb():
    small = catalog.recommend("photo", dict(ram_gb=8, device="cpu"))
    assert small["model"] == "small" and "8" in small["reason"]
    big = catalog.recommend("photo", dict(ram_gb=24, device="mps"))
    assert big["model"] == "base" and "24" in big["reason"]
    pano = catalog.recommend("pano360", dict(ram_gb=16, device="cpu"))
    assert pano["method"] == "da360"


def test_estimate_warns_when_memory_is_tight(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTO3D_CACHE", str(tmp_path / "c"))
    e = catalog.estimate("photo", "standard", dict(model="small"),
                         machine=dict(ram_gb=4, free_gb=1.2, device="cpu"))
    assert e["seconds"] >= 5 and e["ram_gb"] > 0 and e["disk_gb"] > 0
    assert e["ok"] is False and e["warnings"]


def test_offline_mode_blocks_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTO3D_CACHE", str(tmp_path / "c"))
    monkeypatch.setenv("PYTO3D_OFFLINE", "1")
    # models.offline reads the env each call
    assert models.offline()
    try:
        catalog.download("sam2-tiny")
        raised = False
    except RuntimeError as e:
        raised = True
        assert "offline" in str(e).lower()
    assert raised
