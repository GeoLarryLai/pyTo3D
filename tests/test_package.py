from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def shipped():
    for p in [ROOT / "README.md", ROOT / "NOTICE", ROOT / "pyproject.toml", *(ROOT / "src").rglob("*"), *(ROOT / "notebooks").rglob("*.ipynb")]:
        if p.is_file() and p.suffix in {".py", ".md", ".toml", ".html", ".js", ".css", ".ipynb", ""}:
            yield p


def test_no_local_paths_in_shipped_files():
    bad = [p.name for p in shipped() if any(s in p.read_text(errors="ignore") for s in ("/workspace", "/home/", "/Users/"))]
    assert bad == []


def test_depth_anything_3_is_vendored_and_has_its_license():
    from pyto3d.models import _import_da3
    _import_da3()
    import depth_anything_3
    root = Path(depth_anything_3.__file__).resolve().parent
    assert root.parts[-2:] == ("_vendor", "depth_anything_3")
    assert (root / "LICENSE").is_file() and (root / "NOTICE").is_file()
    assert (root / "configs" / "da3-base.yaml").is_file()


def test_project_files_do_not_depend_on_git_installs():
    text = (ROOT / "pyproject.toml").read_text() + (ROOT / "README.md").read_text()
    assert "git+" not in text and "git+https" not in text


def test_lightglue_and_aliked_are_vendored_with_their_licenses():
    from pyto3d._vendor import lightglue
    root = Path(lightglue.__file__).resolve().parent
    for f in ("LICENSE", "LICENSE-ALIKED-BSD-3.txt", "NOTICE"):
        assert (root / f).is_file()
    assert "Apache License" in (root / "LICENSE").read_text()
    bsd = (root / "LICENSE-ALIKED-BSD-3.txt").read_text()
    assert "BSD 3-Clause" in bsd and "Zhao Xiaoming" in bsd and "Neither the name" in bsd
    assert lightglue.ALIKED and lightglue.LightGlue


def test_sam2_is_vendored_with_its_license_and_commit():
    from pyto3d.models import _import_sam2
    _import_sam2()
    import sam2
    root = Path(sam2.__file__).resolve().parent
    assert root.parts[-2:] == ("_vendor", "sam2")
    assert (root / "LICENSE").is_file() and (root / "NOTICE").is_file()
    assert (root / "configs" / "sam2.1" / "sam2.1_hiera_t.yaml").is_file()
    assert sam2.UPSTREAM_COMMIT == "2b90b9f5ceec907a1c18123530e92e794ad901a4"
    lic = (root / "LICENSE").read_text()
    assert "Apache License" in lic
    # no pip extras at all; SAM 2.1 is vendored, not a dependency
    text = (ROOT / "pyproject.toml").read_text()
    assert "[project.optional-dependencies]" not in text and '"sam2' not in text
    deps = text.split("dependencies = [", 1)[1].split("]", 1)[0].lower()
    assert "pillow-heif" in deps and "dracopy" in deps
    for name in ("numba", "pi-heif", "pytest"):
        assert name not in deps


def test_pi_heif_is_gone_from_shipped_files():
    hits = []
    for p in shipped():
        text = p.read_text(errors="ignore")
        if "pi-heif" in text.lower() or "pi_heif" in text:
            hits.append(p.name)
    assert hits == []
