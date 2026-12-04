# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Features, pair selection and matching for COLMAP, as one swappable setting.

A setting is a preset name (see ``PRESETS``), a dict of ``Matching`` fields, a ``Matching``,
or the name of your own function added with ``register``.
"""
from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, asdict, replace
from functools import cache
from pathlib import Path


@dataclass(frozen=True)
class Matching:
    features: str = "SIFT"              # pycolmap FeatureExtractorType: SIFT, ALIKED_N16ROT, ALIKED_N32
    matcher: str = "SIFT_BRUTEFORCE"    # pycolmap FeatureMatcherType: SIFT_BRUTEFORCE, ALIKED_LIGHTGLUE, ...
    pairs: str = "sequential"           # sequential, offsets or exhaustive
    overlap: int = 12                   # sequential: each frame with the next N frames
    offsets: tuple = (1, 2, 4, 8)       # offsets: each frame with frame + k for each k
    loop_detection: bool = False        # sequential: also look for revisits (needs a vocabulary tree)
    max_features: int | None = None     # None = from the run mode


PRESETS = {
    "sift": Matching(),
    "sift-exhaustive": Matching(pairs="exhaustive"),
    "aliked-lightglue": Matching("ALIKED_N16ROT", "ALIKED_LIGHTGLUE", "offsets", max_features=1024),
}
_CUSTOM = {}


def register(name, fn):
    """Add your own step: ``fn(database_path, image_folder, prof)`` writes features and matches
    into the COLMAP database. Then use ``matching=name`` in the video options."""
    _CUSTOM[name] = fn


def names():
    return list(PRESETS) + list(_CUSTOM)


def resolve(setting):
    if callable(setting) or (isinstance(setting, str) and setting in _CUSTOM):
        return setting
    if isinstance(setting, Matching):
        return setting
    if isinstance(setting, dict):
        base = PRESETS[setting.get("preset", "sift")]
        return replace(base, **{k: tuple(v) if k == "offsets" else v for k, v in setting.items() if k != "preset"})
    if setting in PRESETS:
        return PRESETS[setting]
    raise ValueError(f"Unknown matching setting {setting!r}. Choose one of: {', '.join(names())}")


def describe(setting):
    m = resolve(setting)
    return m if isinstance(m, str) else (getattr(m, "__name__", "custom") if callable(m) else asdict(m))


def offset_pairs(names_sorted, offsets):
    """Frame pairs (a, a + k) for each k: covers short and long baselines with few pairs."""
    n = len(names_sorted)
    return [(names_sorted[i], names_sorted[i + k]) for k in offsets for i in range(n - k)]


_PROBE = """
import sys, tempfile, numpy as np, pycolmap
from pathlib import Path
from PIL import Image
d = Path(tempfile.mkdtemp())
(d / "i").mkdir()
Image.fromarray((np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)).save(d / "i" / "a.jpg")
o = pycolmap.FeatureExtractionOptions()
o.type = getattr(pycolmap.FeatureExtractorType, sys.argv[1])
pycolmap.extract_features(d / "db.db", d / "i", extraction_options=o, device=pycolmap.Device.cpu)
"""


@cache
def features_work(kind):
    """True when this pycolmap build can run ``kind`` features. Tried in a separate process,
    because a build without them stops the whole program instead of raising an error."""
    if kind == "SIFT":
        return True
    r = subprocess.run([sys.executable, "-c", _PROBE, kind], capture_output=True, timeout=600)
    return r.returncode == 0


def run(db, images, prof, setting="sift", camera_model="SIMPLE_RADIAL"):
    """Features + matches into ``db`` for every image in ``images``."""
    import pycolmap
    m = resolve(setting)
    if callable(m) or isinstance(m, str):
        (_CUSTOM[m] if isinstance(m, str) else m)(db, images, prof)
        return
    if not features_work(m.features):
        raise RuntimeError(f"This pycolmap build cannot run {m.features} features. Use matching='sift', "
                           "or install a pycolmap build with ONNX support.")
    dev = pycolmap.Device.cpu if prof.device == "cpu" else pycolmap.Device.auto
    ex = pycolmap.FeatureExtractionOptions()
    ex.type = getattr(pycolmap.FeatureExtractorType, m.features)
    ex.num_threads = prof.threads
    if m.features == "SIFT":
        ex.sift.max_num_features = m.max_features or prof.sift_features
    elif m.max_features and hasattr(ex, "aliked"):
        ex.aliked.max_num_features = m.max_features
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = camera_model
    pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=ex, device=dev)
    mo = pycolmap.FeatureMatchingOptions()
    mo.type = getattr(pycolmap.FeatureMatcherType, m.matcher)
    mo.num_threads = prof.threads
    if m.pairs == "sequential":
        po = pycolmap.SequentialPairingOptions()
        po.overlap = m.overlap
        po.quadratic_overlap = False
        po.loop_detection = m.loop_detection
        pycolmap.match_sequential(db, matching_options=mo, pairing_options=po, device=dev)
    elif m.pairs == "exhaustive":
        pycolmap.match_exhaustive(db, matching_options=mo, device=dev)
    elif m.pairs == "offsets":
        files = sorted(p.name for p in Path(images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        lst = Path(db).with_name("pairs.txt")
        lst.write_text("".join(f"{a} {b}\n" for a, b in offset_pairs(files, m.offsets)))
        po = pycolmap.ImportedPairingOptions()
        po.match_list_path = str(lst)
        pycolmap.match_image_pairs(db, matching_options=mo, pairing_options=po, device=dev)
    else:
        raise ValueError(f"pairs must be sequential, offsets or exhaustive, not {m.pairs!r}")
