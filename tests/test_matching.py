import pytest
from pyto3d import matching


def test_offset_pairs_mix_short_and_long_steps():
    pairs = matching.offset_pairs(["a", "b", "c", "d", "e"], (1, 4))
    assert ("a", "b") in pairs and ("a", "e") in pairs and ("b", "f") not in pairs
    assert len(pairs) == 4 + 1


def test_a_dict_setting_changes_only_what_it_names():
    m = matching.resolve({"preset": "sift", "pairs": "offsets", "offsets": [1, 3]})
    assert (m.features, m.pairs, m.offsets) == ("SIFT", "offsets", (1, 3))


def test_unknown_setting_lists_the_choices():
    with pytest.raises(ValueError, match="sift"):
        matching.resolve("nope")


def test_your_own_matcher_is_used(tmp_path):
    pytest.importorskip("pycolmap")
    seen = []
    matching.register("mine", lambda db, images, prof: seen.append((db, images)))
    matching.run(tmp_path / "db.db", tmp_path, prof=None, setting="mine")
    assert seen == [(tmp_path / "db.db", tmp_path)] and "mine" in matching.names()
