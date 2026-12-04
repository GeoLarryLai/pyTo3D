import numpy as np
import pytest
from pyto3d import scale as sc

BOX = np.array([[0, 0, 0], [2, 1, 0.5]] * 50, float)


def test_typing_one_size_scales_all_three():
    s = sc.new(1.0)
    d = sc.dims(BOX, 1.0, "m", 0, 100)
    s2 = sc.from_axis(s, d, 0, 4.0, "m")
    assert sc.dims(BOX, s2["meters_per_unit"], "m", 0, 100) == pytest.approx([4, 2, 1])
    assert s2["source"] == "typed"


def test_units_convert():
    assert sc.dims(BOX, 1.0, "mm", 0, 100) == pytest.approx([2000, 1000, 500])


def test_known_objects_calibrate_and_report_spread():
    s = sc.from_references(sc.new(1.0), [([0, 0, 0], [1, 0, 0], 50), ([0, 0, 0], [0, 2, 0], 110)], unit="cm")
    assert s["source"] == "calibrated"
    assert s["meters_per_unit"] == pytest.approx(0.525)
    assert s["rough_error"] == pytest.approx(0.0476, abs=1e-3)
    assert "Calibrated" in sc.label(s)


def test_three_known_objects_use_their_average():
    pairs = [([0, 0, 0], [1, 0, 0], 1.0), ([0, 0, 0], [2, 0, 0], 2.2), ([0, 0, 0], [4, 0, 0], 3.6)]
    s = sc.from_references(sc.new(1.0), pairs, unit="m")
    assert s["meters_per_unit"] == pytest.approx((1.0 + 1.1 + 0.9) / 3)
    assert s["rough_error"] == pytest.approx(0.1, abs=1e-3)


def test_bad_measurements_are_refused():
    with pytest.raises(ValueError):
        sc.from_references(sc.new(1.0), [([1, 1, 1], [1, 1, 1], 1.0)])


def test_estimate_label_shows_rough_error():
    assert sc.label(sc.new(0.5, "estimated", 0.15)) == "Model estimate, about ±15%"
    assert sc.label(sc.new()).startswith("No real size yet")
