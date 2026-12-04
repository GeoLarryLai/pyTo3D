# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Real-world size: start from the model's estimate, then let people correct it by typing one
dimension, by measuring a known object, or from phone depth / LiDAR."""
from __future__ import annotations
import numpy as np

UNITS = {"mm": 1000.0, "cm": 100.0, "m": 1.0, "in": 1 / 0.0254}


def new(meters_per_unit=None, source="estimated", rough_error=None, method=""):
    """A scale record. Without an estimate the model stays in its own units (source 'none')."""
    if meters_per_unit is None:
        return dict(meters_per_unit=1.0, source="none", rough_error=None, method="no estimate (model units)")
    return dict(meters_per_unit=float(meters_per_unit), source=source, rough_error=rough_error, method=method)


def dims(points, meters_per_unit, unit="m", lo_pct=1.0, hi_pct=99.0):
    """Bounding-box size (X, Y, Z) in ``unit``. Percentiles ignore a few stray points."""
    P = np.asarray(points).reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    lo, hi = np.percentile(P, lo_pct, axis=0), np.percentile(P, hi_pct, axis=0)
    return ((hi - lo) * meters_per_unit * UNITS[unit]).tolist()


def from_axis(scale, current_dims, axis, value, unit="m"):
    """Someone typed ``value`` for one box edge (axis 0, 1 or 2): scale uniformly to match."""
    cur = current_dims[axis]
    if cur <= 0 or value <= 0:
        raise ValueError("sizes must be positive")
    k = value / cur
    return dict(scale, meters_per_unit=scale["meters_per_unit"] * k, source="typed", rough_error=None,
                method=f"typed {value:g} {unit} on {'XYZ'[axis]}")


def from_axes(current_dims, values):
    """Non-uniform scaling (lock off): one factor per axis."""
    return [v / c for v, c in zip(values, current_dims)]


def from_references(scale, pairs, unit="m"):
    """Known objects: ``pairs`` is a list of (point_a, point_b, real_length) in model units and
    ``unit``. The size is the average of what each object implies; with two or more, the largest
    difference from that average is the error."""
    ks = []
    for a, b, length in pairs:
        d = float(np.linalg.norm(np.subtract(a, b)))
        if d <= 0 or length <= 0:
            raise ValueError("pick two different points and a positive length")
        ks.append(length / UNITS[unit] / d)
    k = float(np.mean(ks))
    err = float(np.max(np.abs(np.array(ks) / k - 1))) if len(ks) > 1 else 0.02
    return dict(scale, meters_per_unit=k, source="calibrated", rough_error=round(err, 3),
                method=f"{len(ks)} known object{'s' if len(ks) > 1 else ''}")


def label(scale):
    """One plain sentence for the app, e.g. 'Model estimate, about ±15%'."""
    s = scale["source"]
    if s == "none":
        return "No real size yet (model units). Type a size or measure a known object."
    names = {"estimated": "Model estimate", "calibrated": "Calibrated with a known object", "typed": "Size you typed",
             "iPhone depth": "Calibrated with iPhone depth", "LiDAR": "Calibrated with LiDAR"}
    e = scale.get("rough_error")
    return names.get(s, s) + (f", about ±{round(100 * e)}%" if e else "")
