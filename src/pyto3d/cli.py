# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Command line: pyto3d INPUT [-o FOLDER] [--mode boost] [--print] [--printable] [--splat-steps N] [--splat-px N]
[--animations [combined|separate|showcase,buildup|all]]"""
from __future__ import annotations
import argparse, json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pyto3d", description="Photo, panorama, 360 photo or video -> 3D model")
    ap.add_argument("input", help="photo, panorama, 360 photo, video, or scan file")
    ap.add_argument("-o", "--out", default=None, help="project folder (default: <input name>_pyto3d)")
    ap.add_argument("--kind", choices=["photo", "panorama", "pano360", "video", "video360", "scan"], help="override the detected input type")
    ap.add_argument("--mode", choices=["standard", "boost"], default="standard", help="standard leaves room for other work; boost uses more of the computer")
    ap.add_argument("--print", dest="print3d", action="store_true", help="also make a 3D-print file (STL/3MF)")
    ap.add_argument("--no-splat", action="store_true", help="video: skip splat training")
    ap.add_argument("--printable", action="store_true", help="also make a hole-filled, closed mesh (STL/3MF for printing, OBJ/GLB for Blender)")
    ap.add_argument("--splat-steps", type=int, help="video: splat training steps (default 40000)")
    ap.add_argument("--splat-px", type=int, help="video: longest side of the training pictures in pixels (default 1600, 360 video 800)")
    ap.add_argument("--animations", nargs="?", const="combined", default="",
                    help="also make videos: combined (default: one video), separate (build-up and fly-through), "
                         "or a comma list of showcase, buildup, combined; all = all three")
    a = ap.parse_args(argv)
    named = {"all": "combined,showcase,buildup", "separate": "showcase,buildup"}
    anims = tuple(k for k in named.get(a.animations, a.animations).split(",") if k)
    if any(k not in ("combined", "showcase", "buildup") for k in anims):
        ap.error("--animations takes combined, separate, showcase, buildup or all")
    from pathlib import Path
    from .pipeline import run
    src = Path(a.input)
    out = Path(a.out or f"{src.stem}_pyto3d")
    opts = {"train_splat": False} if a.no_splat else {}
    opts.update({k: v for k, v in (("splat_steps", a.splat_steps), ("splat_px", a.splat_px)) if v})
    p = run(src, out, a.kind, a.mode, a.print3d, animations=anims, printable=a.printable, **opts)
    print(json.dumps(dict(kind=p.kind, scale=p.scale, total=p.timer.total(), stages=p.timer.rows), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
