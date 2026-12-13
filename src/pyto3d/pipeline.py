# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""The whole workflow in five steps (plus optional 3D printing), shared by the app and notebooks:

    1 open -> 2 preview -> 3 build 3D -> 4 view & scale -> 5 export -> (6 3D print)

Every step writes its files into one project folder and can be re-run on its own.
"""
from __future__ import annotations
from pathlib import Path
import hashlib, json, shutil

import numpy as np

from . import inputs, resources, scale as sc
from .resources import Timer

ANIMATIONS = ("combined", "showcase", "buildup")   # combined = one video; showcase + buildup = two separate videos

DEFAULTS = {
    "photo": dict(model="base", mesh_step=2, max_jump=0.05),
    "panorama": dict(model="mono-large", mesh_step=3, max_jump=0.10, tile_hfov=48.0),
    "pano360": dict(method="da360", model="small", mesh_step=3, max_jump=0.15),
    # splat training: the settings used for the example models (40k steps; growth tuned for denser splats)
    "video": dict(frames=None, fps_target=8.0, mapper="incremental", matching="sift", train_splat=True, splat_steps=40_000,
                  splat_px=1600, growth_grad=3e-5, growth_select=0.15, growth_stop=20_000, max_splats=3_000_000, sh_degree=3,
                  mesh_from_splat=True, checkpoints=8),
    "video360": dict(frames=None, fps_target=2.0, mapper="global", matching="kp512_self_wide", people_masks=True, train_splat=True,
                     splat_steps=40_000, splat_px=800, growth_grad=3e-5, growth_select=0.15, growth_stop=20_000, max_splats=4_500_000,
                     sh_degree=3, mesh_from_splat=True, mesh_views=60, checkpoints=8, view_layout="balanced_12",
                     fast_masks=True, fast_matching=True),
    "scan": dict(),
}



def print_width_mm(kind, scale, dims_mm, width_mm=None, shape="relief"):
    """Print width in mm. Photos (and video/scan meshes with a scale) use the real estimated
    size when ``width_mm`` is omitted; panorama and 360 plaques default to 100 mm."""
    if width_mm is not None:
        return float(width_mm)
    if kind == "photo" or (kind in ("video", "scan") and shape == "model"):
        if scale and scale.get("source") != "none" and dims_mm:
            return float(dims_mm[0])
    return 100.0


class Project:
    """One input file and its results in ``folder``. ``mode`` is 'standard' or 'boost'."""

    def __init__(self, source, folder, kind=None, mode="standard", on_progress=None, **options):
        self.source = Path(source)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        det = inputs.detect(self.source)
        self.detected = det
        self.kind = kind or det["kind"]
        self.options = {**DEFAULTS[self.kind], **options}
        self.set_mode(mode)
        self.on_progress = on_progress
        self.timer = Timer(on_stage=lambda s: self._say(s, 0))
        self.files, self.data, self.done = {}, {}, set(["open"])
        self.scale = sc.new()

    def set_mode(self, mode):
        self.mode = mode
        self.prof = resources.profile(mode)
        resources.apply(self.prof)

    def _say(self, text, frac):
        if self.on_progress:
            self.on_progress(text, frac)

    def _cache(self, tag):
        """Cache file for slow results: depends on the input file, kind, options and sizes."""
        st = self.source.stat()
        key = json.dumps([str(self.source.name), st.st_size, int(st.st_mtime), self.kind, tag, self.options,
                          self.prof.work_px, self.prof.tile_px, self.prof.pano360_px], sort_keys=True, default=str)
        d = self.folder / "cache"
        d.mkdir(exist_ok=True)
        return d / f"{tag}_{hashlib.sha1(key.encode()).hexdigest()[:10]}.npz"

    # ---------- 2 preview ----------
    def preview(self, resume=True):
        from . import figures, depth
        if resume and self._resume("preview"):
            return self.files.get("preview")
        k, o, out = self.kind, self.options, self.folder
        if k in ("video", "video360"):
            inputs.require_colmap()
        if k in ("photo", "panorama", "pano360"):
            cache = self._cache("depth")
            if cache.exists():
                with self.timer.stage("depth (cached)"):
                    z = dict(np.load(cache, allow_pickle=True))
                    self.data = {kk: (v.item() if v.dtype == object and v.shape == () else v) for kk, v in z.items()}
            else:
                with self.timer.stage("depth"):
                    if k == "photo":
                        r = depth.photo(self.source, self.prof, o["model"])
                    elif k == "panorama":
                        r = depth.panorama(self.source, self.prof, o["model"], tile_hfov=o["tile_hfov"])
                    else:
                        r = depth.pano360(self.source, self.prof, o["method"], o["model"])
                keep = {kk: v for kk, v in r.items() if kk not in ("pano", "faces")}
                if "pano" in r:
                    keep["pano"] = dict(kind=r["pano"].kind, w=r["pano"].w, h=r["pano"].h, f=r["pano"].f)
                np.savez_compressed(cache, **{kk: (np.array(v, dtype=object) if not isinstance(v, np.ndarray) else v)
                                              for kk, v in keep.items() if v is not None})
                self.data = keep
            d = self.data
            with self.timer.stage("preview picture"):
                dm = d["depth"] if k == "photo" else d["distance"]
                self.files["preview"] = figures.depth_preview(d["rgb"], dm, out / "preview_depth.png",
                                                              "depth", d.get("sky") if k != "photo" else None, log=k != "photo")
            if d.get("scale"):
                s = d["scale"]
                self._set_estimate(sc.new(s["meters_per_unit"], s["source"], s["rough_error"], s["method"]))
        elif k == "video":
            n = o["frames"] or int(min(self.prof.max_frames, max(30, inputs.video_info(self.source)["seconds"] * o["fps_target"])))
            with self.timer.stage("pick sharp frames"):
                from . import video
                info = video.pick_frames(self.source, out / "frames", n, self.prof.view_px,
                                         progress=lambda f: self._say("picking frames", f))
            self.data["frames"] = info
            self.files["preview"] = figures.contact_sheet(sorted((out / "frames").glob("*.jpg")), out / "preview_frames.jpg")
        elif k == "video360":
            from . import video360
            with self.timer.stage("pick sharp 360 frames"):
                files, _ = video360.pick_panos(self.source, out / "pano", self.prof, o["fps_target"],
                                               progress=lambda f: self._say("picking frames", f), frames=o["frames"])
            cuts = video360.find_cuts([out / "pano" / f for f in files])
            self.data["frames"] = dict(count=len(files), cuts=cuts)
            self.files["preview"] = figures.contact_sheet([out / "pano" / f for f in files[::max(1, len(files) // 24)]],
                                                          out / "preview_frames.jpg", cols=6, cell=240)
        elif k == "scan":
            pass
        self.done.add("preview")
        self._save()
        return self.files.get("preview")

    # ---------- 3 build 3D ----------
    def build(self, resume=True):
        from . import mesh, geometry, figures
        if resume and self._resume("build"):
            return self.files
        k, o, out, d = self.kind, self.options, self.folder, self.data
        if k in ("photo", "panorama", "pano360"):
            with self.timer.stage("point cloud + mesh"):
                if k == "photo":
                    P = geometry.unproject(d["depth"], float(d["f_px"]))
                    valid = None
                    wrap = False
                else:
                    pv = d["pano"]
                    pano = geometry.Pano(pv["kind"], pv["w"], pv["h"], pv["f"])
                    R = d["distance"].copy()
                    sky = d.get("sky")
                    good = ~sky if sky is not None else np.ones_like(R, bool)
                    cap = float(np.percentile(R[good], 99))
                    R = np.minimum(R, cap)
                    if sky is not None:
                        R[sky] = cap                      # sky becomes a far dome
                    P = geometry.pano_points(pano, R)
                    valid = None
                    wrap = k == "pano360"
                st = o["mesh_step"]
                Pg, Cg = P[::st, ::st], d["rgb"][::st, ::st]
                if k != "photo" and d.get("sky") is not None:
                    valid = ~d["sky"][::st, ::st]
                V, C, F, stats = geometry.grid_mesh(Pg, Cg, valid, o["max_jump"], wrap=wrap)
                tm = mesh.to_trimesh(V, F, C)
                self.files.update(mesh.save_mesh(tm, out, "mesh", ("glb", "ply")))
                pts_mask = (~d["sky"]).ravel() if (k != "photo" and d.get("sky") is not None) else None
                Pp, Cp = P.reshape(-1, 3), d["rgb"].reshape(-1, 3)
                if pts_mask is not None:
                    Pp, Cp = Pp[pts_mask], Cp[pts_mask]
                every = max(1, len(Pp) // 400_000)
                self.files["points"] = str(out / "points.ply")
                n_pts = mesh.save_points(self.files["points"], Pp, Cp, every)
                self.data["stats"] = dict(points=n_pts, **stats)
                self.data["bbox_points"] = Pp[::max(1, len(Pp) // 50_000)]
        elif k in ("video", "video360"):
            from . import video
            if k == "video":
                with self.timer.stage("camera positions (COLMAP)"):
                    rec, stats = video.sfm(out / "frames", out / "sfm", self.prof, o["mapper"], o["matching"])
                dataset = video.brush_dataset(rec, out / "frames", out / "brush_dataset")
                images, prefix = out / "frames", None
            else:
                from . import video360
                rec, stats, dataset = video360.build(self.source, out, self.prof, o["matching"], o["mapper"], o["fps_target"],
                                                     o["people_masks"], reuse_frames=(not o["frames"] or o["frames"] == (self.data.get("frames") or {}).get("count")), stage=self.timer.stage, frames=o["frames"],
                                                     progress=self._say, layout=o.get("view_layout"),
                                                     fast_masks=o.get("fast_masks", True), fast_matching=o.get("fast_matching", True))
                images, prefix = Path(dataset) / "images", f"c{video360.forward_index(o.get('view_layout'))}_"
            P, C = video.sparse_points(rec)
            self.files["points"] = str(out / "points.ply")
            mesh.save_points(self.files["points"], P * [1, -1, -1], C)
            cams = video.cameras(rec, prefix)
            figures.camera_path(P, C, np.array([c for _, c, _ in cams]), out / "camera_path.png",
                                f"{stats['registered']} of {stats['frames']} frames placed, {stats['points']} points")
            self.files["camera_path"] = str(out / "camera_path.png")
            self.files["brush_dataset"] = dataset
            with self.timer.stage("scale estimate"):
                s = video.estimate_scale(rec, images, self.prof, prefix=prefix)
            if s:
                self._set_estimate(sc.new(s["meters_per_unit"], s["source"], s["rough_error"], s["method"]))
            self.data.update(stats=stats, bbox_points=P * [1, -1, -1])
            if o["train_splat"]:
                from . import splat
                with self.timer.stage("splat training (Brush)"):
                    self.files["splat"] = self._train_splat(dataset, out / "splat")
            if o.get("splat_file"):
                self.files["splat"] = str(o["splat_file"])
            if self.files.get("splat") and o["mesh_from_splat"]:
                from . import splat
                with self.timer.stage("splat -> mesh (TSDF)"):
                    G = splat.load(self.files["splat"])
                    tm = splat.to_mesh(G, rec, progress=lambda f: self._say("splat to mesh", f), max_views=o.get("mesh_views"))
                    tm.apply_transform(np.diag([1, -1, -1, 1]))
                    self.files.update(mesh.save_mesh(tm, out, "mesh", ("glb", "ply")))
                    self.data["stats"]["mesh_faces"] = int(len(tm.faces))
                    # light preview points for the viewer: splat centers with their base colors
                    self.files["splat_points"] = str(out / "splat_points.ply")
                    pc, rgb = splat.preview_cloud(G)
                    mesh.save_points(self.files["splat_points"], pc * [1, -1, -1], rgb)
        elif k == "scan":
            from . import lidar
            with self.timer.stage("read scan"):
                if self.source.is_dir():
                    P, C = lidar.read_stray_scanner(self.source)
                    self.files["points"] = str(out / "points.ply")
                    mesh.save_points(self.files["points"], P, C)
                    self.data["bbox_points"] = P[::max(1, len(P) // 50_000)]
                else:
                    tm = lidar.read_scan(self.source)
                    if hasattr(tm, "faces"):
                        self.files.update(mesh.save_mesh(tm, out, "mesh", ("glb", "ply")))
                    else:
                        self.files["points"] = str(out / "points.ply")
                        tm.export(self.files["points"])
                    self.data["bbox_points"] = np.asarray(tm.vertices)[::max(1, len(tm.vertices) // 50_000)]
            self._set_estimate(sc.new(1.0, "LiDAR", 0.02, "scan file in meters"))
        resources.free_memory()
        self.done.add("build")
        self._save()
        return self.files

    def _train_splat(self, dataset, out):
        from . import splat
        o = self.options
        steps = int(o["splat_steps"])
        return splat.train(dataset, out, steps, int(o["splat_px"]), sh_degree=int(o.get("sh_degree", 1)),
                           max_splats=int(o.get("max_splats", 150_000)), checkpoints=o.get("checkpoints", 0),
                           growth_grad=o.get("growth_grad"), growth_select=o.get("growth_select"),
                           # a shorter run than the growth stop: grow for its first half
                           growth_stop=(int(o["growth_stop"]) if int(o["growth_stop"]) < steps else steps // 2) if o.get("growth_stop") else None)

    # ---------- animations (View / Export) ----------
    def animate(self, kind="combined", frames=None, width=None, height=None, res="720p", fps=None,
                crf=None, target_mb=None, bitrate=None, caption=None):
        """Short video of the finished scene. ``kind``: 'combined' (build-up, fly to the first camera, the camera track,
        fly out, one orbit; needs a splat), 'showcase' (fly-through, needs a splat) or 'buildup' (cameras and
        points appear, then the splat; for a photo or panorama the depth points appear near to far, then fill in).
        ``res`` is 360p, 480p, 720p (default), 1080p or 4k.
        Returns the MP4 path; the GIF sits beside it."""
        from . import animate, splat
        if kind not in ANIMATIONS:
            raise ValueError("kind is 'combined', 'showcase' or 'buildup'")
        if kind == "combined" and not self.files.get("splat"):      # photo / panorama: only the build-up exists
            kind = "buildup"
        out = self.folder / "animation"
        say = lambda text, f: self._say(text, f)
        enc = dict(res=res, width=width, height=height, crf=crf or animate.DEFAULT_CRF,
                   target_mb=target_mb, bitrate=bitrate, caption=caption, progress=say)
        if not self.files.get("splat"):
            if kind == "buildup" and self.files.get("points") and not self.files.get("brush_dataset"):
                with self.timer.stage("animation (buildup)"):          # photo / panorama: depth points build-up
                    r = animate.buildup_points(self.files["points"], out, n_frames=frames or 180, fps=fps or 15, **enc)
                self.files[kind], self.files[kind + "_gif"] = r["mp4"], r["gif"]
                self._save()
                return r["mp4"]
            raise ValueError("This video needs a splat: build a video or 360 video with splat training on."
                             if kind != "buildup" else "Build the model first.")
        import pycolmap
        rec = pycolmap.Reconstruction(str(Path(self.files["brush_dataset"]) / "sparse" / "0"))
        with self.timer.stage(f"animation ({kind})"):
            if kind == "showcase":
                r = animate.showcase(self.files["splat"], rec, out, n_frames=frames or 1086, fps=fps or 30, **enc)
            else:
                ck = [str(c) for c in splat.checkpoint_files(Path(self.files["splat"]).parent)] or [self.files["splat"]]
                if kind == "combined":
                    r = animate.combined(rec, ck, out, video360=self.kind == "video360", n_frames=frames, fps=fps or 30, **enc)
                else:
                    r = animate.buildup(rec, ck, out, n_sparse=frames or 120, n_splat=int((frames or 120) * 1.25),
                                        fps=fps or 15, **enc)
        self.files[kind], self.files[kind + "_gif"] = r["mp4"], r["gif"]
        self._save()
        return r["mp4"]

    # ---------- 4 view & scale ----------
    def _set_estimate(self, scale):
        self.scale = scale
        self.estimate = dict(scale)

    def bbox(self):
        """Box around the model (1st-99th percentile), model units: (low corner, high corner)."""
        P = self.data["bbox_points"]
        return np.percentile(P, 1, axis=0).tolist(), np.percentile(P, 99, axis=0).tolist()

    def dims(self, unit="m"):
        d = sc.dims(self.data["bbox_points"], self.scale["meters_per_unit"], unit)
        return [v * k for v, k in zip(d, self.scale.get("axis_factors", [1, 1, 1]))]

    def reset_scale(self):
        self.scale = dict(getattr(self, "estimate", sc.new()))
        self._save()
        return self.scale

    def set_axis_sizes(self, values, unit="m"):
        """Lock off: stretch each axis to its own typed size."""
        base = sc.dims(self.data["bbox_points"], self.scale["meters_per_unit"], unit)
        self.scale = dict(self.scale, axis_factors=sc.from_axes(base, values), source="typed", rough_error=None,
                          method="typed X, Y and Z separately")
        self._save()
        return self.scale

    def _matrix(self):
        """4x4 transform from model units to meters (with per-axis stretch if set)."""
        k = self.scale.get("axis_factors", [1, 1, 1])
        return np.diag([self.scale["meters_per_unit"] * f for f in k] + [1.0])

    def set_size(self, axis, value, unit="m"):
        self.scale = sc.from_axis(self.scale, self.dims(unit), axis, value, unit)
        self._save()
        return self.scale

    def measure(self, pairs, unit="m"):
        """Known objects: list of (point_a, point_b, length) with points in viewer coordinates."""
        self.scale = sc.from_references(self.scale, pairs, unit)
        self._save()
        return self.scale

    # ---------- 5 export ----------
    def export(self, folder=None, formats=("glb", "ply", "points", "splat"), compress=True):
        """Copies of the results in meters (or model units when no scale is known).

        ``formats``: 'glb', 'obj', 'ply' (mesh), 'points' (point cloud PLY: float xyz + rgb, opens in Blender),
        'splat' (SPZ when ``compress``, else PLY), 'splat_ply' (always the standard 3D Gaussian splat PLY, for
        Blender with a splat add-on) and 'spz' (always SPZ).
        ``compress=True`` (default) writes a Draco-compressed GLB,
        and a 'splat' as SPZ (a compact gzip-packed format). Turn it off for a plain GLB and a raw PLY splat.
        """
        import trimesh
        from . import compress as cx
        dst = Path(folder or self.folder / "export")
        dst.mkdir(parents=True, exist_ok=True)
        s = self.scale["meters_per_unit"]
        out = {}
        with self.timer.stage("export"):
            if "glb" in self.files and ("glb" in formats or "ply" in formats or "obj" in formats):
                tm = trimesh.load(self.files["glb"], force="mesh", process=False)
                tm.apply_transform(self._matrix())
                if "glb" in formats:
                    path, used = cx.write_glb(tm, dst / "model.glb", compress=compress)
                    out["glb"] = path
                    out["glb_draco"] = used
                if "ply" in formats:
                    out["ply"] = str(dst / "model.ply")
                    tm.export(out["ply"])
                if "obj" in formats:
                    out["obj"] = str(dst / "model.obj")
                    tm.export(out["obj"])
            if "points" in formats and self.files.get("points"):
                from . import mesh as meshmod
                pc = trimesh.load(self.files["points"], process=False)
                pc.apply_transform(self._matrix())
                out["points"] = str(dst / "points.ply")
                rgb = np.asarray(pc.colors)[:, :3] if getattr(pc, "colors", None) is not None and len(pc.colors) else None
                meshmod.write_points_ply(out["points"], np.asarray(pc.vertices), rgb)
            if self.files.get("splat") and ("splat_ply" in formats or ("splat" in formats and not compress)):
                out["splat_ply"] = str(dst / "splat.ply")
                scale_splat(self.files["splat"], out["splat_ply"], s)
            if self.files.get("splat") and "spz" in formats and not ("splat" in formats and compress):
                raw = dst / "_splat_raw.ply"
                scale_splat(self.files["splat"], raw, s)
                out["spz"] = cx.write_spz(raw, dst / "splat.spz", scale=1.0)
                raw.unlink(missing_ok=True)
            if "splat" in formats and self.files.get("splat"):
                if compress:
                    raw = dst / "_splat_raw.ply"
                    scale_splat(self.files["splat"], raw, s)
                    out["splat"] = cx.write_spz(raw, dst / "splat.spz", scale=1.0)
                    raw.unlink(missing_ok=True)
                    out["splat_format"] = "spz"
                else:
                    out["splat"] = out["splat_ply"]
                    out["splat_format"] = "ply"
            for kind in ANIMATIONS:
                for key in (kind, kind + "_gif"):
                    if self.files.get(key) and Path(self.files[key]).exists():
                        shutil.copy(self.files[key], dst / Path(self.files[key]).name)
            (dst / "scale.json").write_text(json.dumps(dict(self.scale, unit="meters" if self.scale["source"] != "none" else "model units",
                                                            note=sc.label(self.scale)), indent=1))
        self.files["export"] = str(dst)
        self.done.add("export")
        self._save()
        return out

    # ---------- 6 optional 3D print ----------
    def print_model(self, shape=None, width_mm=None, solid=True, base=True, relief_mm=10.0, formats=("3mf",)):
        """Printable file in mm. ``shape``: 'relief' (photos), 'tiny_planet' (360 photos) or
        'model' (video / scan meshes). ``width_mm`` None = the estimated real size for photos,
        or a 100 mm plaque for panorama / 360 reliefs; for a video / scan mesh, the estimated
        real size (or model units if no scale is known)."""
        from . import mesh
        import trimesh
        k = self.kind
        shape = shape or ("model" if k in ("video", "scan") else "relief")
        dst = self.folder / "print"
        dst.mkdir(exist_ok=True)
        with self.timer.stage(f"3D print ({shape})"):
            if shape in ("relief", "tiny_planet"):
                import cv2
                d = self.data
                if shape == "tiny_planet":
                    _, t = mesh.tiny_planet(d["rgb"], d["distance"], d.get("sky"))
                    t = t[::2, ::2]
                else:
                    dm = d["depth"] if k == "photo" else d["distance"]
                    small = cv2.resize(dm, (min(500, dm.shape[1]), round(min(500, dm.shape[1]) * dm.shape[0] / dm.shape[1])),
                                       interpolation=cv2.INTER_AREA)
                    t = mesh.relief_height(small, log=k != "photo", flatten=k == "photo")
                    if k != "photo" and d.get("sky") is not None:
                        t[cv2.resize(d["sky"].astype(np.uint8), small.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0] = 0
                w = print_width_mm(self.kind, self.scale, self.dims("mm"), width_mm, shape)
                if solid:
                    V, F = mesh.relief_solid(t, w, relief_mm, 3.0 if base else 0.8)
                    tm = mesh.repair(V, F)
                else:
                    V, F = mesh.relief_surface(t, w, relief_mm)
                    tm = trimesh.Trimesh(V, F, process=False)
            else:
                if "glb" not in self.files:
                    raise ValueError("No mesh yet. Train the splat in step 3 (or open a splat file), then try again.")
                tm = trimesh.load(self.files["glb"], force="mesh", process=False)
                tm, src_ext = self._print_solid(tm, width_mm, solid, base)
            r = mesh.export_print(tm, dst, "print", formats)
            if shape not in ("relief", "tiny_planet"):
                self._thin_warning(r, src_ext)
        self.files["print"] = r
        self.done.add("print")
        self._save()
        return r

    def _print_solid(self, tm, width_mm, solid, base):
        """A mesh in meters (y up) -> millimeters (z up), scaled to ``width_mm``, made solid, on a base."""
        from . import mesh
        import trimesh
        tm.apply_transform(self._matrix() @ np.diag([1000.0, 1000.0, 1000.0, 1]))          # meters -> mm
        tm.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))   # y-up -> z-up
        if width_mm:
            tm.apply_scale(width_mm / tm.extents[0])
        src_ext = np.asarray(tm.extents, float)
        if solid:
            tm = mesh.solidify(tm)
        if base:
            tm = mesh.add_base(tm)
        return tm, src_ext

    @staticmethod
    def _thin_warning(r, src_ext):
        if float(np.min(src_ext)) / max(float(np.max(src_ext)), 1e-9) < 0.12:
            r["check"].setdefault("warnings", []).append(
                "This model is very thin. The print is a thickened solid of the surface; quality may be uneven.")

    def printable(self, width_mm=None, base=True, formats=("stl", "3mf", "obj", "glb")):
        """Hole-filled, closed (watertight) copy of any model, for Blender and 3D printing.
        A splat or point cloud is turned into a mesh first; then holes are filled, small loose pieces dropped,
        the mesh is made solid and (optionally) put on a flat base. STL and 3MF are in millimeters for a slicer;
        OBJ and GLB are the same solid in meters for Blender. Writes into ``printable/``."""
        from . import mesh, tools
        import trimesh
        if not self.files.get("glb"):
            self.convert()
        dst = self.folder / "printable"
        dst.mkdir(exist_ok=True)
        with self.timer.stage("printable mesh"):
            tm = trimesh.load(self.files["glb"], force="mesh", process=False)
            tm, _, _ = tools.repair_mesh(tm, fill_holes=True, small_pieces=True)
            tm, src_ext = self._print_solid(tm, width_mm, True, base)
            r = mesh.export_print(tm, dst, "printable", [f for f in formats if f in ("stl", "3mf")])
            self._thin_warning(r, src_ext)
            blender = tm.copy()                                               # mm, z up -> meters, y up (glTF / OBJ)
            blender.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
            blender.apply_scale(0.001)
            for f in ("obj", "glb"):
                if f in formats:
                    r[f] = str(dst / f"printable.{f}")
                    blender.export(r[f])
        self.files["printable"] = r
        self.done.add("printable")
        self._save()
        return r

    # ---------- model tools: repair and convert ----------
    def _cloud(self):
        """(points file key, positions, colors) of the point cloud to work on, or None."""
        import trimesh
        key = "splat_points" if self.files.get("splat_points") else "points" if self.files.get("points") else None
        if key is None:
            return None
        pc = trimesh.load(self.files[key], process=False)
        rgb = np.asarray(pc.colors)[:, :3] if getattr(pc, "colors", None) is not None and len(pc.colors) else np.full((len(pc.vertices), 3), 180, np.uint8)
        return key, np.asarray(pc.vertices, float), rgb.astype(np.uint8)

    def repair(self, fill_holes=False, floaters=False, simplify=None):
        """Optional clean-up of the mesh (fill holes, drop small pieces, simplify) or, when there is only a
        point cloud or splat, drop isolated floaters. Returns ``dict(kind, before, after)``."""
        from . import tools, mesh as meshmod
        import trimesh
        out = dict(kind="mesh")
        with self.timer.stage("repair"):
            if self.files.get("glb"):
                tm = trimesh.load(self.files["glb"], force="mesh", process=False)
                tm, out["before"], out["after"] = tools.repair_mesh(tm, fill_holes, floaters, simplify)
                self.files.update(meshmod.save_mesh(tm, self.folder, "mesh", ("glb", "ply")))
                self.data["bbox_points"] = np.asarray(tm.vertices)
            else:
                c = self._cloud()
                if c is None:
                    raise ValueError("Nothing to repair yet.")
                out["kind"] = "points"
                key, P, rgb = c
                out["before"] = dict(points=int(len(P)))
                if floaters:
                    keep = tools.floater_mask(P)
                    if self.files.get("splat"):
                        tmp = self.folder / "splat_clean.ply"
                        tools.filter_splat(self.files["splat"], tmp, keep)
                        self.files["splat"] = str(tmp)
                    P, rgb = P[keep], rgb[keep]
                    meshmod.save_points(self.files[key], P, rgb)
                    self.data["bbox_points"] = P
                out["after"] = dict(points=int(len(P)))
        self.data["repair_report"] = out
        self.done.add("repair")
        self._save()
        return out

    def convert(self, depth=8):
        """Splat or point cloud -> mesh (screened Poisson). Skipped when a mesh already exists."""
        from . import tools, mesh as meshmod
        if self.files.get("glb"):
            return dict(skipped=True)
        c = self._cloud()
        if c is None:
            raise ValueError("There is no point cloud or splat to turn into a mesh.")
        _, P, rgb = c
        with self.timer.stage("convert to mesh"):
            tm = tools.cloud_to_mesh(P, rgb, depth=int(depth))
            self.files.update(meshmod.save_mesh(tm, self.folder, "mesh", ("glb", "ply")))
            self.data["bbox_points"] = np.asarray(tm.vertices)
        self.done.add("convert")
        self._save()
        return dict(skipped=False, **tools.mesh_stats(tm))

    def start_camera(self):
        """Where the first camera stood and which way it looked, in the viewer's frame (None without cameras)."""
        if "start_cam" in self.data:
            return self.data["start_cam"]
        ds = self.files.get("brush_dataset")
        cam = None
        if ds and (Path(ds) / "sparse" / "0").exists():
            import pycolmap
            from . import video
            rec = pycolmap.Reconstruction(str(Path(ds) / "sparse" / "0"))
            cams = video.cameras(rec, "c4_" if self.kind == "video360" else None) or video.cameras(rec)
            if cams:
                _, c, R = cams[0]
                flip = np.array([1.0, -1.0, -1.0])
                cam = dict(pos=(c * flip).tolist(), dir=((R @ np.array([0.0, 0.0, 1.0])) * flip).tolist())
        self.data["start_cam"] = cam
        return cam

    # ---------- state ----------
    def report(self):
        return dict(source=self.source.name, source_path=str(self.source), kind=self.kind, mode=self.mode, profile=self.prof.as_dict(),
                    done=sorted(self.done),
                    options=self.options, scale=self.scale, scale_label=sc.label(self.scale),
                    stats=self.data.get("stats"), frames=self.data.get("frames"),
                    files={k: v for k, v in self.files.items()}, stages=self.timer.rows, total=self.timer.total())

    def _save(self):
        if self.data.get("bbox_points") is not None:
            np.save(self.folder / "bbox_points.npy", self.data["bbox_points"])
        (self.folder / "project.json").write_text(json.dumps(self.report(), indent=1, default=str))


    def _resume(self, stage):
        """Skip a finished stage when its files are still in the project folder."""
        meta_path = self.folder / "project.json"
        if not meta_path.exists():
            return False
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            return False
        if meta.get("kind") and meta["kind"] != self.kind:
            return False
        if meta.get("options") and meta["options"] != self.options:
            return False
        done = set(meta.get("done") or [])
        if stage not in done:
            return False
        files = {k: v for k, v in (meta.get("files") or {}).items() if isinstance(v, str)}
        if stage == "preview":
            prev = files.get("preview")
            if not prev or not Path(prev).exists():
                return False
        elif stage == "build":
            if not any(files.get(k) and Path(files[k]).exists() for k in ("glb", "points", "splat", "splat_points")):
                return False
        self.files.update({k: v for k, v in files.items() if Path(v).exists()})
        self.done = done
        if meta.get("scale"):
            self.scale = meta["scale"]
            self.estimate = dict(self.scale)
        self._restore_data(meta)
        self._say(f"{stage} already done — continuing", 1)
        return True

    def _restore_data(self, meta=None):
        bp = self.folder / "bbox_points.npy"
        if bp.exists():
            self.data["bbox_points"] = np.load(bp)
        if meta:
            if meta.get("stats"):
                self.data["stats"] = meta["stats"]
            if meta.get("frames"):
                self.data["frames"] = meta["frames"]
        # photo / panorama depth cache (hash includes options)
        try:
            cache = self._cache("depth")
        except Exception:
            cache = None
        if cache is not None and cache.exists() and "depth" not in self.data and "distance" not in self.data:
            z = dict(np.load(cache, allow_pickle=True))
            self.data.update({kk: (v.item() if v.dtype == object and v.shape == () else v) for kk, v in z.items()})

    @classmethod
    def from_folder(cls, folder, on_progress=None):
        """Re-open a project from its folder (``project.json``) and continue from the last finished step."""
        folder = Path(folder)
        meta_path = folder / "project.json"
        if not meta_path.exists() and (folder / "work" / "project.json").exists():
            folder = folder / "work"
            meta_path = folder / "project.json"
        if not meta_path.exists():
            raise FileNotFoundError("This folder has no project.json (not a pyTo3D project).")
        meta = json.loads(meta_path.read_text())
        src = Path(meta.get("source_path") or meta.get("source") or "")
        if not src.exists():
            cand = folder / Path(meta.get("source") or "input").name
            src = cand if cand.exists() else src
        if not src.exists():
            # a model opened for viewing may live under files
            for k in ("glb", "splat", "points", "ply"):
                v = (meta.get("files") or {}).get(k)
                if v and Path(v).exists():
                    src = Path(v)
                    break
        if not src.exists():
            raise FileNotFoundError("The original file for this project is no longer at its saved path.")
        opts = {k: v for k, v in (meta.get("options") or {}).items()}
        p = cls(src, folder, kind=meta.get("kind"), mode=meta.get("mode") or "standard",
                on_progress=on_progress, **opts)
        p.files = {k: v for k, v in (meta.get("files") or {}).items() if isinstance(v, str) and Path(v).exists()}
        if isinstance((meta.get("files") or {}).get("print"), dict):
            p.files["print"] = meta["files"]["print"]
        p.done = set(meta.get("done") or ["open"])
        if meta.get("scale"):
            p.scale = meta["scale"]
            p.estimate = dict(p.scale)
        p._restore_data(meta)
        return p


def open_model(path, folder=None, on_progress=None):
    """Load a finished splat or mesh, or a pyTo3D project folder, straight into a viewer-ready project.

    Accepts PLY (mesh or splat), SPZ, compressed or raw, GLB (including Draco), OBJ, or a folder
    with ``project.json``. Skips preview and build.
    """
    path = Path(path)
    if path.is_dir() or path.name == "project.json":
        folder = path.parent if path.name == "project.json" else path
        return Project.from_folder(folder, on_progress=on_progress)
    from . import compress as cx, mesh as meshmod
    import trimesh
    folder = Path(folder) if folder else path.parent / (path.stem + "_pyto3d")
    folder.mkdir(parents=True, exist_ok=True)
    p = Project(path, folder, kind="scan", on_progress=on_progress)
    ext = path.suffix.lower()
    if ext == ".spz":
        ply = folder / "splat.ply"
        cx.spz_to_ply(path, ply)
        p.files["splat"] = str(ply)
        G = cx.read_spz(path)
        rgb = np.clip((0.5 + 0.28209479177 * G["color"]) * 255, 0, 255).astype(np.uint8)
        p.files["splat_points"] = str(folder / "splat_points.ply")
        meshmod.save_points(p.files["splat_points"], G["xyz"] * [1, -1, -1], rgb)
        p.data["bbox_points"] = G["xyz"] * [1, -1, -1]
    elif ext == ".ply" and cx.is_splat_ply(path):
        p.files["splat"] = str(path)
        from . import splat as splatmod
        G = splatmod.load(path)
        p.files["splat_points"] = str(folder / "splat_points.ply")
        pc, rgb = splatmod.preview_cloud(G)
        meshmod.save_points(p.files["splat_points"], pc * [1, -1, -1], rgb)
        p.data["bbox_points"] = G["xyz"] * [1, -1, -1]
    else:
        tm = trimesh.load(path, force=None, process=False)
        if hasattr(tm, "geometry") and not hasattr(tm, "faces"):
            tm = tm.to_geometry() if hasattr(tm, "to_geometry") else (tm.dump(concatenate=True) if hasattr(tm, "dump") else list(tm.geometry.values())[0])
        if hasattr(tm, "faces") and len(getattr(tm, "faces", [])):
            p.files.update(meshmod.save_mesh(tm, folder, "mesh", ("glb", "ply")))
            p.data["bbox_points"] = np.asarray(tm.vertices)
        else:
            p.files["points"] = str(folder / "points.ply")
            if hasattr(tm, "export"):
                tm.export(p.files["points"])
            else:
                raise ValueError(f"Cannot open {path.name} as a mesh or point cloud.")
            p.data["bbox_points"] = np.asarray(getattr(tm, "vertices", getattr(tm, "points")))
    p.done.update({"open", "preview", "build"})
    p._save()
    return p


def scale_splat(src, dst, s):
    """Copy a splat PLY with positions times ``s`` and sizes grown to match."""
    with open(src, "rb") as f:
        hdr = b""
        while not hdr.endswith(b"end_header\n"):
            hdr += f.readline()
        body = f.read()
    lines = hdr.decode().splitlines()
    names = [l.split()[2] for l in lines if l.startswith("property")]
    n = int([l for l in lines if l.startswith("element vertex")][0].split()[2])
    a = np.frombuffer(body[: n * 4 * len(names)], "<f4").reshape(n, len(names)).copy()
    for c in ("x", "y", "z"):
        a[:, names.index(c)] *= s
    for c in ("scale_0", "scale_1", "scale_2"):
        a[:, names.index(c)] += np.log(s)
    with open(dst, "wb") as f:
        f.write(hdr)
        f.write(a.tobytes())
        f.write(body[n * 4 * len(names):])


def run(source, folder, kind=None, mode="standard", print3d=False, animations=(), printable=False, **options):
    """Everything in one call with default choices. Returns the project.
    ``animations``: "combined" (one video), or "showcase" and "buildup" (two videos; the fly-through needs a splat);
    made before export."""
    p = Project(source, folder, kind, mode, **options)
    p.preview()
    p.build()
    for k in animations:                  # showcase needs a splat; buildup (and combined, as a build-up) works for every input
        if p.files.get("splat") or (k != "showcase" and p.files.get("points")):
            p.animate(k)
    p.export()
    if print3d:
        p.print_model()
    if printable:
        p.printable()
    return p
