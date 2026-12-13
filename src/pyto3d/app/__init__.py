# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""app: pyTo3D local browser app - open a file, follow the steps, get a 3D model.

    pyto3d-app [PROJECTS_FOLDER]          # opens http://127.0.0.1:<free port>/

Local only (127.0.0.1). Files you open are copied into the projects folder; nothing is uploaded
anywhere else. Long steps run in the background and report progress.
"""
from pathlib import Path
import argparse, os, shutil, socket, subprocess, sys, threading, traceback, uuid, webbrowser

__all__ = ["create_app", "main"]
STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = ("127.0.0.1", "localhost")


class Job:
    def __init__(self):
        self.id = uuid.uuid4().hex[:8]
        self.state, self.text, self.frac, self.error, self.result = "running", "starting", 0.0, None, None

    def as_dict(self):
        return dict(id=self.id, state=self.state, text=self.text, frac=round(self.frac, 3), error=self.error, result=self.result)


def _url(pid, path, root, folder=None):
    try:
        return f"/files/{pid}/" + Path(path).resolve().relative_to(root / pid).as_posix()
    except (ValueError, TypeError):
        pass
    try:                      # a project folder opened from elsewhere on this computer
        return f"/files/{pid}/@/" + Path(path).resolve().relative_to(Path(folder).resolve()).as_posix()
    except (ValueError, TypeError):
        return None


def _numba_ok():
    try:
        import numba  # noqa: F401
        return True
    except ImportError:
        return False


def create_app(projects_dir: str = "pyto3d_projects", allowed_hosts=LOCAL_HOSTS):
    from fastapi import FastAPI, HTTPException, UploadFile, File, Body
    from fastapi.responses import HTMLResponse, FileResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    from .. import inputs, resources, scale as sc, __version__
    from ..pipeline import Project, open_model

    root = Path(projects_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="pyTo3D", docs_url=None, redoc_url=None)
    app.state.root, app.state.projects, app.state.jobs = root, {}, {}
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    def project(pid) -> Project:
        p = app.state.projects.get(pid)
        if p is None:
            raise HTTPException(404, "unknown project; open the file again")
        return p

    def state(pid):
        p = project(pid)
        files = {k: _url(pid, v, root, p.folder) for k, v in p.files.items() if isinstance(v, str)}
        files["source"] = _url(pid, p.source, root, p.folder)
        out = dict(id=pid, name=p.source.name, kind=p.kind, sentence=p.detected["sentence"], done=sorted(p.done),
                   mode=p.mode, options=p.options, files=files, scale=p.scale, scale_label=sc.label(p.scale),
                   stats=p.data.get("stats"), frames=p.data.get("frames"), stages=p.timer.rows, total=p.timer.total())
        if "build" in p.done and p.data.get("bbox_points") is not None:
            out["bbox"] = p.bbox()
            out["dims_m"] = p.dims("m")
        out["repair"] = p.data.get("repair_report")
        out["cloud_n"] = int(len(p.data["bbox_points"])) if p.data.get("bbox_points") is not None else 0
        out["has_mesh"] = bool(p.files.get("glb"))
        out["start_cam"] = p.start_camera() if "build" in p.done else None
        for key in ("print", "printable"):
            if isinstance(p.files.get(key), dict):
                pr = p.files[key]
                out[key] = dict(check=pr["check"], **{k: _url(pid, v, root, p.folder) for k, v in pr.items() if k != "check"})
        return out

    def run_job(fn, pid):
        job = Job()
        app.state.jobs[job.id] = job
        p = project(pid)

        def progress(text, frac):
            job.text, job.frac = text, frac
        p.on_progress = progress

        def work():
            try:
                fn(p)
                job.state, job.frac, job.result = "done", 1.0, state(pid)
            except Exception as e:                      # shown to the person in the app
                job.state, job.error = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc()
        threading.Thread(target=work, daemon=True).start()
        return job.as_dict()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text()

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return FileResponse(STATIC / "favicon.ico")

    @app.get("/api/info")
    def info():
        m = resources.machine()
        modes = {k: {f: v for f, v in resources.profile(k).as_dict().items() if f != "machine"} for k in ("standard", "boost")}
        from .. import matching, video360, catalog, models, raster
        from .. import animate
        rec = {k: catalog.recommend(k, m) for k in ("photo", "panorama", "pano360", "video", "video360", "scan")}
        return dict(version=__version__, machine=m, modes=modes, kinds=inputs.KINDS, matching=matching.names(),
                    matching360=video360.names(), view_layouts=video360.layouts(), video_res=list(animate.RESOLUTIONS),
                    models=catalog.status(), cache=catalog.cache_usage(), recommend=rec,
                    offline=models.offline(), models_dir=_short(models.models_dir()),
                    draco=True, heic=True, colmap=inputs.colmap_ok(), numba=_numba_ok(), render=raster.default_device())

    @app.post("/api/open")
    async def open_file(file: UploadFile = File(...)):
        """A file chosen or dropped in the browser: copied into a new project folder."""
        pid = uuid.uuid4().hex[:8]
        name = Path(file.filename or "input").name
        d = root / pid
        d.mkdir()
        dst = d / name
        with dst.open("wb") as fp:
            shutil.copyfileobj(file.file, fp, 1 << 20)
        return _new_project(pid, dst)

    @app.post("/api/open_path")
    def open_path(body: dict = Body(...)):
        """A file or pyTo3D project folder on this computer given by its path (no copy)."""
        src = Path(body.get("path", "")).expanduser()
        if not src.exists():
            raise HTTPException(404, "file not found")
        pid = uuid.uuid4().hex[:8]
        (root / pid).mkdir()
        if src.is_dir() or src.name == "project.json" or body.get("as_model"):
            return _open_model(pid, src)
        return _new_project(pid, src)

    @app.post("/api/open_model")
    async def open_model_api(file: UploadFile = File(...)):
        """A finished splat or mesh chosen in the browser, opened straight in the viewer."""
        pid = uuid.uuid4().hex[:8]
        d = root / pid
        d.mkdir()
        name = Path(file.filename or "model").name
        dst = d / name
        with dst.open("wb") as fp:
            shutil.copyfileobj(file.file, fp, 1 << 20)
        return _open_model(pid, dst)

    def _open_model(pid, src):
        try:
            p = open_model(src, root / pid / "work")
        except (ValueError, FileNotFoundError, ImportError) as e:
            raise HTTPException(400, str(e))
        app.state.projects[pid] = p
        return state(pid)

    def _new_project(pid, src):
        try:
            p = Project(src, root / pid / "work")
        except (ValueError, ImportError) as e:
            raise HTTPException(400, str(e))
        app.state.projects[pid] = p
        return state(pid)

    @app.post("/api/{pid}/kind")
    def set_kind(pid: str, body: dict = Body(...)):
        p = project(pid)
        kind = body.get("kind")
        if kind not in inputs.KINDS:
            raise HTTPException(400, "unknown kind")
        new = Project(p.source, p.folder, kind, p.mode)
        app.state.projects[pid] = new
        return state(pid)

    @app.post("/api/{pid}/mode")
    def set_mode(pid: str, body: dict = Body(...)):
        project(pid).set_mode(body.get("mode", "standard"))
        return state(pid)

    @app.post("/api/{pid}/options")
    def set_options(pid: str, body: dict = Body(...)):
        p = project(pid)
        p.options.update({k: (None if k == "frames" and not v else v) for k, v in body.items() if k in p.options})
        return state(pid)

    @app.post("/api/{pid}/preview")
    def preview(pid: str):
        return run_job(lambda p: p.preview(), pid)

    @app.post("/api/{pid}/build")
    def build(pid: str):
        return run_job(lambda p: p.build(), pid)

    @app.post("/api/{pid}/repair")
    def repair(pid: str, body: dict = Body(default={})):
        simplify = body.get("simplify")
        return run_job(lambda p: p.repair(fill_holes=bool(body.get("fill_holes")), floaters=bool(body.get("floaters")),
                                          simplify=float(simplify) if simplify else None), pid)

    @app.post("/api/{pid}/convert")
    def convert(pid: str, body: dict = Body(default={})):
        return run_job(lambda p: p.convert(depth=int(body.get("depth", 8))), pid)

    @app.post("/api/{pid}/scale")
    def set_scale(pid: str, body: dict = Body(...)):
        p = project(pid)
        unit = body.get("unit", "m")
        try:
            if body.get("reset"):
                p.reset_scale()
            elif "pairs" in body:
                p.measure(body["pairs"], unit)
            elif "values" in body:
                p.set_axis_sizes(body["values"], unit)
            else:
                p.set_size(int(body["axis"]), float(body["value"]), unit)
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e))
        return state(pid)

    @app.post("/api/{pid}/export")
    def export(pid: str, body: dict = Body(default={})):
        fm = tuple(body.get("formats") or ("glb", "ply", "points", "splat"))
        compress = bool(body.get("compress", True))
        return run_job(lambda p: p.export(formats=fm, compress=compress), pid)

    @app.post("/api/{pid}/animate")
    def animate(pid: str, body: dict = Body(default={})):
        kind = body.get("kind", "combined")
        if kind not in ("combined", "showcase", "buildup"):
            raise HTTPException(400, "kind is combined, showcase or buildup")
        files = project(pid).files
        if not files.get("splat") and not (kind != "showcase" and files.get("points")):
            raise HTTPException(400, "The fly-through needs a splat. Build a video with splat training on."
                                if kind == "showcase" else "Build the model first.")
        return run_job(lambda p: p.animate(kind, frames=body.get("frames"), res=body.get("res", "720p"),
                                           fps=body.get("fps"), crf=body.get("crf"), target_mb=body.get("target_mb"),
                                           bitrate=body.get("bitrate"), width=body.get("width"),
                                           height=body.get("height"), caption=body.get("caption")), pid)

    @app.post("/api/{pid}/print")
    def print3d(pid: str, body: dict = Body(default={})):
        kw = dict(shape=body.get("shape"), width_mm=body.get("width_mm"), solid=bool(body.get("solid", True)),
                  base=bool(body.get("base", True)), formats=tuple(body.get("formats") or ("stl", "3mf")))
        return run_job(lambda p: p.print_model(**kw), pid)

    @app.post("/api/{pid}/printable")
    def printable(pid: str, body: dict = Body(default={})):
        w = body.get("width_mm")
        return run_job(lambda p: p.printable(width_mm=float(w) if w else None, base=bool(body.get("base", True))), pid)


    @app.get("/api/models")
    def models_status():
        from .. import catalog
        return dict(models=catalog.status(), cache=catalog.cache_usage())

    @app.post("/api/models/{item_id}/download")
    def models_download(item_id: str):
        from .. import catalog
        return run_catalog(lambda: catalog.download(item_id))

    @app.post("/api/models/{item_id}/delete")
    def models_delete(item_id: str):
        from .. import catalog
        try:
            ok = catalog.delete(item_id)
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        return dict(deleted=ok, models=catalog.status(), cache=catalog.cache_usage())

    @app.post("/api/offline")
    def set_offline(body: dict = Body(...)):
        import os
        from .. import models, catalog
        on = bool(body.get("offline"))
        if on:
            os.environ["PYTO3D_OFFLINE"] = "1"
            models.apply_env()
        else:
            os.environ.pop("PYTO3D_OFFLINE", None)
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        return dict(offline=models.offline(), cache=catalog.cache_usage())

    @app.post("/api/models_dir")
    def set_models_dir(body: dict = Body(...)):
        import os
        from .. import models, catalog
        path = body.get("path") or ""
        if path:
            os.environ["PYTO3D_MODELS"] = str(Path(path).expanduser())
        else:
            os.environ.pop("PYTO3D_MODELS", None)
        return dict(models_dir=_short(models.models_dir()), models=catalog.status(), cache=catalog.cache_usage())

    @app.post("/api/estimate")
    def estimate(body: dict = Body(...)):
        from .. import catalog
        return catalog.estimate(body.get("kind") or "photo", body.get("mode") or "standard",
                                body.get("options") or {})

    def run_catalog(fn):
        job = Job()
        app.state.jobs[job.id] = job
        def work():
            try:
                path = fn()
                from .. import catalog
                job.state, job.frac, job.result = "done", 1.0, dict(path=str(path), models=catalog.status(), cache=catalog.cache_usage())
            except Exception as e:
                job.state, job.error = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc()
        threading.Thread(target=work, daemon=True).start()
        return job.as_dict()

    @app.get("/api/{pid}")
    def get_state(pid: str):
        return state(pid)

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        j = app.state.jobs.get(jid)
        if j is None:
            raise HTTPException(404, "unknown job")
        return j.as_dict()

    @app.get("/files/{pid}/{path:path}")
    def files(pid: str, path: str):
        base = root / pid
        if path.startswith("@/"):
            base, path = project(pid).folder.resolve(), path[2:]
        f = (base / path).resolve()
        if base not in f.parents or not f.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(f)

    @app.post("/api/{pid}/open_folder")
    def open_folder(pid: str):
        p = project(pid)
        d = Path(p.files.get("export") or p.folder)
        if not getattr(app.state, "testing", False):
            _open_folder(d)
        return dict(opened=d.name)

    @app.post("/api/quit")
    def quit_():
        srv = getattr(app.state, "server", None)
        if srv is not None:
            srv.should_exit = True
        return dict(quitting=True)

    return app


def _short(path):
    """A folder path for display: the home folder is written as ~."""
    s = str(path)
    home = str(Path.home())
    return "~" + s[len(home):] if s == home or s.startswith(home + os.sep) else s


def _open_folder(p):
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    elif os.name == "nt":
        os.startfile(str(p))          # noqa: S606 - local folder made by the app
    else:
        subprocess.Popen(["xdg-open", str(p)])


def _free_port(preferred=8770):
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("no free port")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pyto3d-app", description="pyTo3D app (local browser window)")
    ap.add_argument("folder", nargs="?", default="pyto3d_projects", help="where projects are saved (default: ./pyto3d_projects)")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    a = ap.parse_args(argv)
    import uvicorn
    app = create_app(a.folder)
    port = _free_port(a.port or 8770)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    app.state.server = server
    url = f"http://127.0.0.1:{port}/"
    print(f"pyTo3D app: {url}  (Ctrl+C or the Quit button to stop)")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    print("pyTo3D app stopped.")
    return 0
