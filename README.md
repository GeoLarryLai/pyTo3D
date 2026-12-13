<p align="center"><img src="image/logo.png" alt="pyTo3D" width="220"></p>
<p align="center">
<a href="https://doi.org/10.5281/zenodo.24814937"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24814937-blue" alt="DOI"></a> <a href="https://github.com/GeoLarryLai/pyTo3D/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-lightgrey" alt="License"></a>
<br>
<a href="https://pypi.org/project/pyto3d/"><img src="https://img.shields.io/badge/python-3.10%2B-lightgrey" alt="Python versions"></a> <a href="https://pypi.org/project/pyto3d/"><img src="https://img.shields.io/pypi/v/pyto3d?color=orange" alt="PyPI version"></a> <a href="https://pepy.tech/projects/pyto3d"><img src="https://img.shields.io/pepy/dt/pyto3d?label=pypi%20downloads&color=orange" alt="PyPI downloads"></a> <a href="https://anaconda.org/conda-forge/pyto3d"><img src="https://img.shields.io/conda/vn/conda-forge/pyto3d?label=conda-forge&color=green" alt="conda-forge version"></a> <a href="https://anaconda.org/conda-forge/pyto3d"><img src="https://img.shields.io/conda/dn/conda-forge/pyto3d?label=conda%20downloads&color=green" alt="conda downloads"></a>
</p>

# pyTo3D

> [!WARNING]
> **pyTo3D** is at an early stage of development. Many parts are experimental and not yet validated. Sizes from the model are estimates; check them before relying on them.

**pyTo3D** turns a single photo, a panorama, a 360 photo, a phone video or a 360 video into a 3D model on your own computer. Photos get a depth estimate from open-licensed AI models. Videos get camera positions (COLMAP) and a Gaussian splat (Brush). Every model can become a point cloud, a mesh and a closed, hole-filled mesh for 3D printing, in real-world size. A local browser app walks you through each step, and nothing is uploaded.

## Installation

```bash
pip install pyto3d
```

From the repository:

```bash
git clone https://github.com/GeoLarryLai/pyTo3D.git
cd pyTo3D
pip install -e .
```

Requires Python 3.10 or newer (tested up to 3.14). iPhone HEIC photos (and their depth maps) and Draco-compressed GLB mesh exports are included.

On Intel Macs and on Linux ARM (aarch64) computers, pip has no build of pycolmap, so the phone video and 360 video types are greyed out in the app until you add it with one line:

```bash
conda install -c conda-forge pycolmap
```

Photos, panoramas and 360 photos work with the plain pip install on every system. Brush (Gaussian splat training) has no official build for Intel Macs or Linux ARM, so splat training is not available there. Intel Macs with pip also need Python 3.10 to 3.12, because PyTorch has no newer Intel Mac builds on pip; use conda-forge for Python 3.13 or newer.

pyTo3D uses the computer's graphics card for the AI depth models, people masks, feature matching and animation frame drawing when the installed PyTorch supports that card. Pick the matching PyTorch build at https://pytorch.org. Brush training already runs on most graphics cards. Frame drawing on non-Mac graphics cards hasn't been timed on real hardware yet.

On computers where pyTo3D can't use the graphics card, `pip install numba` (or `conda install -c conda-forge numba`) speeds up drawing the frames for the animation videos (the build-up, fly-through and orbit videos). On the processor it's about 5× faster for a 200,000-splat scene (0.14 s versus 0.76 s per 400×225 frame, measured on an 8-core computer) and about 15× faster for a 2.4-million-splat model (0.64 s versus 9.8 s per frame). The frames look the same, and it doesn't affect depth, camera solving, splat training or meshes.

```bash
pip install numba
conda install -c conda-forge numba
```

To run the tests from a clone: `pip install pytest` and then `pytest`.

Model weights and the Brush program download once, on first use, into a cache folder (about 0.1 to 1.4 GB per model, 40 to 160 MB for Brush). You can move the cache, point to a folder of models you already have, or turn downloads off; see [Settings](#settings).

## Citation

Lai, L.S.-H. (2026) pyTo3D. *Zenodo*, [https://doi.org/10.5281/zenodo.24814937](https://doi.org/10.5281/zenodo.24814937)

## What it can do

| Input | Files | What you get |
|---|---|---|
| Single photo | JPEG, PNG, TIFF, WebP, HEIC | depth estimate, point cloud, mesh, relief plaque (the hidden back side is guessed) |
| Panorama | wide photo (2.3:1 or wider) | a 3D scene you can look around in |
| 360 photo | 2:1 equirectangular JPEG or PNG | a full 3D room or landscape around the camera, tiny-planet plaque |
| Phone video | MOV, MP4, M4V | camera path, sparse points, Gaussian splat, mesh |
| 360 video | stitched 2:1 MP4 | camera path through every cut, sparse points, Gaussian splat, mesh |
| 3D scan or model | OBJ, GLB, PLY, SPZ or STL (for example from Polycam or Scaniverse) | opened straight in the viewer |

- **Real size.** A metric depth model gives a first size, marked *estimated*. Type a known size, or click both ends of something you know and enter its length; the size is then marked *calibrated*.
- **Splat training you can tune.** Training steps and picture size are set in the app. The defaults (40,000 steps; 1600 px for phone video, 800 px for 360 video) give the sharpest result.
- **Animations.** For videos, one combined video: the model builds up, the camera flies to the first camera, follows the whole capture path, flies out and circles the model once. Separate build-up and fly-through videos are also available.
- **Model tools.** Fill holes, remove floaters and loose pieces, simplify, turn a splat or point cloud into a mesh.
- **Exports for Blender and other 3D apps.** Mesh (GLB, OBJ, PLY), point cloud (PLY) and Gaussian splat (PLY, and SPZ for web viewers), in meters.
- **3D printing.** A closed, hole-filled solid with an optional flat base, in millimeters (STL and 3MF), plus the same solid as OBJ and GLB for Blender. Photos can print as a relief plaque, 360 photos as a tiny-planet plaque.
- **Runs on ordinary computers.** It checks memory, processor cores and the graphics card and picks working sizes to match. *Standard* leaves room for other work; *Boost* uses most of the computer. It stops with a clear message instead of freezing the computer.

Limitations: one photo cannot show what is behind the subject, so the back of a photo model is guessed. Splat training needs a GPU to finish in reasonable time (about 70 minutes for the defaults on a fast laptop GPU; many hours on a processor alone). Shiny, moving or textureless surfaces and empty sky reconstruct poorly. Colors are not kept in the printable mesh.

## Examples

**Phone video to a Gaussian splat.** A handheld iPhone video of The Wave, Arizona. The cameras and points appear in capture order, the splat sharpens through training, then the camera flies along the capture path and circles the model.

<p align="center"><img src="image/ex_phone_video.gif" alt="Phone video to a Gaussian splat"></p>

**360 video to a Gaussian splat.** A walk through Wall Street in [Bryce Canyon National Park](https://www.nps.gov/brca/), Utah, filmed with a 360 camera and solved as one camera rig of 12 views.

<p align="center"><img src="image/ex_360_video.gif" alt="360 video to a Gaussian splat"></p>

**Panorama to a 3D scene.** Depth estimated from one iPhone panorama of White Pocket, Arizona, seen from around the camera.

<p align="center"><img src="image/ex_panorama.gif" alt="Panorama to a 3D scene"></p>

**Single photo to 3D.** A photo of Vincent van Gogh's *Self-Portrait* at the [Harvard Art Museums](https://harvardartmuseums.org/), turned into a depth model.

<p align="center"><img src="image/ex_photo.gif" alt="Single photo to 3D"></p>

**Hole-filled printable mesh.** The same model after cleaning, closed into one solid on a flat base, ready for a slicer.

<p align="center"><img src="image/ex_print.gif" alt="Printable mesh"></p>

**An early test: a phone video of a painting.** A short handheld clip turned into a splat.

<p align="center"><img src="image/ex_painting_splat.gif" alt="Painting splat from a phone video"></p>

Five notebooks run every step in Python, with explanations and settings at the top: single photo, panorama, 360 photo, phone video and 360 video (`notebooks/`).

## Interactive app

```bash
pyto3d-app                 # opens the app in your browser
pyto3d-app my_projects     # keep projects in another folder
```

[![The whole app demo](docs/videos/pyTo3D_demo.webp)](docs/videos/pyTo3D_demo.mp4)

*Sped-up preview. Click it to [watch the 720p video](docs/videos/pyTo3D_demo.mp4) (about 3 minutes): a phone video and a 360 video to Gaussian splats, a panorama and a painting photo to 3D, then cleaning and a printable mesh.*

Drop a file on the start page, or pick **Photo types**, **Video types** or **Open model**. The left rail shows the steps; finished steps get a check mark and you can go back to any of them.

1. **Open.** pyTo3D guesses the input type and says so in one sentence; you can pick another. Short capture tips are shown here.
2. **Preview.** A depth map for photos, or the sharpest frames for videos.
3. **Build 3D.** One button, with a rough estimate of time, memory and disk. *More options* holds the depth model, detail settings and, for videos, the camera solver, the feature matching and the splat training settings. An interrupted run continues from the last finished step.
4. **View & scale.** Orbit or walk (WASD) through the model, with a size box. **Enter VR** appears when the browser supports it. Check or set the real size here: type one size, or click the two ends of something you know and type its length. Each known object gets its own colour, as a line with two dots on the model and as a row in the side panel. With two or more, the size is their average, and the panel says how far apart they are.
5. **Model tools.** View, repair, convert to a mesh, and export, including the printable mesh and, for videos, the animations.

The Models page lists every downloadable model with its size and license, can download or delete each one, and can switch to offline mode.

## Command line

```bash
pyto3d photo.jpg                                      # all steps with default choices
pyto3d video.mov --mode boost --print                 # use more of the computer, and make a print file
pyto3d video.mov --splat-steps 10000 --splat-px 800   # faster, softer splat
pyto3d video.mov --animations                         # one combined video (or: separate, all)
pyto3d photo.jpg --printable                          # hole-filled closed mesh for printing and Blender
```

## Opening the results in Blender

- **Mesh, point cloud and printable mesh** (GLB, OBJ, PLY, STL): Blender opens these with no add-on (File > Import). A point cloud comes in as points, without faces.
- **Gaussian splat (PLY)**: Blender's own PLY import shows only the splat centres as points. To see the real splat, install the free **3DGS Render** add-on by KIRI Engine (Apache 2.0 license, from its GitHub releases page; install the ZIP from Blender's Preferences, Get Extensions, Install from Disk). Version 4 works with Blender 4.2 to 4.5; version 5.1 works with Blender 5.1 and 5.2. The add-on reads the splat PLY, not SPZ.
- **3MF**: Blender has no built-in 3MF import. Use the STL or OBJ in Blender, and the 3MF in a slicer.

## Settings

| Environment variable | What it does |
|---|---|
| `PYTO3D_CACHE` | moves the folder for downloads and cached results |
| `PYTO3D_MODELS` | a folder of model files you already have |
| `PYTO3D_OFFLINE=1` | refuses any further downloads |
| `PYTO3D_BRUSH` | uses your own Brush program |

People in 360 video are masked with SAM 2.1 (Tiny, about 156 MB, downloaded on first use; boxes are used if it cannot download).

## Models and licenses

Default models have licenses that allow any use:

| Model | Used for | Weights license |
|---|---|---|
| Depth Anything 3 Small, Base, Mono-Large | depth of photos and panoramas | Apache-2.0 |
| Depth Anything 3 Metric-Large | first real-world size | Apache-2.0 |
| DA360 Small | depth of 360 photos | Apache-2.0 (built on Depth Anything V2 Small) |

Optional models (DA360 Base and Large, Depth Anything 3 Large and Giant, Depth Pro) have non-commercial or research-only weights. They are never bundled and download only when you choose them and accept their license.

Brush (Apache-2.0) is downloaded as its official program and run separately. COLMAP and pycolmap (BSD-3-Clause), PyMeshLab (GPL-3.0), scikit-image (BSD-3-Clause), trimesh (MIT) and three.js (MIT) are used under their own licenses; see NOTICE.
