# pyTo3D

Turn a single photo, a panorama, a 360 photo, a phone video or a 360 video into a 3D model on your own computer.

- Depth estimates for photos and panoramas from open-licensed AI models.
- Camera positions (COLMAP) and Gaussian splats (Brush) for phone and 360 video, with training steps and picture size you can set.
- Point clouds, meshes and Gaussian splats in real-world size, ready for Blender and other 3D apps.
- A closed, hole-filled mesh for 3D printing (STL and 3MF), with an optional flat base.
- Animations for videos: the model builds up, then the camera follows the capture path and circles the model.
- A local browser app that walks you through each step. Nothing is uploaded.
- Works on laptops and workstations: it checks memory, processor cores and the graphics card.

```bash
pip install pyto3d
pyto3d-app
```

On a computer with a graphics card, install the matching PyTorch build from https://pytorch.org.

On Intel Macs and Linux ARM (aarch64), phone video and 360 video need one more line, because pip has no pycolmap build there: `conda install -c conda-forge pycolmap`. Splat training has no official Brush build on those two systems.

Early-stage research software: many parts are experimental, and sizes from the model are estimates.

Source, examples and documentation: https://github.com/GeoLarryLai/pyTo3D

License: AGPL-3.0-or-later.
