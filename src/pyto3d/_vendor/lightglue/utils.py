# Trimmed from LightGlue utils.py (Apache-2.0, https://github.com/cvg/LightGlue): the image
# helpers are reduced to what ALIKED needs, and kornia is replaced by torch.nn.functional.
from types import SimpleNamespace
from typing import Tuple

import torch
import torch.nn.functional as F


class ImagePreprocessor:
    default_conf = {"resize": None, "side": "long", "interpolation": "bilinear", "align_corners": None, "antialias": True}

    def __init__(self, **conf) -> None:
        super().__init__()
        self.conf = SimpleNamespace(**{**self.default_conf, **conf})

    def __call__(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resize and preprocess an image, return image and resize scale"""
        h, w = img.shape[-2:]
        if self.conf.resize is not None:
            k = self.conf.resize / (max(h, w) if self.conf.side == "long" else min(h, w))
            size = (round(h * k), round(w * k))
            img = F.interpolate(img, size=size, mode=self.conf.interpolation, align_corners=self.conf.align_corners,
                                antialias=self.conf.antialias)
        scale = torch.Tensor([img.shape[-1] / w, img.shape[-2] / h]).to(img)
        return img, scale


class Extractor(torch.nn.Module):
    def __init__(self, **conf):
        super().__init__()
        # Patch origin --> default to center of pixel
        self.conf = SimpleNamespace(**{"origin": "center", **self.default_conf, **conf})
        if self.conf.origin not in ("center", "corner"):
            raise ValueError(f"Unknown origin: {self.conf.origin}")

    @property
    def coords_offset(self) -> float:
        """Offset added to pixel-center keypoints to output them in self.conf.origin."""
        return 0.5 if self.conf.origin == "corner" else 0.0

    def scale_keypoints(self, keypoints: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Scale keypoints by a scale factor"""
        if self.conf.origin == "corner":
            return keypoints / scales[None]  # origin at corner of pixel
        return (keypoints + 0.5) / scales[None] - 0.5  # origin at center of pixel

    @torch.no_grad()
    def extract(self, img: torch.Tensor, **conf) -> dict:
        """Perform extraction with online resizing"""
        if img.dim() == 3:
            img = img[None]  # add batch dim
        assert img.dim() == 4 and img.shape[0] == 1
        shape = img.shape[-2:][::-1]
        img, scales = ImagePreprocessor(**{**self.preprocess_conf, **conf})(img)
        feats = self.forward({"image": img})
        feats["image_size"] = torch.tensor(shape)[None].to(img).float()
        feats["keypoints"] = self.scale_keypoints(feats["keypoints"], scales)
        return feats
