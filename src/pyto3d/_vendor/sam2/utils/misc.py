# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# pyTo3D: kept mask_to_box and a CPU/MPS connected-components helper. The official
# CUDA extension and the video-frame loaders are omitted.

import numpy as np
import torch


def get_connected_components(mask):
    """8-connected labels and areas for binary masks of shape (N, 1, H, W). Pure PyTorch/OpenCV, no CUDA extension."""
    import cv2

    labels, areas = [], []
    arr = mask.detach().to("cpu").numpy()
    for i in range(arr.shape[0]):
        binary = (arr[i, 0] > 0).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        area = np.zeros(lab.shape, np.int32)
        for k in range(1, n):
            area[lab == k] = stats[k, cv2.CC_STAT_AREA]
        labels.append(lab)
        areas.append(area)
    dev = mask.device
    return (torch.from_numpy(np.stack(labels)[:, None]).to(dev),
            torch.from_numpy(np.stack(areas)[:, None]).to(dev))


def mask_to_box(masks: torch.Tensor):
    """compute bounding box given an input mask

    Inputs:
    - masks: [B, 1, H, W] masks, dtype=torch.Tensor

    Returns:
    - box_coords: [B, 1, 4], contains (x, y) coordinates of top left and bottom right box corners, dtype=torch.Tensor
    """
    B, _, h, w = masks.shape
    device = masks.device
    xs = torch.arange(w, device=device, dtype=torch.int32)
    ys = torch.arange(h, device=device, dtype=torch.int32)
    grid_xs, grid_ys = torch.meshgrid(xs, ys, indexing="xy")
    grid_xs = grid_xs[None, None, ...].expand(B, 1, h, w)
    grid_ys = grid_ys[None, None, ...].expand(B, 1, h, w)
    min_xs, _ = torch.min(torch.where(masks, grid_xs, w).flatten(-2), dim=-1)
    max_xs, _ = torch.max(torch.where(masks, grid_xs, -1).flatten(-2), dim=-1)
    min_ys, _ = torch.min(torch.where(masks, grid_ys, h).flatten(-2), dim=-1)
    max_ys, _ = torch.max(torch.where(masks, grid_ys, -1).flatten(-2), dim=-1)
    return torch.stack([min_xs, min_ys, max_xs, max_ys], dim=-1)
