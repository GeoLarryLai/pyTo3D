# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0.
#
# pyTo3D: hydra and the video-predictor builders are omitted. Configs are loaded
# with OmegaConf and instantiated with importlib so the image predictor runs on
# CPU, CUDA or MPS with only torch, torchvision and omegaconf.

from __future__ import annotations
import importlib
import logging
from pathlib import Path

import torch
from omegaconf import OmegaConf


def instantiate(cfg):
    """Build an object (and its nested objects) from a config with ``_target_`` keys."""
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    if isinstance(cfg, dict):
        if "_target_" in cfg:
            target = cfg["_target_"]
            kwargs = {k: instantiate(v) for k, v in cfg.items() if k != "_target_"}
            mod, name = target.rsplit(".", 1)
            return getattr(importlib.import_module(mod), name)(**kwargs)
        return {k: instantiate(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [instantiate(v) for v in cfg]
    return cfg


def build_sam2(config_file, ckpt_path=None, device="cpu", mode="eval", apply_postprocessing=True):
    """Build the SAM 2 image model from a YAML config and an optional checkpoint file."""
    cfg = OmegaConf.load(str(config_file))
    OmegaConf.resolve(cfg)
    if apply_postprocessing:
        extra = dict(dynamic_multimask_via_stability=True, dynamic_multimask_stability_delta=0.05,
                     dynamic_multimask_stability_thresh=0.98)
        if "sam_mask_decoder_extra_args" in cfg.model and cfg.model.sam_mask_decoder_extra_args is not None:
            cfg.model.sam_mask_decoder_extra_args.update(extra)
        else:
            cfg.model.sam_mask_decoder_extra_args = extra
    model = instantiate(cfg.model)
    if ckpt_path:
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        missing, unexpected = model.load_state_dict(sd)
        if missing or unexpected:
            logging.error("missing=%s unexpected=%s", missing, unexpected)
            raise RuntimeError("SAM 2 checkpoint did not match the model.")
    model = model.to(device)
    if mode == "eval":
        model.eval()
    return model
