# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""LOOPMAP, SOLV3R and PI4: registration on every task, their shared transform helpers, and Pi4's output
conversion (camera-frame points, camera-to-world poses and a metric scale -> depth, w2c, intrinsics, points)."""

from __future__ import annotations

import argparse

import numpy as np
import pytest
import torch
from PIL import Image

from spatialarena import methods
from spatialarena.models import pi4 as pi4_model
from spatialarena.models import registry
from spatialarena.models import utils
from spatialarena.task_track_matrix import TASK_TRACK_MATRIX, runnable_tracks

NEW_METHODS = ("LOOPMAP", "SOLV3R", "PI4")


@pytest.mark.parametrize("name", NEW_METHODS)
def test_runs_on_the_rgb_track_of_every_task(name):
    spec = methods.resolve_method(name)
    assert registry.get_model(name).name == name
    for task in TASK_TRACK_MATRIX:
        assert runnable_tracks(task, spec) == ("rgb",), task


def test_intrinsics_are_recovered_from_camera_frame_points():
    height, width, focal_x, focal_y = 48, 64, 70.0, 55.0
    v, u = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    depth = 1.0 + np.random.default_rng(0).random((height, width))
    x = (u - (width - 1) / 2) / focal_x * depth
    y = (v - (height - 1) / 2) / focal_y * depth
    points = np.stack([x, y, depth], axis=-1)[None]

    intrinsics = utils.intrinsics_from_camera_points(points)

    np.testing.assert_allclose(
        intrinsics[0], [[focal_x, 0,
                         (width - 1) / 2], [0, focal_y,
                                            (height - 1) / 2], [0, 0, 1]],
        rtol=1e-5)


def test_fixed_input_crop_transforms_match_the_patch_grid_crop(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGB", (504, 378)).save(path)

    images = utils.load_patch_grid_tensor([str(path)], 16)
    [transform] = utils.patch_grid_crop_transforms([str(path)], 16)

    assert transform.model_wh == (images.shape[-1], images.shape[-2]) == (496,
                                                                          368)
    assert transform.crop == (4, 5, 4, 5)


def test_pure_resize_transforms_follow_exif_orientation(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6  # Rotated 90 degrees: shown as 30 x 40.
    Image.new("RGB", (40, 30)).save(path, exif=exif)

    [plain] = utils.pure_resize_transforms([str(path)], (16, 16))
    [oriented] = utils.pure_resize_transforms([str(path)], (16, 16),
                                              exif_transpose=True)

    assert plain.source_wh == (40, 30) and oriented.source_wh == (30, 40)


def test_pi4_model_size_follows_its_loader():
    assert pi4_model.pi4_model_size(1024, 436, 512) == (512, 224)
    assert pi4_model.pi4_model_size(640, 480, 512) == (512, 384)


class _FakePi4(torch.nn.Module):
    """Returns fixed camera-frame points, poses and metric scale."""

    def __init__(self, local_points, c2w, scale):
        super().__init__()
        self.local_points, self.c2w, self.scale = local_points, c2w, scale

    def forward(self, images):
        assert images.shape[:3] == (1, 2, 3)
        frames, _, height, width = images.shape[1:]
        return {
            "local_points": self.local_points[None],
            "camera_poses": self.c2w[None],
            "metric_scale": torch.tensor([self.scale]),
            "confidence": torch.ones(1, frames, height, width),
        }


def test_pi4_applies_its_metric_scale_to_depth_poses_and_points():
    height, width, scale = 16, 32, 2.5
    v, u = torch.meshgrid(torch.arange(height),
                          torch.arange(width),
                          indexing="ij")
    depth = torch.full((height, width), 3.0)
    focal = 20.0
    local = torch.stack([(u - (width - 1) / 2) / focal * depth,
                         (v - (height - 1) / 2) / focal * depth, depth],
                        dim=-1)
    local_points = torch.stack([local, local])
    c2w = torch.eye(4).repeat(2, 1, 1)
    c2w[1, :3, 3] = torch.tensor([1.0, 0.0, 0.0])

    model = pi4_model.Pi4(argparse.Namespace(resolution=512))
    model.model = _FakePi4(local_points, c2w, scale)
    inputs = pi4_model.base.ModelInput(["a.png", "b.png"],
                                       torch.zeros(2, 3, height, width))
    prediction = model.forward(inputs)

    np.testing.assert_allclose(prediction.depth, 3.0 * scale)
    np.testing.assert_allclose(prediction.intrinsics[0][0, 0], focal, rtol=1e-5)
    # Camera 1 sits at x = 2.5 m (its translation times the scale); w2c holds -R^T t.
    np.testing.assert_allclose(prediction.extrinsics_w2c[1][:3, 3],
                               [-scale, 0, 0],
                               atol=1e-6)
    np.testing.assert_allclose(prediction.points[1],
                               local.numpy() * scale + [scale, 0, 0],
                               atol=1e-5)
    assert model.metric_scales == [scale]
