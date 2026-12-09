# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Pi4 (yyfz/Pi4): feed-forward 4D geometry, run for its geometry only.

The images are resized as Pi4's own loader does (`pi4.io.load_images`: EXIF
orientation, Lanczos resize of the long side to --resolution, each side
rounded to a multiple of the 16-pixel patch, no crop or padding), so depth
and intrinsics are restored to each source image. On the SLAM protocol's
fixed-size inputs the frames are only center-cropped to the patch grid.

Pi4 predicts camera-frame points, camera-to-world poses and one metric scale
per sequence: depth is the points' z and the poses' translations, both
multiplied by that scale (metric world points are m * (R @ P + t)). Pi4
predicts no intrinsics; they are fitted to the camera-frame points with the
principal point at the image center, as for Pi3. The tracking and motion
heads are not run (no query frame). Pi4 needs its own env (torch 2.12.1;
scripts/slurm/build_pi4_env.sh).
"""

from __future__ import annotations

import numpy as np

from spatialarena.models import base
from spatialarena.models import registry
from spatialarena.models import utils

PATCH_SIZE = 16


def pi4_model_size(width, height, long_side):
    """Returns Pi4's (width, height) model size of an image (pi4.io)."""
    scale = long_side / max(height, width)
    return (max(PATCH_SIZE,
                round(width * scale / PATCH_SIZE) * PATCH_SIZE),
            max(PATCH_SIZE,
                round(height * scale / PATCH_SIZE) * PATCH_SIZE))


def load_pi4_images(image_paths, long_side):
    """Loads images as Pi4's loader does, at the first image's model size.

    Returns:
        A [N, 3, H, W] float tensor in [0, 1].
    """
    # pylint: disable=import-outside-toplevel
    import torch
    from PIL import Image
    from PIL import ImageOps

    frames = []
    target = None
    for path in image_paths:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if target is None:
                target = pi4_model_size(image.width, image.height, long_side)
            frames.append(
                np.asarray(image.resize(target, Image.Resampling.LANCZOS)))
    images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    return images.float().div(255)


@registry.register_model
class Pi4(base.BaseModel):
    """Pi4."""

    name = "PI4"
    aliases = ("PI_4",)
    description = "Run Pi4 benchmark adapter."
    code_path_env = "PI4_CODE_PATH"
    code_packages = ("pi4",)
    ckpt_env = "PI4_CKPT_PATH"
    ckpt_default = "yyfz233/Pi4"
    uses_image_load_resolution = False
    resolution_help = "Long side of the model input (Pi4's max_size)."
    default_resolution = 512
    batch_size_from_env = True
    requires_cuda = True

    def __init__(self, args):
        super().__init__(args)
        self.metric_scales = []

    def load(self, device):
        from pi4 import Pi4 as Pi4Network  # pylint: disable=import-outside-toplevel

        return Pi4Network.from_pretrained(self.args.ckpt_path).to(device).eval()

    def preprocess(self, image_paths, batch_index=None):
        if utils.fixed_input_size(image_paths):
            images = utils.load_patch_grid_tensor(image_paths, PATCH_SIZE)
            transforms = utils.patch_grid_crop_transforms(
                image_paths, PATCH_SIZE)
        else:
            images = load_pi4_images(image_paths, self.args.resolution)
            transforms = utils.pure_resize_transforms(
                image_paths, (images.shape[-1], images.shape[-2]),
                exif_transpose=True,
                policy="pi4_resize_patch16")
        utils.record_model_input(images.shape[-1], images.shape[-2])
        return base.ModelInput(image_paths, images, transforms, batch_index)

    def forward(self, inputs):
        import torch  # pylint: disable=import-outside-toplevel

        images = inputs.data
        with torch.no_grad():
            result = self.model(images[None].to(self.device))
        scale = float(result["metric_scale"][0])
        local_points = utils.as_numpy(
            result["local_points"][0].float()).astype("float32")
        c2w = utils.as_numpy(
            result["camera_poses"][0].float()).astype("float32")
        c2w[:, :3, 3] *= scale
        depth = local_points[..., 2] * scale
        extrinsics = utils.c2w_to_w2c(c2w)
        intrinsics = utils.intrinsics_from_camera_points(local_points)
        self.metric_scales.append(scale)
        return base.Prediction(
            depth=depth,
            confidence=utils.as_numpy(
                result["confidence"][0].float()).astype("float32"),
            extrinsics_w2c=extrinsics,
            intrinsics=intrinsics,
            # Pi4's metric world points: m * (R @ P + t).
            points=np.einsum("nij,nhwj->nhwi", c2w[:, :3, :3],
                             local_points * scale) + c2w[:, None, None, :3, 3],
            colors=utils.colors_from_torch_images(images),
        )

    def metrics_extra(self, depth_only, images_per_run=None):
        extra = super().metrics_extra(depth_only, images_per_run)
        extra["patch_size"] = PATCH_SIZE
        extra["metric_scale"] = self.metric_scales
        extra["intrinsics"] = "fitted to the camera-frame points, centered"
        return extra
