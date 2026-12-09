# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Solv3R (ubc-vision/solv3r): a looped Transformer solving all views offline.

The images go through Solv3R's own loader (EXIF orientation, antialiased
bilinear resize of the long side to --resolution, each side rounded to a
multiple of the 14-pixel patch, no crop or padding), so depth and intrinsics
are restored to each source image. On the SLAM protocol's fixed-size inputs
the frames are only center-cropped to the patch grid.

As in Solv3R's offline benchmark (paper Table 1, eval/offline.py): all views
are solved together with --calls calls of the looped block (16), the cameras
are fitted to the predicted rays, and the world points are the depth maps
unprojected with those cameras.
"""

from __future__ import annotations

from spatialarena.models import base
from spatialarena.models import registry
from spatialarena.models import utils

PATCH_SIZE = 14


@registry.register_model
class Solv3R(base.BaseModel):
    """Solv3R."""

    name = "SOLV3R"
    description = "Run Solv3R benchmark adapter."
    code_path_env = "SOLV3R_CODE_PATH"
    code_packages = ("solv3r",)
    ckpt_env = "SOLV3R_CKPT_PATH"
    ckpt_default = "jgkwak/solv3r"
    uses_image_load_resolution = False
    resolution_help = "Long side of the model input (Solv3R's LONG_SIDE)."
    default_resolution = 504
    batch_size_from_env = True
    requires_cuda = True

    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument(
            "--calls",
            type=int,
            default=16,
            help="Calls of the looped block (16 in the paper's Table 1).")

    def __init__(self, args):
        super().__init__(args)
        self.solv3r = None

    def load(self, device):
        import solv3r  # pylint: disable=import-outside-toplevel
        from solv3r import images as solv3r_images  # pylint: disable=import-outside-toplevel
        from solv3r import model as solv3r_model  # pylint: disable=import-outside-toplevel

        self.solv3r = {
            "model_size": solv3r_images.model_size,
            "load_images": solv3r_images.load_images,
            "cameras_from_rays": solv3r_model.cameras_from_rays,
        }
        return solv3r.Solv3R.from_pretrained(self.args.ckpt_path, device=device)

    def preprocess(self, image_paths, batch_index=None):
        if utils.fixed_input_size(image_paths):
            images = utils.load_patch_grid_tensor(image_paths, PATCH_SIZE)
            transforms = utils.patch_grid_crop_transforms(
                image_paths, PATCH_SIZE)
        else:
            width, height = utils.source_image_size(image_paths[0],
                                                    exif_transpose=True)
            size = self.solv3r["model_size"](height,
                                             width,
                                             long_side=self.args.resolution)
            images = self.solv3r["load_images"](image_paths, size=size)
            transforms = utils.pure_resize_transforms(
                image_paths, (images.shape[-1], images.shape[-2]),
                exif_transpose=True,
                policy="solv3r_resize_patch14")
        utils.record_model_input(images.shape[-1], images.shape[-2])
        return base.ModelInput(image_paths, images, transforms, batch_index)

    def forward(self, inputs):
        images = inputs.data
        ctx = self.model.encode(images)
        state = self.model.solve(ctx, calls=self.args.calls)
        pred = self.model.decode(state, ctx)
        depth_conf = pred["depth_conf"].float()
        c2w, intrinsics = self.solv3r["cameras_from_rays"](pred["rays"],
                                                           depth_conf,
                                                           PATCH_SIZE)
        depth = utils.as_numpy(pred["depth"].float()[..., 0]).astype("float32")
        extrinsics = utils.c2w_to_w2c(utils.as_numpy(c2w).astype("float32"))
        intrinsics = utils.as_numpy(intrinsics).astype("float32")
        return base.Prediction(
            depth=depth,
            confidence=utils.as_numpy(depth_conf).astype("float32"),
            extrinsics_w2c=extrinsics,
            intrinsics=intrinsics,
            points=utils.unproject_depths_to_world(depth, extrinsics,
                                                   intrinsics),
            colors=utils.colors_from_torch_images(images),
        )

    def metrics_extra(self, depth_only, images_per_run=None):
        extra = super().metrics_extra(depth_only, images_per_run)
        extra["patch_size"] = PATCH_SIZE
        extra["calls"] = self.args.calls
        extra["cameras"] = "fitted to the predicted rays"
        return extra
