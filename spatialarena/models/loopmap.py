# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""LoopMap (facebookresearch/loopmap): VGGT-Omega looped at test time.

The images go through LoopMap's own loader (EXIF orientation, bicubic resize
of the long side to --resolution, each side rounded half up to a multiple of
the 16-pixel patch, no crop or padding), so depth and intrinsics are restored
to each source image. On the SLAM protocol's fixed-size inputs the frames are
only center-cropped to the patch grid. The loop stops adaptively (LoopMap's
latent-token rule, at most --max_steps passes); its primary result is
exported. LoopMap predicts no confidence.
"""

from __future__ import annotations

from spatialarena.models import base
from spatialarena.models import registry
from spatialarena.models import utils

PATCH_SIZE = 16


@registry.register_model
class LoopMap(base.BaseModel):
    """LoopMap."""

    name = "LOOPMAP"
    description = "Run LoopMap benchmark adapter."
    code_path_env = "LOOPMAP_CODE_PATH"
    code_packages = ("loopmap",)
    ckpt_env = "LOOPMAP_CKPT_PATH"
    ckpt_default = "facebook/loopmap"
    uses_image_load_resolution = False
    resolution_help = "Long side of the model input (LoopMap's long_side)."
    default_resolution = 512
    batch_size_from_env = True
    requires_cuda = True

    @classmethod
    def add_arguments(cls, parser):
        parser.add_argument(
            "--max_steps",
            type=int,
            default=32,
            help="Most loop passes; the adaptive rule usually stops earlier.")
        parser.add_argument(
            "--memory_efficient_above",
            type=int,
            default=500,
            help=("Run LoopMap's MemoryEfficientInference from this many "
                  "views on (0: never)."))

    def __init__(self, args):
        super().__init__(args)
        self.load_images = None
        self.memory_efficient_cls = None
        self.steps = []

    def load(self, device):
        # pylint: disable=import-outside-toplevel
        import loopmap

        self.load_images = loopmap.load_images
        self.memory_efficient_cls = loopmap.MemoryEfficientInference
        return loopmap.LoopMapper.from_pretrained(self.args.ckpt_path,
                                                  device=device)

    def preprocess(self, image_paths, batch_index=None):
        if utils.fixed_input_size(image_paths):
            images = utils.load_patch_grid_tensor(image_paths, PATCH_SIZE)
            transforms = utils.patch_grid_crop_transforms(
                image_paths, PATCH_SIZE)
        else:
            # "stretch": frames of another aspect ratio take the first one's
            # grid instead of failing, as in the other methods' loaders.
            images = self.load_images(image_paths,
                                      long_side=self.args.resolution,
                                      patch_size=PATCH_SIZE,
                                      resize_policy="stretch")
            transforms = utils.pure_resize_transforms(
                image_paths, (images.shape[-1], images.shape[-2]),
                exif_transpose=True,
                policy="loopmap_resize_patch16")
        utils.record_model_input(images.shape[-1], images.shape[-2])
        return base.ModelInput(image_paths, images, transforms, batch_index)

    def forward(self, inputs):
        images = inputs.data
        threshold = self.args.memory_efficient_above
        self.model.model.memory_efficient_inference = (
            self.memory_efficient_cls()
            if threshold > 0 and images.shape[0] >= threshold else None)
        result = self.model.loop(images, max_steps=self.args.max_steps).primary
        self.steps.append(int(result.refinement_steps))
        c2w = utils.as_numpy(result.camera_to_world).astype("float32")
        intrinsics = utils.as_numpy(result.intrinsics).astype("float32")
        return base.Prediction(
            depth=utils.as_numpy(result.depth).astype("float32"),
            extrinsics_w2c=utils.c2w_to_w2c(c2w),
            intrinsics=intrinsics,
            points=utils.as_numpy(result.points).astype("float32"),
            colors=utils.colors_from_torch_images(images),
        )

    def metrics_extra(self, depth_only, images_per_run=None):
        extra = super().metrics_extra(depth_only, images_per_run)
        extra["patch_size"] = PATCH_SIZE
        extra["max_steps"] = self.args.max_steps
        extra["refinement_steps"] = self.steps
        return extra
