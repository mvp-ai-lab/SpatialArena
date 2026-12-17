#!/usr/bin/env python
# Copyright (c) 2026 Yu Chen. All rights reserved.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Materialize TerraSky3D test scenes into canonical SfM benchmark datasets.

Source: Hugging Face dataset `mattia-durso/TerraSky3D` (CC BY 4.0), downloaded
as one tar per test scene (`test/<scene>.tar`, ~17.5 GB total) by
`scripts/download/terrasky3d.sh`, or extracted scene folders containing
`frames_anonymized/` or `frames/` and `colmap/sparse/0/`.

The 12 official test scenes are split into two canonical SfM datasets:

- `SfM/terrasky3d_ground`: 9 ground landmark scenes (uniform 2160x3840; eight
  spanning multiple focal lengths and `salzburg_recthe_altstadt` using 13 mm
  only).
- `SfM/terrasky3d_aerial2ground`: 3 mixed aerial+ground landmark scenes
  (2160x3840 ground + 3840x2160 drone aerial).

By default each scene keeps up to 100 equispaced registered images (pinned in
`scripts/preprocess/assets/terrasky3d_sfm_split.json`), flattens
`<cam>/<frame>.jpg` to `images/<cam>__<frame>.jpg`, verifies that each frame
matches its COLMAP camera dimensions without EXIF rotation, and writes a pruned
text COLMAP model (cameras, images, and surviving 3D points) to `sparse/0/`.
Dense depth maps are intentionally omitted.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
import logging
import pathlib
import shutil
import sys
import tarfile
import tempfile

import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# pylint: disable=wrong-import-position
from spatialarena.eval import dataset_registry  # noqa: E402
from spatialarena.geometry import read_write_model  # noqa: E402

# pylint: enable=wrong-import-position

LOGGER = logging.getLogger(__name__)

TERRASKY3D_REPO = "mattia-durso/TerraSky3D"
# Pinned revision of the HF dataset repo (read 2026-12-17).
TERRASKY3D_REVISION = "86e15a103fe6bd11eff4c6e8bfc28ffba26ef179"

DEFAULT_SOURCE_ROOT = (dataset_registry.DEFAULT_BENCHMARK_ROOT / "SfM_source" /
                       "terrasky3d")
DEFAULT_SPLIT_PATH = (pathlib.Path(__file__).resolve().parent / "assets" /
                      "terrasky3d_sfm_split.json")

GROUND_DATASET = "terrasky3d_ground"
AERIAL2GROUND_DATASET = "terrasky3d_aerial2ground"
GROUND_SCENES = (
    "graz_church",
    "graz_townhall",
    "graz_university",
    "munich_frauenkirche",
    "munich_marienplatz",
    "munich_theatine_church",
    "salzburg_andrakirche",
    "salzburg_recthe_altstadt",
    "vienna_state_opera",
)
AERIAL2GROUND_SCENES = (
    "udine_devils_bridge",
    "udine_fagagna_church",
    "udine_villalta_castle",
)
DATASET_SCENES: dict[str, tuple[str, ...]] = {
    GROUND_DATASET: GROUND_SCENES,
    AERIAL2GROUND_DATASET: AERIAL2GROUND_SCENES,
}
COLMAP_FORMATS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (".bin", ("cameras.bin", "images.bin", "points3D.bin")),
    (".txt", ("cameras.txt", "images.txt", "points3D.txt")),
)
FRAMES_DIR_CANDIDATES = ("frames_anonymized", "frames")
EXIF_ORIENTATION_TAG = 274


def load_split(split_path: pathlib.Path = DEFAULT_SPLIT_PATH) -> dict:
    """Loads the committed TerraSky3D split manifest.

    Args:
        split_path: Path to the JSON split manifest.

    Returns:
        Parsed JSON dictionary with split metadata and per-scene frame lists.

    Raises:
        FileNotFoundError: If `split_path` does not exist.
    """
    resolved = pathlib.Path(split_path)
    if not resolved.is_file():
        raise FileNotFoundError(
            f"TerraSky3D split manifest not found: {resolved}")
    return json.loads(resolved.read_text(encoding="utf-8"))


def flatten_image_name(relative_name: str) -> str:
    """Converts `<cam>/<frame>.jpg` into a flat `<cam>__<frame>.jpg` name.

    Args:
        relative_name: COLMAP image name relative to the scene's frames root.

    Returns:
        Flattened filename preserving the camera-folder prefix.

    Raises:
        ValueError: If `relative_name` is empty or traverses parent directories.
    """
    normalized = str(relative_name).replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if not normalized or normalized.startswith("/"):
        raise ValueError(f"Invalid TerraSky3D image name: {relative_name!r}")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in {".", ".."} for part in parts):
        raise ValueError(f"Invalid TerraSky3D image name: {relative_name!r}")
    return "__".join(parts)


def select_equispaced_names(names: Iterable[str], max_frames: int) -> list[str]:
    """Returns up to `max_frames` equispaced names from sorted `names`.

    Args:
        names: Candidate image names.
        max_frames: Maximum number of frames to keep (<= 0 keeps all).

    Returns:
        Selected image names in sorted order.
    """
    ordered = sorted(names)
    if max_frames <= 0 or len(ordered) <= max_frames:
        return ordered
    indices = np.linspace(0, len(ordered) - 1, max_frames, dtype=int)
    return [ordered[int(index)] for index in indices]


def prune_colmap_model(
    cameras: dict[int, read_write_model.Camera],
    images: dict[int, read_write_model.BaseImage],
    points3d: dict[int, read_write_model.Point3D],
    selected_names: list[str],
    name_map: dict[str, str],
) -> tuple[
        dict[int, read_write_model.Camera],
        dict[int, read_write_model.BaseImage],
        dict[int, read_write_model.Point3D],
]:
    """Prunes a COLMAP model to `selected_names` and renames kept images.

    Reassigns contiguous 1-based image IDs in `selected_names` order, drops 3D
    points with fewer than two surviving observations, and updates both
    `points3D` tracks and image `point3D_ids` so the exported model stays
    self-consistent.

    Args:
        cameras: Original COLMAP cameras keyed by camera ID.
        images: Original COLMAP images keyed by image ID.
        points3d: Original COLMAP 3D points keyed by point ID.
        selected_names: Original COLMAP image names to keep, in output order.
        name_map: Mapping from original COLMAP image name to exported filename.

    Returns:
        A `(cameras, images, points3d)` tuple for the pruned model.

    Raises:
        ValueError: If any selected image name is missing from `images`.
    """
    by_name = {image.name: image for image in images.values()}
    missing = [name for name in selected_names if name not in by_name]
    if missing:
        raise ValueError(
            f"Selected images missing from COLMAP model: {missing[:5]}")

    old_to_new_id: dict[int, int] = {}
    selected_ordered: list[read_write_model.BaseImage] = []
    for new_id, orig_name in enumerate(selected_names, start=1):
        image = by_name[orig_name]
        old_to_new_id[int(image.id)] = new_id
        selected_ordered.append(image)

    pruned_points = _prune_points3d(points3d, old_to_new_id)
    kept_point_ids = set(pruned_points)

    pruned_images: dict[int, read_write_model.BaseImage] = {}
    used_camera_ids: set[int] = set()
    for new_id, image in enumerate(selected_ordered, start=1):
        point_ids = np.asarray(image.point3D_ids, dtype=np.int64).copy()
        drop_mask = [
            int(pid) >= 0 and int(pid) not in kept_point_ids
            for pid in point_ids
        ]
        if any(drop_mask):
            point_ids[np.asarray(drop_mask, dtype=bool)] = -1
        pruned_images[new_id] = read_write_model.BaseImage(
            id=new_id,
            qvec=np.asarray(image.qvec, dtype=np.float64),
            tvec=np.asarray(image.tvec, dtype=np.float64),
            camera_id=int(image.camera_id),
            name=name_map[image.name],
            xys=np.asarray(image.xys, dtype=np.float64),
            point3D_ids=point_ids,
        )
        used_camera_ids.add(int(image.camera_id))

    pruned_cameras = {
        cam_id: cameras[cam_id] for cam_id in sorted(used_camera_ids)
    }
    return pruned_cameras, pruned_images, pruned_points


def _prune_points3d(
    points3d: dict[int, read_write_model.Point3D],
    old_to_new_id: dict[int, int],
) -> dict[int, read_write_model.Point3D]:
    """Keeps 3D points observed by at least two surviving images."""
    pruned: dict[int, read_write_model.Point3D] = {}
    for point_id, point in points3d.items():
        kept_img_ids: list[int] = []
        kept_p2d_idxs: list[int] = []
        for old_img_id, p2d_idx in zip(point.image_ids,
                                       point.point2D_idxs,
                                       strict=True):
            new_img_id = old_to_new_id.get(int(old_img_id))
            if new_img_id is not None:
                kept_img_ids.append(new_img_id)
                kept_p2d_idxs.append(int(p2d_idx))
        if len(kept_img_ids) < 2:
            continue
        pruned[int(point_id)] = read_write_model.Point3D(
            id=int(point_id),
            xyz=np.asarray(point.xyz, dtype=np.float64),
            rgb=np.asarray(point.rgb, dtype=np.int64),
            error=float(point.error),
            image_ids=np.asarray(kept_img_ids, dtype=np.int64),
            point2D_idxs=np.asarray(kept_p2d_idxs, dtype=np.int64),
        )
    return pruned


def locate_scene_source(source_root: pathlib.Path,
                        scene: str) -> tuple[str, pathlib.Path]:
    """Finds a scene's tar archive or extracted directory under `source_root`.

    Args:
        source_root: Download or extracted TerraSky3D root.
        scene: Scene name (e.g. `graz_church`).

    Returns:
        A `("tar", path)` or `("dir", path)` tuple.

    Raises:
        FileNotFoundError: If neither a tar archive nor a directory is found.
    """
    tar_candidates = (
        source_root / "test" / f"{scene}.tar",
        source_root / f"{scene}.tar",
    )
    for candidate in tar_candidates:
        if candidate.is_file():
            return "tar", candidate

    dir_candidates = (
        source_root / "test" / scene,
        source_root / scene,
    )
    for candidate in dir_candidates:
        if candidate.is_dir():
            return "dir", candidate

    raise FileNotFoundError(
        f"TerraSky3D scene {scene!r} not found under {source_root} "
        f"(checked test/{scene}.tar, {scene}.tar, test/{scene}/, {scene}/)")


def _tar_member_map(tar: tarfile.TarFile,
                    scene: str) -> dict[str, tarfile.TarInfo]:
    """Indexes regular tar members by path relative to the scene root."""
    prefix = f"{scene}/"
    members: dict[str, tarfile.TarInfo] = {}
    for member in tar:
        if not member.isfile():
            continue
        name = member.name
        while name.startswith("./"):
            name = name[2:]
        if name.startswith(prefix):
            name = name[len(prefix):]
        members[name] = member
    return members


def _extract_member_to_file(
    tar: tarfile.TarFile,
    member: tarfile.TarInfo,
    dst_path: pathlib.Path,
) -> None:
    """Streams one tar member to `dst_path` without buffering it in memory."""
    extracted = tar.extractfile(member)
    if extracted is None:
        raise ValueError(f"Could not extract {member.name} from tar")
    with extracted, dst_path.open("wb") as out_file:
        shutil.copyfileobj(extracted, out_file)


def _read_tar_colmap(
    tar: tarfile.TarFile,
    members: dict[str, tarfile.TarInfo],
) -> tuple[
        dict[int, read_write_model.Camera],
        dict[int, read_write_model.BaseImage],
        dict[int, read_write_model.Point3D],
]:
    """Reads `colmap/sparse/0/` (.bin or .txt) from an open scene tar."""
    chosen_ext = None
    chosen_files: tuple[str, ...] = ()
    for ext, filenames in COLMAP_FORMATS:
        if all(f"colmap/sparse/0/{name}" in members for name in filenames):
            chosen_ext = ext
            chosen_files = filenames
            break
    if chosen_ext is None:
        raise FileNotFoundError(
            "Missing COLMAP sparse model (.bin or .txt) under colmap/sparse/0/ "
            "inside tar")

    with tempfile.TemporaryDirectory(prefix="terrasky3d_colmap_") as tmp_dir:
        tmp_path = pathlib.Path(tmp_dir)
        for filename in chosen_files:
            member = members[f"colmap/sparse/0/{filename}"]
            _extract_member_to_file(tar, member, tmp_path / filename)
        model = read_write_model.read_model(str(tmp_path), ext=chosen_ext)
        if model is None:
            raise ValueError(
                f"Failed to read COLMAP {chosen_ext} model from tar")
        return model


def _resolve_tar_frames_prefix(
    members: dict[str, tarfile.TarInfo],
    tar_path: pathlib.Path,
) -> str:
    """Returns the preferred frames folder prefix inside a scene tar."""
    for candidate in FRAMES_DIR_CANDIDATES:
        prefix = f"{candidate}/"
        if any(name.startswith(prefix) for name in members):
            return candidate
    raise FileNotFoundError(
        f"No frames_anonymized/ or frames/ directory in {tar_path.name}")


def _resolve_dir_frames_root(scene_dir: pathlib.Path) -> pathlib.Path:
    """Returns the preferred RGB root of an extracted TerraSky3D scene."""
    for candidate in FRAMES_DIR_CANDIDATES:
        path = scene_dir / candidate
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"No frames_anonymized/ or frames/ directory in {scene_dir}")


def _expected_selection_mode(
    max_frames: int,
    split_data: dict | None,
) -> str:
    """Computes the canonical selection mode string for a run."""
    if max_frames < 0:
        raise ValueError(f"max_frames must be >= 0, got {max_frames}")
    if max_frames == 0:
        return "all"
    if split_data is not None and max_frames == int(
            split_data.get("max_frames_per_scene", 100)):
        version = int(split_data.get("version", 1))
        return f"split_v{version}"
    return f"equispaced_{max_frames}"


def _resolve_selected_names(
    images: dict[int, read_write_model.BaseImage],
    dataset_name: str,
    scene: str,
    max_frames: int,
    split_data: dict | None,
) -> tuple[list[str], str]:
    """Determines the original COLMAP image names and selection mode."""
    selection_mode = _expected_selection_mode(max_frames, split_data)
    if selection_mode == "all":
        selected = select_equispaced_names(
            (img.name for img in images.values()), 0)
        return selected, selection_mode

    if selection_mode.startswith("split_v") and split_data is not None:
        ds_entry = split_data.get("datasets", {}).get(dataset_name, {})
        pinned = ds_entry.get("scenes", {}).get(scene)
        if pinned is None:
            raise ValueError(
                f"Scene {scene!r} for dataset {dataset_name!r} is missing from "
                "the TerraSky3D split manifest")
        return list(pinned), selection_mode

    selected = select_equispaced_names((img.name for img in images.values()),
                                       max_frames)
    return selected, selection_mode


def _verify_image_matches_camera(
    image_path: pathlib.Path,
    camera: read_write_model.Camera,
    orig_name: str,
) -> None:
    """Asserts that an exported image matches its COLMAP camera without EXIF."""
    with Image.open(image_path) as image:
        orientation = image.getexif().get(EXIF_ORIENTATION_TAG)
        if orientation not in (None, 1):
            raise ValueError(
                f"Unexpected EXIF Orientation={orientation} on {orig_name!r} "
                f"({image_path.name}); expected absent or 1")
        expected_size = (int(camera.width), int(camera.height))
        if image.size != expected_size:
            raise ValueError(
                f"Image {orig_name!r} has size {image.size}, expected COLMAP "
                f"camera {camera.id} size {expected_size}")


def _lookup_camera_for_image(
    by_name: dict[str, read_write_model.BaseImage],
    cameras: dict[int, read_write_model.Camera],
    orig_name: str,
) -> read_write_model.Camera:
    """Returns the COLMAP camera for `orig_name` or raises a clear error."""
    colmap_image = by_name.get(orig_name)
    if colmap_image is None:
        raise ValueError(f"Selected image {orig_name!r} missing from COLMAP")
    camera = cameras.get(int(colmap_image.camera_id))
    if camera is None:
        raise ValueError(
            f"Missing COLMAP camera {colmap_image.camera_id} for {orig_name!r}")
    return camera


def _export_scene_from_tar(
    tar_path: pathlib.Path,
    scene: str,
    dataset_name: str,
    output_scene: pathlib.Path,
    max_frames: int,
    split_data: dict | None,
) -> dict:
    """Materializes one scene by streaming selected files from its tar."""
    with tarfile.open(tar_path, "r") as tar:
        members = _tar_member_map(tar, scene)
        frames_prefix = _resolve_tar_frames_prefix(members, tar_path)
        cameras, images, points3d = _read_tar_colmap(tar, members)
        selected, selection_mode = _resolve_selected_names(
            images, dataset_name, scene, max_frames, split_data)
        name_map = _build_unique_name_map(selected)
        by_name = {image.name: image for image in images.values()}

        images_dir = output_scene / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for orig_name in selected:
            rel_frame = f"{frames_prefix}/{orig_name}"
            member = members.get(rel_frame)
            if member is None:
                raise FileNotFoundError(
                    f"Missing {rel_frame} in {tar_path.name}")
            dst_path = images_dir / name_map[orig_name]
            _extract_member_to_file(tar, member, dst_path)
            camera = _lookup_camera_for_image(by_name, cameras, orig_name)
            _verify_image_matches_camera(dst_path, camera, orig_name)

    LOGGER.info(
        "Materialized %s/%s from tar (%s, %d/%d frames, %s)",
        dataset_name,
        scene,
        frames_prefix,
        len(selected),
        len(images),
        selection_mode,
    )
    return _write_pruned_model(
        output_scene,
        scene,
        dataset_name,
        cameras,
        images,
        points3d,
        selected,
        name_map,
        selection_mode=selection_mode,
        source_frames_dir=frames_prefix,
    )


def _detect_colmap_ext(sparse_dir: pathlib.Path) -> str:
    """Detects `.bin` or `.txt` COLMAP model files inside `sparse_dir`."""
    for ext, filenames in COLMAP_FORMATS:
        if all((sparse_dir / name).is_file() for name in filenames):
            return ext
    raise FileNotFoundError(
        f"No COLMAP .bin or .txt model found in {sparse_dir}")


def _export_scene_from_dir(
    scene_dir: pathlib.Path,
    scene: str,
    dataset_name: str,
    output_scene: pathlib.Path,
    max_frames: int,
    split_data: dict | None,
) -> dict:
    """Materializes one scene from an extracted TerraSky3D directory."""
    sparse_dir = scene_dir / "colmap" / "sparse" / "0"
    if not sparse_dir.is_dir():
        raise FileNotFoundError(f"Missing COLMAP sparse model: {sparse_dir}")
    frames_root = _resolve_dir_frames_root(scene_dir)
    ext = _detect_colmap_ext(sparse_dir)
    model = read_write_model.read_model(str(sparse_dir), ext=ext)
    if model is None:
        raise FileNotFoundError(
            f"No COLMAP .bin or .txt model found in {sparse_dir}")
    cameras, images, points3d = model
    selected, selection_mode = _resolve_selected_names(images, dataset_name,
                                                       scene, max_frames,
                                                       split_data)
    name_map = _build_unique_name_map(selected)
    by_name = {image.name: image for image in images.values()}

    images_dir = output_scene / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for orig_name in selected:
        src_image = frames_root / orig_name
        if not src_image.is_file():
            raise FileNotFoundError(f"Missing frame {src_image}")
        dst_path = images_dir / name_map[orig_name]
        shutil.copy2(src_image, dst_path)
        camera = _lookup_camera_for_image(by_name, cameras, orig_name)
        _verify_image_matches_camera(dst_path, camera, orig_name)

    LOGGER.info(
        "Materialized %s/%s from dir (%s, %d/%d frames, %s)",
        dataset_name,
        scene,
        frames_root.name,
        len(selected),
        len(images),
        selection_mode,
    )
    return _write_pruned_model(
        output_scene,
        scene,
        dataset_name,
        cameras,
        images,
        points3d,
        selected,
        name_map,
        selection_mode=selection_mode,
        source_frames_dir=frames_root.name,
    )


def _build_unique_name_map(selected: list[str]) -> dict[str, str]:
    """Maps original `<cam>/<frame>` names to unique flat filenames."""
    name_map: dict[str, str] = {}
    seen: set[str] = set()
    for orig_name in selected:
        flat_name = flatten_image_name(orig_name)
        if flat_name in seen:
            raise ValueError(
                f"Flattened filename collision for {orig_name!r}: {flat_name!r}"
            )
        seen.add(flat_name)
        name_map[orig_name] = flat_name
    return name_map


def _write_pruned_model(
    output_scene: pathlib.Path,
    scene: str,
    dataset_name: str,
    cameras: dict[int, read_write_model.Camera],
    images: dict[int, read_write_model.BaseImage],
    points3d: dict[int, read_write_model.Point3D],
    selected: list[str],
    name_map: dict[str, str],
    *,
    selection_mode: str,
    source_frames_dir: str,
) -> dict:
    """Writes the pruned COLMAP text model and returns the scene summary."""
    pruned_cams, pruned_imgs, pruned_pts = prune_colmap_model(
        cameras, images, points3d, selected, name_map)
    sparse_out = output_scene / "sparse" / "0"
    sparse_out.mkdir(parents=True, exist_ok=True)
    read_write_model.write_model(
        pruned_cams,
        pruned_imgs,
        pruned_pts,
        str(sparse_out),
        ext=".txt",
    )
    return {
        "dataset_name": dataset_name,
        "scene_name": scene,
        "root_directory": scene,
        "total_images": len(pruned_imgs),
        "source_total_images": len(images),
        "num_cameras": len(pruned_cams),
        "num_points3d": len(pruned_pts),
        "selection_mode": selection_mode,
        "source_frames_dir": source_frames_dir,
    }


def _write_json(path: pathlib.Path, payload: object) -> None:
    """Writes JSON atomically via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _load_existing_scene_records(
    output_root: pathlib.Path,
    allowed_scenes: tuple[str, ...],
) -> dict[str, dict]:
    """Reads existing `metadata.json` records whose scene folders exist."""
    metadata_path = output_root / "metadata.json"
    if not metadata_path.is_file():
        return {}
    existing = json.loads(metadata_path.read_text(encoding="utf-8"))
    allowed = set(allowed_scenes)
    records: dict[str, dict] = {}
    for entry in existing.get("scenes", []):
        scene_name = entry.get("scene_name")
        if scene_name in allowed and (output_root / scene_name).is_dir():
            records[scene_name] = dict(entry)
    return records


def _read_hf_download_revision(
    source_root: pathlib.Path,
    scene: str,
) -> str | None:
    """Reads the commit hash recorded by `hf_hub_download`, if present."""
    meta_path = (source_root / ".cache" / "huggingface" / "download" / "test" /
                 f"{scene}.tar.metadata")
    if not meta_path.is_file():
        return None
    lines = meta_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return None
    commit_hash = lines[0].strip()
    if len(commit_hash) == 40 and all(
            ch in "0123456789abcdef" for ch in commit_hash):
        return commit_hash
    return None


def _commit_staged_scene(staging: pathlib.Path,
                         output_scene: pathlib.Path) -> None:
    """Atomically promotes `staging` into `output_scene`, keeping old on err."""
    if not output_scene.exists():
        staging.rename(output_scene)
        return
    backup = output_scene.with_name(f".backup_{output_scene.name}")
    if backup.exists():
        shutil.rmtree(backup)
    output_scene.rename(backup)
    try:
        staging.rename(output_scene)
    except Exception:
        if not output_scene.exists() and backup.exists():
            backup.rename(output_scene)
        raise
    shutil.rmtree(backup)


def _materialize_single_scene(
    *,
    kind: str,
    src_path: pathlib.Path,
    scene: str,
    dataset_name: str,
    output_root: pathlib.Path,
    max_frames: int,
    split_data: dict | None,
) -> dict:
    """Stages, verifies, and commits one TerraSky3D scene folder."""
    output_scene = output_root / scene
    staging = output_root / f".staging_{scene}"
    orphaned_backup = output_root / f".backup_{scene}"
    if staging.exists():
        shutil.rmtree(staging)
    if orphaned_backup.exists():
        shutil.rmtree(orphaned_backup)
    try:
        if kind == "tar":
            record = _export_scene_from_tar(src_path, scene, dataset_name,
                                            staging, max_frames, split_data)
        else:
            record = _export_scene_from_dir(src_path, scene, dataset_name,
                                            staging, max_frames, split_data)
        _commit_staged_scene(staging, output_scene)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return record


def _resolve_split_version(scene_records: list[dict]) -> int | None:
    """Returns the split version if any scene in the dataset used a split."""
    versions: set[int] = set()
    for rec in scene_records:
        mode = str(rec.get("selection_mode") or "")
        if mode.startswith("split_v"):
            versions.add(int(mode.removeprefix("split_v")))
    if versions:
        return max(versions)
    return None


def _resolve_source_revision(
    source_root: pathlib.Path,
    selected_scenes: list[str],
    split_data: dict | None,
) -> str:
    """Returns the observed HF download revision if available, else expected."""
    expected = (str(split_data.get("revision", TERRASKY3D_REVISION))
                if split_data is not None else TERRASKY3D_REVISION)
    observed: set[str] = set()
    for scene in selected_scenes:
        rev = _read_hf_download_revision(source_root, scene)
        if rev is not None:
            observed.add(rev)
    if not observed:
        return expected
    if observed != {expected}:
        LOGGER.warning(
            "Observed HF download revision(s) %s differ from expected %s",
            sorted(observed),
            expected,
        )
    if len(observed) == 1:
        return next(iter(observed))
    return expected


def _write_dataset_metadata(
    output_root: pathlib.Path,
    dataset_name: str,
    allowed_scenes: tuple[str, ...],
    merged_records: dict[str, dict],
    source_revision: str,
) -> dict:
    """Writes merged, canonically ordered dataset `metadata.json`."""
    scene_records = [
        merged_records[name]
        for name in allowed_scenes
        if name in merged_records
    ]
    total_images = sum(int(rec["total_images"]) for rec in scene_records)
    metadata = {
        "dataset_name": dataset_name,
        "root_directory": ".",
        "provenance": {
            "source_repo": TERRASKY3D_REPO,
            "source_revision": source_revision,
            "split_version": _resolve_split_version(scene_records),
        },
        "total_images": total_images,
        "average_images_per_scene":
            (total_images / len(scene_records) if scene_records else 0.0),
        "scenes": scene_records,
    }
    _write_json(output_root / "metadata.json", metadata)
    return metadata


def _resolve_requested_scenes(
    dataset_name: str,
    scenes: list[str] | None,
) -> tuple[tuple[str, ...], list[str]]:
    """Validates `dataset_name` and deduplicates requested `scenes`."""
    if dataset_name not in DATASET_SCENES:
        raise ValueError(
            f"Unknown TerraSky3D dataset {dataset_name!r}; expected one of "
            f"{sorted(DATASET_SCENES)}")
    allowed_scenes = DATASET_SCENES[dataset_name]
    if scenes is None:
        return allowed_scenes, list(allowed_scenes)
    selected_scenes = list(dict.fromkeys(scenes))
    if not selected_scenes:
        raise ValueError(
            f"scenes must not be empty for {dataset_name}; omit --scenes to "
            "materialize all scenes")
    unknown = [s for s in selected_scenes if s not in allowed_scenes]
    if unknown:
        raise ValueError(
            f"Unknown scenes for {dataset_name}: {unknown}; expected subset of "
            f"{list(allowed_scenes)}")
    return allowed_scenes, selected_scenes


def materialize_dataset(
    source_root: pathlib.Path,
    benchmark_root: pathlib.Path,
    *,
    dataset_name: str,
    scenes: list[str] | None = None,
    max_frames: int = 100,
    split_path: pathlib.Path | None = DEFAULT_SPLIT_PATH,
    overwrite: bool = False,
) -> dict:
    """Materializes one TerraSky3D SfM dataset into `<benchmark_root>/SfM/`.

    Args:
        source_root: Folder holding `test/<scene>.tar` archives or extracted
            scene directories.
        benchmark_root: Target SpatialArena benchmark root.
        dataset_name: `terrasky3d_ground` or `terrasky3d_aerial2ground`.
        scenes: Optional subset of scenes to materialize.
        max_frames: Maximum equispaced frames per scene (`0` keeps all).
        split_path: Optional path to the pinned split manifest JSON.
        overwrite: Rebuild existing scene directories when True.

    Returns:
        Summary dictionary with dataset name, output root, and scene counts.

    Raises:
        ValueError: If `dataset_name` or any requested scene is unknown.
        FileNotFoundError: If `split_path` or a needed scene source is missing.
    """
    allowed_scenes, selected_scenes = _resolve_requested_scenes(
        dataset_name, scenes)
    split_data = load_split(pathlib.Path(split_path)) if split_path else None
    expected_mode = _expected_selection_mode(max_frames, split_data)

    source_root = pathlib.Path(source_root).expanduser().resolve()
    output_root = (pathlib.Path(benchmark_root).expanduser().resolve() / "SfM" /
                   dataset_name)
    existing_records = _load_existing_scene_records(output_root, allowed_scenes)

    # Validate reused scenes and locate needed sources before mutating disk.
    reused_records: dict[str, dict] = {}
    sources_to_build: dict[str, tuple[str, pathlib.Path]] = {}
    for scene in selected_scenes:
        output_scene = output_root / scene
        if output_scene.exists() and not overwrite:
            reused_records[scene] = _validate_reusable_scene(
                output_scene,
                scene,
                dataset_name,
                existing_records.get(scene),
                expected_mode,
            )
            continue
        sources_to_build[scene] = locate_scene_source(source_root, scene)

    source_revision = _resolve_source_revision(source_root, selected_scenes,
                                               split_data)
    output_root.mkdir(parents=True, exist_ok=True)
    merged_records = dict(existing_records)
    metadata: dict | None = None
    for scene in selected_scenes:
        if scene in reused_records:
            LOGGER.info("Reusing existing %s/%s (%s)", dataset_name, scene,
                        expected_mode)
            merged_records[scene] = reused_records[scene]
            continue

        kind, src_path = sources_to_build[scene]
        merged_records[scene] = _materialize_single_scene(
            kind=kind,
            src_path=src_path,
            scene=scene,
            dataset_name=dataset_name,
            output_root=output_root,
            max_frames=max_frames,
            split_data=split_data,
        )
        metadata = _write_dataset_metadata(output_root, dataset_name,
                                           allowed_scenes, merged_records,
                                           source_revision)

    if metadata is None:
        metadata = _write_dataset_metadata(output_root, dataset_name,
                                           allowed_scenes, merged_records,
                                           source_revision)
    return {
        "dataset": dataset_name,
        "output_root": str(output_root),
        "num_scenes": len(metadata["scenes"]),
        "total_images": metadata["total_images"],
        "materialized_scenes": selected_scenes,
    }


def _read_existing_sparse(
    output_scene: pathlib.Path,
) -> tuple[
        dict[int, read_write_model.Camera],
        dict[int, read_write_model.BaseImage],
        dict[int, read_write_model.Point3D],
]:
    """Reads an existing materialized scene's COLMAP model or raises."""
    sparse_dir = output_scene / "sparse" / "0"
    ext = _detect_colmap_ext(sparse_dir)
    model = read_write_model.read_model(str(sparse_dir), ext=ext)
    if model is None:
        raise FileNotFoundError(
            f"Existing scene {output_scene} has no readable COLMAP model under "
            f"{sparse_dir}")
    return model


def _validate_reusable_scene(
    output_scene: pathlib.Path,
    scene: str,
    dataset_name: str,
    stored_record: dict | None,
    expected_mode: str,
) -> dict:
    """Validates that an existing scene matches `expected_mode` and disk."""
    cameras, images, points3d = _read_existing_sparse(output_scene)
    stored_mode = (stored_record.get("selection_mode")
                   if stored_record is not None else "existing_unknown")
    if stored_mode != expected_mode:
        raise ValueError(
            f"Existing scene {dataset_name}/{scene} was built with "
            f"selection_mode={stored_mode!r}, expected {expected_mode!r}; "
            "rerun with --overwrite (or target a separate --benchmark_root)")
    if stored_record is None:
        raise ValueError(
            f"Existing scene {dataset_name}/{scene} has no metadata record; "
            "rerun with --overwrite")
    disk_counts = (len(images), len(cameras), len(points3d))
    meta_counts = (
        stored_record.get("total_images"),
        stored_record.get("num_cameras"),
        stored_record.get("num_points3d"),
    )
    if disk_counts != meta_counts:
        raise ValueError(
            f"Existing scene {dataset_name}/{scene} metadata counts "
            f"{meta_counts} do not match sparse/0 counts {disk_counts}; "
            "rerun with --overwrite")
    return stored_record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source_root",
        type=pathlib.Path,
        default=DEFAULT_SOURCE_ROOT,
        help=("Directory holding TerraSky3D test tars (test/<scene>.tar) or "
              "extracted scene folders."),
    )
    parser.add_argument(
        "--benchmark_root",
        type=pathlib.Path,
        default=dataset_registry.DEFAULT_BENCHMARK_ROOT,
        help="Target SpatialArena benchmark root.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=(GROUND_DATASET, AERIAL2GROUND_DATASET),
        default=[GROUND_DATASET, AERIAL2GROUND_DATASET],
        help="Which TerraSky3D SfM dataset(s) to materialize.",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="Optional scene filter (only valid with a single dataset).",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=100,
        help=("Maximum equispaced frames per scene (0 keeps every frame; use a "
              "separate --benchmark_root for non-canonical builds)."),
    )
    parser.add_argument(
        "--split_path",
        type=pathlib.Path,
        default=DEFAULT_SPLIT_PATH,
        help=("Pinned TerraSky3D split JSON (used when --max_frames matches "
              "the split's max_frames_per_scene; pass --max_frames 0 into a "
              "separate --benchmark_root to keep every frame)."),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild existing materialized scenes.",
    )
    args = parser.parse_args(argv)
    if args.max_frames < 0:
        parser.error("--max_frames must be >= 0")
    if args.scenes and len(args.datasets) != 1:
        parser.error("--scenes requires a single --datasets entry")
    return args


def main(argv: list[str] | None = None) -> None:
    """Materializes the requested TerraSky3D SfM datasets."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    summaries = []
    for dataset_name in args.datasets:
        summaries.append(
            materialize_dataset(
                args.source_root,
                args.benchmark_root,
                dataset_name=dataset_name,
                scenes=args.scenes,
                max_frames=args.max_frames,
                split_path=args.split_path,
                overwrite=args.overwrite,
            ))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
