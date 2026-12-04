#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Internal index-building helpers for the Stage 1 generation entry point."""

import json
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
from PIL import Image


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_mask(mask_path: Path) -> np.ndarray:
    mask = Image.open(mask_path)
    mask = np.array(mask)
    if mask.ndim != 2:
        raise ValueError(f"Annotation mask must be single-channel, but got shape {mask.shape} at: {mask_path}")
    return mask


def get_present_classes(mask: np.ndarray, all_classes: List[int]) -> List[int]:
    unique_vals = np.unique(mask)
    present = [c for c in all_classes if c in unique_vals]
    return present


def collect_video_dirs(root: Path) -> List[str]:
    video_names = [p.name for p in root.iterdir() if p.is_dir()]
    video_names.sort()
    return video_names


def collect_frame_files(video_dir: Path) -> List[Path]:
    # 用户数据描述中使用的是 .png，这里只收集 png
    frame_files = [p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg")]
    frame_files.sort()
    return frame_files


def build_single_video_index(
    video_id: str,
    jpeg_video_dir: Path,
    ann_video_dir: Path,
    all_classes: List[int],
) -> Dict[str, Any]:
    image_files = collect_frame_files(jpeg_video_dir)
    label_files = collect_frame_files(ann_video_dir)

    if len(image_files) == 0:
        raise ValueError(f"No PNG images found in: {jpeg_video_dir}")
    if len(label_files) == 0:
        raise ValueError(f"No PNG labels found in: {ann_video_dir}")

    image_names = [p.name for p in image_files]
    label_names = [p.name for p in label_files]

    if image_names != label_names:
        raise ValueError(
            f"Frame file names do not match between image and annotation folders for video: {video_id}\n"
            f"JPEGImages: {image_names[:5]} ...\n"
            f"Annotations: {label_names[:5]} ..."
        )

    frames: List[Dict[str, Any]] = []
    frame_present_classes: Dict[str, List[int]] = {}
    first_occurrence: Dict[int, Dict[str, Any]] = {}

    for idx, (img_path, lab_path) in enumerate(zip(image_files, label_files)):
        frame_id = img_path.stem
        mask = load_mask(lab_path)

        present_classes = get_present_classes(mask, all_classes)
        frame_present_classes[frame_id] = present_classes

        for c in present_classes:
            if c not in first_occurrence:
                first_occurrence[c] = {
                    "frame_id": frame_id,
                    "frame_index": idx,
                    "label_value": c
                }

        frames.append({
            "frame_id": frame_id,
            "frame_index": idx,
            "image_path": str(img_path.as_posix()),
            "label_path": str(lab_path.as_posix())
        })

    present_classes_video = sorted(first_occurrence.keys())
    anchors = {str(c): first_occurrence[c] for c in present_classes_video}

    video_index = {
        "video_id": video_id,
        "image_dir": str(jpeg_video_dir.as_posix()),
        "label_dir": str(ann_video_dir.as_posix()),
        "num_frames": len(frames),
        "all_classes": all_classes,
        "present_classes": present_classes_video,
        "frames": frames,
        "frame_present_classes": frame_present_classes,
        "anchors": anchors
    }
    return video_index


def save_json(obj: Dict[str, Any], save_path: Path):
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def build_dataset_index(train_root: Path, num_classes: int) -> Path:
    """Build the original first-occurrence index under train_root / Index.

    All frame ordering, class-presence detection and anchor selection follow the
    original index builder. This module is called by the generation entry point.
    """
    train_root = Path(train_root)
    jpeg_root = train_root / "JPEGImages"
    ann_root = train_root / "Annotations"
    index_root = train_root / "Index"
    ensure_dir(index_root)

    if not jpeg_root.exists():
        raise FileNotFoundError(f"JPEGImages directory does not exist: {jpeg_root}")
    if not ann_root.exists():
        raise FileNotFoundError(f"Annotations directory does not exist: {ann_root}")

    all_classes = list(range(1, num_classes + 1))

    jpeg_videos = collect_video_dirs(jpeg_root)
    ann_videos = collect_video_dirs(ann_root)

    if jpeg_videos != ann_videos:
        raise ValueError(
            "Video subfolder names under JPEGImages and Annotations do not match.\n"
            f"JPEGImages videos: {jpeg_videos}\n"
            f"Annotations videos: {ann_videos}"
        )

    dataset_index = {
        "jpeg_dir": str(jpeg_root.as_posix()),
        "ann_dir": str(ann_root.as_posix()),
        "index_dir": str(index_root.as_posix()),
        "num_classes": num_classes,
        "all_classes": all_classes,
        "videos": []
    }

    for video_id in jpeg_videos:
        jpeg_video_dir = jpeg_root / video_id
        ann_video_dir = ann_root / video_id

        video_index = build_single_video_index(
            video_id=video_id,
            jpeg_video_dir=jpeg_video_dir,
            ann_video_dir=ann_video_dir,
            all_classes=all_classes
        )

        video_json_path = index_root / f"{video_id}.json"
        save_json(video_index, video_json_path)

        dataset_index["videos"].append({
            "video_id": video_id,
            "index_path": f"{video_id}.json",
            "num_frames": video_index["num_frames"],
            "present_classes": video_index["present_classes"]
        })

        print(f"[OK] Saved video index: {video_json_path}")

    dataset_json_path = index_root / "dataset_index.json"
    save_json(dataset_index, dataset_json_path)
    print(f"[OK] Saved dataset index: {dataset_json_path}")
    print(f"[Done] Total videos: {len(dataset_index['videos'])}")

    return dataset_json_path


