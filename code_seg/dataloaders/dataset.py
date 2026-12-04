#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import random
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_rgb_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_mask_image(path: Path) -> Image.Image:
    return Image.open(path)


class SurgicalPseudoTrainDataset(Dataset):
    def __init__(
        self,
        train_root: str,
        image_size: Tuple[int, int] = (256, 256),
        num_classes: int = None,
        use_augmentation: bool = True,
    ):
        self.train_root = Path(train_root)
        self.image_size = image_size
        self.use_augmentation = use_augmentation

        self.jpeg_root = self.train_root / "JPEGImages"
        self.ann_root = self.train_root / "Annotations"
        self.index_root = self.train_root / "Index"
        self.pseudo_root = self.train_root / "PseudoLabels"
        self.seq_root = self.pseudo_root / "sequential"
        self.pair_root = self.pseudo_root / "pairwise"

        if not self.index_root.exists():
            raise FileNotFoundError(f"Index folder not found: {self.index_root}")

        dataset_index_path = self.index_root / "dataset_index.json"
        if not dataset_index_path.exists():
            raise FileNotFoundError(f"dataset_index.json not found: {dataset_index_path}")

        if not self.seq_root.exists():
            raise FileNotFoundError(f"Sequential pseudo-label folder not found: {self.seq_root}")
        if not self.pair_root.exists():
            raise FileNotFoundError(f"Pairwise pseudo-label folder not found: {self.pair_root}")

        self.dataset_index = load_json(dataset_index_path)

        if num_classes is None:
            self.num_classes = int(self.dataset_index["num_classes"])
        else:
            self.num_classes = int(num_classes)

        self.all_classes = list(range(1, self.num_classes + 1))

        self.samples: List[Dict[str, Any]] = []
        self._build_samples()

    def _build_samples(self):
        videos = self.dataset_index["videos"]
        for video_item in videos:
            video_id = video_item["video_id"]
            video_index_path = self.index_root / video_item["index_path"]
            video_index = load_json(video_index_path)

            for frame_item in video_index["frames"]:
                frame_id = frame_item["frame_id"]
                sample = {
                    "video_id": video_id,
                    "frame_id": frame_id,
                    "image_path": Path(frame_item["image_path"]),
                    "label_path": Path(frame_item["label_path"]),
                }
                self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def _load_dual_view_spec_targets(
        self,
        video_id: str,
        frame_id: str,
    ) -> Tuple[List[Image.Image], List[Image.Image]]:

        seq_masks_pil: List[Image.Image] = []
        pair_masks_pil: List[Image.Image] = []

        for class_id in self.all_classes:
            seq_mask_path = self.seq_root / video_id / f"class_{class_id}" / f"{frame_id}.png"
            pair_mask_path = self.pair_root / video_id / f"class_{class_id}" / f"{frame_id}.png"

            if not seq_mask_path.exists():
                raise FileNotFoundError(f"Sequential pseudo mask not found: {seq_mask_path}")
            if not pair_mask_path.exists():
                raise FileNotFoundError(f"Pairwise pseudo mask not found: {pair_mask_path}")

            seq_mask_img = load_mask_image(seq_mask_path)
            pair_mask_img = load_mask_image(pair_mask_path)

            seq_masks_pil.append(seq_mask_img)
            pair_masks_pil.append(pair_mask_img)

        return seq_masks_pil, pair_masks_pil

    def _sync_transform(
        self,
        image: Image.Image,
        label: Image.Image,
        seq_masks: List[Image.Image],
        pair_masks: List[Image.Image],
    ) -> Tuple[Image.Image, Image.Image, List[Image.Image], List[Image.Image]]:

        h, w = self.image_size

        image = TF.resize(image, size=[h, w], interpolation=InterpolationMode.BILINEAR)
        label = TF.resize(label, size=[h, w], interpolation=InterpolationMode.NEAREST)

        seq_masks = [
            TF.resize(m, size=[h, w], interpolation=InterpolationMode.NEAREST)
            for m in seq_masks
        ]
        pair_masks = [
            TF.resize(m, size=[h, w], interpolation=InterpolationMode.NEAREST)
            for m in pair_masks
        ]

        if self.use_augmentation:
            if random.random() < 0.5:
                image = TF.hflip(image)
                label = TF.hflip(label)
                seq_masks = [TF.hflip(m) for m in seq_masks]
                pair_masks = [TF.hflip(m) for m in pair_masks]

            if random.random() < 0.5:
                image = TF.vflip(image)
                label = TF.vflip(label)
                seq_masks = [TF.vflip(m) for m in seq_masks]
                pair_masks = [TF.vflip(m) for m in pair_masks]

        return image, label, seq_masks, pair_masks

    def _to_tensor(
        self,
        image: Image.Image,
        label: Image.Image,
        seq_masks: List[Image.Image],
        pair_masks: List[Image.Image],
    ) -> Dict[str, Any]:
        # image -> float tensor [3,H,W]
        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(image_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        # label -> long tensor [H,W]
        label_np = np.array(label, dtype=np.int64)
        label_tensor = torch.from_numpy(label_np).long()

        # seq_masks -> [C,H,W], >0 二值化
        seq_target_list = []
        for mask_img in seq_masks:
            mask_np = np.array(mask_img, dtype=np.uint8)
            binary_np = (mask_np > 0).astype(np.float32)
            seq_target_list.append(torch.from_numpy(binary_np).float())
        spec_targets_seq = torch.stack(seq_target_list, dim=0)  # [C,H,W]

        # pair_masks -> [C,H,W], >0 二值化
        pair_target_list = []
        for mask_img in pair_masks:
            mask_np = np.array(mask_img, dtype=np.uint8)
            binary_np = (mask_np > 0).astype(np.float32)
            pair_target_list.append(torch.from_numpy(binary_np).float())
        spec_targets_pair = torch.stack(pair_target_list, dim=0)  # [C,H,W]

        return {
            "image": image_tensor,
            "label": label_tensor,
            "spec_targets_seq": spec_targets_seq,
            "spec_targets_pair": spec_targets_pair,
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        video_id = sample["video_id"]
        frame_id = sample["frame_id"]

        image = load_rgb_image(sample["image_path"])
        label = load_mask_image(sample["label_path"])

        seq_masks, pair_masks = self._load_dual_view_spec_targets(
            video_id=video_id,
            frame_id=frame_id,
        )

        image, label, seq_masks, pair_masks = self._sync_transform(
            image=image,
            label=label,
            seq_masks=seq_masks,
            pair_masks=pair_masks,
        )

        out = self._to_tensor(
            image=image,
            label=label,
            seq_masks=seq_masks,
            pair_masks=pair_masks,
        )
        out["video_id"] = video_id
        out["frame_id"] = frame_id
        return out


class SurgicalValDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        image_size: Tuple[int, int] = (256, 256),
    ):
        self.data_root = Path(data_root)
        self.image_size = image_size

        self.jpeg_root = self.data_root / "JPEGImages"
        self.ann_root = self.data_root / "Annotations"

        if not self.jpeg_root.exists():
            raise FileNotFoundError(f"JPEGImages folder not found: {self.jpeg_root}")
        if not self.ann_root.exists():
            raise FileNotFoundError(f"Annotations folder not found: {self.ann_root}")

        self.samples: List[Dict[str, Any]] = []
        self._build_samples()

    def _build_samples(self):
        video_dirs = [p for p in self.jpeg_root.iterdir() if p.is_dir()]
        video_dirs.sort(key=lambda x: x.name)

        for video_dir in video_dirs:
            video_id = video_dir.name
            ann_video_dir = self.ann_root / video_id
            if not ann_video_dir.exists():
                raise FileNotFoundError(f"Annotation video folder not found: {ann_video_dir}")

            image_files = sorted([p for p in video_dir.iterdir() if p.suffix.lower() == ".png"])
            for img_path in image_files:
                frame_id = img_path.stem
                label_path = ann_video_dir / f"{frame_id}.png"
                if not label_path.exists():
                    raise FileNotFoundError(f"Label not found: {label_path}")

                self.samples.append({
                    "video_id": video_id,
                    "frame_id": frame_id,
                    "image_path": img_path,
                    "label_path": label_path,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        video_id = sample["video_id"]
        frame_id = sample["frame_id"]

        image = load_rgb_image(sample["image_path"])
        label = load_mask_image(sample["label_path"])

        orig_w, orig_h = image.size

        h, w = self.image_size
        image_resized = TF.resize(image, size=[h, w], interpolation=InterpolationMode.BILINEAR)
        label_resized = TF.resize(label, size=[h, w], interpolation=InterpolationMode.NEAREST)

        # image -> tensor
        image_tensor = TF.to_tensor(image_resized)
        image_tensor = TF.normalize(image_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        label_np = np.array(label_resized, dtype=np.int64)
        label_tensor = torch.from_numpy(label_np).long()

        return {
            "image": image_tensor,
            "label": label_tensor,
            "video_id": video_id,
            "frame_id": frame_id,
        }


class SurgicalTestDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        image_size: Tuple[int, int] = (256, 256),
    ):
        self.data_root = Path(data_root)
        self.image_size = image_size

        self.jpeg_root = self.data_root / "JPEGImages"
        self.ann_root = self.data_root / "Annotations"

        if not self.jpeg_root.exists():
            raise FileNotFoundError(f"JPEGImages folder not found: {self.jpeg_root}")
        if not self.ann_root.exists():
            raise FileNotFoundError(f"Annotations folder not found: {self.ann_root}")

        self.samples: List[Dict[str, Any]] = []
        self._build_samples()

    def _build_samples(self):
        video_dirs = [p for p in self.jpeg_root.iterdir() if p.is_dir()]
        video_dirs.sort(key=lambda x: x.name)

        for video_dir in video_dirs:
            video_id = video_dir.name
            ann_video_dir = self.ann_root / video_id
            if not ann_video_dir.exists():
                raise FileNotFoundError(f"Annotation video folder not found: {ann_video_dir}")

            image_files = sorted([p for p in video_dir.iterdir() if p.suffix.lower() == ".png"])
            for img_path in image_files:
                frame_id = img_path.stem
                label_path = ann_video_dir / f"{frame_id}.png"
                if not label_path.exists():
                    raise FileNotFoundError(f"Label not found: {label_path}")

                self.samples.append({
                    "video_id": video_id,
                    "frame_id": frame_id,
                    "image_path": img_path,
                    "label_path": label_path,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        video_id = sample["video_id"]
        frame_id = sample["frame_id"]

        image = load_rgb_image(sample["image_path"])
        label = load_mask_image(sample["label_path"])

        orig_w, orig_h = image.size

        h, w = self.image_size
        image_resized = TF.resize(image, size=[h, w], interpolation=InterpolationMode.BILINEAR)

        # image -> tensor
        image_tensor = TF.to_tensor(image_resized)
        image_tensor = TF.normalize(image_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        # label 保留原始尺寸
        label_np = np.array(label, dtype=np.int64)
        label_tensor = torch.from_numpy(label_np).long()

        return {
            "image": image_tensor,
            "label": label_tensor,
            "original_size": (orig_h, orig_w),
            "video_id": video_id,
            "frame_id": frame_id,
        }