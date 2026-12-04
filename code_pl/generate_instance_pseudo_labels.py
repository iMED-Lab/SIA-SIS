#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Generate Stage 1 indices and dual-view class-wise pseudo-labels in one run."""

import gc
import json
import shutil
import tempfile
import argparse
from pathlib import Path
from typing import Dict, List, Any, Tuple
import time

import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2_video_predictor
from build_video_index import build_dataset_index


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build first-appearance anchors and generate dual-view pseudo-labels.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--train_root", type=Path,
        default="E:\Github_Code\data\Edv17\Train",
        help="Training directory containing JPEGImages/ and Annotations/.",
    )
    parser.add_argument(
        "--num_classes", type=int,
        default=7,
        help="Number of foreground instrument classes; background is 0.",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(__file__).resolve().parent / "checkpoints" / "sam2.1_hiera_large.pt",
        help="SAM2 checkpoint. An explicitly supplied relative path is relative to the working directory.",
    )
    parser.add_argument(
        "--cfg",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
        help="Hydra config name in the SAM2 package, matched to the checkpoint.",
    )
    runtime = parser.add_argument_group("optional runtime settings")
    runtime.add_argument(
        "--device",
        default="cuda", choices=["cuda", "cpu", "mps"],
        help="Inference device.",
    )
    runtime.add_argument(
        "--offload_video_to_cpu", action="store_true",
        help="Offload video frames to CPU memory (unchanged original option).",
    )
    runtime.add_argument(
        "--offload_state_to_cpu", action="store_true",
        help="Offload inference state to CPU memory (unchanged original option).",
    )
    args = parser.parse_args(argv)
    if args.num_classes < 1:
        parser.error("--num_classes must be a positive integer.")
    return args


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        device = torch.device("cuda")
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    elif device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def load_mask(mask_path: Path) -> np.ndarray:
    mask = Image.open(mask_path)
    mask = np.array(mask)
    if mask.ndim != 2:
        raise ValueError(f"Mask must be single-channel, got shape {mask.shape} at {mask_path}")
    return mask


def save_mask(mask: np.ndarray, save_path: Path):
    ensure_dir(save_path.parent)
    Image.fromarray(mask.astype(np.uint8)).save(save_path)


def get_frame_names_from_video_index(video_index: Dict[str, Any]) -> List[str]:
    return [frame_item["frame_id"] for frame_item in video_index["frames"]]


def get_frame_paths_from_video_index(video_index: Dict[str, Any]) -> Tuple[List[Path], List[Path]]:
    image_paths = [Path(frame_item["image_path"]) for frame_item in video_index["frames"]]
    label_paths = [Path(frame_item["label_path"]) for frame_item in video_index["frames"]]
    return image_paths, label_paths


def extract_anchor_mask_from_gt(label_path: Path, class_id: int) -> np.ndarray:
    label = load_mask(label_path)
    binary = (label == class_id).astype(np.uint8)
    return binary


def build_class_value_mask(binary_mask: np.ndarray, class_id: int) -> np.ndarray:
    out = np.zeros_like(binary_mask, dtype=np.uint8)
    out[binary_mask > 0] = np.uint8(class_id)
    return out


def logits_to_binary_mask(mask_logits: torch.Tensor) -> np.ndarray:
    """
    单对象单类别传播结果，采用 SAM2 默认方式二值化：logits > 0
    输入可能形状为:
      - (1, H, W)
      - (1, 1, H, W)
    返回:
      - (H, W) uint8 binary mask
    """
    if mask_logits.dim() == 4:
        mask_logits = mask_logits.squeeze(1)
    if mask_logits.dim() == 3:
        mask_logits = mask_logits[0]
    binary = (mask_logits > 0).detach().cpu().numpy().astype(np.uint8)
    return binary


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_single_class_bidirectional_propagation(
    predictor,
    video_frame_dir: Path,
    anchor_frame_idx: int,
    anchor_binary_mask: np.ndarray,
    frame_names: List[str],
    offload_video_to_cpu: bool = False,
    offload_state_to_cpu: bool = False,
    class_id: int = 1,
) -> Dict[int, np.ndarray]:
    """
    Sequential view:
        在整个序列上以 anchor 为起点做 forward/backward 传播

    返回:
        pred_masks: {frame_idx: binary_mask}
        其中:
            - anchor前面的帧来自 reverse=True 的结果
            - anchor后面的帧来自 reverse=False 的结果
            - anchor帧后续由 GT 覆盖
    """
    pred_masks: Dict[int, np.ndarray] = {}

    # ---------- forward: anchor -> end ----------
    inference_state = predictor.init_state(
        video_path=str(video_frame_dir),
        offload_video_to_cpu=offload_video_to_cpu,
        offload_state_to_cpu=offload_state_to_cpu,
    )
    predictor.reset_state(inference_state)

    predictor.add_new_mask(
        inference_state=inference_state,
        frame_idx=anchor_frame_idx,
        obj_id=int(class_id),
        mask=anchor_binary_mask,
    )

    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
        inference_state, reverse=False
    ):
        if out_frame_idx <= anchor_frame_idx:
            continue
        binary_mask = logits_to_binary_mask(out_mask_logits)
        pred_masks[out_frame_idx] = binary_mask

    del inference_state
    cleanup_cuda()

    # ---------- backward: anchor -> start ----------
    if anchor_frame_idx > 0:
        inference_state = predictor.init_state(
            video_path=str(video_frame_dir),
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
        )
        predictor.reset_state(inference_state)

        predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=anchor_frame_idx,
            obj_id=int(class_id),
            mask=anchor_binary_mask,
        )

        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
            inference_state, reverse=True
        ):
            if out_frame_idx >= anchor_frame_idx:
                continue
            binary_mask = logits_to_binary_mask(out_mask_logits)
            pred_masks[out_frame_idx] = binary_mask

        del inference_state
        cleanup_cuda()

    return pred_masks


def build_two_frame_sequence(
    anchor_image_path: Path,
    target_image_path: Path,
    tmp_root: Path,
) -> Path:
    """
    构造一个长度为2的临时序列目录:
        00000000.<ext> -> anchor
        00000001.<ext> -> target
    返回该目录路径
    """
    seq_dir = tmp_root / "pair_seq"
    ensure_dir(seq_dir)

    anchor_dst = seq_dir / f"00000000{anchor_image_path.suffix.lower()}"
    target_dst = seq_dir / f"00000001{target_image_path.suffix.lower()}"

    shutil.copy2(anchor_image_path, anchor_dst)
    shutil.copy2(target_image_path, target_dst)

    return seq_dir


def run_single_class_pairwise_propagation(
    predictor,
    anchor_image_path: Path,
    target_image_path: Path,
    anchor_binary_mask: np.ndarray,
    offload_video_to_cpu: bool = False,
    offload_state_to_cpu: bool = False,
    class_id: int = 1,
) -> np.ndarray:
    """
    Pairwise view:
        对 anchor 帧和目标帧构造长度为2的序列:
            frame 0 = anchor
            frame 1 = target
        在 frame 0 输入 mask，传播到 frame 1

    返回:
        target_binary_mask: [H, W], uint8
    """
    with tempfile.TemporaryDirectory(prefix="sam2_pairwise_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        pair_seq_dir = build_two_frame_sequence(
            anchor_image_path=anchor_image_path,
            target_image_path=target_image_path,
            tmp_root=tmp_root,
        )

        inference_state = predictor.init_state(
            video_path=str(pair_seq_dir),
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
        )
        predictor.reset_state(inference_state)

        predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=0,
            obj_id=int(class_id),
            mask=anchor_binary_mask,
        )

        target_binary_mask = None
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
            inference_state, reverse=False
        ):
            if out_frame_idx != 1:
                continue
            target_binary_mask = logits_to_binary_mask(out_mask_logits)
            break

        del inference_state
        cleanup_cuda()

        if target_binary_mask is None:
            raise RuntimeError(
                f"Pairwise propagation failed for class {class_id} "
                f"from anchor {anchor_image_path.name} to target {target_image_path.name}"
            )

        return target_binary_mask


def save_class_mask_sequence(
    view_root: Path,
    video_id: str,
    class_id: int,
    frame_names: List[str],
    masks_by_frame_idx: Dict[int, np.ndarray],
):
    class_dir = view_root / video_id / f"class_{class_id}"
    ensure_dir(class_dir)

    for frame_idx, frame_id in enumerate(frame_names):
        if frame_idx not in masks_by_frame_idx:
            raise KeyError(
                f"Missing mask for view_root={view_root}, video={video_id}, "
                f"class={class_id}, frame_idx={frame_idx}, frame_id={frame_id}"
            )
        binary_mask = masks_by_frame_idx[frame_idx]
        value_mask = build_class_value_mask(binary_mask, class_id)
        save_path = class_dir / f"{frame_id}.png"
        save_mask(value_mask, save_path)


def generate_zero_class_mask_sequence(
    view_root: Path,
    video_id: str,
    class_id: int,
    frame_names: List[str],
    height: int,
    width: int,
) -> Dict[int, np.ndarray]:
    class_dir = view_root / video_id / f"class_{class_id}"
    ensure_dir(class_dir)

    zero_masks: Dict[int, np.ndarray] = {}
    for frame_idx, frame_id in enumerate(frame_names):
        zero_mask = np.zeros((height, width), dtype=np.uint8)
        zero_masks[frame_idx] = zero_mask
        save_path = class_dir / f"{frame_id}.png"
        save_mask(zero_mask, save_path)
    return zero_masks


def prepare_sequential_view_masks_for_video(
    predictor,
    video_index: Dict[str, Any],
    sequential_root: Path,
    offload_video_to_cpu: bool,
    offload_state_to_cpu: bool,
):
    video_id = video_index["video_id"]
    all_classes = [int(c) for c in video_index["all_classes"]]
    present_classes = set(int(c) for c in video_index["present_classes"])
    anchors = video_index["anchors"]

    frame_names = get_frame_names_from_video_index(video_index)
    _, label_paths = get_frame_paths_from_video_index(video_index)
    num_frames = len(frame_names)

    sample_label = load_mask(label_paths[0])
    height, width = sample_label.shape

    video_frame_dir = Path(video_index["image_dir"])

    for class_id in all_classes:
        print(f"    [Sequential][Class {class_id}] processing...")

        if class_id in present_classes:
            anchor_info = anchors[str(class_id)]
            anchor_frame_idx = int(anchor_info["frame_index"])
            anchor_label_path = Path(video_index["frames"][anchor_frame_idx]["label_path"])

            anchor_binary_mask = extract_anchor_mask_from_gt(anchor_label_path, class_id)

            pred_masks = run_single_class_bidirectional_propagation(
                predictor=predictor,
                video_frame_dir=video_frame_dir,
                anchor_frame_idx=anchor_frame_idx,
                anchor_binary_mask=anchor_binary_mask,
                frame_names=frame_names,
                offload_video_to_cpu=offload_video_to_cpu,
                offload_state_to_cpu=offload_state_to_cpu,
                class_id=class_id,
            )

            full_masks: Dict[int, np.ndarray] = {}
            for frame_idx in range(num_frames):
                if frame_idx == anchor_frame_idx:
                    full_masks[frame_idx] = anchor_binary_mask.astype(np.uint8)
                else:
                    if frame_idx in pred_masks:
                        full_masks[frame_idx] = pred_masks[frame_idx].astype(np.uint8)
                    else:
                        full_masks[frame_idx] = np.zeros((height, width), dtype=np.uint8)

            save_class_mask_sequence(
                view_root=sequential_root,
                video_id=video_id,
                class_id=class_id,
                frame_names=frame_names,
                masks_by_frame_idx=full_masks,
            )

        else:
            generate_zero_class_mask_sequence(
                view_root=sequential_root,
                video_id=video_id,
                class_id=class_id,
                frame_names=frame_names,
                height=height,
                width=width,
            )


def prepare_pairwise_view_masks_for_video(
    predictor,
    video_index: Dict[str, Any],
    pairwise_root: Path,
    offload_video_to_cpu: bool,
    offload_state_to_cpu: bool,
):
    video_id = video_index["video_id"]
    all_classes = [int(c) for c in video_index["all_classes"]]
    present_classes = set(int(c) for c in video_index["present_classes"])
    anchors = video_index["anchors"]

    frame_names = get_frame_names_from_video_index(video_index)
    image_paths, label_paths = get_frame_paths_from_video_index(video_index)
    num_frames = len(frame_names)

    sample_label = load_mask(label_paths[0])
    height, width = sample_label.shape

    for class_id in all_classes:
        print(f"    [Pairwise][Class {class_id}] processing...")

        if class_id in present_classes:
            anchor_info = anchors[str(class_id)]
            anchor_frame_idx = int(anchor_info["frame_index"])
            anchor_image_path = Path(video_index["frames"][anchor_frame_idx]["image_path"])
            anchor_label_path = Path(video_index["frames"][anchor_frame_idx]["label_path"])

            anchor_binary_mask = extract_anchor_mask_from_gt(anchor_label_path, class_id)

            full_masks: Dict[int, np.ndarray] = {}
            for frame_idx in range(num_frames):
                if frame_idx == anchor_frame_idx:
                    full_masks[frame_idx] = anchor_binary_mask.astype(np.uint8)
                else:
                    target_image_path = image_paths[frame_idx]
                    target_binary_mask = run_single_class_pairwise_propagation(
                        predictor=predictor,
                        anchor_image_path=anchor_image_path,
                        target_image_path=target_image_path,
                        anchor_binary_mask=anchor_binary_mask,
                        offload_video_to_cpu=offload_video_to_cpu,
                        offload_state_to_cpu=offload_state_to_cpu,
                        class_id=class_id,
                    )
                    full_masks[frame_idx] = target_binary_mask.astype(np.uint8)

            save_class_mask_sequence(
                view_root=pairwise_root,
                video_id=video_id,
                class_id=class_id,
                frame_names=frame_names,
                masks_by_frame_idx=full_masks,
            )

        else:
            generate_zero_class_mask_sequence(
                view_root=pairwise_root,
                video_id=video_id,
                class_id=class_id,
                frame_names=frame_names,
                height=height,
                width=width,
            )


def process_single_video(
    predictor,
    video_index_path: Path,
    sequential_root: Path,
    pairwise_root: Path,
    offload_video_to_cpu: bool,
    offload_state_to_cpu: bool,
):
    video_index = load_json(video_index_path)
    video_id = video_index["video_id"]

    print(f"[Video] {video_id}")

    # 1) sequential view
    prepare_sequential_view_masks_for_video(
        predictor=predictor,
        video_index=video_index,
        sequential_root=sequential_root,
        offload_video_to_cpu=offload_video_to_cpu,
        offload_state_to_cpu=offload_state_to_cpu,
    )

    # 2) pairwise view
    prepare_pairwise_view_masks_for_video(
        predictor=predictor,
        video_index=video_index,
        pairwise_root=pairwise_root,
        offload_video_to_cpu=offload_video_to_cpu,
        offload_state_to_cpu=offload_state_to_cpu,
    )

    print(f"[Done] {video_id}")
    cleanup_cuda()


def main():
    args = parse_args()

    train_root = args.train_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    for name in ("JPEGImages", "Annotations"):
        if not (train_root / name).is_dir():
            raise FileNotFoundError(f"Missing training directory: {train_root / name}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM2 checkpoint not found: {checkpoint}")

    print(f"[Stage 1/2] Building first-appearance indices in {train_root / 'Index'}")
    dataset_index_path = build_dataset_index(train_root, args.num_classes)
    pseudo_root = train_root / "PseudoLabels"
    print("[Stage 2/2] Generating sequential and pairwise pseudo-labels")

    sequential_root = pseudo_root / "sequential"
    pairwise_root = pseudo_root / "pairwise"
    ensure_dir(sequential_root)
    ensure_dir(pairwise_root)

    dataset_index = load_json(dataset_index_path)
    index_root = dataset_index_path.parent

    device = setup_device(args.device)
    print(f"[Info] Using device: {device}")

    print("[Info] Loading SAM2 video predictor...")
    predictor = build_sam2_video_predictor(
        config_file=args.cfg,
        ckpt_path=str(checkpoint),
        device=device,
    )
    print("[Info] SAM2 loaded.")

    videos = dataset_index["videos"]
    total_videos = len(videos)
    print(f"[Info] Total videos: {total_videos}")
    print(f"[Info] Sequential pseudo labels will be saved to: {sequential_root}")
    print(f"[Info] Pairwise pseudo labels will be saved to: {pairwise_root}")

    for i, video_item in enumerate(videos, start=1):
        video_id = video_item["video_id"]
        video_index_path = index_root / video_item["index_path"]
        print(f"\n[{i}/{total_videos}] Processing {video_id}")
        process_single_video(
            predictor=predictor,
            video_index_path=video_index_path,
            sequential_root=sequential_root,
            pairwise_root=pairwise_root,
            offload_video_to_cpu=args.offload_video_to_cpu,
            offload_state_to_cpu=args.offload_state_to_cpu,
        )

    print("\n[All Done] Sequential-view and pairwise-view instance pseudo labels have been generated.")


if __name__ == "__main__":
    total_time_start = time.time()
    main()
    total_time = time.time() - total_time_start
    print(f"[Stage 1 Done] Total time={format_seconds(total_time)}")

