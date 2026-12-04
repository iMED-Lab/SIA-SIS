#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import json
import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloaders.dataset import SurgicalTestDataset
from networks.net_factory import net_factory
from utils.metrics import ch_dice, ch_iou


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference, save prediction masks and evaluate ch_dice/ch_iou."
    )

    parser.add_argument(
        "--data_root",
        type=str,
        default=r"E:\Github_Code\data\Edv17\Test",
        help="Path to Test folder"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=r"E:\Github_Code\SIA-SIS\code_seg\model\Edv17_Ours\checkpoint_epoch_100.pth",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--branch",
        type=str,
        default="seq",
        choices=["seq", "pair"],
        help="Which decoder branch main head to use for inference"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Default: code_seg/pred/<dataset>_Ours_pred"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="dual_branch_gs_unet",
        help="Model name"
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=7,
        help="Number of foreground classes"
    )
    parser.add_argument(
        "--in_channels",
        type=int,
        default=3,
        help="Input image channels"
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=256,
        help="Resize image to image_size x image_size before feeding into the network"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for test"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader num_workers"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"]
    )

    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="Save predicted masks"
    )
    parser.add_argument(
        "--no_save_predictions",
        action="store_false",
        dest="save_predictions",
        help="Do not save predicted masks"
    )
    parser.set_defaults(save_predictions=True)

    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    elif device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return torch.device("mps")
    else:
        return torch.device("cpu")


def collate_test_batch(samples):
    """Stack resized inputs while retaining each frame's original-size GT."""
    return {
        "image": torch.stack([sample["image"] for sample in samples]),
        "label": [sample["label"] for sample in samples],
        "original_size": [sample["original_size"] for sample in samples],
        "video_id": [sample["video_id"] for sample in samples],
        "frame_id": [sample["frame_id"] for sample in samples],
    }


def parse_original_size(original_size_batch) -> Tuple[int, int]:
    """
    Robustly parse original_size from DataLoader batch.

    Possible formats:
    - [tensor([H]), tensor([W])]
    - (tensor([H]), tensor([W]))
    - tensor([[H, W]])
    - tensor([H, W])
    """
    if isinstance(original_size_batch, torch.Tensor):
        if original_size_batch.ndim == 2 and original_size_batch.shape[0] == 1 and original_size_batch.shape[1] == 2:
            return int(original_size_batch[0, 0].item()), int(original_size_batch[0, 1].item())
        if original_size_batch.ndim == 1 and original_size_batch.shape[0] == 2:
            return int(original_size_batch[0].item()), int(original_size_batch[1].item())

    if isinstance(original_size_batch, (list, tuple)):
        if len(original_size_batch) == 2:
            h_obj, w_obj = original_size_batch[0], original_size_batch[1]

            if isinstance(h_obj, torch.Tensor):
                h = int(h_obj.view(-1)[0].item())
            elif isinstance(h_obj, (list, tuple)):
                h = int(h_obj[0])
            else:
                h = int(h_obj)

            if isinstance(w_obj, torch.Tensor):
                w = int(w_obj.view(-1)[0].item())
            elif isinstance(w_obj, (list, tuple)):
                w = int(w_obj[0])
            else:
                w = int(w_obj)

            return h, w

    raise ValueError(f"Unsupported original_size format: {type(original_size_batch)} -> {original_size_batch}")


def save_prediction_mask(pred_mask: torch.Tensor, save_path: Path):
    """
    pred_mask: [H, W], class index map
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pred_np = pred_mask.detach().cpu().numpy().astype(np.uint8)
    Image.fromarray(pred_np, mode="L").save(str(save_path))


def select_main_logits(outputs, branch: str) -> torch.Tensor:
    if branch == "seq":
        if "main_logits_seq" not in outputs:
            raise KeyError("Model output does not contain 'main_logits_seq'.")
        return outputs["main_logits_seq"]
    elif branch == "pair":
        if "main_logits_pair" not in outputs:
            raise KeyError("Model output does not contain 'main_logits_pair'.")
        return outputs["main_logits_pair"]
    else:
        raise ValueError(f"Unsupported branch: {branch}")


@torch.no_grad()
def test(
    model,
    loader,
    device,
    branch: str,
    save_predictions: bool = False,
    pred_root: Path = None,
):
    model.eval()

    total_infer_time = 0.0
    total_images = 0
    ch_dice_values = []
    ch_iou_values = []

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    progress_bar = tqdm(loader, ncols=120, desc="Inference", leave=True)

    for batch in progress_bar:
        images = batch["image"].to(device, non_blocking=True)   # [B,3,H,W]
        original_size = batch["original_size"]
        video_ids = batch["video_id"]
        frame_ids = batch["frame_id"]

        # timing starts right before forward
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()

        outputs = model(images)
        main_logits = select_main_logits(outputs, branch=branch)
        pred = []
        for i in range(images.size(0)):
            orig_h, orig_w = parse_original_size(original_size[i])
            resized_logits = F.interpolate(
                main_logits[i:i + 1],
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            pred.append(torch.argmax(resized_logits, dim=1)[0])

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        end_time = time.perf_counter()

        batch_infer_time = end_time - start_time
        total_infer_time += batch_infer_time
        total_images += images.size(0)

        for i, prediction in enumerate(pred):
            if save_predictions:
                save_path = pred_root / video_ids[i] / f"{frame_ids[i]}.png"
                save_prediction_mask(prediction, save_path)
            pred_np = prediction.detach().cpu().numpy().astype(np.uint8)
            target_np = batch["label"][i].cpu().numpy()
            if pred_np.shape != target_np.shape:
                raise ValueError(
                    f"Shape mismatch for {video_ids[i]}/{frame_ids[i]}: "
                    f"prediction {pred_np.shape} vs GT {target_np.shape}"
                )
            ch_dice_values.append(ch_dice(pred_np, target_np))
            ch_iou_values.append(ch_iou(pred_np, target_np))

        current_fps = total_images / max(total_infer_time, 1e-12)
        progress_bar.set_postfix({
            "imgs": total_images,
            "fps": f"{current_fps:.2f}",
        })

    avg_fps = total_images / max(total_infer_time, 1e-12)

    if device.type == "cuda":
        max_memory_mb = torch.cuda.max_memory_allocated(device) / 1024.0 / 1024.0
    else:
        max_memory_mb = 0.0

    return {
        "num_images": total_images,
        "total_infer_time_sec": total_infer_time,
        "fps": avg_fps,
        "max_memory_mb": max_memory_mb,
        "ch_dice": {
            "mean": float(np.mean(ch_dice_values)) if ch_dice_values else 0.0,
            "std": float(np.std(ch_dice_values)) if ch_dice_values else 0.0,
        },
        "ch_iou": {
            "mean": float(np.mean(ch_iou_values)) if ch_iou_values else 0.0,
            "std": float(np.std(ch_iou_values)) if ch_iou_values else 0.0,
        },
    }


def main():
    args = parse_args()
    if args.save_dir is None:
        dataset_name = Path(args.data_root).resolve().parent.name
        args.save_dir = str(Path(__file__).resolve().parent / "pred" / f"{dataset_name}_Ours_pred")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    pred_root = save_dir if args.save_predictions else None
    if pred_root is not None:
        pred_root.mkdir(parents=True, exist_ok=True)

    device = setup_device(args.device)
    print(f"[Info] Device: {device}")

    # dataset
    test_dataset = SurgicalTestDataset(
        data_root=args.data_root,
        image_size=(args.image_size, args.image_size),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_test_batch,
    )

    print(f"[Info] Test samples: {len(test_dataset)}")

    # model
    model = net_factory(
        net_type=args.model,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
    ).to(device)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(str(checkpoint_path), map_location=device)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        print("[Info] Loaded model_state_dict from checkpoint.")
    else:
        model.load_state_dict(ckpt)
        print("[Info] Loaded raw state_dict from checkpoint.")

    stats = test(
        model=model,
        loader=test_loader,
        device=device,
        branch=args.branch,
        save_predictions=args.save_predictions,
        pred_root=pred_root,
    )

    if args.save_predictions:
        print(f"[Info] Prediction masks saved to: {pred_root}")

    print("========== Inference Statistics ==========")
    print(f"[Info] Branch: {args.branch}")
    print(f"[Info] Number of images: {stats['num_images']}")
    print(f"[Info] Total inference time: {stats['total_infer_time_sec']:.4f} s")
    print(f"[Info] FPS: {stats['fps']:.4f}")

    if device.type == "cuda":
        print(f"[Info] Peak GPU memory: {stats['max_memory_mb']:.2f} MB")
    else:
        print(f"[Info] Peak GPU memory: N/A on device type '{device.type}'")

    print("========== Evaluation Results ==========")
    print(f"ch_dice: Mean = {stats['ch_dice']['mean']:.4f}, Std = {stats['ch_dice']['std']:.4f}")
    print(f"ch_iou : Mean = {stats['ch_iou']['mean']:.4f}, Std = {stats['ch_iou']['std']:.4f}")
    output_json = save_dir / "metrics.json"
    with output_json.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"[Info] Metrics saved to: {output_json}")


if __name__ == "__main__":
    main()
