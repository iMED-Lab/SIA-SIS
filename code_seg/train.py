#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import time
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloaders.dataset import SurgicalPseudoTrainDataset, SurgicalValDataset
from networks.net_factory import net_factory
from utils.aggregation import aggregate_from_logits
from utils import ramps
from utils.losses import (
    compute_specialist_loss,
    soft_kl_loss,
    branch_prediction_consistency_loss,
    topk_exclusive_loss,
    LossMeter,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train dual-branch GS-UNet with sequential/pairwise pseudo labels."
    )

    # data
    parser.add_argument("--train_root", type=str, default=r"E:\Github_Code\data\Edv17\Train", help="Path to Train folder")
    parser.add_argument("--num_classes", type=int, default=7, help="Number of foreground classes")
    parser.add_argument("--image_size", type=int, default=256, help="Resize image to image_size x image_size")

    # model
    parser.add_argument("--model", type=str, default="dual_branch_gs_unet", help="Model name")
    parser.add_argument("--in_channels", type=int, default=3, help="Input image channels")

    # training
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader num_workers")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--base_lr", type=float, default=1e-3, help="Base learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")

    # loss weights
    parser.add_argument("--lambda_spec_seq", type=float, default=1.0, help="Weight of seq branch specialist loss")
    parser.add_argument("--lambda_spec_pair", type=float, default=1.0, help="Weight of pair branch specialist loss")

    parser.add_argument("--lambda_cross_seq", type=float, default=1.0, help="Weight of pair->seq main-head KL distillation")
    parser.add_argument("--lambda_cross_pair", type=float, default=1.0, help="Weight of seq->pair main-head KL distillation")

    parser.add_argument("--lambda_consistency_max", type=float, default=0.1, help="Maximum weight of branch consistency loss (MSE)")
    parser.add_argument("--consistency_rampup", type=int, default=100, help="Ramp-up epochs for branch consistency loss")

    parser.add_argument("--lambda_excl_seq", type=float, default=0.5, help="Weight of seq branch exclusivity loss")
    parser.add_argument("--lambda_excl_pair", type=float, default=0.5, help="Weight of pair branch exclusivity loss")
    parser.add_argument("--topk", type=int, default=3, help="TopK for exclusivity loss")

    # optimizer / schedule
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adam", "adamw", "sgd"])
    parser.add_argument("--scheduler", type=str, default="poly", choices=["none", "poly", "cosine", "step"])
    parser.add_argument("--step_size", type=int, default=30, help="StepLR step size if using step scheduler")
    parser.add_argument("--gamma", type=float, default=0.1, help="StepLR gamma if using step scheduler")

    # runtime
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu", "mps"])
    parser.add_argument("--seed", type=int, default=1337, help="Random seed")
    parser.add_argument("--deterministic", default=1, help="whether use deterministic training")
    parser.add_argument("--save_dir", type=str, default=None, help="Default: code_seg/model/<dataset>_Ours")
    parser.add_argument("--val_interval", type=int, default=1, help="Validate every N epochs")
    parser.add_argument("--save_interval", type=int, default=1, help="Save latest checkpoint every N epochs")

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        device = torch.device("cuda")
    elif device_arg == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def build_optimizer(args, model):
    if args.optimizer == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.base_lr,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.base_lr,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.base_lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    return optimizer


def build_scheduler(args, optimizer):
    if args.scheduler == "none":
        return None
    elif args.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
        )
        return scheduler
    elif args.scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.gamma,
        )
        return scheduler
    elif args.scheduler == "poly":
        return "poly"
    else:
        raise ValueError(f"Unsupported scheduler: {args.scheduler}")


def update_poly_lr(optimizer, base_lr, cur_epoch, max_epoch, power=0.9):
    lr = base_lr * (1.0 - float(cur_epoch) / float(max_epoch)) ** power
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


def sigmoid_rampup(current: int, rampup_length: int) -> float:
    if rampup_length == 0:
        return 1.0
    current = np.clip(current, 0.0, rampup_length)
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


def get_current_consistency_weight(epoch: int, consistency_max: float, rampup_length: int) -> float:
    return consistency_max * sigmoid_rampup(epoch, rampup_length)


def save_checkpoint(state: dict, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(save_path))


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def main():
    args = parse_args()
    if args.save_dir is None:
        dataset_name = Path(args.train_root).resolve().parent.name
        args.save_dir = str(Path(__file__).resolve().parent / "model" / f"{dataset_name}_Ours")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    total_train_start = time.time()

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    set_seed(args.seed)
    device = setup_device(args.device)

    with open(save_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    print(f"[Info] Device: {device}")
    print(f"[Info] Save dir: {save_dir}")

    # datasets
    train_dataset = SurgicalPseudoTrainDataset(
        train_root=args.train_root,
        image_size=(args.image_size, args.image_size),
        num_classes=args.num_classes,
        use_augmentation=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    print(f"[Info] Train samples: {len(train_dataset)}")

    # model
    model = net_factory(
        net_type=args.model,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
    ).to(device)

    # optimizer / scheduler
    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)

    best_seq_mdice = -1.0
    best_seq_epoch = -1

    best_pair_mdice = -1.0
    best_pair_epoch = -1

    best_overall_mdice = -1.0
    best_overall_epoch = -1
    best_overall_head = "none"

    log_file = save_dir / "train_log.txt"
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("Training started.\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()

        if scheduler == "poly":
            current_lr = update_poly_lr(
                optimizer=optimizer,
                base_lr=args.base_lr,
                cur_epoch=epoch - 1,
                max_epoch=args.epochs,
                power=0.9,
            )
        else:
            current_lr = optimizer.param_groups[0]["lr"]

        current_consistency_weight = get_current_consistency_weight(
            epoch=epoch - 1,
            consistency_max=args.lambda_consistency_max,
            rampup_length=args.consistency_rampup,
        )

        loss_meter = LossMeter()

        progress_bar = tqdm(
            train_loader,
            ncols=130,
            desc=f"Epoch {epoch:03d}/{args.epochs:03d}",
            leave=False,
        )

        for batch in progress_bar:
            images = batch["image"].to(device, non_blocking=True)                    # [B,3,H,W]
            spec_targets_seq = batch["spec_targets_seq"].to(device, non_blocking=True)      # [B,C,H,W]
            spec_targets_pair = batch["spec_targets_pair"].to(device, non_blocking=True)    # [B,C,H,W]

            outputs = model(images)

            main_logits_seq = outputs["main_logits_seq"]    # [B,C+1,H,W]
            spec_logits_seq = outputs["spec_logits_seq"]    # [B,C,H,W]

            main_logits_pair = outputs["main_logits_pair"]  # [B,C+1,H,W]
            spec_logits_pair = outputs["spec_logits_pair"]  # [B,C,H,W]

            # 1) branch-specific specialist supervision
            spec_loss_dict_seq = compute_specialist_loss(
                spec_logits=spec_logits_seq,
                spec_targets=spec_targets_seq,
            )
            loss_spec_seq = spec_loss_dict_seq["loss"]

            spec_loss_dict_pair = compute_specialist_loss(
                spec_logits=spec_logits_pair,
                spec_targets=spec_targets_pair,
            )
            loss_spec_pair = spec_loss_dict_pair["loss"]

            # 2) aggregate specialist predictions of each branch
            agg_probs_seq, _ = aggregate_from_logits(spec_logits_seq)      # [B,C+1,H,W]
            agg_probs_pair, _ = aggregate_from_logits(spec_logits_pair)    # [B,C+1,H,W]

            # 3) cross-branch main-head distillation
            #    seq main <- pair agg
            #    pair main <- seq agg
            loss_cross_seq = soft_kl_loss(
                student_logits=main_logits_seq,
                teacher_probs=agg_probs_pair.detach(),
                reduction="mean",
            )
            loss_cross_pair = soft_kl_loss(
                student_logits=main_logits_pair,
                teacher_probs=agg_probs_seq.detach(),
                reduction="mean",
            )

            # 4) intra-branch consistency
            loss_cons = branch_prediction_consistency_loss(
                main_logits=main_logits_seq,
                agg_probs=main_logits_pair,
                detach_agg=False,
            )

            # 5) exclusivity
            loss_excl_seq = topk_exclusive_loss(
                spec_logits=spec_logits_seq,
                topk=args.topk,
            )
            loss_excl_pair = topk_exclusive_loss(
                spec_logits=spec_logits_pair,
                topk=args.topk,
            )

            # total loss
            loss = (
                    args.lambda_spec_seq * loss_spec_seq
                    + args.lambda_spec_pair * loss_spec_pair
                    + args.lambda_cross_seq * loss_cross_seq
                    + args.lambda_cross_pair * loss_cross_pair
                    + current_consistency_weight * loss_cons
                    + args.lambda_excl_seq * loss_excl_seq
                    + args.lambda_excl_pair * loss_excl_pair
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_meter.update({
                "loss_total": loss,

                "loss_spec_seq": loss_spec_seq,
                "loss_spec_seq_bce": spec_loss_dict_seq["loss_bce"],
                "loss_spec_seq_dice": spec_loss_dict_seq["loss_dice"],

                "loss_spec_pair": loss_spec_pair,
                "loss_spec_pair_bce": spec_loss_dict_pair["loss_bce"],
                "loss_spec_pair_dice": spec_loss_dict_pair["loss_dice"],

                "loss_cross_seq": loss_cross_seq,
                "loss_cross_pair": loss_cross_pair,

                "loss_cons": loss_cons,

                "loss_excl_seq": loss_excl_seq,
                "loss_excl_pair": loss_excl_pair,
            }, n=images.size(0))

            avg_losses = loss_meter.average()
            progress_bar.set_postfix({
                "L": f"{avg_losses['loss_total']:.3f}",
                "S_seq": f"{avg_losses['loss_spec_seq']:.3f}",
                "S_pair": f"{avg_losses['loss_spec_pair']:.3f}",
                "C": f"{current_consistency_weight:.3f}",
                "KL_s": f"{avg_losses['loss_cross_seq']:.3f}",
                "KL_p": f"{avg_losses['loss_cross_pair']:.3f}",
            })

        if scheduler is not None and scheduler != "poly":
            scheduler.step()

        avg_losses = loss_meter.average()
        epoch_time = time.time() - epoch_start

        msg = (
            f"[Epoch {epoch:03d}/{args.epochs:03d}] "
            f"lr={current_lr:.6e} "
            f"cons_w={current_consistency_weight:.4f} "
            f"loss_total={avg_losses['loss_total']:.4f} "
            f"loss_spec_seq={avg_losses['loss_spec_seq']:.4f} "
            f"loss_spec_pair={avg_losses['loss_spec_pair']:.4f} "
            f"loss_cross_seq={avg_losses['loss_cross_seq']:.4f} "
            f"loss_cross_pair={avg_losses['loss_cross_pair']:.4f} "
            f"loss_excl_seq={avg_losses['loss_excl_seq']:.4f} "
            f"loss_excl_pair={avg_losses['loss_excl_pair']:.4f} "
            f"time={epoch_time:.1f}s"
        )
        print(msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


        # save checkpoint
        if epoch % args.save_interval == 0 or epoch == args.epochs:
            latest_ckpt_path = save_dir / f"checkpoint_epoch_{epoch:03d}.pth"
            save_checkpoint({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(args),
            }, latest_ckpt_path)

    total_train_time = time.time() - total_train_start
    final_msg = (
        f"[Training Done] "
        f"Total time={format_seconds(total_train_time)}"
    )
    print(final_msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(final_msg + "\n")


if __name__ == "__main__":
    main()
