# 🔎 SIA-SIS: Sparse Instance Annotation Enables Efficient Surgical Instrument Segmentation

Official implementation of our paper accepted by **IEEE Transactions on Medical Imaging (TMI)**.

> **One class-specific anchor annotation per instrument category in each training video.**
> SIA-SIS combines SAM2 propagation with cross-view generalist-specialist learning to train a segmentation model that requires no prompts on unseen videos.

[Overview](#-overview) · [Installation](#-installation) · [Data](#-dataset-preparation) · [Usage](#-usage) · [Outputs](#-outputs)

---

## 👀 Overview

SIA-SIS consists of two stages:

1. **Dual-view pseudo-label generation.** Frozen SAM2 propagates each class-specific anchor mask sequentially through the video and independently from the anchor to every target frame.
2. **Cross-view generalist-specialist learning.** A dual-decoder UNet learns from the two pseudo-label views using GSID, CGSC and CASE. The selected generalist branch produces the final multiclass prediction.

```text
code_pl/                     # Stage 1: index construction and pseudo-label generation
code_seg/                    # Stage 2: training, prediction and evaluation
requirements.txt             # Dependencies for both stages
```

## 🚀 Installation

Download or clone this repository, then run the following commands from its root:

```bash
conda create -n SAM2 python=3.10 -y
conda activate SAM2
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

The inspected environment uses **Windows 11, Python 3.10.21, PyTorch 2.5.1+cu124 and an RTX 4090**. If using another CUDA build, follow the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/). An existing compatible `SAM2` environment can be reused.

SAM2 source is included in `code_pl/sam2/`; no separate editable installation is required for these scripts. Use the provided source and matching weights to reproduce this implementation.

### SAM2 checkpoint

Download [SAM2.1 Hiera-Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) from the [official SAM2 repository](https://github.com/facebookresearch/sam2) and place it at:

```text
code_pl/checkpoints/sam2.1_hiera_large.pt
```

The default configuration is `configs/sam2.1/sam2.1_hiera_l.yaml`. Other variants can be selected with matching `--checkpoint` and `--cfg` arguments.

## 📂 Dataset Preparation

Organize each dataset as follows. `Index/` and `PseudoLabels/` are created automatically by Stage 1.

```text
DatasetName/
├── Train/
│   ├── JPEGImages/<video_id>/<frame_id>.png
│   ├── Annotations/<video_id>/<frame_id>.png
│   ├── Index/                                      # generated
│   │   ├── dataset_index.json
│   │   └── <video_id>.json
│   └── PseudoLabels/                               # generated
│       ├── sequential/<video_id>/class_<c>/<frame_id>.png
│       └── pairwise/<video_id>/class_<c>/<frame_id>.png
└── Test/
    ├── JPEGImages/<video_id>/<frame_id>.png
    └── Annotations/<video_id>/<frame_id>.png
```

- Use RGB images and single-channel class-index annotations: background `0`, instruments `1..C`. Keep image and annotation filenames identical, and ensure frame names sort chronologically.
- The current benchmark loaders expect the annotation files. Stage 1 uses them to select first-appearance anchors and extract the corresponding class masks; the segmentation losses use the generated pseudo-labels.
- Pseudo-label files use values `0/c`. Preserve their directory structure for Stage 2.

## 🔧 Usage

**Run all commands below from the repository root.** Replace the example dataset paths with your own. Set `--num_classes` to the number of foreground instrument categories, excluding background.

### 1. Generate dual-view pseudo-labels

```bash
python code_pl/generate_instance_pseudo_labels.py --train_root "E:/Github_Code/data/Edv17/Train" --num_classes 7
```

This single command builds the index and generates both views. `build_video_index.py` is an internal helper and does not need to be run separately. Optional `--offload_video_to_cpu` and `--offload_state_to_cpu` reduce GPU memory use; both retain their original default of off.

### 2. Train the segmentation model

```bash
python code_seg/train.py --train_root "E:/Github_Code/data/Edv17/Train" --num_classes 7
```

Defaults: **100 epochs**, batch size **4**, input size **256**, AdamW with learning rate **0.001**, and seed **1337**. Epoch checkpoints and logs are saved automatically to `code_seg/model/Edv17_Ours/`. The last epoch is always saved; the default save interval is one epoch. Training performs no test-set evaluation.

### 3. Predict and evaluate

```bash
python code_seg/test.py --data_root "E:/Github_Code/data/Edv17/Test" --checkpoint "code_seg/model/Edv17_Ours/checkpoint_epoch_100.pth" --num_classes 7 --branch seq
```

Predictions and metrics are saved automatically to `code_seg/pred/Edv17_Ours_pred/`. Use `--branch pair` for the pairwise branch; select the branch before inspecting test results. No separate evaluation command is needed. Non-default training input sizes must also be supplied with `--image_size` during testing.

<details>
<summary>Optional settings and evaluation convention</summary>

- Use `--help` on any of the three entry points for all available options. Training and testing retain optional `--save_dir` overrides. On Windows, `--num_workers 0` can help diagnose multiprocessing issues.
- Checkpoints, predictions and indices with matching names are overwritten on subsequent runs. Use separate output folders when comparing runs or decoder branches.
- Predictions are evaluated at the original image resolution: bilinearly resize logits (`align_corners=False`), then apply argmax. `ch_dice` and `ch_iou` average over GT-present foreground classes within each frame and then over frames. A pure-background GT frame scores 1 for an all-background prediction and 0 otherwise, matching the original evaluator.
- JSON metrics are fractions in `[0, 1]`; `std` is the population standard deviation across frames. Keep the same model, preprocessing, loss settings and metric convention when reproducing results.

</details>

## 📦 Outputs

| Stage | Default location | Contents |
|---|---|---|
| Pseudo-labels | `<Train>/Index/`, `<Train>/PseudoLabels/` | Video indices and two views of class-wise masks |
| Training | `code_seg/model/<dataset>_Ours/` | `checkpoint_epoch_XXX.pth`, configuration and training log |
| Testing | `code_seg/pred/<dataset>_Ours_pred/` | `<video>/<frame>.png` and `metrics.json` with `ch_dice`/`ch_iou` |

The dataset name is taken from the parent directory of `Train/` or `Test/`. Generated masks and checkpoints are not included in the source release.

## 🙏 Acknowledgements

We thank the authors of [SAM2](https://github.com/facebookresearch/sam2) for making their implementation and pretrained models available.
