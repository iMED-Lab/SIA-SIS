# SIA-SIS

Official implementation of **Sparse Instance Annotation Enables Efficient Surgical Instrument Segmentation**, accepted by **IEEE Transactions on Medical Imaging (TMI)**.

SIA-SIS uses one class-specific anchor annotation per instrument category in each training video. SAM2 generates dual-view pseudo-labels, followed by cross-view generalist-specialist learning for automatic multiclass segmentation.

## Installation

Run from the repository root:

```bash
conda create -n SIA-SIS python=3.10 -y
conda activate SIA-SIS
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Download [SAM2.1 Hiera-Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) to `code_pl/checkpoints/sam2.1_hiera_large.pt`.

## Data

Each dataset should contain `Train/` and `Test/`, with images in `JPEGImages/<video>/<frame>.png` and matching class-index masks in `Annotations/<video>/<frame>.png`. Background is `0`; instrument classes are `1..C`.

## Usage

Replace the example data paths and foreground class count as needed. Run all commands from the repository root.

### 1. Generate pseudo-labels

```bash
python code_pl/generate_instance_pseudo_labels.py --train_root "data/Edv17/Train" --num_classes 7
```

### 2. Train

```bash
python code_seg/train.py --train_root "data/Edv17/Train" --num_classes 7
```

Checkpoints are saved to `code_seg/model/Edv17_Ours/`.

### 3. Test and evaluate

```bash
python code_seg/test.py --data_root "data/Edv17/Test" --checkpoint "code_seg/model/Edv17_Ours/checkpoint_epoch_100.pth" --num_classes 7 --branch seq
```

Predictions and `dice`/`iou` scores are saved to `code_seg/pred/Edv17_Ours_pred/`. Use `--branch pair` for the pairwise branch and `--help` for other options.

## Acknowledgements

We thank [SAM2](https://github.com/facebookresearch/sam2) for the publicly available code and pretrained models.
