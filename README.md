# Phase 2 – Object-Centric Learning on DAVIS

See [Phase 3 experiments on DAVIS and CO3D](PHASE3.md) for the developmental-constraints runbook.

## 1. Overview

This phase extends the STEVE (Slot Transformer for Video) implementation to perform unsupervised object-centric learning on the DAVIS video segmentation dataset.

The objectives are to:

- Adapt the existing STEVE implementation to support DAVIS.
- Train the model using RGB video sequences without segmentation supervision.
- Evaluate object segmentation using FG-ARI and Mean Best Overlap (mBO).
- Qualitatively analyze the predicted segmentation masks.

The original STEVE model architecture is retained.

## 2. Dataset

The DAVIS 2017 Unsupervised dataset is used for training and validation.

| Parameter | Value |
|---|---|
| Original resolution | 480p |
| Training sequences | 60 |
| Validation sequences | 30 |
| Model input resolution | 64 × 64 |
| Training clip length | 3 frames |
| Evaluation clip length | 6 frames |
| Training clips | 1,380 |
| Evaluation clips | 323 |

RGB images are resized to 64 × 64. Ground-truth segmentation masks are resized using nearest-neighbor interpolation to preserve object labels.

Ground-truth masks are used exclusively during evaluation.

## 3. Implementation

The following files were modified or introduced:

| File | Description |
|---|---|
| `data.py` | DAVIS dataset loading, official split support and ground-truth mask processing |
| `train.py` | Configurable image format and dataset split files |
| `ari.py` | Original FG-ARI implementation |
| `mbo.py` | Mean Best Overlap implementation |
| `eval_fgari_video.py` | Combined metric evaluation and segmentation visualization |

The original STEVE architecture and training objective remain unchanged.

## 4. Environment

Experiments were conducted using Google Colab with GPU acceleration.

The original STEVE dependencies are required, including PyTorch, NumPy, Pillow and Matplotlib.

Clone the repository:

```bash
git clone -b phase2-davis https://github.com/Rickfdalton/steve.git
cd steve
```

Download and extract the DAVIS 2017 Unsupervised train-validation dataset.

The expected dataset structure is:

```text
DAVIS/
├── JPEGImages/
│   └── 480p/
├── Annotations_unsupervised/
│   └── 480p/
└── ImageSets/
    └── 2017/
        ├── train.txt
        └── val.txt
```

## 5. Training Configuration

| Parameter | Value |
|---|---:|
| Image resolution | 64 × 64 |
| Batch size | 4 |
| Number of slots | 15 |
| Training epochs | 20 |
| Iterations per epoch | 345 |
| Total training iterations | 6,900 |
| Learning rate warmup steps | 500 |
| Number of workers | 2 |

Other model and training parameters follow the original STEVE implementation defaults.

### Training Command

```bash
python train.py \
 --data_path "/content/davis/trainval/DAVIS/JPEGImages/480p/*" \
 --train_split_file "/content/davis/trainval/DAVIS/ImageSets/2017/train.txt" \
 --val_split_file "/content/davis/trainval/DAVIS/ImageSets/2017/val.txt" \
 --img_glob "*.jpg" \
 --image_size 64 \
 --batch_size 4 \
 --epochs 20 \
 --lr_warmup_steps 500 \
 --num_workers 2 \
 --log_path logs/davis_20epochs/
```

Adjust the dataset paths according to the local environment.

## 6. Evaluation

Two metrics are used to evaluate segmentation performance.

### Foreground Adjusted Rand Index (FG-ARI)

FG-ARI measures the agreement between predicted object assignments and ground-truth foreground segmentation, excluding ground-truth background pixels.

The original STEVE FG-ARI implementation is used. Scores are averaged across complete six-frame clips containing foreground pixels.

### Mean Best Overlap (mBO)

For each visible ground-truth foreground object, the maximum Intersection over Union (IoU) with any predicted slot is calculated.

The final mBO score is averaged across visible ground-truth object masks over all evaluated frames.

Ignored pixels are excluded from the mBO calculation.

### Evaluation Command

```bash
python eval_fgari_video.py \
 --data_path "/content/davis/trainval/DAVIS/JPEGImages/480p/*" \
 --mask_root "/content/davis/trainval/DAVIS/Annotations_unsupervised/480p" \
 --split_file "/content/davis/trainval/DAVIS/ImageSets/2017/val.txt" \
 --trained_model_paths "PATH_TO_BEST_MODEL/best_model.pt" \
 --image_size 64 \
 --batch_size 4 \
 --num_workers 2 \
 --ep_len 6
```

Replace `PATH_TO_BEST_MODEL` with the corresponding training output directory.

## 7. Results

Two independent training experiments were conducted: an initial one-epoch smoke test and a longer 20-epoch training run.

### Quantitative Results

| Metric | 1 Epoch | 20-Epoch Run |
|---|---:|---:|
| FG-ARI (%) | 0.537 | **9.398** |
| mBO (%) | 7.121 | **24.151** |
| Best validation loss | 1456.939 | **937.535** |
| Evaluated clips | 323 | 323 |
| Best checkpoint epoch | 1 | 19 |

The best checkpoint from the 20-epoch training run was obtained at epoch 19 based on validation loss.

### Training Progress

| Epoch | Validation Loss |
|---:|---:|
| 1 | 1481.693 |
| 5 | 1565.703 |
| 10 | 1114.641 |
| 15 | 974.691 |
| 19 | 937.535 |
| 20 | 948.616 |

The validation loss decreased by approximately 36.72% between the first epoch and the best checkpoint of the longer training run.

Longer training also improved FG-ARI by 8.861 percentage points and mBO by 17.030 percentage points.

## 8. Qualitative Results

Each visualization contains three rows:

1. Original RGB video frames.
2. Ground-truth segmentation masks.
3. Predicted slot segmentation masks.

### After One Epoch

![Segmentation after one epoch](results/davis_1epoch.png)

The model exhibits dominant slot assignments and poor foreground object separation. Predicted segmentation is also inconsistent across consecutive frames.

### After 20 Epochs

![Segmentation after longer training](results/davis_20epochs.png)

The model demonstrates improved slot utilization, more structured spatial segmentation and better temporal consistency in the illustrated sequence.

However, foreground objects remain fragmented across multiple slots, and accurate object-level segmentation has not been fully achieved.

## 9. Limitations

- Training was restricted to 64 × 64 resolution and 20 epochs due to computational constraints.
- DAVIS contains complex real-world scenes, backgrounds and object motion.
- Predicted slots do not always correspond to complete semantic objects.
- Incomplete clips at the end of video sequences are excluded.
- Experiments were conducted using a single training seed.
- The downloaded DAVIS Test-Dev 2019 dataset does not contain ground-truth segmentation annotations. Therefore, the reported quantitative results are obtained using the official DAVIS 2017 validation split rather than Test-Dev.

## 10. Conclusion

The STEVE model was successfully adapted to support unsupervised object-centric learning on DAVIS.

Increasing the training duration improved both FG-ARI and mBO, while qualitative results showed improved spatial segmentation and temporal consistency in the illustrated example.

Although segmentation accuracy remains limited, the implementation establishes a working pipeline for subsequent experiments investigating developmental constraints.

## References

- STEVE: Slot Transformer for Video
- DAVIS: Densely Annotated VIdeo Segmentation
- DAVIS dataset: https://davischallenge.org/