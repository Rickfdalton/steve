# Object-Centric Learning with Developmental Constraints — Phase 3

## 1. Overview

This phase investigates the effect of developmental visual constraints on unsupervised object-centric learning using STEVE (Slot Transformer for Video).

The experiments investigate whether early exposure to restricted visual information, such as blurred and grayscale images, improves object discovery and segmentation.

The original STEVE architecture is retained, with additional support for configurable visual diets, curriculum learning, dataset splitting and evaluation.

## 2. Datasets

### DAVIS 2017

The DAVIS 2017 unsupervised 480p train/validation dataset is used.

- Total video sequences: 90
- Training and validation: 80%
- Testing: 20%
- Random seed: 0
- Input resolution: 64 × 64

Dataset splitting is performed at the video-sequence level to prevent data leakage.

### CO3D

Based on the student index number (268237E), the first ten categories in the official CO3D download manifest were selected:

1. Apple
2. TV
3. Microwave
4. Parking meter
5. Baseball glove
6. Baseball bat
7. Hot dog
8. Frisbee
9. Pizza
10. Kite

The combined compressed download size of these categories is approximately 270.3 GiB, exceeding the available Colab storage capacity of approximately 109 GiB.

Dataset preparation has been initiated. A reduced dataset and sequential archive processing strategy are planned to address resource limitations.

CO3D training and evaluation are pending.

## 3. Experimental Configurations

Four experimental configurations are investigated.

| Experiment | Description |
|---|---|
| RGB | Training with normal RGB images |
| Blur | Training with Gaussian-blurred images |
| Blur + Grayscale | Training with blurred grayscale images |
| Curriculum | Fine-tuning the blur-trained model while gradually restoring visual information |

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Model | STEVE |
| Image resolution | 64 × 64 |
| Batch size | 4 |
| Data loader workers | 2 |
| RGB training epochs | 5 |
| Blur training epochs | 5 |
| Blur + grayscale training epochs | 5 |
| Curriculum fine-tuning epochs | 3 |
| Learning rate warmup steps | 500 |
| Random seed | 0 |
| Environment | Google Colab |

The number of training epochs was reduced due to computational resource constraints.

## 5. Evaluation Metrics

### Foreground Adjusted Rand Index (FG-ARI)

FG-ARI measures the agreement between predicted and ground-truth object segmentations while excluding background pixels.

### Mean Best Overlap (mBO)

Each ground-truth foreground mask is matched to the predicted segmentation mask with the highest Intersection over Union (IoU). The mean of these best overlaps is reported.

Both metrics are reported as percentages.

## 6. DAVIS Results

All four trained models were evaluated on the same held-out test split containing 202 video clips using clean RGB inputs.

| Experiment | Test Clips | FG-ARI (%) | mBO (%) |
|---|---:|---:|---:|
| RGB baseline | 202 | 9.161 | 14.976 |
| Blur | 202 | 1.465 | 8.480 |
| Blur + Grayscale | 202 | 3.699 | 7.442 |
| Curriculum | 202 | **9.640** | **15.156** |

### Results Comparison

![DAVIS experimental comparison](results/davis/comparison.png)

The curriculum-trained model achieves the highest FG-ARI and mBO scores among the four configurations.

Compared with the RGB baseline, curriculum learning achieves:

- An FG-ARI improvement of 0.479 percentage points (5.23% relative improvement).
- An mBO improvement of 0.180 percentage points (1.20% relative improvement).

Training exclusively with restricted visual inputs results in lower segmentation performance when evaluated on clean RGB images.

Although curriculum learning shows a modest improvement, the additional training epochs and single-seed evaluation prevent drawing definitive conclusions about the effectiveness of developmental constraints.

Evaluation using corresponding blurred and blurred grayscale test inputs remains pending.

### Results Comparison

![DAVIS experimental comparison](results/davis/comparison.png)

### Qualitative Results

Representative segmentation visualizations are generated for each experimental configuration.

- RGB baseline
- Blur
- Blur + grayscale
- Curriculum learning

## 7. Discussion

The RGB baseline performs better than models trained exclusively on restricted visual inputs when evaluated using clean RGB images.

The curriculum-trained model achieves slightly higher FG-ARI and mBO scores than the RGB baseline in the current experiment.

This suggests that gradually restoring visual information may help object-centric learning. However, the curriculum model receives additional training epochs compared with the baseline, and the experiments use a single random seed. Therefore, the improvement cannot be attributed exclusively to the developmental curriculum.

## 8. Reproducing the Experiments

### Repository Setup

    git clone -b phase3-developmental https://github.com/Rickfdalton/steve.git
    cd steve

### Dependencies

    pip install tensorboard "moviepy<2"

Install PyTorch and the remaining dependencies required by the original STEVE implementation.

### DAVIS Dataset Preparation

Download and extract the DAVIS 2017 unsupervised 480p train/validation dataset.

Generate the dataset splits:

    python phase3_splits.py --output splits/davis davis \
      --official_train /content/davis/trainval/DAVIS/ImageSets/2017/train.txt \
      --official_val /content/davis/trainval/DAVIS/ImageSets/2017/val.txt

### Training

    python train.py \
      --data_path "/content/davis/trainval/DAVIS/JPEGImages/480p/*" \
      --train_split_file splits/davis/train.txt \
      --val_split_file splits/davis/val.txt \
      --img_glob "*.jpg" \
      --image_size 64 \
      --batch_size 4 \
      --num_workers 2 \
      --diet rgb \
      --epochs 5 \
      --lr_warmup_steps 500 \
      --run_dir logs/phase3/full/davis/rgb \
      --skip_train_video

Repeat the command using the following visual diets and corresponding output directories:

- rgb
- blur
- blur_gray

For curriculum learning, use:

    python train.py \
      --data_path "/content/davis/trainval/DAVIS/JPEGImages/480p/*" \
      --train_split_file splits/davis/train.txt \
      --val_split_file splits/davis/val.txt \
      --img_glob "*.jpg" \
      --image_size 64 \
      --batch_size 4 \
      --num_workers 2 \
      --diet curriculum \
      --epochs 3 \
      --curriculum_epochs 3 \
      --init_weights logs/phase3/full/davis/blur/best_model.pt \
      --lr_warmup_steps 500 \
      --run_dir logs/phase3/full/davis/curriculum \
      --skip_train_video

### Evaluation

    python eval_fgari_video.py \
      --data_path "/content/davis/trainval/DAVIS/JPEGImages/480p/*" \
      --mask_root /content/davis/trainval/DAVIS/Annotations_unsupervised/480p \
      --split_file splits/davis/test.txt \
      --trained_model_paths logs/phase3/full/davis/rgb/best_model.pt \
      --image_size 64 \
      --batch_size 4 \
      --num_workers 2 \
      --diet rgb \
      --sample_indices 0 1 2 \
      --output_dir logs/phase3/full/davis/rgb/eval \
      --metrics_json logs/phase3/full/davis/rgb/eval/metrics.json

Replace the checkpoint and output paths to evaluate the remaining configurations.

Use the corresponding visual diet to evaluate models under their respective restricted input conditions.

## 9. Limitations

- Reduced training epochs due to computational resource limitations.
- Reduced image resolution of 64 × 64.
- Experiments conducted using a single random seed.
- Unequal total training duration between baseline and curriculum configurations.
- CO3D experiments remain pending due to dataset download and storage constraints.
- Evaluation under corresponding restricted visual diets remains pending.

Future-frame prediction is excluded according to the assignment exemption for MSc in Computer Science students.

## 10. Current Progress

- [x] Developmental visual diet implementation
- [x] Curriculum learning implementation
- [x] DAVIS dataset preparation
- [x] DAVIS training experiments
- [x] DAVIS clean RGB evaluation
- [x] Segmentation visualizations
- [x] Results comparison
- [x] CO3D category selection
- [ ] DAVIS restricted-input evaluation
- [ ] CO3D dataset preparation
- [ ] CO3D training and evaluation

