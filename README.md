# Object-Centric Learning with Developmental Constraints

## Phase 1 – STEVE

This project reproduces STEVE (Slot Transformer for Videos) for unsupervised object-centric learning using the MOVi-A dataset with an input resolution of 64 × 64.

## Original Implementation

- Paper: [Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos](https://openreview.net/pdf?id=eYfIM88MTUE)
- Original repository: https://github.com/singhgautam/steve

## Repository Structure

- `master` – Dataset preparation and model training.
- `evaluate` – Dataset preparation with segmentation masks and FG-ARI evaluation.

## Dataset

MOVi-A was used for training and evaluation. The original 128 × 128 video frames were resized to 64 × 64 using the existing STEVE dataset loader.

20 training shards and one validation shard were downloaded. The official validation shard was used for independent FG-ARI evaluation.

## Training Configuration

| Parameter | Value |
|---|---|
| Model | STEVE |
| Dataset | MOVi-A |
| Input resolution | 64 × 64 |
| GPU | NVIDIA Tesla T4 |
| Batch size | 4 |
| Epochs | 10 |
| Training clip length | 3 |
| Learning rate warmup steps | 500 |
| Training iterations per epoch | 530 |
| Evaluation videos | 16 |
| Random seed | 0 |

The dataset size and training iterations were reduced due to computational resource limitations.

## Modifications

The original model architecture, training procedure and evaluation algorithm were retained.

The dataset download scripts were modified to support locally downloaded TFRecord files due to Google Cloud Storage authentication issues.

## Reproduction

The dataset preparation, training and evaluation steps are available in the following Google Colab notebook.

**Google Colab:** [https://colab.research.google.com/drive/1eRRjbW2upjheOgECACkdp5dDdOzyGZXj?usp=sharing]

### Training

Using the `master` branch:

```bash
python train.py \
    --data_path "data/*" \
    --image_size 64 \
    --batch_size 4 \
    --epochs 10 \
    --lr_warmup_steps 500 \
    --num_workers 2 \
    --log_path logs/phase1/
```

### Evaluation

Use `eval_fgari_video.py` from the `evaluate` branch with the trained model checkpoint and the prepared evaluation dataset.

## Results

All experiments were evaluated on 16 unseen MOVi-A videos from the official validation split using the original STEVE video-level FG-ARI implementation.

| Experiment | Training Videos | Evaluated Epoch | FG-ARI (%) |
|---|---:|---:|---:|
| Initial smoke test | 13 | 1 | 3.407 |
| Larger experiment (best validation checkpoint) | 265 | 1 | 0.652 |
| Larger experiment (final checkpoint) | 265 | 10 | 0.215 |

The original STEVE training and evaluation pipeline was successfully executed with 64 × 64 inputs.

Although the reconstruction error decreased during training, the object segmentation performance remained low. The reduced dataset size and limited training iterations may have contributed to this performance.

Further training and investigation are required to improve segmentation accuracy.

## References

Singh, G., Wu, Y. F., and Ahn, S. (2022). Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos. Advances in Neural Information Processing Systems, 35.