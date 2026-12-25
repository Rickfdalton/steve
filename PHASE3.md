# Phase 3 · STEVE with developmental constraints

Phase 3 covers the clean CO3D baseline (Task 2.b) and the developmental experiments on DAVIS and CO3D (Task 3). All runs use 64 × 64 input and the original STEVE reconstruction objective. Ground-truth masks are read during evaluation.

| Task | Run | Training input | Held-out test input |
| --- | --- | --- | --- |
| 2.a / 2.b | `rgb` | Clean color | Clean color |
| 3.a | `blur` | Blurred color | Blurred color at the same sigma |
| 3.b | `blur_gray` | Blurred grayscale | Blurred grayscale at the same sigma |
| 3.c | `curriculum` | Start from the corresponding 3.a model and gradually sharpen and restore color | Clean color |

The default Gaussian sigma is 2 pixels at 64 × 64. The filter uses a radius of three sigma rounded up, reflection padding, and the same parameters across every frame. Grayscale has three identical channels. Task 3.c starts at the configured sigma and zero saturation, since 3.a already trained with color. Over the configured number of epochs, sigma and grayscale blending decrease linearly, reaching clean color at the final curriculum epoch. Fine-tuning starts a fresh optimizer. Checkpoint selection for the curriculum uses clean validation and starts when the training input has reached clean color. The model reconstructs the same input representation it receives during training.

## Set up Colab and datasets

Open [phase3_colab.ipynb](phase3_colab.ipynb) in Colab for the same workflow as runnable cells. The Bash commands below are also available for a terminal session.

After the branch is published, use a GPU runtime and clone it into a separate folder. Record the output of `git rev-parse HEAD` with the runs.

```bash
git clone --branch phase3-developmental https://github.com/Rickfdalton/steve.git /content/steve-phase3
cd /content/steve-phase3
git rev-parse HEAD
nvidia-smi
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.cuda.is_available()'
python -m pip install tensorboard matplotlib scipy pillow
```

Mount your personal Drive in Colab if using the output location below. Stage DAVIS 2017 Unsupervised 480p train/validation with its RGB images, indexed masks, and official list files. For CO3Dv2, stage the ten assigned categories with their `frame_annotations.jgz`, images, and foreground masks. The [official CO3D tooling](https://github.com/facebookresearch/co3d#dataset-format) documents the archive format. The loader orders each sequence by the annotated frame number, builds non-overlapping complete clips, and thresholds foreground masks at 128 after nearest-neighbor resize.

Create `co3d-category-order.txt` with one exact CO3D directory name per line in the assignment’s category order. Keep the list with the run metadata. The split tool takes entries 1–10 for an odd index and 11–20 for an even index.

```bash
cd /content/steve-phase3
DAVIS=/content/davis/trainval/DAVIS
CO3D=/content/co3d
OUT=/content/drive/MyDrive/steve-phase3
PARITY=odd  # Set to your index parity before running.
mkdir -p "$OUT/splits"

python phase3_splits.py --output "$OUT/splits/davis" --seed 0 davis \
  --official_train "$DAVIS/ImageSets/2017/train.txt" \
  --official_val "$DAVIS/ImageSets/2017/val.txt"

python phase3_splits.py --output "$OUT/splits/co3d.json" --seed 0 co3d \
  --root "$CO3D" --category_order "$OUT/splits/co3d-category-order.txt" \
  --index_parity "$PARITY"
```

DAVIS pools the official train/validation lists, draws an 80% development pool and holds out 20% for testing. CO3D draws 100 instances at random per category, uses the first 80 as the development pool and holds out the remaining 20. By default, 10% of each development pool is reserved for checkpoint validation. If the training budget is limited, regenerate the manifests with `--train_limit` before the dataset name. This limits training sequences per CO3D category or across DAVIS and keeps the selected validation and test sequences fixed. Archive the exact manifests and split options. The submitted Phase 2 DAVIS scores used a different split, so use the fresh `davis/rgb` run for Phase 3 comparisons.

## Run the experiments

Use the variables above in the same shell, or repeat their definitions in your Colab Bash cell. Define the function below. For each dataset, it trains the three initial models, fine-tunes from the best `blur` weights, and evaluates the four conditions on their assigned test inputs.

```bash
set -euo pipefail

run_dataset() {
  local dataset="$1"
  local root="$2"
  local epochs="$3"
  local finetune_epochs="$4"
  shift 4
  local run="$root/$dataset"
  local -a extra=("$@") train_data eval_data
  local -a common=(--image_size 64 --seed 0 --batch_size 4 --num_workers 2 --blur_sigma 2)
  if [[ "$dataset" == davis ]]; then
    train_data=(--data_path "$DAVIS/JPEGImages/480p/*" --img_glob '*.jpg'
      --train_split_file "$OUT/splits/davis/train.txt" --val_split_file "$OUT/splits/davis/val.txt")
    eval_data=(--data_path "$DAVIS/JPEGImages/480p/*" --mask_root "$DAVIS/Annotations_unsupervised/480p"
      --split_file "$OUT/splits/davis/test.txt")
  else
    train_data=(--dataset co3d --data_path "$CO3D" --manifest "$OUT/splits/co3d.json")
    eval_data=("${train_data[@]}")
  fi

  local diet test_diet
  for diet in rgb blur blur_gray; do
    python train.py "${common[@]}" "${train_data[@]}" "${extra[@]}" \
      --ep_len 3 --lr_warmup_steps 500 --skip_train_video \
      --epochs "$epochs" --diet "$diet" --run_dir "$run/$diet"
  done
  python train.py "${common[@]}" "${train_data[@]}" "${extra[@]}" \
    --ep_len 3 --lr_warmup_steps 500 --skip_train_video \
    --epochs "$finetune_epochs" --curriculum_epochs "$finetune_epochs" --diet curriculum \
    --init_weights "$run/blur/best_model.pt" --run_dir "$run/curriculum"

  for diet in rgb blur blur_gray curriculum; do
    test_diet="$diet"
    [[ "$diet" != curriculum ]] || test_diet=rgb
    python eval_fgari_video.py "${common[@]}" "${eval_data[@]}" "${extra[@]}" \
      --ep_len 6 --diet "$test_diet" --sample_indices 0 1 2 \
      --trained_model_paths "$run/$diet/best_model.pt" \
      --output_dir "$run/$diet/eval" --metrics_json "$run/$diet/eval/metrics.json"
  done
}
```

Run a short pilot before making the full run. It uses at most eight clips per split and two fine-tuning epochs, which exercises the transition to clean input. Pilot outputs are for pipeline validation.

```bash
run_dataset davis "$OUT/pilot" 1 2 --max_clips 8
run_dataset co3d "$OUT/pilot" 1 2 --max_clips 8
```

Choose the full budget from pilot throughput and the printed number of training updates per epoch. Here are example commands with a short starting budget. Run each condition with the same training split and initial training budget within a dataset.

```bash
run_dataset davis "$OUT/full" 5 3
run_dataset co3d "$OUT/full" 5 3
```

To resume an interrupted run, rerun that run’s `train.py` command with the same `--run_dir` and settings, and add `--checkpoint_path "$run_dir/checkpoint.pt.tar"`. For a curriculum resume, remove `--init_weights` and keep `--curriculum_epochs` at the original value. The checkpoint restores the optimizer, training epoch and RNG state. Each checkpoint records the number of optimizer updates per epoch and the training configuration. The effective number of updates in a curriculum run includes its source checkpoint's pretraining.

## Results

Phase 3 results are pending the Colab runs. For each row in the experiment matrix on each dataset, report the FG-ARI and mBO percentages from the held-out evaluation JSON and show a few matched segmentation panels. Record the GPU, commit, split seed, training seed, clip counts, checkpoint epoch and actual optimizer updates. Ground-truth foreground-only ARI can be high when one slot absorbs a CO3D object's pixels. mBO and the panels also show how closely that slot overlaps the object.
