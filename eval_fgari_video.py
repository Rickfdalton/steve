import argparse
import numpy as np
from mbo import evaluate_mbo

import torch

from torch.utils.data import DataLoader

from steve import STEVE
from data import DavisVideoDatasetWithMasks
from ari import evaluate_ari


parser = argparse.ArgumentParser()

parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=24)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--image_size', type=int, default=128)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--ep_len', type=int, default=6)

parser.add_argument('--trained_model_paths', nargs='+', default=[
    'logs_for_seed_1/best_model_until_200000_steps.pt',
    'logs_for_seed_2/best_model_until_200000_steps.pt',
    'logs_for_seed_3/best_model_until_200000_steps.pt',
])
parser.add_argument('--data_path', default='eval_data/*')
parser.add_argument('--data_num_segs_per_frame', type=int, default=25)

parser.add_argument('--num_iterations', type=int, default=2)
parser.add_argument('--num_slots', type=int, default=15)
parser.add_argument('--cnn_hidden_size', type=int, default=64)
parser.add_argument('--slot_size', type=int, default=192)
parser.add_argument('--mlp_hidden_size', type=int, default=192)
parser.add_argument('--num_predictor_blocks', type=int, default=1)
parser.add_argument('--num_predictor_heads', type=int, default=4)
parser.add_argument('--predictor_dropout', type=int, default=0.0)

parser.add_argument('--vocab_size', type=int, default=4096)
parser.add_argument('--num_decoder_blocks', type=int, default=8)
parser.add_argument('--num_decoder_heads', type=int, default=4)
parser.add_argument('--d_model', type=int, default=192)
parser.add_argument('--dropout', type=int, default=0.1)
parser.add_argument('--mask_root', required=True)
parser.add_argument('--split_file', required=True)

args = parser.parse_args()

torch.manual_seed(args.seed)

eval_dataset = DavisVideoDatasetWithMasks(
    root=args.data_path,
    mask_root=args.mask_root,
    split_file=args.split_file,
    img_size=args.image_size,
    num_segs=args.data_num_segs_per_frame,
    ep_len=args.ep_len
)

eval_sampler = None

loader_kwargs = {
    'batch_size': args.batch_size,
    'shuffle': False,
    'num_workers': args.num_workers,
    'pin_memory': True,
    'drop_last': False,
}

eval_loader = DataLoader(eval_dataset, sampler=eval_sampler, **loader_kwargs)

models = []
for path in args.trained_model_paths:
    model = STEVE(args)
    state_dict = torch.load(path, map_location='cpu')
    model.load_state_dict(state_dict)
    model = model.cuda()
    models += [model]


with torch.no_grad():

    for model in models:
        model.eval()

    fgaris = [[] for _ in models]
    mbo_sums = np.zeros(len(models))
    mbo_counts = np.zeros(len(models), dtype=int)

    for batch, (video, true_masks) in enumerate(eval_loader):

        video = video.cuda()

        # Exclude ground-truth background for FG-ARI.
        gt_fg = true_masks.permute(
            0, 2, 1, 3, 4, 5
        )[:, 1:].flatten(start_dim=2)

        for m, model in enumerate(models):

            _, _, pred_masks = model.encode(video)

            pred_flat = pred_masks.permute(
                0, 2, 1, 3, 4, 5
            ).flatten(start_dim=2)

            # Original FG-ARI, evaluated per clip.
            for i in range(video.size(0)):

                # Skip clips with no foreground pixels.
                if gt_fg[i].sum().item() == 0:
                    continue

                score = evaluate_ari(
                    gt_fg[i:i+1],
                    pred_flat[i:i+1]
                )

                fgaris[m].append(100 * float(score))

            # Mean best overlap.
            iou_sum, count = evaluate_mbo(
                true_masks, pred_masks
            )

            mbo_sums[m] += iou_sum
            mbo_counts[m] += count

        if (batch + 1) % 20 == 0:
            print(f"Completed {batch + 1}/{len(eval_loader)} batches")

    fgari_scores = [
        np.mean(scores) if scores else np.nan
        for scores in fgaris
    ]

    mbo_scores = [
        100 * total / count if count else np.nan
        for total, count in zip(mbo_sums, mbo_counts)
    ]

    print("\n===== Evaluation Results =====")
    print("Clips:", len(eval_dataset))
    print(f"FG-ARI: {np.mean(fgari_scores):.3f}%")
    print(f"mBO:    {np.mean(mbo_scores):.3f}%")

import matplotlib.pyplot as plt

model = models[0]

sample_idx = 0

video, true_masks = eval_dataset[sample_idx]

with torch.no_grad():
    _, _, pred_masks = model.encode(
        video.unsqueeze(0).cuda()
    )

pred_masks = pred_masks[0].cpu()

fig, axes = plt.subplots(3, 6, figsize=(15, 8))

for t in range(6):

    # Original RGB image
    axes[0, t].imshow(
        video[t].permute(1, 2, 0).clamp(0, 1)
    )

    # Ground-truth segmentation
    axes[1, t].imshow(
        true_masks[t].argmax(dim=0).squeeze(),
        cmap="tab20",
        vmin=0,
        vmax=24
    )

    # Predicted segmentation
    axes[2, t].imshow(
        pred_masks[t].argmax(dim=0).squeeze(),
        cmap="tab20",
        vmin=0,
        vmax=24
    )

    axes[0, t].set_title(f"Frame {t + 1}")

    for row in range(3):
        axes[row, t].axis("off")

axes[0, 0].set_ylabel("RGB")
axes[1, 0].set_ylabel("Ground truth")
axes[2, 0].set_ylabel("Prediction")

plt.tight_layout()
plt.savefig("davis_segmentation.png", dpi=200)
plt.close()