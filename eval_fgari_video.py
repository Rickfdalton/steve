import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader, Subset

from ari import evaluate_ari
from data import Co3dVideoDataset, DavisVideoDatasetWithMasks
from mbo import evaluate_mbo
from steve import STEVE
from visual_diet import add_diet_arguments, apply_diet, diet_parameters


def save_panel(path, video, truth, prediction):
    import matplotlib.pyplot as plt

    frames = len(video)
    fig, axes = plt.subplots(3, frames, squeeze=False, figsize=(2.5 * frames, 7))
    for t in range(frames):
        axes[0, t].imshow(video[t].permute(1, 2, 0).clamp(0, 1))
        axes[1, t].imshow(truth[t].argmax(dim=0)[0], cmap='tab20', vmin=0, vmax=24)
        axes[2, t].imshow(prediction[t].argmax(dim=0)[0], cmap='tab20', vmin=0, vmax=24)
        axes[0, t].set_title(f'Frame {t + 1}')
        for row in axes:
            row[t].set_xticks([])
            row[t].set_yticks([])
    for row, label in zip(axes, ('Model input', 'Ground truth', 'Prediction')):
        row[0].set_ylabel(label)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.no_grad()
def evaluate(model, loader, device, diet, sample_indices, figure_path):
    fgaris = []
    iou_sum = 0.0
    mask_count = 0
    clip_offset = 0

    for batch, (video, truth) in enumerate(loader, start=1):
        video = apply_diet(video.to(device), *diet)
        _, _, prediction = model.encode(video)

        true_fg = truth.transpose(1, 2)[:, 1:].flatten(start_dim=2)
        pred_flat = prediction.transpose(1, 2).flatten(start_dim=2).cpu()
        for gt, pred in zip(true_fg, pred_flat):
            if gt.any():
                fgaris.append(float(evaluate_ari(gt.unsqueeze(0), pred.unsqueeze(0))))

        total, count = evaluate_mbo(truth, prediction)
        iou_sum += total
        mask_count += count

        for clip_index in sample_indices:
            index = clip_index - clip_offset
            if 0 <= index < len(video):
                save_panel(figure_path(clip_index), video[index].cpu(), truth[index], prediction[index].cpu())

        clip_offset += len(video)
        if batch % 20 == 0:
            print(f'Completed {batch}/{len(loader)} batches')

    return {
        'clips': clip_offset,
        'fgari_clips': len(fgaris),
        'mbo_masks': mask_count,
        'fgari_percent': 100 * mean(fgaris) if fgaris else None,
        'mbo_percent': 100 * iou_sum / mask_count if mask_count else None,
    }


def main():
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
    parser.add_argument('--mask_root')
    parser.add_argument('--split_file')


    parser.add_argument('--dataset', choices=('davis', 'co3d'), default='davis')
    parser.add_argument('--manifest', help='CO3D split manifest produced by phase3_splits.py')
    parser.add_argument('--co3d_split', choices=('val', 'test'), default='test')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--sample_indices', nargs='*', type=int, default=[0])
    parser.add_argument('--output_dir', type=Path, default=Path('.'))
    parser.add_argument('--metrics_json', type=Path)
    parser.add_argument('--max_clips', type=int, help='Pilot only: cap the number of evaluation clips')
    add_diet_arguments(parser)
    args = parser.parse_args()

    if args.ep_len < 1 or args.batch_size < 1:
        parser.error('--ep_len and --batch_size must be positive')
    if args.max_clips is not None and args.max_clips < 1:
        parser.error('--max_clips must be positive')
    if args.diet != 'rgb' and args.img_channels != 3:
        parser.error('Visual diets require three-channel model inputs')
    try:
        diet = diet_parameters(args.diet, args.blur_sigma)
    except ValueError as error:
        parser.error(str(error))
    if args.dataset == 'co3d':
        if not args.manifest:
            parser.error('--dataset co3d requires --manifest')
        dataset = Co3dVideoDataset(
            args.data_path, args.manifest, args.co3d_split, args.image_size, args.ep_len, with_masks=True
        )
    else:
        if not args.mask_root or not args.split_file:
            parser.error('DAVIS requires --mask_root and --split_file')
        dataset = DavisVideoDatasetWithMasks(
            args.data_path, args.mask_root, args.split_file, args.image_size, args.data_num_segs_per_frame, args.ep_len
        )
    if not len(dataset):
        parser.error('No complete clips in the evaluation split')
    if args.max_clips is not None:
        dataset = Subset(dataset, range(min(len(dataset), args.max_clips)))
    if any(index < 0 or index >= len(dataset) for index in args.sample_indices):
        parser.error(f'Sample indices must be between 0 and {len(dataset) - 1}')

    device = torch.device(args.device)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == 'cuda'
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for model_index, path in enumerate(args.trained_model_paths, start=1):
        model = STEVE(args)
        checkpoint = torch.load(path, map_location='cpu')
        model.load_state_dict(checkpoint.get('model', checkpoint))
        del checkpoint
        model.to(device).eval()
        torch.manual_seed(args.seed)

        def figure_path(clip_index):
            name = f'{args.dataset}_segmentation'
            if len(args.trained_model_paths) > 1:
                name += f'_model{model_index}'
            if len(args.sample_indices) > 1 or clip_index != 0:
                name += f'_clip{clip_index}'
            return args.output_dir / f'{name}.png'

        result = evaluate(model, loader, device, diet, sorted(set(args.sample_indices)), figure_path)
        result['checkpoint'] = path
        results.append(result)
        print(json.dumps(result, indent=2))
        del model

    if len(results) > 1:
        for label, key in (('FG-ARI', 'fgari_percent'), ('mBO', 'mbo_percent')):
            scores = [result[key] for result in results if result[key] is not None]
            if scores:
                print(f'Mean {label}: {mean(scores):.3f}%')

    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps({
            'dataset': args.dataset,
            'data_path': args.data_path,
            'split': args.split_file if args.dataset == 'davis' else args.co3d_split,
            'manifest': args.manifest,
            'seed': args.seed,
            'clip_length': args.ep_len,
            'image_size': args.image_size,
            'diet': args.diet,
            'blur_sigma': diet[0],
            'results': results,
        }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
