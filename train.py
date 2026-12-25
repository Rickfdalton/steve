import math
import os
import argparse

import torch
import torchvision.utils as vutils

from torch.optim import Adam
from torch.nn import DataParallel as DP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from datetime import datetime

from steve import STEVE
from data import Co3dVideoDataset, GlobVideoDataset
from utils import cosine_anneal, linear_warmup
from visual_diet import add_diet_arguments, apply_diet, diet_parameters


def visualize(video, recon_dvae, recon_tf, attns, num_slots, N=8):
    B, T, C, H, W = video.size()

    frames = []
    for t in range(T):
        video_t = video[:N, t, None, :, :, :]
        recon_dvae_t = recon_dvae[:N, t, None, :, :, :]
        recon_tf_t = recon_tf[:N, t, None, :, :, :]
        attns_t = attns[:N, t, :, :, :, :]

        # tile
        tiles = torch.cat((video_t, recon_dvae_t, recon_tf_t, attns_t), dim=1).flatten(end_dim=1)

        # grid
        frame = vutils.make_grid(tiles, nrow=(num_slots + 3), pad_value=0.8)
        frames += [frame]

    frames = torch.stack(frames, dim=0).unsqueeze(0)

    return frames


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=24)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=128)
    parser.add_argument('--img_channels', type=int, default=3)
    parser.add_argument('--ep_len', type=int, default=3)

    parser.add_argument('--checkpoint_path', help='Resume a training checkpoint, including optimizer and epoch')
    parser.add_argument('--init_weights', help='Initialize a new run from best_model.pt')
    parser.add_argument('--dataset', choices=('glob', 'co3d'), default='glob')
    parser.add_argument('--data_path', default='data/*')
    parser.add_argument('--manifest', help='CO3D split manifest produced by phase3_splits.py')
    parser.add_argument('--img_glob', default='????????_image.png')
    parser.add_argument('--train_split_file', default=None)
    parser.add_argument('--val_split_file', default=None)
    parser.add_argument('--log_path', default='logs/')
    parser.add_argument('--run_dir', help='Exact output directory for a run')
    parser.add_argument('--max_clips', type=int, help='Pilot only: cap clips in each split')
    parser.add_argument('--skip_train_video', action='store_true')
    parser.add_argument('--device', default='cuda')
    add_diet_arguments(parser, training=True)

    parser.add_argument('--lr_dvae', type=float, default=3e-4)
    parser.add_argument('--lr_enc', type=float, default=1e-4)
    parser.add_argument('--lr_dec', type=float, default=3e-4)
    parser.add_argument('--lr_warmup_steps', type=int, default=30000)
    parser.add_argument('--lr_half_life', type=int, default=250000)
    parser.add_argument('--clip', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--steps', type=int, default=200000)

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

    parser.add_argument('--tau_start', type=float, default=1.0)
    parser.add_argument('--tau_final', type=float, default=0.1)
    parser.add_argument('--tau_steps', type=int, default=30000)

    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--use_dp', default=True, action='store_true')

    args = parser.parse_args()

    if args.ep_len < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error('--ep_len, --epochs and --batch_size must be positive')
    if args.max_clips is not None and args.max_clips < 1:
        parser.error('--max_clips must be positive')
    if args.init_weights and args.checkpoint_path:
        parser.error('Choose either --init_weights or --checkpoint_path')
    if args.diet == 'curriculum':
        if not (args.init_weights or args.checkpoint_path):
            parser.error('Curriculum needs a blur checkpoint via --init_weights, or a resume via --checkpoint_path')
        if args.curriculum_epochs is None or not 2 <= args.curriculum_epochs <= args.epochs:
            parser.error('--curriculum_epochs must be between 2 and --epochs')
    if args.dataset == 'co3d' and not args.manifest:
        parser.error('--dataset co3d requires --manifest')
    if args.diet != 'rgb' and args.img_channels != 3:
        parser.error('Visual diets require three-channel model inputs')
    try:
        diet_parameters(args.diet, args.blur_sigma, curriculum_epochs=args.curriculum_epochs)
    except ValueError as error:
        parser.error(str(error))

    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    if args.dataset == 'co3d':
        train_dataset = Co3dVideoDataset(args.data_path, args.manifest, 'train', args.image_size, args.ep_len)
        val_dataset = Co3dVideoDataset(args.data_path, args.manifest, 'val', args.image_size, args.ep_len)
    else:
        train_dataset = GlobVideoDataset(
            args.data_path, 'train', args.image_size, args.ep_len, args.img_glob, args.train_split_file
        )
        val_dataset = GlobVideoDataset(
            args.data_path, 'val', args.image_size, args.ep_len, args.img_glob, args.val_split_file
        )
    if not len(train_dataset) or not len(val_dataset):
        parser.error(f'Need complete clips in both splits (train={len(train_dataset)}, val={len(val_dataset)})')
    if args.max_clips is not None:
        train_dataset = Subset(train_dataset, range(min(len(train_dataset), args.max_clips)))
        val_dataset = Subset(val_dataset, range(min(len(val_dataset), args.max_clips)))

    loader_kwargs = {
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'pin_memory': device.type == 'cuda',
    }

    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=len(train_dataset) >= args.batch_size, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    train_epoch_size = len(train_loader)
    log_interval = max(1, train_epoch_size // 5)
    print(f'Train clips: {len(train_dataset)}, validation clips: {len(val_dataset)}, updates per epoch: {train_epoch_size}')

    run_config = {
        key: value for key, value in vars(args).items()
        if key not in {'checkpoint_path', 'init_weights', 'log_path', 'run_dir', 'epochs', 'device', 'num_workers'}
    }
    run_config['updates_per_epoch'] = train_epoch_size
    checkpoint_path = args.checkpoint_path
    if not checkpoint_path and not args.init_weights and not args.run_dir and args.diet == 'rgb':
        if os.path.isfile('checkpoint.pt.tar'):
            checkpoint_path = 'checkpoint.pt.tar'
    log_dir = args.run_dir or os.path.join(args.log_path, datetime.today().strftime('%Y%m%d-%H%M%S-%f'))
    output_checkpoint = os.path.join(log_dir, 'checkpoint.pt.tar')
    if args.run_dir and os.path.exists(log_dir):
        same_run = checkpoint_path and os.path.abspath(checkpoint_path) == os.path.abspath(output_checkpoint)
        if not same_run:
            parser.error('--run_dir already exists. Choose a new directory or resume its checkpoint')

    model = STEVE(args)

    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        saved_config = checkpoint.get('run_config')
        if saved_config is not None and saved_config != run_config:
            changed = [key for key in run_config if saved_config.get(key) != run_config[key]]
            parser.error(f'Resume settings differ from the checkpoint: {", ".join(changed)}')
        if args.diet == 'curriculum' and saved_config is None:
            parser.error('Resume a curriculum checkpoint or use --init_weights to start fine-tuning')
        start_epoch = checkpoint['epoch']
        best_val_loss = checkpoint['best_val_loss']
        best_epoch = checkpoint['best_epoch']
        model.load_state_dict(checkpoint['model'])
    else:
        checkpoint = None
        start_epoch = 0
        best_val_loss = math.inf
        best_epoch = 0
        if args.init_weights:
            model.load_state_dict(torch.load(args.init_weights, map_location='cpu'))

    if start_epoch >= args.epochs:
        parser.error('--epochs must exceed the completed epoch stored in the checkpoint')
    model = model.to(device)
    args.use_dp = args.use_dp and device.type == 'cuda' and device.index is None
    if args.use_dp:
        model = DP(model)

    optimizer = Adam([
        {'params': (x[1] for x in model.named_parameters() if 'dvae' in x[0]), 'lr': args.lr_dvae},
        {'params': (x[1] for x in model.named_parameters() if 'steve_encoder' in x[0]), 'lr': 0.0},
        {'params': (x[1] for x in model.named_parameters() if 'steve_decoder' in x[0]), 'lr': 0.0},
    ])

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
        if 'torch_rng' in checkpoint:
            torch.set_rng_state(checkpoint['torch_rng'])
        cuda_rng = checkpoint.get('cuda_rng')
        if device.type == 'cuda' and cuda_rng and len(cuda_rng) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_rng)

    writer = SummaryWriter(log_dir)
    writer.add_text('hparams', str(vars(args)))


    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_diet = diet_parameters(args.diet, args.blur_sigma, epoch, args.curriculum_epochs)
        val_diet = (0.0, 1.0) if args.diet == 'curriculum' else train_diet
        writer.add_scalar('TRAIN/blur_sigma', train_diet[0], epoch + 1)
        writer.add_scalar('TRAIN/saturation', train_diet[1], epoch + 1)
        print(f'Epoch {epoch + 1} input: sigma={train_diet[0]:.3f}, saturation={train_diet[1]:.3f}')

        for batch, video in enumerate(train_loader):
            global_step = epoch * train_epoch_size + batch

            tau = cosine_anneal(
                global_step,
                args.tau_start,
                args.tau_final,
                0,
                args.tau_steps)

            lr_warmup_factor_enc = linear_warmup(
                global_step,
                0.,
                1.0,
                0.,
                args.lr_warmup_steps)

            lr_warmup_factor_dec = linear_warmup(
                global_step,
                0.,
                1.0,
                0,
                args.lr_warmup_steps)

            lr_decay_factor = math.exp(global_step / args.lr_half_life * math.log(0.5))

            optimizer.param_groups[0]['lr'] = args.lr_dvae
            optimizer.param_groups[1]['lr'] = lr_decay_factor * lr_warmup_factor_enc * args.lr_enc
            optimizer.param_groups[2]['lr'] = lr_decay_factor * lr_warmup_factor_dec * args.lr_dec

            video = apply_diet(video.to(device), *train_diet)

            optimizer.zero_grad()

            (recon, cross_entropy, mse, attns) = model(video, tau, args.hard)

            if args.use_dp:
                mse = mse.mean()
                cross_entropy = cross_entropy.mean()

            loss = mse + cross_entropy

            loss.backward()
            clip_grad_norm_(model.parameters(), args.clip, 'inf')
            optimizer.step()

            with torch.no_grad():
                if batch % log_interval == 0:
                    print('Train Epoch: {:3} [{:5}/{:5}] \t Loss: {:F} \t MSE: {:F}'.format(
                          epoch+1, batch, train_epoch_size, loss.item(), mse.item()))

                    writer.add_scalar('TRAIN/loss', loss.item(), global_step)
                    writer.add_scalar('TRAIN/cross_entropy', cross_entropy.item(), global_step)
                    writer.add_scalar('TRAIN/mse', mse.item(), global_step)

                    writer.add_scalar('TRAIN/tau', tau, global_step)
                    writer.add_scalar('TRAIN/lr_dvae', optimizer.param_groups[0]['lr'], global_step)
                    writer.add_scalar('TRAIN/lr_enc', optimizer.param_groups[1]['lr'], global_step)
                    writer.add_scalar('TRAIN/lr_dec', optimizer.param_groups[2]['lr'], global_step)

        if not args.skip_train_video:
            with torch.no_grad():
                gen_video = (model.module if args.use_dp else model).reconstruct_autoregressive(video[:8])
                frames = visualize(video, recon, gen_video, attns, args.num_slots, N=8)
                writer.add_video('TRAIN_recons/epoch={:03}'.format(epoch+1), frames)

        with torch.no_grad():
            model.eval()

            val_cross_entropy = 0.
            val_mse = 0.
            val_tau = args.tau_final if args.diet == 'curriculum' else tau

            for video in val_loader:
                video = apply_diet(video.to(device), *val_diet)

                (recon, cross_entropy, mse, attns) = model(video, val_tau, args.hard)

                if args.use_dp:
                    mse = mse.mean()
                    cross_entropy = cross_entropy.mean()

                val_cross_entropy += cross_entropy.item() * len(video)
                val_mse += mse.item() * len(video)

            val_cross_entropy /= len(val_dataset)
            val_mse /= len(val_dataset)

            val_loss = val_mse + val_cross_entropy

            writer.add_scalar('VAL/loss', val_loss, epoch+1)
            writer.add_scalar('VAL/cross_entropy', val_cross_entropy, epoch + 1)
            writer.add_scalar('VAL/mse', val_mse, epoch+1)

            print('====> Epoch: {:3} \t Loss = {:F}'.format(epoch+1, val_loss))

            if train_diet == val_diet and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1

                torch.save(model.module.state_dict() if args.use_dp else model.state_dict(), os.path.join(log_dir, 'best_model.pt'))

                if global_step < args.steps:
                    torch.save(model.module.state_dict() if args.use_dp else model.state_dict(), os.path.join(log_dir, f'best_model_until_{args.steps}_steps.pt'))

                if 50 <= epoch and not args.skip_train_video:
                    gen_video = (model.module if args.use_dp else model).reconstruct_autoregressive(video[:8])
                    frames = visualize(video, recon, gen_video, attns, args.num_slots, N=8)
                    writer.add_video('VAL_recons/epoch={:03}'.format(epoch + 1), frames)

            if best_epoch:
                writer.add_scalar('VAL/best_loss', best_val_loss, epoch+1)

            checkpoint = {
                'epoch': epoch + 1,
                'best_val_loss': best_val_loss,
                'best_epoch': best_epoch,
                'model': model.module.state_dict() if args.use_dp else model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'run_config': run_config,
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
            }

            torch.save(checkpoint, output_checkpoint + '.tmp')
            os.replace(output_checkpoint + '.tmp', output_checkpoint)

            if best_epoch:
                print('====> Best Loss = {:F} @ Epoch {}'.format(best_val_loss, best_epoch))

    writer.close()


if __name__ == '__main__':
    main()
