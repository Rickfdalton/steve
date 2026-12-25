import os
import glob
import json
import torch
import numpy as np

from pathlib import Path
from PIL import Image, ImageFile
from torchvision import transforms
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_video(paths, image_size):
    frames = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((image_size, image_size))
            frames.append(transforms.functional.to_tensor(rgb))
    return torch.stack(frames)


class GlobVideoDataset(Dataset):
    def __init__(self, root, phase, img_size, ep_len=3,
                 img_glob='*.png', split_file=None):

        self.root = root
        self.img_size = img_size
        self.total_dirs = sorted(glob.glob(root))
        self.ep_len = ep_len

        # Support official dataset splits (DAVIS)
        if split_file is not None:
            with open(split_file, 'r') as f:
                sequences = [
                    line.strip() for line in f if line.strip()
                ]

            directories = {
                os.path.basename(os.path.normpath(d)): d
                for d in self.total_dirs
            }

            self.total_dirs = [
                directories[name] for name in sequences
            ]

        # Original STEVE splitting logic
        elif phase == 'train':
            self.total_dirs = self.total_dirs[
                :int(len(self.total_dirs) * 0.7)
            ]
        elif phase == 'val':
            self.total_dirs = self.total_dirs[
                int(len(self.total_dirs) * 0.7):
                int(len(self.total_dirs) * 0.85)
            ]
        elif phase == 'test':
            self.total_dirs = self.total_dirs[
                int(len(self.total_dirs) * 0.85):
            ]

        # Chunk into episodes
        self.episodes = []

        for directory in self.total_dirs:
            frame_buffer = []

            image_paths = sorted(
                glob.glob(os.path.join(directory, img_glob))
            )

            for path in image_paths:
                frame_buffer.append(path)

                if len(frame_buffer) == self.ep_len:
                    self.episodes.append(frame_buffer)
                    frame_buffer = []

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        return load_video(self.episodes[idx], self.img_size)



class DavisVideoDatasetWithMasks(GlobVideoDataset):

    def __init__(self, root, mask_root, split_file,
                 img_size=64, num_segs=25, ep_len=6):

        super().__init__(
            root=root,
            phase='val',
            img_size=img_size,
            ep_len=ep_len,
            img_glob='*.jpg',
            split_file=split_file
        )

        self.mask_root = Path(mask_root)
        self.num_segs = num_segs

    def __getitem__(self, idx):

        # Reuse existing RGB loading and resizing
        video = super().__getitem__(idx)

        masks = []

        for image_path in self.episodes[idx]:

            p = Path(image_path)

            mask_path = (
                self.mask_root / p.parent.name / f"{p.stem}.png"
            )

            with Image.open(mask_path) as mask:
                mask = mask.resize(
                    (self.img_size, self.img_size),
                    Image.Resampling.NEAREST
                )

                labels = torch.from_numpy(
                    np.array(mask, dtype=np.int64)
                )

            # Check that all object IDs are supported.
            # 255 represents ignored pixels.
            if ((labels >= self.num_segs) & (labels != 255)).any():
                raise ValueError(f"Unsupported object ID: {mask_path}")

            # Convert object IDs into separate binary masks
            object_ids = torch.arange(self.num_segs)[:, None, None]

            frame_masks = (labels == object_ids).float()
            frame_masks = frame_masks.unsqueeze(1)

            masks.append(frame_masks)

        masks = torch.stack(masks, dim=0)

        return video, masks


class Co3dVideoDataset(Dataset):
    def __init__(self, root, manifest_path, split, img_size, ep_len, with_masks=False):
        self.root = Path(root)
        self.img_size = img_size
        self.with_masks = with_masks
        with open(manifest_path, encoding="utf-8") as manifest:
            splits = json.load(manifest)["splits"]

        seen = set()
        for entries in splits.values():
            for entry in entries:
                name = entry["sequence"]
                if name in seen:
                    raise ValueError(f"Duplicate CO3D sequence in manifest: {name}")
                seen.add(name)

        self.episodes = []
        for sequence in splits[split]:
            frames = sequence["frames"]
            for start in range(0, len(frames) - ep_len + 1, ep_len):
                clip = frames[start:start + ep_len]
                self.episodes.append(clip)

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        images, mask_paths = zip(*self.episodes[idx])
        video = load_video((self.root / path for path in images), self.img_size)
        if not self.with_masks:
            return video

        masks = []
        for image_path, mask_path in zip(images, mask_paths):
            if mask_path is None:
                raise ValueError(f"No CO3D foreground mask for {image_path}")
            with Image.open(self.root / mask_path) as mask:
                mask = mask.convert("L").resize(
                    (self.img_size, self.img_size), Image.Resampling.NEAREST
                )
                foreground = torch.from_numpy(np.array(mask) >= 128)
            masks.append(torch.stack((~foreground, foreground)).unsqueeze(1))
        return video, torch.stack(masks).float()
