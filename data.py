import os
import glob
import torch

from PIL import Image, ImageFile
from torchvision import transforms
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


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

        self.transform = transforms.ToTensor()

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        video = []

        for img_loc in self.episodes[idx]:
            image = Image.open(img_loc).convert("RGB")
            image = image.resize(
                (self.img_size, self.img_size)
            )

            tensor_image = self.transform(image)
            video.append(tensor_image)

        return torch.stack(video, dim=0)
