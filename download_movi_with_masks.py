
import os
import torch
import argparse

import tensorflow as tf
import tensorflow_datasets as tfds
import torchvision.utils as vutils

from torchvision import transforms


parser = argparse.ArgumentParser()

parser.add_argument('--out_path', default='eval_data/')
parser.add_argument('--level', default='e')
parser.add_argument('--split', default='validation')
parser.add_argument('--version', default='1.0.0')
parser.add_argument('--image_size', type=int, default=128)
parser.add_argument('--max_num_objs', type=int, default=25)

# Added: local TFRecord support
parser.add_argument('--local_file', default=None)

args = parser.parse_args()


def read_local_videos(path):
    dataset = tf.data.TFRecordDataset([path])

    for record in dataset:
        example = tf.train.Example.FromString(record.numpy())
        features = example.features.feature

        video = tf.stack([
            tf.io.decode_image(frame, channels=3)
            for frame in features['video'].bytes_list.value
        ]).numpy()

        masks = tf.stack([
            tf.io.decode_image(mask, channels=1)
            for mask in features['segmentations'].bytes_list.value
        ]).numpy()

        yield {
            'video': video,
            'segmentations': masks
        }


if args.local_file is not None:
    train_iter = read_local_videos(args.local_file)
else:
    ds, ds_info = tfds.load(
        f"movi_{args.level}/{args.image_size}x{args.image_size}:{args.version}",
        data_dir="gs://kubric-public/tfds",
        with_info=True
    )

    train_iter = iter(tfds.as_numpy(ds[args.split]))


# Original authors' extraction logic
to_tensor = transforms.ToTensor()

b = 0
for record in train_iter:
    video = record['video']
    masks = record['segmentations']
    T, *_ = video.shape

    path_vid = os.path.join(args.out_path, f"{b:08}")
    os.makedirs(path_vid, exist_ok=True)

    for t in range(T):
        img = video[t]
        img = to_tensor(img)

        vutils.save_image(
            img,
            os.path.join(path_vid, f"{t:08}_image.png")
        )

        for n in range(args.max_num_objs):
            mask = (masks[t] == n).astype(float)
            mask = torch.Tensor(mask).permute(2, 0, 1)

            vutils.save_image(
                mask,
                os.path.join(path_vid, f'{t:08}_mask_{n:02}.png')
            )

    b += 1

print(f"Completed: {b} evaluation videos extracted.")
