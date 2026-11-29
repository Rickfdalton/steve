
import os
import argparse

import tensorflow as tf
import tensorflow_datasets as tfds
import torchvision.utils as vutils

from torchvision import transforms


parser = argparse.ArgumentParser()

parser.add_argument('--out_path', default='data/')
parser.add_argument('--level', default='e')
parser.add_argument('--split', default='train')
parser.add_argument('--version', default='1.0.0')
parser.add_argument('--image_size', type=int, default=128)

# Added: support locally downloaded TFRecord files
parser.add_argument('--local_file', nargs='+', default=None)

args = parser.parse_args()


def read_local_videos(path):
    dataset = tf.data.TFRecordDataset(path)

    for record in dataset:
        example = tf.train.Example.FromString(record.numpy())
        frames = example.features.feature['video'].bytes_list.value

        video = tf.stack([
            tf.io.decode_image(frame, channels=3)
            for frame in frames
        ]).numpy()

        yield {'video': video}


# Select local or original cloud dataset source
if args.local_file is not None:
    train_iter = read_local_videos(args.local_file)
else:
    ds, ds_info = tfds.load(
        f"movi_{args.level}/{args.image_size}x{args.image_size}:{args.version}",
        data_dir="gs://kubric-public/tfds",
        with_info=True
    )

    train_iter = iter(tfds.as_numpy(ds[args.split]))


# Original authors' frame extraction and saving logic
to_tensor = transforms.ToTensor()

b = 0
for record in train_iter:
    video = record['video']
    T, *_ = video.shape

    # setup dirs
    path_vid = os.path.join(args.out_path, f"{b:08}")
    os.makedirs(path_vid, exist_ok=True)

    for t in range(T):
        img = video[t]
        img = to_tensor(img)
        vutils.save_image(
            img,
            os.path.join(path_vid, f"{t:08}_image.png")
        )

    b += 1

print(f"Completed: {b} videos extracted.")
