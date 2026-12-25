"""Build deterministic, sequence-level splits for the assignment."""

import argparse
import gzip
import json
import random
from pathlib import Path


def read_names(path):
    names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"Expected a nonempty list of distinct names in {path}")
    return names


def split_sequences(names, rng, validation_fraction, instances=None, train_limit=None):
    names = sorted(names)
    if instances is not None:
        if len(names) < instances:
            raise ValueError(f"Requested {instances} instances, found {len(names)}")
        names = rng.sample(names, instances)
    else:
        rng.shuffle(names)

    train_pool_size = len(names) * 4 // 5
    val_size = max(1, round(train_pool_size * validation_fraction))
    if val_size >= train_pool_size or train_pool_size >= len(names):
        raise ValueError("Need nonempty train, validation and test splits")

    train_end = train_pool_size - val_size
    return {
        "train": names[:min(train_end, train_limit)] if train_limit else names[:train_end],
        "val": names[train_end:train_pool_size],
        "test": names[train_pool_size:],
    }


def co3d_frames(root, category):
    annotations = root / category / "frame_annotations.jgz"
    with gzip.open(annotations, "rt", encoding="utf-8") as handle:
        frames = json.load(handle)

    sequences = {}
    for frame in frames:
        image = frame["image"]["path"]
        mask = (frame.get("mask") or {}).get("path")
        frame_number = frame["frame_number"]
        sequences.setdefault(frame["sequence_name"], []).append((frame_number, image, mask))

    return {
        name: [(image, mask) for _, image, mask in sorted(frames, key=lambda frame: frame[0])]
        for name, frames in sequences.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation_fraction", type=float, default=0.1)
    parser.add_argument("--train_limit", type=int, help="Maximum training sequences per category for CO3D, or total for DAVIS")
    datasets = parser.add_subparsers(dest="dataset", required=True)
    davis = datasets.add_parser("davis")
    davis.add_argument("--official_train", type=Path, required=True)
    davis.add_argument("--official_val", type=Path, required=True)
    co3d = datasets.add_parser("co3d")
    co3d.add_argument("--root", type=Path, required=True)
    co3d.add_argument("--category_order", type=Path, required=True)
    co3d.add_argument("--index_parity", choices=("odd", "even"), required=True)
    co3d.add_argument("--instances_per_category", type=int, default=100)
    args = parser.parse_args()

    if not 0 < args.validation_fraction < 1:
        parser.error("--validation_fraction must be between 0 and 1")
    if args.train_limit is not None and args.train_limit < 1:
        parser.error("--train_limit must be positive")
    rng = random.Random(args.seed)

    if args.dataset == "davis":
        train = read_names(args.official_train)
        val = read_names(args.official_val)
        if set(train) & set(val):
            parser.error("The DAVIS source lists overlap")
        splits = split_sequences(train + val, rng, args.validation_fraction, train_limit=args.train_limit)
        args.output.mkdir(parents=True, exist_ok=True)
        for split, names in splits.items():
            (args.output / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    else:
        order = read_names(args.category_order)
        if len(order) < 20 or args.instances_per_category < 3:
            parser.error("Supply at least 20 ordered categories and request at least 3 instances")
        offset = 0 if args.index_parity == "odd" else 10
        categories = order[offset:offset + 10]
        splits = {"train": [], "val": [], "test": []}
        for category in categories:
            sequences = co3d_frames(args.root, category)
            names_by_split = split_sequences(
                sequences, rng, args.validation_fraction, args.instances_per_category, args.train_limit
            )
            for split, names in names_by_split.items():
                for name in names:
                    splits[split].append({
                        "sequence": f"{category}/{name}",
                        "frames": sequences[name],
                    })
        manifest = {"seed": args.seed, "categories": categories, "splits": splits}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for split, sequences in splits.items():
        print(f"{split}: {len(sequences)} sequences")


if __name__ == "__main__":
    main()
