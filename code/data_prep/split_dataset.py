
import os
import random
import argparse


def main(images_dir, output_dir, n_test, seed, extensions):
    # 1. Collect all image filenames (filter by extension to avoid picking up masks/other files)
    all_files = sorted([
        f for f in os.listdir(images_dir)
        if f.lower().endswith(extensions)
    ])

    total = len(all_files)
    print(f"Found {total} images in {images_dir}")

    if n_test >= total:
        raise ValueError(f"n_test ({n_test}) must be smaller than total images ({total})")

    # 2. Shuffle with a fixed seed for reproducibility
    random.seed(seed)
    shuffled = all_files.copy()
    random.shuffle(shuffled)

    # 3. Split
    test_files = sorted(shuffled[:n_test])
    train_files = sorted(shuffled[n_test:])

    print(f"Train: {len(train_files)} images | Test: {len(test_files)} images")

    # 4. Save to .txt files (one filename per line)
    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train_list.txt")
    test_path = os.path.join(output_dir, "test_list.txt")

    with open(train_path, "w") as f:
        f.write("\n".join(train_files))

    with open(test_path, "w") as f:
        f.write("\n".join(test_files))

    print(f"Saved: {train_path}")
    print(f"Saved: {test_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", type=str, required=True,
                         help="Folder containing the 158 images")
    parser.add_argument("--output_dir", type=str, default="data/splits",
                         help="Where to save train_list.txt / test_list.txt")
    parser.add_argument("--n_test", type=int, default=58,
                         help="Number of images to reserve for testing")
    parser.add_argument("--seed", type=int, default=42,
                         help="Random seed for reproducibility")
    parser.add_argument("--extensions", type=str, nargs="+", default=(".png", ".jpg", ".nii", ".nii.gz"),
                         help="Valid image file extensions")
    args = parser.parse_args()

    main(args.images_dir, args.output_dir, args.n_test, args.seed, tuple(args.extensions))