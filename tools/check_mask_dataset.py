"""Check YOLO-format mask dataset structure and label ranges."""

from __future__ import annotations

from collections import Counter
from pathlib import Path


def main() -> None:
    root = Path("datasets/mask_yolo")
    for split in ["train", "val"]:
        images = sorted((root / "images" / split).glob("*"))
        labels = sorted((root / "labels" / split).glob("*.txt"))
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        print(f"{split}: images={len(images)}, labels={len(labels)}")
        print(f"  images_without_labels={len(image_stems - label_stems)}")
        print(f"  labels_without_images={len(label_stems - image_stems)}")

    counts: Counter[int] = Counter()
    min_coord = 1.0
    max_coord = 0.0
    empty_files = 0
    bad_labels: list[tuple[str, str, str]] = []

    for label_path in (root / "labels").glob("*/*.txt"):
        lines = [line.strip() for line in label_path.read_text().splitlines() if line.strip()]
        if not lines:
            empty_files += 1
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                bad_labels.append((str(label_path), line, "wrong_field_count"))
                continue
            class_id = int(float(parts[0]))
            values = list(map(float, parts[1:]))
            counts[class_id] += 1
            min_coord = min(min_coord, *values)
            max_coord = max(max_coord, *values)
            if (
                class_id not in {0, 1, 2}
                or any(value < 0 or value > 1 for value in values)
                or values[2] <= 0
                or values[3] <= 0
            ):
                bad_labels.append((str(label_path), line, "invalid_range"))

    print(f"class_counts={dict(sorted(counts.items()))}")
    print(f"coord_min={min_coord:.6f}, coord_max={max_coord:.6f}")
    print(f"empty_label_files={empty_files}")
    print(f"bad_labels={len(bad_labels)}")
    if bad_labels:
        print(f"bad_label_sample={bad_labels[:3]}")

    print("sample label files:")
    for label_path in sorted((root / "labels" / "train").glob("*.txt"))[:3]:
        preview = label_path.read_text().strip().splitlines()[:3]
        print(f"  {label_path}: {preview}")


if __name__ == "__main__":
    main()
