"""Prepare the Kaggle Face Mask Detection dataset for YOLOv5.

Expected source archive:
    datasets/raw/archive.zip

The archive should contain:
    images/*.png
    annotations/*.xml

Output:
    datasets/mask_yolo/images/train
    datasets/mask_yolo/images/val
    datasets/mask_yolo/labels/train
    datasets/mask_yolo/labels/val
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET


CLASS_TO_ID = {
    "with_mask": 0,
    "without_mask": 1,
    "mask_weared_incorrect": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert face mask VOC labels to YOLO labels.")
    parser.add_argument("--archive", default="datasets/raw/archive.zip", help="Path to Kaggle archive.zip.")
    parser.add_argument("--work-dir", default="datasets/raw/face_mask_detection", help="Temporary extracted data dir.")
    parser.add_argument("--out-dir", default="datasets/mask_yolo", help="Output YOLO dataset dir.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split.")
    return parser.parse_args()


def voc_box_to_yolo(
    image_width: int,
    image_height: int,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[float, float, float, float]:
    x_center = ((xmin + xmax) / 2.0) / image_width
    y_center = ((ymin + ymax) / 2.0) / image_height
    width = (xmax - xmin) / image_width
    height = (ymax - ymin) / image_height
    return x_center, y_center, width, height


def convert_xml(xml_path: Path) -> tuple[str, list[str], Counter]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext("filename")
    if filename is None:
        filename = xml_path.with_suffix(".png").name

    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")

    image_width = int(size.findtext("width"))
    image_height = int(size.findtext("height"))

    lines: list[str] = []
    counts: Counter = Counter()
    for obj in root.findall("object"):
        class_name = obj.findtext("name")
        if class_name not in CLASS_TO_ID:
            continue

        difficult = obj.findtext("difficult")
        if difficult is not None and int(difficult) == 1:
            continue

        box = obj.find("bndbox")
        if box is None:
            continue

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        x_center, y_center, width, height = voc_box_to_yolo(
            image_width=image_width,
            image_height=image_height,
            xmin=xmin,
            ymin=ymin,
            xmax=xmax,
            ymax=ymax,
        )

        class_id = CLASS_TO_ID[class_name]
        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        counts[class_name] += 1

    return filename, lines, counts


def reset_output_dirs(out_dir: Path) -> None:
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            split_dir = out_dir / kind / split
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    archive_path = Path(args.archive)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}\n"
            "Download https://www.kaggle.com/datasets/andrewmvd/face-mask-detection "
            "and place it at datasets/raw/archive.zip"
        )

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as zip_ref:
        zip_ref.extractall(work_dir)

    image_dir = work_dir / "images"
    annotation_dir = work_dir / "annotations"
    if not image_dir.exists() or not annotation_dir.exists():
        raise FileNotFoundError(
            f"Expected extracted directories {image_dir} and {annotation_dir}"
        )

    xml_paths = sorted(annotation_dir.glob("*.xml"))
    if not xml_paths:
        raise FileNotFoundError(f"No XML annotations found in {annotation_dir}")

    random.seed(args.seed)
    random.shuffle(xml_paths)
    val_count = max(1, int(len(xml_paths) * args.val_ratio))
    val_set = set(xml_paths[:val_count])

    reset_output_dirs(out_dir)

    image_count = Counter()
    object_count = Counter()
    skipped_images = 0

    for xml_path in xml_paths:
        split = "val" if xml_path in val_set else "train"
        filename, label_lines, counts = convert_xml(xml_path)

        image_path = image_dir / filename
        if not image_path.exists():
            alt_paths = list(image_dir.glob(f"{xml_path.stem}.*"))
            if not alt_paths:
                skipped_images += 1
                continue
            image_path = alt_paths[0]

        shutil.copy2(image_path, out_dir / "images" / split / image_path.name)
        label_path = out_dir / "labels" / split / f"{image_path.stem}.txt"
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

        image_count[split] += 1
        object_count.update(counts)

    print(f"Output dataset: {out_dir}")
    print(f"Images: train={image_count['train']}, val={image_count['val']}, skipped={skipped_images}")
    print("Objects per class:")
    for class_name, class_id in CLASS_TO_ID.items():
        print(f"  {class_id} {class_name}: {object_count[class_name]}")


if __name__ == "__main__":
    main()
