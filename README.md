# Improved YOLOv5s Face Mask Detection

Face mask detection is an object detection task that recognizes whether people are wearing masks correctly in images or videos.

<p align="center">
  <img src="assets/sak_input_video_demo.gif" />
</p>

## Dataset

The model was trained on the [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) dataset, which contains 853 images with Pascal VOC bounding-box annotations. The classes are:

- `with_mask`
- `without_mask`
- `mask_weared_incorrect`

The converted YOLO dataset split used in this project is:

| Split | Images |
| :-: | :-: |
| train | 683 |
| val | 170 |

## Setup

```bash
git clone https://github.com/ultralytics/yolov5 yolov5-mask-r61
cd yolov5-mask-r61
git checkout v6.1
```

```bash
conda create -n yolov5-r61 python=3.9 -y
conda activate yolov5-r61
pip install -r requirements.txt
```

## Dataset Preparation

```bash
python tools/prepare_face_mask_dataset.py \
  --source datasets/raw/yolov5-face-mask-detection \
  --output datasets/mask_yolo
```

```bash
python tools/check_mask_dataset.py --data data/mask.yaml
```

## Training

```bash
conda run -n yolov5-r61 python train.py \
  --img 640 \
  --batch 16 \
  --epochs 100 \
  --data data/mask.yaml \
  --cfg models/yolov5s_sak.yaml \
  --weights yolov5s.pt \
  --device 0 \
  --workers 0 \
  --project runs/train_sak \
  --name yolov5s_mask_sak_e100
```

## Inference

```bash
conda run -n yolov5-r61 python detect.py \
  --weights runs/train_sak/yolov5s_mask_sak_e100/weights/best.pt \
  --source path/to/image_or_video \
  --img 640 \
  --conf 0.25 \
  --device 0
```

```bash
conda run -n yolov5-r61 python detect.py \
  --weights runs/train_sak/yolov5s_mask_sak_e100/weights/best.pt \
  --source datasets/raw/yolov5-face-mask-detection/datasets/input.mp4 \
  --img 640 \
  --conf 0.25 \
  --device 0
```

## Results

<p align="center">
  <img src="runs/train_sak/yolov5s_mask_sak_e100/results.png" />
</p>

| Precision Curve | Recall Curve | PR Curve |
| :-: | :-: | :-: |
| <p align="center"><img src="runs/train_sak/yolov5s_mask_sak_e100/P_curve.png"/></p> | <p align="center"><img src="runs/train_sak/yolov5s_mask_sak_e100/R_curve.png"/></p> | <p align="center"><img src="runs/train_sak/yolov5s_mask_sak_e100/PR_curve.png"/></p> |

Baseline YOLOv5s:

| Class | #Labels | Precision | Recall | mAP<sup>val<br>0.5 | mAP<sup>val<br>0.5:0.95 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `with_mask` | 630 | 0.94 | 0.90 | 0.95 | 0.64 |
| `without_mask` | 104 | 0.86 | 0.82 | 0.90 | 0.60 |
| `mask_weared_incorrect` | 20 | 0.72 | 0.30 | 0.43 | 0.24 |
| `total` | 754 | 0.84 | 0.67 | 0.76 | 0.49 |

Improved YOLOv5s:

| Class | #Labels | Precision | Recall | mAP<sup>val<br>0.5 | mAP<sup>val<br>0.5:0.95 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `with_mask` | 593 | 0.974 | 0.963 | 0.983 | 0.713 |
| `without_mask` | 114 | 0.946 | 0.789 | 0.895 | 0.574 |
| `mask_weared_incorrect` | 19 | 0.937 | 0.783 | 0.792 | 0.557 |
| `total` | 726 | 0.949 | 0.819 | 0.877 | 0.610 |

## Ground Truths vs Predictions

| Ground Truth | Prediction |
| :-: | :-: |
| ![](runs/train_sak/yolov5s_mask_sak_e100/val_batch0_labels.jpg) | ![](runs/train_sak/yolov5s_mask_sak_e100/val_batch0_pred.jpg) |
| ![](runs/train_sak/yolov5s_mask_sak_e100/val_batch1_labels.jpg) | ![](runs/train_sak/yolov5s_mask_sak_e100/val_batch1_pred.jpg) |
| ![](runs/train_sak/yolov5s_mask_sak_e100/val_batch2_labels.jpg) | ![](runs/train_sak/yolov5s_mask_sak_e100/val_batch2_pred.jpg) |

## Reference

- [YOLOv5](https://github.com/ultralytics/yolov5)
- [Face Mask Detection dataset](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
- [Reference baseline repository](https://github.com/spacewalk01/yolov5-face-mask-detection)
