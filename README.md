# Face Mask Detection

Face mask detection is an object detection task that recognizes whether people are wearing masks correctly in images or videos. This project builds a face mask detector with YOLOv5 R6.1 and improves the baseline with SAK-means anchor optimization.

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

Clone YOLOv5 and check out the R6.1 codebase:

```bash
git clone https://github.com/ultralytics/yolov5 yolov5-mask-r61
cd yolov5-mask-r61
git checkout v6.1
```

Create the environment:

```bash
conda create -n yolov5-r61 python=3.9 -y
conda activate yolov5-r61
pip install -r requirements.txt
```

This project was verified with:

```text
YOLOv5 v6.1
Python 3.9
torch 1.12.1+cu116
torchvision 0.13.1+cu116
numpy 1.26.4
opencv-python 4.9.0
GPU: NVIDIA A10
```

## Dataset Preparation

Convert the Pascal VOC XML annotations to YOLO format:

```bash
python tools/prepare_face_mask_dataset.py \
  --source datasets/raw/yolov5-face-mask-detection \
  --output datasets/mask_yolo
```

Validate the converted dataset:

```bash
python tools/check_mask_dataset.py --data data/mask.yaml
```

## Training

Train the current best model, YOLOv5s with SAK-means anchors:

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

Run inference on an image, video, directory, or webcam stream:

```bash
conda run -n yolov5-r61 python detect.py \
  --weights runs/train_sak/yolov5s_mask_sak_e100/weights/best.pt \
  --source path/to/image_or_video \
  --img 640 \
  --conf 0.25 \
  --device 0
```

Run inference on the demo video:

```bash
conda run -n yolov5-r61 python detect.py \
  --weights runs/train_sak/yolov5s_mask_sak_e100/weights/best.pt \
  --source datasets/raw/yolov5-face-mask-detection/datasets/input.mp4 \
  --img 640 \
  --conf 0.25 \
  --device 0
```

The generated demo video in this workspace is:

```text
runs/detect_demo/sak_input_video_cpu/input.mp4
```

## Results

The following charts were obtained after training YOLOv5s with SAK anchors at input size 640x640 for 100 epochs.

<p align="center">
  <img src="runs/train_sak/yolov5s_mask_sak_e100/results.png" />
</p>

Precision-Recall (PR) measures the overlap quality between predicted bounding boxes and ground-truth bounding boxes.

| Precision Curve | Recall Curve | PR Curve |
| :-: | :-: | :-: |
| <p align="center"><img src="runs/train_sak/yolov5s_mask_sak_e100/P_curve.png"/></p> | <p align="center"><img src="runs/train_sak/yolov5s_mask_sak_e100/R_curve.png"/></p> | <p align="center"><img src="runs/train_sak/yolov5s_mask_sak_e100/PR_curve.png"/></p> |

The baseline metrics below are the YOLOv5s results reported by the reference repository. The proposed model is our current best checkpoint, `YOLOv5s + SAK anchors`.

| Model | Validation Images | Labels | Precision | Recall | mAP<sup>val<br>0.5 | mAP<sup>val<br>0.5:0.95 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Baseline YOLOv5s | 171 | 754 | 0.84 | 0.67 | 0.76 | 0.49 |
| Ours YOLOv5s + SAK anchors | 170 | 726 | 0.945 | 0.819 | 0.877 | 0.606 |

Per-class metrics of our current best model:

| Class | #Labels | Precision | Recall | mAP<sup>val<br>0.5 | mAP<sup>val<br>0.5:0.95 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `with_mask` | 593 | 0.965 | 0.944 | 0.980 | 0.703 |
| `without_mask` | 114 | 0.932 | 0.728 | 0.859 | 0.557 |
| `mask_weared_incorrect` | 19 | 0.937 | 0.783 | 0.792 | 0.557 |
| `total` | 726 | 0.945 | 0.819 | 0.877 | 0.606 |

The `mask_weared_incorrect` class remains the hardest category because it has far fewer samples than the other two classes.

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
