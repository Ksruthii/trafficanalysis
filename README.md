# TrafficVision

Real-time traffic analysis from CCTV for signalized intersections.

## What it does
- Detects vehicles using YOLOv8 / RT-DETR
- Tracks with ByteTrack
- Estimates metric speeds via homography
- Predicts queue clearance time (TTC)
- Recommends green signal duration

## Dataset setup
Edit `configs/local_paths.yaml` to point to your IITM-HeTra folder.

## Quick start (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python scripts/inspect_dataset.py
python scripts/prepare_iitm_hetra.py
python scripts/train_yolov8.py
python scripts/evaluate_detectors.py

# Inference on images
yolo detect predict model=runs/detect/yolov8_iitm_hetra/weights/best.pt source=workspace/yolo_dataset/images/test imgsz=416 save=True

# Video pipeline (queue prediction)
python scripts/run_video_pipeline.py --source path/to/video.mp4
```

## Classes (from IITM-HeTra remap)
- 0: bike (two-wheeler, from original person label)
- 1: car
- 2: bus

## Results location
- Training: `runs/detect/yolov8_iitm_hetra/`
- Validation metrics: `runs/detect/yolov8_iitm_hetra/results.csv`
- Predictions: `runs/detect/predict/`
- Queue output: `results/video_pipeline_output.json`
