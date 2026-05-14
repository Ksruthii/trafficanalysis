import yaml
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detectors.ultralytics_models import load_yolov8, load_rtdetr

cfg = yaml.safe_load((ROOT / 'configs' / 'training.yaml').read_text())
data_yaml = str((ROOT / 'workspace' / 'yolo_dataset' / 'iitm_hetra.yaml').resolve())

print('Evaluating YOLOv8...')
yolo = load_yolov8(str(ROOT / 'runs' / 'detect' / 'yolov8_iitm_hetra' / 'weights' / 'best.pt'))
print(yolo.val(data=data_yaml, imgsz=cfg['training']['imgsz']))

print('Evaluating RT-DETR...')
rtdetr = load_rtdetr(str(ROOT / 'runs' / 'detect' / 'rtdetr_iitm_hetra' / 'weights' / 'best.pt'))
print(rtdetr.val(data=data_yaml, imgsz=cfg['training']['imgsz']))
