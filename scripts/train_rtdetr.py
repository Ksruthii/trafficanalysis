import yaml
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detectors.ultralytics_models import load_rtdetr

cfg = yaml.safe_load((ROOT / 'configs' / 'training.yaml').read_text())
data_yaml = str((ROOT / 'workspace' / 'yolo_dataset' / 'iitm_hetra.yaml').resolve())
model = load_rtdetr(cfg['training']['rtdetr_model'])
model.train(
    data=data_yaml,
    imgsz=cfg['training']['imgsz'],
    epochs=cfg['training']['epochs'],
    batch=cfg['training']['batch'],
    device=cfg['training']['device'],
    workers=cfg['training']['workers'],
    patience=cfg['training']['patience'],
    project=cfg['training']['project'],
    name='rtdetr_iitm_hetra'
)
