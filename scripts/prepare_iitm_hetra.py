import yaml
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_utils.yolo_prepare import prepare_yolo_dataset

paths = yaml.safe_load((ROOT / 'configs' / 'local_paths.yaml').read_text())
train_cfg = yaml.safe_load((ROOT / 'configs' / 'training.yaml').read_text())
out_root = ROOT / 'workspace' / 'yolo_dataset'
out_root.mkdir(parents=True, exist_ok=True)
result = prepare_yolo_dataset(paths['dataset_root'], out_root, train_cfg['classes']['names'])
print(result)
