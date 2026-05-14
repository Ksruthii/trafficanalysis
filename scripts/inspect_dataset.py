import yaml
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_utils.dataset_scanner import scan_dataset, save_scan

cfg = yaml.safe_load((ROOT / 'configs' / 'local_paths.yaml').read_text())
report = scan_dataset(cfg['dataset_root'])
out_path = ROOT / 'results' / 'dataset_scan.json'
out_path.parent.mkdir(exist_ok=True)
save_scan(report, out_path)
print(f"Saved scan report to: {out_path}")
print(report)
