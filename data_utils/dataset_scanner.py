from pathlib import Path
from collections import Counter
import json

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
LABEL_EXTS = {'.txt', '.xml', '.json'}

def scan_dataset(root):
    root = Path(root)
    files = list(root.rglob('*'))
    counts = Counter()
    image_files = []
    label_files = []
    for p in files:
        if p.is_file():
            counts[p.suffix.lower()] += 1
            if p.suffix.lower() in IMAGE_EXTS:
                image_files.append(str(p))
            if p.suffix.lower() in LABEL_EXTS:
                label_files.append(str(p))
    return {
        'root': str(root),
        'exists': root.exists(),
        'num_images': len(image_files),
        'num_labels': len(label_files),
        'suffix_counts': dict(counts),
        'sample_images': image_files[:10],
        'sample_labels': label_files[:10],
    }

def save_scan(report, out_path):
    Path(out_path).write_text(json.dumps(report, indent=2), encoding='utf-8')
