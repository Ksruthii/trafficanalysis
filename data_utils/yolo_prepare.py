from pathlib import Path
import shutil
import random
import yaml
import xml.etree.ElementTree as ET

# IITM-HeTra local version remapping: person = two-wheeler
CLASS_MAP = {
    "person": 0,   # two-wheeler / bike
    "car": 1,
    "bus": 2,
}

def convert_box(size, box):
    w, h = size
    xmin, xmax, ymin, ymax = box
    x = ((xmin + xmax) / 2.0) / w
    y = ((ymin + ymax) / 2.0) / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h
    return x, y, bw, bh

def parse_voc_xml(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    labels = []
    raw_classes = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        raw_classes.append(name)
        if name not in CLASS_MAP:
            continue
        xmlbox = obj.find("bndbox")
        xmin = float(xmlbox.find("xmin").text)
        xmax = float(xmlbox.find("xmax").text)
        ymin = float(xmlbox.find("ymin").text)
        ymax = float(xmlbox.find("ymax").text)
        x, y, bw, bh = convert_box((w, h), (xmin, xmax, ymin, ymax))
        cls_id = CLASS_MAP[name]
        labels.append(f"{cls_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")
    return labels, raw_classes

def read_split_file(txt_path):
    lines = [x.strip() for x in Path(txt_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    names = [Path(line).stem for line in lines]
    return names

def prepare_yolo_dataset(root, out_root, class_names):
    root = Path(root)
    out_root = Path(out_root)
    images_dir = root / "images"
    xmls_dir = root / "xmls"
    trainval_txt = root / "trainval.txt"
    test_txt = root / "test.txt"
    if not images_dir.exists() or not xmls_dir.exists():
        raise FileNotFoundError("Expected images/ and xmls/ folders inside dataset root.")
    if not trainval_txt.exists() or not test_txt.exists():
        raise FileNotFoundError("Expected trainval.txt and test.txt in dataset root.")
    trainval_ids = read_split_file(trainval_txt)
    test_ids = read_split_file(test_txt)
    random.seed(42)
    random.shuffle(trainval_ids)
    split_idx = int(0.9 * len(trainval_ids))
    train_ids = trainval_ids[:split_idx]
    val_ids = trainval_ids[split_idx:]
    for split in ["train", "val", "test"]:
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    observed_classes = set()
    skipped_missing = 0
    def process_ids(id_list, split):
        nonlocal skipped_missing
        for stem in id_list:
            img_path = images_dir / f"{stem}.jpg"
            xml_path = xmls_dir / f"{stem}.xml"
            if not img_path.exists() or not xml_path.exists():
                skipped_missing += 1
                continue
            labels, raw_classes = parse_voc_xml(xml_path)
            observed_classes.update(raw_classes)
            shutil.copy2(img_path, out_root / "images" / split / img_path.name)
            label_out = out_root / "labels" / split / f"{stem}.txt"
            label_out.write_text("\n".join(labels), encoding="utf-8")
    process_ids(train_ids, "train")
    process_ids(val_ids, "val")
    process_ids(test_ids, "test")
    yaml_path = out_root / "iitm_hetra.yaml"
    data = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(class_names)}
    }
    yaml_path.write_text(yaml.dump(data, sort_keys=False), encoding="utf-8")
    return {
        "yaml_path": str(yaml_path),
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "test_count": len(test_ids),
        "observed_raw_classes": sorted(observed_classes),
        "skipped_missing": skipped_missing,
    }
