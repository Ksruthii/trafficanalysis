import argparse
import json
import yaml
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tracking.byte_tracker_runner import run_bytetrack
from prediction.physics import physics_ttc
from prediction.trajectory_stub import TrajectoryModel
from prediction.fusion import DensityAdaptiveFusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument(
        "--model",
        default=str(ROOT / "runs" / "yolov8_iitm_hetra" / "weights" / "best.pt"),
    )
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())

    results = run_bytetrack(
        model_path=args.model,
        source=args.source,
        tracker=cfg["tracking"]["tracker"],
        conf=cfg["tracking"]["conf"],
        iou=cfg["tracking"]["iou"],
        save=True,
        persist=True,
    )

    unique_ids = set()
    frame_counts = []
    speed_history = []

    for result in results:
        count = 0

        if result.boxes is not None and result.boxes.id is not None:
            ids_list = result.boxes.id.int().cpu().tolist()
            unique_ids.update(ids_list)
            count = len(ids_list)

        frame_counts.append(count)

        if count > 0:
            speed_history.append(10.0)

    vehicle_count = len(unique_ids) if unique_ids else (max(frame_counts) if frame_counts else 0)

    area_m2 = 3.5 * 17.5
    density = vehicle_count / area_m2 if area_m2 > 0 else 0.0

    ttc_phys = physics_ttc(
        vehicle_count,
        cfg["prediction"]["sf0"],
        cfg["prediction"]["beta"],
        density,
    )

    ttc_ml = TrajectoryModel().predict(speed_history, frame_counts)

    fusion = DensityAdaptiveFusion(
        jam_density=cfg["prediction"]["jam_density"],
        yellow_s=cfg["signal"]["yellow_s"],
        all_red_s=cfg["signal"]["all_red_s"],
        buffer_s=cfg["signal"]["buffer_s"],
    )

    out = fusion.fuse(ttc_phys, ttc_ml, density)
    out["vehicle_count"] = int(vehicle_count)
    out["frame_peak_count"] = int(max(frame_counts) if frame_counts else 0)
    out["frames_with_detections"] = int(sum(1 for c in frame_counts if c > 0))
    out["density_veh_per_m2"] = round(density, 4)
    out["avg_speed_kmh"] = round(sum(speed_history) / len(speed_history), 3) if speed_history else None

    out_path = ROOT / "results" / "video_pipeline_output.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()