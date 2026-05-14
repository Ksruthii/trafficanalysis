from ultralytics import YOLO

def run_bytetrack(model_path, source, tracker='bytetrack.yaml', conf=0.25, iou=0.5, save=True, persist=True):
    model = YOLO(model_path)
    return model.track(source=source, tracker=tracker, conf=conf, iou=iou, save=save, persist=persist, stream=True)
