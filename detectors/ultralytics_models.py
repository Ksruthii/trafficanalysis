from ultralytics import YOLO, RTDETR

def load_yolov8(model_name='yolov8n.pt'):
    return YOLO(model_name)

def load_rtdetr(model_name='rtdetr-l.pt'):
    return RTDETR(model_name)
