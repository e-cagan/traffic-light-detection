from ultralytics import YOLO

model = YOLO('models/best.pt', task='detect')

model.export(
    format='onnx',
    dynamic=True,
    imgsz=640,
    optimize=True
)