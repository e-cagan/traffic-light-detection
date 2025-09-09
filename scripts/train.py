# Train notebook link: https://colab.research.google.com/drive/1qXt9vkM2dQUSer51-8uLW2y4QcbT5Eho

import torch
from ultralytics import YOLO

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO('models/yolo11s.pt', task='detect').to(device)

model.train(
    data='/content/extracted_dataset/data.yaml',
    imgsz=640,
    epochs=120,
    device=device,
    save=True,
    patience=30,
    cos_lr=True,
    lr0=0.001,
    plots=True
)