import torch
from ultralytics import YOLO

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO('models/best.pt', task='detect').to(device)

results = model.val(
    data='/home/cagan/traffic-light/dataset/data.yaml',
    imgsz=640,
    conf=0.15,
    iou=0.6,
    device=device,
    plots=False,
    save_txt=False,
    verbose=False
)

# Save results to CSV file
csv_text = results.to_csv()  # Class,Images,Instances,Box-P,Box-R,Box-F1,mAP50,mAP50-95 ...
with open('results.csv', 'w', encoding='utf-8') as f:
    f.write(csv_text)

print('Saved: results.csv')