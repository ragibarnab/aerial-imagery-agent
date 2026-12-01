from ultralytics import YOLO

model = YOLO("yolo11s-obb.pt")

metrics = model.val(
    data="dota128.yaml",
    imgsz=1024,
    device=0
)

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
