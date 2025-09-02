from ultralytics import YOLO

model = YOLO('yolov8s.pt')  

model.train(
    data='/home/ubuntu/work_nfs/jyliu/score/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,      
    name='fire_yolov8s',
    project='/home/ubuntu/work_nfs/jyliu/score/runs'
)
