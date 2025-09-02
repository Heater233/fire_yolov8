from ultralytics import YOLO
import os
from PIL import Image

model = YOLO('yolov8s.pt')

test_images_dir = '/home/ubuntu/work_nfs/jyliu/score/images/val' 
test_labels_dir = '/home/ubuntu/work_nfs/jyliu/score/labels/val'   

def yolo_to_xyxy(class_id, cx, cy, w, h, img_w, img_h):
    cx *= img_w
    cy *= img_h
    w *= img_w
    h *= img_h
    xmin = cx - w / 2
    ymin = cy - h / 2
    xmax = cx + w / 2
    ymax = cy + h / 2
    return [xmin, ymin, xmax, ymax]

def compute_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x1g, y1g, x2g, y2g = box2
    xi1 = max(x1, x1g)
    yi1 = max(y1, y1g)
    xi2 = min(x2, x2g)
    yi2 = min(y2, y2g)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2g - x1g) * (y2g - y1g)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area else 0

TP, FP, FN = 0, 0, 0
iou_threshold = 0.5
test_images = [f for f in os.listdir(test_images_dir) if f.endswith(('.jpg', '.png'))]

for image_file in test_images:
    image_path = os.path.join(test_images_dir, image_file)
    label_path = os.path.join(test_labels_dir, image_file.replace('.jpg', '.txt').replace('.png', '.txt'))

    image = Image.open(image_path)
    img_w, img_h = image.size

    gt_boxes = []
    with open(label_path, 'r') as file:
        for line in file:
            class_id, cx, cy, w, h = map(float, line.strip().split())
            gt_boxes.append(yolo_to_xyxy(class_id, cx, cy, w, h, img_w, img_h))

    results = model(image_path, verbose=False)
    pred_boxes = []
    for result in results:
        for i, box in enumerate(result.boxes.xyxy):
            pred_boxes.append(box.cpu().numpy().tolist())

    matched_gt = set()
    for pred_box in pred_boxes:
        matched = False
        for i, gt_box in enumerate(gt_boxes):
            iou = compute_iou(pred_box, gt_box)
            if iou >= iou_threshold and i not in matched_gt:
                TP += 1
                matched_gt.add(i)
                matched = True
                break
        if not matched:
            FP += 1
    FN += len(gt_boxes) - len(matched_gt)

precision = TP / (TP + FP) if (TP + FP) else 0
recall = TP / (TP + FN) if (TP + FN) else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
map50 = TP / (TP + FP + FN) if (TP + FP + FN) else 0

print(f'Precision: {precision:.4f}')
print(f'Recall:    {recall:.4f}')
print(f'F1 Score:  {f1:.4f}')
print(f'mAP@0.5:   {map50:.4f}')