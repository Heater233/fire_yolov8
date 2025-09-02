from ultralytics import YOLO
import cv2

model = YOLO('yolov8s.pt')
results = model('https://ultralytics.com/images/bus.jpg')

annotated_img = results[0].plot()  

cv2.imwrite('output.jpg', annotated_img)