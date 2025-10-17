import cv2
import cvzone
import math
import os
from ultralytics import YOLO

# Load video and YOLO model
cap = cv2.VideoCapture('fall.mp4')
model = YOLO('yolov8s.pt')

# Load class names
with open('classes.txt', 'r') as f:
    classnames = f.read().splitlines()

# Define frame size
frame_width = 980
frame_height = 740

# Setup output folder and writer
output_folder = "fall_detection_outputs"
os.makedirs(output_folder, exist_ok=True)
output_path = os.path.join(output_folder, "fall_detection_output.mp4")

# Define codec and create VideoWriter
fps = int(cap.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

while True:
    ret, frame = cap.read()
    if not ret:
        break  # End of video
    
    frame = cv2.resize(frame, (frame_width, frame_height))
    results = model(frame)

    for info in results:
        parameters = info.boxes
        for box in parameters:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            confidence = box.conf[0]
            class_detect = int(box.cls[0])
            class_name = classnames[class_detect]
            conf = math.ceil(confidence * 100)

            height = y2 - y1
            width = x2 - x1
            threshold = height - width

            if conf > 80 and class_name == 'person':
                cvzone.cornerRect(frame, [x1, y1, width, height], l=30, rt=6)
                cvzone.putTextRect(frame, f'{class_name}', [x1 + 8, y1 - 12], thickness=2, scale=2)
                
                if threshold < 0:
                    cvzone.putTextRect(frame, 'Fall Detected', [x1, y1 + height + 20], thickness=2, scale=2)

    # Show and save the processed frame
    cv2.imshow('frame', frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('t'):  # Press 't' to break
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"✅ Fall detection output saved at: {output_path}")
