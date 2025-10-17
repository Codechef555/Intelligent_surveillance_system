import streamlit as st
import cv2
import cvzone
import math
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

# Set page config
st.set_page_config(page_title="Fall Detection System", layout="wide")
st.title("🧍 Fall Detection System")

# Load model with caching
@st.cache_resource
def load_model():
    return YOLO('Fall_detection_pt/yolov8s.pt')

model = load_model()

# Load class names
@st.cache_data
def load_classes():
    with open('Fall_detection_pt/classes.txt', 'r') as f:
        return f.read().splitlines()

classnames = load_classes()

# Upload video file
uploaded_video = st.file_uploader("📹 Upload a video", type=["mp4", "avi", "mov"])

if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())
    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (980, 740))
        results = model(frame)

        for info in results:
            parameters = info.boxes
            for box in parameters:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                confidence = box.conf[0]
                class_detect = box.cls[0]
                class_detect = int(class_detect)
                class_detect = classnames[class_detect]
                conf = math.ceil(confidence * 100)

                height = y2 - y1
                width = x2 - x1
                threshold = height - width

                if conf > 80 and class_detect == 'person':
                    if threshold < 0:
                        # RED bounding box for fall
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), thickness=4)
                        # Bold, big RED text
                        cv2.putText(frame, 'FALL DETECTED', (x1, y2 + 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), thickness=4, lineType=cv2.LINE_AA)
                    else:
                        # Normal person detection
                        cvzone.cornerRect(frame, [x1, y1, width, height], l=30, rt=6)
                        cvzone.putTextRect(frame, f'{class_detect}', [x1 + 8, y1 - 12], thickness=2, scale=2)

        # Convert BGR to RGB for Streamlit
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB", use_column_width=True)

    cap.release()
    os.unlink(tfile.name)

else:
    st.info("⬆️ Please upload a video to start fall detection.")






























