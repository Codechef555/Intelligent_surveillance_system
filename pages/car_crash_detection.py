import streamlit as st
import cv2
import pandas as pd
from ultralytics import YOLO
import cvzone
from PIL import Image
import tempfile
import os

# Set page title
st.set_page_config(page_title="Car Crash Detection", layout="wide")

st.title("🚗 Car Crash Detection System")

# Load model
@st.cache_resource
def load_model():
    return YOLO('C:/Users/gawra/Downloads/code-upgrade/streamlit/car_crash_pt/best.pt')

model = load_model()

# Load class names
@st.cache_data
def load_class_list():
    with open("C:/Users/gawra/Downloads/code-upgrade/streamlit/car_crash_pt/coco1.txt", "r") as f:
        return f.read().split("\n")

class_list = load_class_list()

# Upload video
uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_video.read())
    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        count += 1
        if count % 3 != 0:
            continue

        frame = cv2.resize(frame, (1020, 500))
        results = model.predict(frame)
        detections = results[0].boxes.data
        px = pd.DataFrame(detections).astype("float")

        for _, row in px.iterrows():
            x1, y1, x2, y2 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            class_id = int(row[5])
            class_name = class_list[class_id]

            color = (0, 0, 255) if 'accident' in class_name else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cvzone.putTextRect(frame, f'{class_name}', (x1, y1), 1, 1)

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame_rgb, channels="RGB", use_column_width=True)

    cap.release()
    os.unlink(tfile.name)

else:
    st.info("Please upload a video file to begin car crash detection.")

