import streamlit as st
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import tempfile
import cvzone


# Load model and class names
model = YOLO('violence_pt/best.pt')  # Make sure this path is correct
with open("violence_pt/coco.txt", "r") as f:
    class_list = f.read().splitlines()

# Streamlit interface
st.title("🔍 Violence & Suspicious activity detection")

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])

def process_frame(frame):
    frame = cv2.resize(frame, (1020, 500))
    results = model.predict(frame)
    boxes = results[0].boxes.data
    px = pd.DataFrame(boxes).astype("float")

    for _, row in px.iterrows():
        x1, y1, x2, y2 = map(int, row[:4])
        class_id = int(row[5])
        label = class_list[class_id]

        if 'stabbing' in label:
            color = (0, 0, 255)  # Red
        elif 'violence' in label:
            color = (255, 0, 255)  # Purple
        else:
            color = (0, 255, 0)  # Green

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cvzone.putTextRect(frame, f'{label}', (x1, y1), scale=2, thickness=2, colorB=color)

    return frame

# Process video if uploaded
if uploaded_file:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    cap = cv2.VideoCapture(tfile.name)
    stframe = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        processed = process_frame(frame)
        stframe.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)

    cap.release()
    st.success("✅ Processing complete!")
