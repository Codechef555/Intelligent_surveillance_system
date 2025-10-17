# INTELLIGENT SURVEILLANCE SYSTEM : SUSPICIOUS ACTIVITY TRACKING WITH YOLOV8 AND VISION TRANSFORMER

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8-%2300A3E0.svg?style=flat)](https://ultralytics.com/)
[![Hugging Face Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive intelligent surveillance system that leverages the power of **YOLOv8** for real-time action recognition (Violence, Stabbing, Car Crash, Fall Detection) and **Vision Transformer (ViT)** for fine-grained weapon detection (Shotgun, Knife, Hammer, cleaver, handgun, spear). This project aims to automate the monitoring process, alerting security personnel to critical events as they happen.

---

## 🚀 Features

- **Real-time Anomaly Detection:** Processes live video feeds or pre-recorded footage to identify suspicious activities instantly.
- **Multi-Model Pipeline:**
  - **YOLOv8 Action Recognition:** Detects and classifies complex activities such as:
    - `violence`
    - `non-violence`
    - `stabbing`
    - `car crash`
    - `abnormal fall`
  - **Vision Transformer (ViT) Weapon Detection:** Accurately identifies dangerous objects, including:
    - `shotgun`
    - `knife`
    - `hammer`
    - `cleaverr`
    - `spear`
    - `handgun`
- **Customizable Alert System:** Configurable to trigger audio/visual alerts, send notifications, or log events for later review.
- **High Performance:** Optimized for speed and accuracy, capable of running on various hardware, from CPUs to high-end GPUs.

---

## 🛠️ Tech Stack & Architecture

### **Models Used**
1.  **YOLOv8 (You Only Look Once):**
    - **Role:** Base object detector and activity classifier.
    - **Strength:** Extremely fast and accurate for real-time object detection, perfect for identifying dynamic events like fights and crashes.
    - **Implementation:** Used a custom-trained YOLOv8 model on a dataset annotated with the specified activity classes.

2.  **Vision Transformer (ViT):**
    - **Role:** Specialized weapon detector.
    - **Strength:** Superior ability to capture global context and fine details in an image, leading to high accuracy in classifying small and critical objects like weapons.
    - **Implementation:** A pre-trained ViT model was fine-tuned on a custom weapon dataset.

### **Workflow**
1.  **Frame Capture:** Input video is broken down into individual frames.
2.  **Primary Screening (YOLOv8):** Each frame is passed through the YOLOv8 model to detect persons and classify their ongoing activity (e.g., `violence`, `fall`).
3.  **Secondary Screening (ViT):** If a person is detected, the region of interest (ROI) is cropped and passed to the ViT model to check for the presence of a weapon.
4.  **Decision & Alerting:**
    - If YOLOv8 detects a `violence`, `stabbing`, `car crash`, or `fall` **OR** ViT detects a weapon, the system flags the event.
    - An alert is generated, which can be an on-screen bounding box, a siren, or a push notification.

---

## 📁 Repository Structure
├── car_crash_pt/ # Contains the trained model weights
│ ├── best.pt
│ └── coco1.txt
├── Fall_detection_pt
│ ├── classes.txt 
│ ├── fall.mp4
│ ├── main.py
│ ├── yolov8s.pt
│ └── requirements.txt
├── pages
│ ├── car_crash_detection.py 
│ ├── fall_detection.py
│ ├── violence.py
│ ├── vit_transformer_module.py
│ └── weapon_detection.py
├── test_set/output/ # Directory for output videos with detections
│ ├── o1.jpg
│ ├── o2.jpg
│ ├── o3.jpg
│ └── o4.jpg
├── utils
│ └── vit_tranformer_module.py
├── violence_pt
│ ├── best.pt 
│ ├── coco.txt
│ └── pose.pt
├── home.py # Main home page for all the connected python scripts
└── README.md 

📊 Results & Performance
The system demonstrates robust performance on a variety of test scenarios:

YOLOv8 Activity Detection: Achieved high precision and recall for violence and fall events.

ViT Weapon Detection: Showcased superior accuracy in detecting small and occluded weapons compared to standard CNN-based detectors.

Inference Speed: Capable of running at near real-time speeds on an NVIDIA GTX 1660 Ti GPU.

🗺️ Future Roadmap
Integrate object tracking (e.g., ByteTrack) to maintain IDs across frames.

Develop a web-based dashboard for multi-camera monitoring.

Add more anomaly classes (e.g., loitering, theft detection).

Optimize model for edge devices (NVIDIA Jetson, Google Coral).

Implement a Flask/FastAPI server for easy API access.

🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

Fork the Project

Create your Feature Branch (git checkout -b feature/AmazingFeature)

Commit your Changes (git commit -m 'Add some AmazingFeature')

Push to the Branch (git push origin feature/AmazingFeature)

Open a Pull Request

🙏 Acknowledgments
Ultralytics for the incredible YOLOv8 framework.

Hugging Face for the Transformers library and pre-trained ViT models.

The open-source computer vision community.