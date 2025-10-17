import torch
import torch.nn as nn
import streamlit as st
from torchvision import transforms
from PIL import Image
import cv2
import tempfile
import time
import numpy as np
from utils.vit_transformer_module import ViT

st.set_page_config(
    layout="wide",
    page_title="🔪 Weapon Detection System",
    page_icon="🔪"
)

# Define classes
classes = ['Cleaver', 'Fist', 'Hammer', 'Heavyweapon', 'Knife', 'Pistol', 'Shotgun', 'Spear']
@st.cache_resource
def load_model():
    try:
        model = ViT(
            img_size=224,
            in_channels=3,
            patch_size=16,
            num_transformer_layers=12,
            embedding_dim=768,
            mlp_size=3072,
            num_heads=12,
            num_classes=8
        )
        state_dict = torch.load('C:/Users/gawra/Downloads/code-upgrade/streamlit/pages/vit_trained_model.pth', map_location=torch.device('cpu'))
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    except Exception as e:
        st.error(f"Model loading failed: {str(e)}")
        return None

model = load_model()

class VerifiedTransform:
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, image):
        return self.transform(image)

def predict(image):
    try:
        if not isinstance(image, Image.Image):
            raise ValueError("Input must be a PIL Image")

        if image.mode != 'RGB':
            image = image.convert('RGB')

        transform = VerifiedTransform()
        img_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(img_tensor)
            temperature = 0.3
            scaled_outputs = outputs / temperature
            probs = torch.nn.functional.softmax(scaled_outputs, dim=1)[0]

            confidences = {classes[i]: float(probs[i]) for i in range(len(classes))}
            pred_idx = torch.argmax(probs).item()
            pred_class = classes[pred_idx]
            top_confidence = float(probs[pred_idx])

            if top_confidence < 0.3:
                pred_class = "Uncertain"

        return pred_class, top_confidence, confidences

    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None, None, None

st.title("🔪 Weapon Detection System")
st.write("Upload an image or video to detect weapons")

tab1, tab2 = st.tabs(["Image Detection", "Video Detection"])

with tab1:
    img_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"], key="img_uploader")

    if img_file and model:
        try:
            image = Image.open(img_file)

            col1, col2 = st.columns(2)

            with col1:
                st.image(image, caption="Input Image", use_container_width=True)

            with col2:
                with st.spinner('Analyzing image...'):
                    pred_class, top_conf, confidences = predict(image)

                if pred_class:
                    if pred_class == "Uncertain":
                        st.warning("⚠️ Low confidence prediction")
                    else:
                        st.success(f"🔫 **Predicted Weapon:** {pred_class}")
                        #st.info(f"🎯 **Confidence:** {top_conf:.2%}")

        except Exception as e:
            st.error(f"Image processing error: {str(e)}")

with tab2:
    vid_file = st.file_uploader("Choose a video...", type=["mp4", "avi"], key="vid_uploader")

    if vid_file and model:
        try:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(vid_file.read())

            cap = cv2.VideoCapture(tfile.name)
            st_frame = st.empty()
            stop_button = st.button("Stop Processing")

            while cap.isOpened() and not stop_button:
                ret, frame = cap.read()
                if not ret:
                    break

                try:
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    pred_class, top_conf, _ = predict(pil_img)

                    if pred_class and pred_class != "Uncertain":
                        color = (0, 255, 0) if top_conf > 0.7 else (0, 165, 255)
                        frame = cv2.putText(
                            frame,
                            f"{pred_class} ({top_conf:.1%})",
                            (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            color,
                            2
                        )

                    st_frame.image(frame, channels="BGR", use_container_width=True)
                    time.sleep(0.05)

                except Exception as e:
                    st.warning(f"Frame processing error: {str(e)}")
                    continue

            cap.release()

        except Exception as e:
            st.error(f"Video processing error: {str(e)}")
