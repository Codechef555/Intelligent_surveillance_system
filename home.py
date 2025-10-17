import streamlit as st
from PIL import Image
from streamlit_lottie import st_lottie
import json

st.set_page_config(page_title="Intelligent Surveillance System", layout="wide")
st.title("📷 Intelligent Surveillance System")

st.subheader("🛡️ Panel A: Suspicious Activity Detection")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🔥 Violence Detection")
    st.markdown("- Detects **Violent**, **Non-Violent**, and **Stabbing** scenes.")
    if st.button("Go to Violence Detection"):
        st.switch_page("pages/violence.py")  

with col2:
    st.markdown("### 🚗 Car Crash Detection")
    st.markdown("- Detects sudden **car crash incidents** in footage.")
    if st.button("Go to Car Crash Detection"):
        st.switch_page("pages/car_crash_detection.py")  

with col3:
    st.markdown("### 🤕 Fall Detection")
    st.markdown("- Detects **human falls** for emergency response.")
    if st.button("Go to Fall Detection"):
        st.switch_page("pages/fall_detection.py")  

st.divider()

st.subheader("🔍 Panel B: Weapon Involvement Detection")

st.markdown("""
Upload a **video or image** file to analyze for potential **weapon involvement**. The system will detect and classify weapons, providing a **detailed summary** of findings.
""")

uploaded_file = st.file_uploader("Upload a surveillance image/video file", type=["jpg", "png", "mp4", "avi"])

if uploaded_file is not None:
    st.success("File successfully uploaded!")

st.markdown("##### 🎯 Analyze Video/Image for Weapons")

if st.button("Go to Weapon Detection"):
    st.switch_page("pages/weapon_de.py")

