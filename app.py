import base64
import streamlit as st
from video import extract_frames
from model import load_model, predict_video

st.set_page_config(page_title="Deepfake Detector")
def set_bg(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

set_bg("assets/dark.jpg")

st.title(" Dark Deepfake Video Detector")


@st.cache_resource
def get_model():
    return load_model()

model = get_model()

video = st.file_uploader("Upload a short video", type=["mp4"])

if video:
    with open("temp.mp4", "wb") as f:
        f.write(video.read())

    st.write("Analyzing video...")
    frames = extract_frames("temp.mp4")

    if len(frames) == 0:
        st.error("Could not extract frames from video.")
    else:
        label, score = predict_video(model, frames)
        st.success(f"Prediction: {label}")
        st.write(f"Confidence Score: {score:.2f}")
st.info("Note: This is a lightweight prototype. Accuracy improves with fine-tuning on deepfake datasets.")
