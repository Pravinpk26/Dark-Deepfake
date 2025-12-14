# Dark Deepfake Video Detector

A lightweight deepfake video detection system that classifies videos as **Real** or **Fake** using frame-level analysis and a pretrained CNN. Built as a fast prototype focusing on clarity, simplicity, and end-to-end functionality.

---

## 📌 Project Overview

This project extracts frames from a video, analyzes them using a pretrained **MobileNetV2** model, and aggregates frame-level predictions to determine whether the video is real or deepfake. A **Streamlit web interface** allows users to upload videos and view predictions with confidence scores.

---

## 🛠️ Tech Stack

- **Python**
- **TensorFlow (MobileNetV2)**
- **OpenCV**
- **Streamlit**
- **NumPy**

---

## ⚙️ How It Works

1. User uploads a short video through the web interface  
2. Frames are extracted at regular intervals using OpenCV  
3. Each frame is analyzed by a pretrained CNN  
4. Frame predictions are aggregated to classify the entire video  
5. Final output shows **Real/Fake** label with confidence score  

---

## 🚀 Features

- Lightweight and fast inference  
- Video-level prediction using frame aggregation  
- Simple and clean Streamlit UI  
- Confidence score for predictions  
- Easy to extend with fine-tuning or larger datasets  

---

## ▶️ Installation & Run


pip install tensorflow opencv-python numpy scikit-learn streamlit

python -m streamlit run app.py

---
```bash
📁 Project Structure
deepfake_detector/
│
├── app.py          # Streamlit web application
├── model.py        # CNN model and prediction logic
├── video_utils.py  # Video frame extraction
├── assets/         # Background images (optional)
└── README.md
