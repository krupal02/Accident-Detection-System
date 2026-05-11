---
title: AccidentAI — Real-Time Detection & Alert
emoji: 🚨
colorFrom: red
colorTo: orange
sdk: docker
app_file: streamlit_app.py
pinned: false
license: mit
short_description: YOLOv8 accident detection with automated hospital alerts
---

# 🚨 AccidentAI — Real-Time Accident Detection & Emergency Alert System

A real-time accident and fire detection system powered by **YOLOv8**, built to analyze CCTV footage and automatically alert nearby hospitals.

## ✨ Features

- **YOLOv8 Object Detection** — Custom-trained model detecting Accidents, Fires, and Non-accident scenes
- **Image & Video Support** — Upload JPG/PNG images or MP4/AVI/MOV video files
- **Automated Hospital Alert System** — Finds hospitals within 5 km radius using OpenStreetMap
- **Interactive Map** — Folium-powered dark map showing accident location and nearby hospitals
- **Simulated Emergency Notifications** — Visual dispatch log showing alerts sent to nearest hospitals
- **Optimized Inference** — Frame-skipping for video processing, confidence thresholds, GPU/CPU auto-detection

## 🏗️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Detection Model | YOLOv8 (Ultralytics) |
| Frontend | Streamlit |
| Location | IP Geolocation (ip-api.com) |
| Hospital Search | OpenStreetMap Overpass API |
| Mapping | Folium + streamlit-folium |
| Deployment | Hugging Face Spaces |

## 🔧 How It Works

```
Upload Image/Video
    ↓
YOLOv8 Inference (Accident / Fire / Non-accident)
    ↓
If hazard detected:
    → Geolocate incident (IP-based or manual)
    → Query OpenStreetMap for hospitals in 5 km
    → Sort by distance
    → Display interactive map
    → Dispatch emergency alerts to nearest 3 hospitals
```

## 📦 Local Setup

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 🐳 Docker

```bash
docker build -t accidentai .
docker run -p 7860:7860 accidentai
```

## 🗂️ Project Structure

```
├── streamlit_app.py          # Main Streamlit application
├── app/
│   ├── main.py               # FastAPI backend (alternative API)
│   ├── model.py              # YOLO model loader
│   └── utils.py              # Detection + hospital utilities
├── model/
│   └── best.pt               # Trained YOLOv8 weights
├── requirements.txt          # Python dependencies
├── Dockerfile                # Container config
└── .streamlit/config.toml    # Streamlit theme
```

## 📊 Model Details

- **Architecture:** YOLOv8
- **Classes:** Accident, Non-accident, Fire
- **Training:** Custom dataset with labeled CCTV accident footage
- **Inference:** Supports both CPU and GPU

## 📄 License

MIT