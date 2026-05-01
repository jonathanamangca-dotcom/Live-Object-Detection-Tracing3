import streamlit as st
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO
import av
import cv2
import time
import os
from PIL import Image

# --- Aesthetic Page Configuration and Styling ---
st.set_page_config(page_title="Vision AI Dashboard", page_icon="🎥", layout="wide")

# Add a dark, aesthetic background and styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    .main-title {
        color: #38bdf8;
        text-align: center;
        font-weight: 800;
        letter-spacing: -0.025em;
    }
    .sub-title {
        color: #94a3b8;
        text-align: center;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .card {
        background-color: rgba(30, 41, 59, 0.7);
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# App Title and Description
st.markdown("<h1 class='main-title'>🎥 Live Object Detection & Tracing</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Real-time object tracking, counting, and custom alert system.</p>", unsafe_allow_html=True)

# Create a directory for saving snapshots
SAVE_DIR = "saved_detections"
if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# --- Initialize Session State for Add-ons ---
if "alert_triggered" not in st.session_state:
    st.session_state["alert_triggered"] = False
if "save_frame_flag" not in st.session_state:
    st.session_state["save_frame_flag"] = False

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("### ⚙️ Controls & Configuration")
    
    # Selection for alert objects
    target_object = st.selectbox(
        "Select object to alert:",
        ("person", "cell phone", "car", "dog", "cat"),
        help="Choose an object class you want to trigger an alert for."
    )
    
    # Save frame button
    if st.button("💾 Capture Current Frame", use_container_width=True):
        st.session_state["save_frame_flag"] = True
        
    st.markdown("---")
    
    # Sidebar metrics panel to replace clutter
    st.markdown("### 📊 Live Monitoring")
    obj_count_ph = st.empty()
    alert_ph = st.empty()

# --- Model Loading ---
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

try:
    model = load_model()
except Exception as e:
    st.error("Failed to load YOLO model. Please ensure the model file is available.")

# --- Video Frame Callback ---
def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")

    # Run YOLOv8 tracking
    results = model.track(
        img,
        persist=True,
        conf=0.5,
        verbose=False
    )

    # 1. Object Counting Logic
    annotated_frame = results[0].plot()
    boxes = results[0].boxes
    
    class_counts = {}
    alert_detected = False

    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            
            # Count the object class
            if cls_name not in class_counts:
                class_counts[cls_name] = 0
            class_counts[cls_name] += 1
            
            # 2. Trigger Alerts for specific objects
            if cls_name == target_object:
                alert_detected = True
    
    # Push the counts to the UI state
    st.session_state["current_counts"] = class_counts
    st.session_state["alert_triggered"] = alert_detected

    # 3. Save frame as image feature
    if st.session_state.get("save_frame_flag", False):
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"{SAVE_DIR}/frame_{timestamp}.jpg"
        cv2.imwrite(filename, annotated_frame)
        st.session_state["save_frame_flag"] = False # Reset flag

    return av.VideoFrame.from_ndarray(annotated_frame, format="bgr24")

# --- Streamlit Layout ---
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    webrtc_streamer(
        key="object-detection",
        video_frame_callback=video_frame_callback,
        async_processing=True,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={"video": True, "audio": False},
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("#### 🎯 Active Detections")
    
    # Display updated metrics from the callback
    if "current_counts" in st.session_state:
        for obj, count in st.session_state["current_counts"].items():
            st.metric(label=obj.capitalize(), value=count)
    else:
        st.info("Start the camera to see metrics.")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Alert display box
    st.markdown("#### ⚠️ Security & Alerts")
    if st.session_state.get("alert_triggered", False):
        st.error(f"🚨 ALERT: {target_object.upper()} DETECTED!")
    else:
        st.success("All clear.")
        
    st.markdown("</div>", unsafe_allow_html=True)