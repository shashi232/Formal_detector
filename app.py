import streamlit as st
import cv2
import numpy as np
import os
import tempfile
from model import FormalClothingDetector
from formal_detect1 import LiveFormalDetector
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av

# --- Page Configuration ---
st.set_page_config(
    page_title="Formal Clothing Detector",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Model Loading ---
@st.cache_resource
def load_model():
    """Load the clothing detector model, caching it for performance."""
    try:
        detector = FormalClothingDetector()
        detector.load_model('formal_detector.h5')
        return detector
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.error("Please ensure 'formal_detector.h5' is in the same directory.")
        return None

detector_model = load_model()

# --- WebRTC Video Transformer ---
class VideoProcessor(VideoTransformerBase):
    def __init__(self):
        self.live_detector = LiveFormalDetector(detector_model)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # Convert av.VideoFrame to numpy array (BGR format)
        img = frame.to_ndarray(format="bgr24")

        # Process the frame using the existing logic
        processed_img = self.live_detector.process_frame(img, predict=True)

        # Convert back to av.VideoFrame
        return av.VideoFrame.from_ndarray(processed_img, format="bgr24")


# --- UI Components ---
st.title("👔 Formal Clothing Detector")
st.markdown(
    "Upload an image, a video, or use your webcam to classify attire as **Formal** or **Informal**."
)

if detector_model:
    tab1, tab2, tab3 = st.tabs(["🖼️ Image", "🎬 Video", "📸 Webcam"])

    # --- Image Tab ---
    with tab1:
        st.header("Analyze a Single Image")
        uploaded_image = st.file_uploader(
            "Choose an image file", type=["jpg", "jpeg", "png"]
        )

        if uploaded_image is not None:
            # Convert the file to an opencv image.
            file_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
            opencv_image = cv2.imdecode(file_bytes, 1)
            
            st.image(opencv_image, channels="BGR", caption="Uploaded Image")

            if st.button("Analyze Image", key="analyze_img"):
                with st.spinner("Analyzing..."):
                    # The predict_from_frame method is more direct
                    result = detector_model.predict_from_frame(opencv_image)
                    label = result['label'].upper()
                    confidence = result['confidence']
                    
                    color = "green" if result['label'] == 'formal' else "orange"
                    st.metric(
                        label="Classification Result",
                        value=label,
                        delta=f"{confidence:.1%} Confidence",
                        delta_color="normal" # or "inverse" or "off"
                    )
                    st.progress(confidence)

    # --- Video Tab ---
    with tab2:
        st.header("Process a Video File")
        uploaded_video = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi"])

        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())
            
            st.video(tfile.name)

            if st.button("Process Video", key="process_vid"):
                st.info("Video processing can take a while. Please wait.")
                live_detector = LiveFormalDetector(detector_model)
                
                cap = cv2.VideoCapture(tfile.name)
                st_frame = st.empty()

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Process frame and draw overlays
                    processed_frame = live_detector.process_frame(frame, predict=True)
                    
                    # Display frame in Streamlit
                    st_frame.image(processed_frame, channels="BGR", use_column_width=True)
                
                cap.release()
                os.remove(tfile.name)
                st.success("Video processing complete!")

    # --- Webcam Tab ---
    with tab3:
        st.header("Live Webcam Analysis")
        st.info("Click 'START' to begin the live video stream from your webcam.")
        
        webrtc_streamer(
            key="live-detection",
            video_processor_factory=VideoProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            rtc_configuration={ # Needed for deployment
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            }
        )
        st.markdown("The video stream includes all the rich overlays from the original script, showing classification, confidence, and detected persons.")
else:
    st.warning("Model could not be loaded. Application functionality is disabled.")

st.sidebar.title("About")
st.sidebar.info(
    "This application uses a Convolutional Neural Network (CNN) to classify clothing as formal or informal. It's built with TensorFlow, OpenCV, and Streamlit."
)
