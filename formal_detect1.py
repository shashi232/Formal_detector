import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import time
from collections import deque
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['STREAMLIT_SERVER_HEADLESS'] = 'true'

# Only import model after environment setup
from model import FormalClothingDetector


class PersonDetector:
    """Detect person using HOG or Haar Cascade"""
    def __init__(self):
        try:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.detector_type = 'HOG'
        except Exception as e:
            self.detector_type = None
        
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_fullbody.xml'
            self.body_cascade = cv2.CascadeClassifier(cascade_path)
            if self.body_cascade.empty():
                self.body_cascade = None
        except Exception as e:
            self.body_cascade = None
    
    def detect(self, frame):
        """Detect persons in frame and return bounding boxes"""
        persons = []
        
        if self.detector_type == 'HOG':
            try:
                small_frame = cv2.resize(frame, (640, 480))
                scale = frame.shape[1] / 640
                
                boxes, weights = self.hog.detectMultiScale(
                    small_frame, 
                    winStride=(8, 8),
                    padding=(4, 4),
                    scale=1.05,
                    useMeanshiftGrouping=False
                )
                
                for (x, y, w, h) in boxes:
                    x, y, w, h = int(x*scale), int(y*scale), int(w*scale), int(h*scale)
                    persons.append((x, y, w, h))
            except Exception as e:
                pass
        
        if len(persons) == 0 and self.body_cascade is not None:
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                bodies = self.body_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=3, minSize=(80, 120)
                )
                for (x, y, w, h) in bodies:
                    persons.append((x, y, w, h))
            except Exception as e:
                pass
        
        return persons


class StreamlitFormalDetector:
    """Streamlit-optimized version of LiveFormalDetector"""
    def __init__(self, detector):
        self.detector = detector
        self.person_detector = PersonDetector()
        self.prediction_history = deque(maxlen=10)
        self.last_prediction_time = 0
        self.prediction_interval = 0.3
        self.current_result = None
        self.detected_persons = []
        
    def get_stable_prediction(self):
        """Get stable prediction based on history"""
        if len(self.prediction_history) == 0:
            return None
        
        formal_count = sum(1 for p in self.prediction_history if p['label'] == 'formal')
        informal_count = len(self.prediction_history) - formal_count
        
        if formal_count > informal_count:
            avg_conf = np.mean([p['confidence'] for p in self.prediction_history if p['label'] == 'formal'])
            return {'label': 'formal', 'confidence': avg_conf}
        else:
            avg_conf = np.mean([p['confidence'] for p in self.prediction_history if p['label'] == 'informal'])
            return {'label': 'informal', 'confidence': avg_conf}
    
    def process_frame(self, frame, predict=True, show_boxes=True):
        """Process frame with person detection and clothing classification"""
        current_time = time.time()
        
        # Detect persons
        self.detected_persons = self.person_detector.detect(frame)
        
        # Run prediction
        if predict and (current_time - self.last_prediction_time) >= self.prediction_interval:
            try:
                result = self.detector.predict_from_frame(frame)
                self.prediction_history.append(result)
                self.current_result = self.get_stable_prediction()
                self.last_prediction_time = current_time
            except Exception as e:
                print(f"Prediction error: {e}")
        
        # Draw overlays
        if show_boxes:
            frame = self.draw_overlay(frame)
        
        return frame
    
    def draw_overlay(self, frame):
        """Draw bounding boxes and labels on frame"""
        if self.current_result:
            label = self.current_result['label']
            color = (0, 255, 0) if label == 'formal' else (255, 165, 0)
        else:
            color = (128, 128, 128)
        
        # Draw person boxes
        for i, (x, y, w, h) in enumerate(self.detected_persons):
            # Draw corner rectangles
            thickness = 3
            length = 30
            
            # Top-left
            cv2.line(frame, (x, y), (x + length, y), color, thickness)
            cv2.line(frame, (x, y), (x, y + length), color, thickness)
            
            # Top-right
            cv2.line(frame, (x + w, y), (x + w - length, y), color, thickness)
            cv2.line(frame, (x + w, y), (x + w, y + length), color, thickness)
            
            # Bottom-left
            cv2.line(frame, (x, y + h), (x + length, y + h), color, thickness)
            cv2.line(frame, (x, y + h), (x, y + h - length), color, thickness)
            
            # Bottom-right
            cv2.line(frame, (x + w, y + h), (x + w - length, y + h), color, thickness)
            cv2.line(frame, (x + w, y + h), (x + w, y + h - length), color, thickness)
            
            # Draw label background
            label_height = 35
            overlay = frame.copy()
            cv2.rectangle(overlay, (x, y - label_height), (x + w, y), color, -1)
            frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
            
            # Draw label text
            if self.current_result:
                person_label = f"Person {i+1}: {self.current_result['label'].upper()}"
                conf = self.current_result['confidence']
                label_text = f"{person_label} ({conf:.0%})"
                cv2.putText(frame, label_text, (x + 10, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            else:
                cv2.putText(frame, f"Person {i+1}", (x + 10, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame


def main():
    # Page config
    st.set_page_config(
        page_title="Formal Clothing Detector",
        page_icon="👔",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            background: linear-gradient(90deg, #1E88E5, #43A047);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        .sub-header {
            text-align: center;
            color: #666;
            margin-bottom: 2rem;
            font-size: 1.2rem;
        }
        .stButton>button {
            width: 100%;
            background-color: #1E88E5;
            color: white;
            border-radius: 10px;
            padding: 10px;
            font-weight: bold;
        }
        .stButton>button:hover {
            background-color: #1565C0;
        }
        div[data-testid="metric-container"] {
            background-color: #f0f2f6;
            border-radius: 10px;
            padding: 15px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        </style>
        """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<div class="main-header">👔 Formal Clothing Detector</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-powered clothing classification with person detection</div>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'detector' not in st.session_state:
        st.session_state.detector = None
    if 'live_detector' not in st.session_state:
        st.session_state.live_detector = None
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    
    # Load model
    if not st.session_state.model_loaded:
        with st.spinner("🔄 Loading AI model..."):
            try:
                @st.cache_resource
                def load_model():
                    detector = FormalClothingDetector()
                    detector.load_model('formal_detector.h5')
                    return detector
                
                st.session_state.detector = load_model()
                st.session_state.live_detector = StreamlitFormalDetector(st.session_state.detector)
                st.session_state.model_loaded = True
                st.success("✅ Model loaded successfully!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error loading model: {e}")
                st.info("Please ensure 'formal_detector.h5' is in the same directory.")
                st.stop()
    
    # Sidebar
    st.sidebar.title("⚙️ Settings")
    mode = st.sidebar.radio(
        "Select Mode",
        ["📸 Image Upload", "🎬 Video Upload", "📷 Webcam"],
        index=0
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎯 Detection Settings")
    confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)
    show_detections = st.sidebar.checkbox("Show Person Bounding Boxes", value=True)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ℹ️ About")
    st.sidebar.info("""
    **Formal Clothing Detector v1.0**
    
    This application uses:
    - HOG for person detection
    - Deep learning for clothing classification
    - Real-time processing
    
    **Classification:**
    - 👔 Formal: Suits, dress shirts, ties
    - 👕 Informal: Casual wear, t-shirts
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Stats")
    if st.session_state.live_detector and st.session_state.live_detector.current_result:
        result = st.session_state.live_detector.current_result
        st.sidebar.metric("Current Classification", result['label'].upper())
        st.sidebar.metric("Confidence", f"{result['confidence']:.1%}")
    
    # Main content area
    if mode == "📸 Image Upload":
        st.header("📸 Image Upload Mode")
        st.markdown("Upload an image to detect people and classify their clothing.")
        
        uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'], key="image_uploader")
        
        if uploaded_file is not None:
            # Read image
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if image is None:
                st.error("❌ Error loading image. Please try another file.")
                return
            
            # Create columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📥 Original Image")
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            with col2:
                st.subheader("🔍 Detection Results")
                
                # Process image
                with st.spinner("🔍 Analyzing image..."):
                    processed_frame = st.session_state.live_detector.process_frame(
                        image.copy(), 
                        predict=True, 
                        show_boxes=show_detections
                    )
                
                st.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Display metrics
            st.markdown("---")
            st.subheader("📊 Analysis Results")
            
            if st.session_state.live_detector.current_result:
                result = st.session_state.live_detector.current_result
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    label_emoji = "👔" if result['label'] == 'formal' else "👕"
                    st.metric(
                        label="Classification",
                        value=f"{label_emoji} {result['label'].upper()}"
                    )
                
                with col2:
                    st.metric(
                        label="Confidence",
                        value=f"{result['confidence']:.1%}"
                    )
                
                with col3:
                    st.metric(
                        label="Persons Detected",
                        value=len(st.session_state.live_detector.detected_persons)
                    )
                
                with col4:
                    status = "HIGH" if result['confidence'] >= confidence_threshold else "LOW"
                    st.metric(
                        label="Confidence Status",
                        value=status
                    )
                
                # Progress bar
                st.markdown("**Confidence Level:**")
                st.progress(result['confidence'])
                
                # Status message
                st.markdown("---")
                if result['confidence'] >= confidence_threshold:
                    if result['label'] == 'formal':
                        st.success("✅ **Formal attire detected** with high confidence!")
                    else:
                        st.info("ℹ️ **Informal/casual attire detected**.")
                else:
                    st.warning("⚠️ **Low confidence detection**. Try a clearer image with better lighting.")
                
                # Download button
                _, download_result = cv2.imencode('.jpg', processed_frame)
                st.download_button(
                    label="📥 Download Result",
                    data=download_result.tobytes(),
                    file_name="formal_detection_result.jpg",
                    mime="image/jpeg"
                )
    
    elif mode == "🎬 Video Upload":
        st.header("🎬 Video Upload Mode")
        st.markdown("Upload a video file to process and analyze clothing in real-time.")
        
        uploaded_video = st.file_uploader("Choose a video...", type=['mp4', 'avi', 'mov', 'mkv'], key="video_uploader")
        
        if uploaded_video is not None:
            # Save uploaded video to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())
            tfile.close()
            
            # Open video
            cap = cv2.VideoCapture(tfile.name)
            
            if not cap.isOpened():
                st.error("❌ Could not open video file.")
                return
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Frames", total_frames)
            col2.metric("FPS", fps)
            col3.metric("Resolution", f"{width}x{height}")
            
            st.markdown("---")
            
            # Process video button
            if st.button("🎬 Process Video", type="primary"):
                stframe = st.empty()
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                metrics_placeholder = st.empty()
                
                frame_count = 0
                process_every_n_frames = 2  # Process every 2nd frame for speed
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to beginning
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    
                    if not ret:
                        break
                    
                    frame_count += 1
                    
                    # Process frame
                    if frame_count % process_every_n_frames == 0:
                        processed_frame = st.session_state.live_detector.process_frame(
                            frame, 
                            predict=True, 
                            show_boxes=show_detections
                        )
                        stframe.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
                        
                        # Update metrics
                        if st.session_state.live_detector.current_result:
                            result = st.session_state.live_detector.current_result
                            with metrics_placeholder.container():
                                col1, col2, col3 = st.columns(3)
                                col1.metric("Classification", result['label'].upper())
                                col2.metric("Confidence", f"{result['confidence']:.1%}")
                                col3.metric("Persons", len(st.session_state.live_detector.detected_persons))
                    
                    # Update progress
                    progress = frame_count / total_frames
                    progress_bar.progress(progress)
                    status_text.text(f"Processing frame {frame_count}/{total_frames} ({progress*100:.1f}%)")
                
                cap.release()
                os.unlink(tfile.name)  # Clean up temp file
                
                st.success("✅ Video processing complete!")
                
                # Display final results
                if st.session_state.live_detector.current_result:
                    st.balloons()
    
    elif mode == "📷 Webcam":
        st.header("📷 Webcam Mode")
        st.markdown("📸 Use your webcam to capture and analyze images in real-time.")
        
        # Camera input
        camera_photo = st.camera_input("Take a photo", key="camera")
        
        if camera_photo is not None:
            # Read image
            image = Image.open(camera_photo)
            image = np.array(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Create columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📸 Captured Image")
                st.image(camera_photo, use_container_width=True)
            
            with col2:
                st.subheader("🔍 Detection Results")
                
                # Process image
                with st.spinner("🔍 Analyzing..."):
                    processed_frame = st.session_state.live_detector.process_frame(
                        image.copy(), 
                        predict=True, 
                        show_boxes=show_detections
                    )
                
                st.image(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # Display metrics
            st.markdown("---")
            
            if st.session_state.live_detector.current_result:
                result = st.session_state.live_detector.current_result
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    label_emoji = "👔" if result['label'] == 'formal' else "👕"
                    st.metric("Classification", f"{label_emoji} {result['label'].upper()}")
                
                with col2:
                    st.metric("Confidence", f"{result['confidence']:.1%}")
                
                with col3:
                    st.metric("Persons Detected", len(st.session_state.live_detector.detected_persons))
                
                st.progress(result['confidence'])
                
                # Status
                if result['confidence'] >= confidence_threshold:
                    if result['label'] == 'formal':
                        st.success("✅ Formal attire detected!")
                    else:
                        st.info("Informal attire detected.")
                else:
                    st.warning("Low confidence. Try better lighting.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #666; padding: 20px;'>
            <p>Made with ❤️ using Streamlit, OpenCV, and TensorFlow</p>
            <p>👔 Formal Clothing Detector v1.0 | © 2025</p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()