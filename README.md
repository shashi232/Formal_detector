# 👔 Formal Clothing Detector (Streamlit Web App)

This project provides an AI-powered web application to detect people and classify their attire as "Formal" or "Informal". Built with Streamlit, TensorFlow, and OpenCV, it offers a user-friendly interface for analyzing images, processing video files, and capturing snapshots from a webcam.

<!-- It's recommended to add a screenshot or GIF of the application in action here -->
<!-- ![App Screenshot](link_to_your_screenshot.png) -->

## Features

- **Multi-Modal Input**:
  - **🖼️ Image Upload**: Analyze static images (`.jpg`, `.png`).
  - **🎬 Video Upload**: Process entire video files (`.mp4`, `.avi`) and see frame-by-frame analysis.
  - **📷 Webcam Capture**: Use your webcam to take a snapshot for instant classification.
- **AI-Powered Classification**: Utilizes a Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify clothing.
- **Person Detection**: Automatically identifies people in the frame using a Histogram of Oriented Gradients (HOG) detector, with a Haar Cascade fallback.
- **Rich & Interactive UI**:
  - Clean, modern interface built with Streamlit.
  - Displays bounding boxes around detected individuals.
  - Shows classification results (`Formal`/`Informal`), confidence scores, and person count.
  - Allows downloading of the analyzed image with overlays.
- **Stable Predictions**: Averages recent predictions to provide a more stable and reliable classification result, reducing flicker.

## How It Works

1.  **Model Loading**: The application starts by loading a pre-trained Keras/TensorFlow model (`formal_detector.h5`).
2.  **User Input**: The user selects a mode (Image, Video, or Webcam) from the sidebar.
3.  **Person Detection**: For the given input, the `PersonDetector` class first attempts to locate people using a HOG detector. If it fails, it falls back to a Haar Cascade classifier.
4.  **Clothing Classification**: The image frame is passed to the loaded CNN model (`FormalClothingDetector`), which predicts whether the attire is `formal` or `informal`.
5.  **Prediction Smoothing**: To ensure a stable output, especially for video, the `StreamlitFormalDetector` class maintains a history of the last 10 predictions. The final displayed result is a smoothed average from this history.
6.  **Rendering**: The application uses OpenCV to draw bounding boxes and classification labels on the image/frame. Streamlit is used to render the web interface, display the results, and provide interactive widgets.

## Requirements

The project is built with Python and relies on the following libraries:

- `streamlit`
- `tensorflow`
- `opencv-python`
- `numpy`
- `Pillow`

You will also need the pre-trained model file:
- `formal_detector.h5`

And the training dataset (if you wish to retrain the model):
- A `data/train` directory with `formal` and `informal` subdirectories containing images.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/shashi232/Formal_detector.git
    cd Formal_detecter
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    # On macOS/Linux:
    source venv/bin/activate
    # On Windows:
    # venv\Scripts\activate
    ```

3.  **Install the required packages:**
    A `requirements.txt` file is recommended. You can create one with:
    ```bash
    pip install streamlit tensorflow opencv-python numpy Pillow
    pip freeze > requirements.txt
    ```
    Then, install from the file:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the model:**
    Ensure the `formal_detector.h5` model file is present in the project's root directory. If you don't have it, you must train one first (see below).

## Usage

To run the Streamlit web application, execute the following command in your terminal from the project's root directory:

```bash
streamlit run formal_detect1.py
```

Your web browser will automatically open a new tab with the application running.

1.  Use the sidebar to select the desired mode: **Image Upload**, **Video Upload**, or **Webcam**.
2.  Follow the on-screen instructions to upload a file or capture a photo.
3.  View the analysis and classification results in the main panel.

## Model Training

If you want to train the model from scratch, you can use the `model.py` script.

1.  **Organize your dataset**:
    - Create a directory structure like this:
      ```
      data/
      └── train/
          ├── formal/
          │   ├── image1.jpg
          │   └── image2.png
          └── informal/
              ├── image3.jpg
              └── image4.jpeg
      ```
    - Update the `TRAIN_PATH` variable in `model.py` to point to your `data/train` directory.

2.  **Run the training script**:
    ```bash
    python model.py
    ```

This will build the CNN, train it on your dataset, and save the best-performing model as `formal_detector.h5` in the root directory.
