import os
import sys
import cv2
import gradio as gr
from ultralytics import YOLO

# ---------------------------------------------------
# Get model path (works for Python & PyInstaller)
# ---------------------------------------------------

def resource_path(relative_path):
    """
    Get absolute path to resource.
    Works for development and PyInstaller executable.
    """
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, relative_path)


MODEL_PATH = resource_path("best.pt")

# ---------------------------------------------------
# Load YOLO model once
# ---------------------------------------------------

model = YOLO(MODEL_PATH)

# ---------------------------------------------------
# Prediction Function
# ---------------------------------------------------

def detect_bubbles(image):

    results = model.predict(
        source=image,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    # Draw bounding boxes
    annotated = result.plot()

    # Convert BGR -> RGB
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    # Prepare confidence text
    if len(result.boxes) == 0:
        text = "✅ No bubble detected."

    else:

        lines = []

        for i, box in enumerate(result.boxes):

            conf = float(box.conf)

            lines.append(
                f"Bubble {i+1}: {conf*100:.2f}%"
            )

        text = "\n".join(lines)

    return annotated, text


# ---------------------------------------------------
# Build UI
# ---------------------------------------------------

demo = gr.Interface(
    fn=detect_bubbles,

    inputs=gr.Image(
        type="numpy",
        label="Upload Glass Image"
    ),

    outputs=[
        gr.Image(label="Prediction"),
        gr.Textbox(label="Detection Confidence")
    ],

    title="Glass Bubble Detection",

    description="Upload a glass image to detect bubble defects."
)

# ---------------------------------------------------
# Launch
# ---------------------------------------------------

if __name__ == "__main__":
    demo.launch()