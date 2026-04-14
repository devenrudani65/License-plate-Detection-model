import streamlit as st
import cv2 
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageEnhance 
import os
import tempfile
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from datetime import datetime 

# -----------------------------
# App setup
# -----------------------------
st.title("License Plate Detection Model 🚀")
os.makedirs("temp", exist_ok=True)

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("Options")

model_choice = st.sidebar.selectbox(
    "Choose YOLO Model",
    ["Custom Model (best.pt)", "Pretrained YOLOv8n", "Pretrained YOLOv8s"]
)

try:
    if model_choice == "Custom Model (best.pt)":
        model = YOLO("D:\\License_plate\\License_plate\\best.pt")

    elif model_choice == "Pretrained YOLOv8n":
        model = YOLO('yolov8n.pt')
    else:
        model = YOLO('yolov8s.pt')
except Exception as e:
    st.error(f"Error loading YOLO model: {e}")

use_webcam = st.sidebar.checkbox("Use Webcam for Real-time Detection", False)
show_boxes = st.sidebar.checkbox("Show Bounding Boxes", True)
apply_grayscale = st.sidebar.checkbox("Convert Image to Grayscale", False)
brightness_factor = st.sidebar.slider("Brightness", 0.5, 2.0, 1.0, 0.1)
contrast_factor = st.sidebar.slider("Contrast", 0.5, 2.0, 1.0, 0.1)
sharpness_factor = st.sidebar.slider("Sharpness", 0.5, 2.0, 1.0, 0.1)
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

uploaded_file = st.file_uploader(
    "Upload an image/video",
    type=["jpg", "jpeg", "png", "bmp"]
)

# -----------------------------
# Helpers
# -----------------------------
def preprocess_image(image_path):
    img = Image.open(image_path)
    if apply_grayscale:
        img = img.convert("L").convert("RGB")
    if brightness_factor != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness_factor)
    if contrast_factor != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)
    if sharpness_factor != 1.0:
        img = ImageEnhance.Sharpness(img).enhance(sharpness_factor)
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    img.save(temp_file.name)
    return temp_file.name

def predict_and_save_image(path_test_car, output_image_path, conf_thresh=0.5, prefix="upload"):
    os.makedirs("temp", exist_ok=True)
    results = model.predict(path_test_car, device='cpu', conf=conf_thresh)
    image = cv2.imread(path_test_car)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    detections = []
    cropped_plates = []

    for result in results:
        class_counts = {}
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            if confidence >= conf_thresh and show_boxes:
                label = model.names[class_id]
                class_counts[label] = class_counts.get(label, 0) + 1
                det_label = f"{label}_{class_counts[label]}"
                detections.append((det_label, confidence * 100))

                crop_img = image[y1:y2, x1:x2]
                crop_path = os.path.join("temp", f"{prefix}_{det_label}.jpg")
                cv2.imwrite(crop_path, cv2.cvtColor(crop_img, cv2.COLOR_RGB2BGR))
                cropped_plates.append((det_label, crop_path))

                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, f'{label} {confidence*100:.2f}%',
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 0, 0), 2)

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_image_path, image_bgr)
    return output_image_path, results, detections, cropped_plates

def plot_conf_bar(labels, conf_vals, title="YOLO Detection Confidence per Instance"):
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, conf_vals, edgecolor='black')
    ax.set_xlabel("Detection Instance")
    ax.set_ylabel("Confidence (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    for bar, lbl in zip(bars, labels):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                lbl, ha='center', fontsize=8, color='black')
    return fig

def generate_pdf(detections, cropped_plates, pdf_path, title="YOLO Detection Report"):
    label_to_path = {lbl: p for lbl, p in cropped_plates}
    c = canvas.Canvas(pdf_path, pagesize=letter)

    c.setFont("Times-Roman", 16)
    c.drawString(72, 760, title)
    c.setFont("Times-Roman", 10)
    c.drawString(72, 745, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    y = 720
    for det, conf in detections:
        if y < 120:
            c.showPage()
            c.setFont("Times-Roman", 16)
            c.drawString(72, 760, title + " (cont.)")
            c.setFont("Times-Roman", 10)
            y = 720
        c.setFont("Times-Roman", 12)
        c.drawString(72, y, f"{det}: {conf:.2f}%")
        if det in label_to_path and os.path.exists(label_to_path[det]):
            try:
                c.drawImage(label_to_path[det], 300, y-20, width=160, height=60, preserveAspectRatio=True, mask='auto')
            except Exception:
                pass
        y -= 90

    c.save()
    return pdf_path

def display_results(detections, cropped_plates, context="upload", pdf_enabled=True):
    if not detections:
        return

    st.subheader(f"Detection Results Table ({context})")
    table_data = [{"Detection": det, "Confidence": f"{conf:.2f}%"} for det, conf in detections]
    st.table(table_data)

    st.subheader(f"Detected Number Plates ({context})")
    for idx, (det_label, crop_path) in enumerate(cropped_plates):
        st.image(crop_path, caption=det_label, width=220)
        if os.path.exists(crop_path):
            with open(crop_path, "rb") as f:
                st.download_button(
                    f"Download {det_label}",
                    f,
                    file_name=f"{det_label}.jpg",
                    key=f"{context}_download_{idx}"
                )

    st.subheader(f"Detection Confidence Analysis ({context})")
    labels = [det for det, _ in detections]
    conf_vals = [conf for _, conf in detections]
    fig = plot_conf_bar(labels, conf_vals)
    st.pyplot(fig)

    if pdf_enabled:
        st.markdown("### Report")
        if st.button("Generate PDF Report", key=f"{context}_generate_pdf"):
            pdf_path = os.path.join("temp", f"{context}_detection_report.pdf")
            pdf_file = generate_pdf(detections, cropped_plates, pdf_path,
                                    title=f"YOLO Detection Report - {context}")
            with open(pdf_file, "rb") as f:
                st.download_button(
                    "Download Report PDF",
                    f,
                    file_name=f"{context}_report.pdf",
                    key=f"{context}_download_report_pdf"
                )

# -----------------------------
# File upload flow
# -----------------------------
if uploaded_file is not None:
    os.makedirs("temp", exist_ok=True)
    input_path = os.path.join("temp", uploaded_file.name)
    output_path = os.path.join("temp", f"output_{uploaded_file.name}")
    with open(input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    processed_input = preprocess_image(input_path)
    st.write("Processing...")

    result_path, results, detections, cropped_plates = predict_and_save_image(
        processed_input, output_path, confidence_threshold, prefix="upload"
    )

    if input_path.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        with open(result_path, 'rb') as vf:
            vbytes = vf.read()
        st.video(vbytes)
        st.download_button("Download Processed Video", vbytes,
                           file_name=f"processed_{uploaded_file.name}",
                           key="upload_video_download")
    else:
        st.image(result_path)
        with open(result_path, "rb") as file:
            st.download_button(
                label="Download Processed Image",
                data=file,
                file_name=f"processed_{uploaded_file.name}",
                mime="image/png",
                key="upload_image_download"
            )

    if detections:
        display_results(detections, cropped_plates, context="upload", pdf_enabled=True)

# =========================
# REAL-TIME WEBCAM DETECTION
# =========================
if use_webcam:
    st.subheader("Real-time Webcam Detection")
    run = st.checkbox("Start Webcam", key="start_webcam")
    FRAME_WINDOW = st.image([])
    stats_placeholder = st.empty()

    if "webcam_best_confidences" not in st.session_state:
        st.session_state.webcam_best_confidences = {}
    if "webcam_best_crops" not in st.session_state:
        st.session_state.webcam_best_crops = {}

    if run:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("Could not open webcam.")
        else:
            while run:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to capture from webcam")
                    break

                raw_path = "temp/webcam_raw.jpg"
                cv2.imwrite(raw_path, frame)

                processed_frame_path = preprocess_image(raw_path)

                results = model.predict(processed_frame_path, device='cpu', conf=confidence_threshold)
                image = cv2.imread(processed_frame_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                class_counts = {}
                best_conf = dict(st.session_state.webcam_best_confidences)
                best_crops = dict(st.session_state.webcam_best_crops)

                for result in results:
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        label = model.names[class_id]
                        class_counts[label] = class_counts.get(label, 0) + 1
                        det_label = f"{label}_{class_counts[label]}"

                        new_conf = confidence * 100
                        if det_label not in best_conf or new_conf > best_conf[det_label]:
                            best_conf[det_label] = new_conf
                            crop_img = image[y1:y2, x1:x2]
                            crop_path = os.path.join("temp", f"webcam_{det_label}.jpg")
                            cv2.imwrite(crop_path, cv2.cvtColor(crop_img, cv2.COLOR_RGB2BGR))
                            best_crops[det_label] = crop_path

                        if show_boxes:
                            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            disp_conf = best_conf.get(det_label, new_conf)
                            cv2.putText(image, f'{det_label} {disp_conf:.2f}%',
                                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.7, (255, 0, 0), 2)

                # Save processed annotated frame
                processed_out_path = "temp/webcam_processed.jpg"
                cv2.imwrite(processed_out_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

                st.session_state.webcam_best_confidences = best_conf
                st.session_state.webcam_best_crops = best_crops

                FRAME_WINDOW.image(image)

                run = st.session_state.get("start_webcam", False)

            cap.release()
            st.success("Webcam stopped. Frozen best results are available below.")

    best_conf = st.session_state.get("webcam_best_confidences", {})
    best_crops = st.session_state.get("webcam_best_crops", {})
    if best_conf:
        detections_frozen = sorted(best_conf.items(), key=lambda x: -x[1])
        cropped_frozen = [(lbl, best_crops.get(lbl, "")) for lbl, _ in detections_frozen]
        display_results(detections_frozen, cropped_frozen, context="webcam", pdf_enabled=True)

        if os.path.exists("temp/webcam_processed.jpg"):
            with open("temp/webcam_processed.jpg", "rb") as f:
                st.download_button(
                    "Download Processed Webcam Image",
                    f,
                    file_name="processed_webcam_snapshot.jpg",
                    key="webcam_image_download"
                )
