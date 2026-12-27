import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO

st.set_page_config(page_title="Aquanix | Microplastic Screening", page_icon="🔬", layout="wide")

st.markdown("""
<style>
.main {background: #f7fbfc;}
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg,#073b4c,#118ab2); padding: 1.5rem 1.8rem;
       border-radius: 16px; color: white; margin-bottom: 1rem;}
.hero h1 {color:white; margin:0; letter-spacing:1px;}
.hero p {color:#e7f7fb; margin:.35rem 0 0 0;}
.metric-card {background:white; border:1px solid #dcebef; padding:1rem; border-radius:12px;}
.small-note {color:#58727a; font-size:.9rem;}
</style>
<div class="hero">
  <h1>🔬 AQUANIX</h1>
  <p>Image-based screening of suspected microplastic particles in water · Prototype v1.0</p>
</div>
""", unsafe_allow_html=True)

st.write("Upload a microscope image, calibrate its scale, and screen the image for particle-like objects.")
st.info("Research prototype: detections are candidates for human review, not confirmed microplastics. Image appearance cannot establish polymer chemistry.")

with st.sidebar:
    st.header("⚙️ Detection settings")
    polarity = st.radio("Particle appearance", ["Dark particles on light background", "Light particles on dark background"])
    min_area = st.slider("Minimum object area (pixels)", 3, 1000, 25, 1)
    max_area = st.slider("Maximum object area (pixels)", 100, 50000, 20000, 100)
    st.caption("Adjust these settings if the image contains dust, debris, or uneven illumination.")
    st.divider()
    st.subheader("📏 Size calibration")
    calibration_mode = st.radio("Calibration method", ["Known scale bar", "Known micrometres per pixel", "Not calibrated"])
    um_per_px = None
    if calibration_mode == "Known scale bar":
        px_length = st.number_input("Scale bar length in image (pixels)", min_value=1.0, value=100.0, step=1.0)
        real_length = st.number_input("Scale bar represents (µm)", min_value=0.001, value=100.0, step=1.0)
        um_per_px = real_length / px_length
        st.caption(f"Calculated scale: {um_per_px:.5g} µm/pixel")
    elif calibration_mode == "Known micrometres per pixel":
        um_per_px = st.number_input("Micrometres per pixel (µm/px)", min_value=0.000001, value=1.0, format="%.6f")
    else:
        st.caption("Results will be reported in pixels only.")

uploaded = st.file_uploader("Choose a microscope image", type=["png", "jpg", "jpeg", "tif", "tiff"])

def classify_shape(contour, area, perimeter, w, h):
    aspect = max(w, h) / max(1, min(w, h))
    circularity = (4 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0
    if aspect >= 3.0:
        label = "Fiber-like"
    elif circularity >= 0.72 and aspect < 1.5:
        label = "Rounded / bead-like"
    elif solidity < 0.75:
        label = "Irregular fragment-like"
    else:
        label = "Fragment / film-like"
    return label, aspect, circularity, solidity

if uploaded:
    try:
        pil = Image.open(uploaded).convert("RGB")
        rgb = np.array(pil)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("Original image")
            st.image(rgb, use_container_width=True)

        # Otsu thresholding; polarity is chosen by the user.
        if polarity == "Dark particles on light background":
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Remove isolated specks and smooth tiny gaps.
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        annotated = bgr.copy()
        rows = []
        particle_id = 0
        for contour in contours:
            area_px = cv2.contourArea(contour)
            if area_px < min_area or area_px > max_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            x, y, w, h = cv2.boundingRect(contour)
            if w < 2 or h < 2:
                continue
            particle_id += 1
            label, aspect, circularity, solidity = classify_shape(contour, area_px, perimeter, w, h)
            equivalent_diameter_px = np.sqrt(4 * area_px / np.pi)
            row = {
                "Particle": particle_id,
                "Appearance category": label,
                "Area (px²)": round(area_px, 2),
                "Width (px)": w,
                "Height (px)": h,
                "Equivalent diameter (px)": round(equivalent_diameter_px, 2),
                "Aspect ratio": round(aspect, 2),
                "Circularity": round(circularity, 2),
                "Solidity": round(solidity, 2),
                "Centroid X (px)": int(x + w / 2),
                "Centroid Y (px)": int(y + h / 2)
            }
            if um_per_px is not None:
                row["Equivalent diameter (µm)"] = round(equivalent_diameter_px * um_per_px, 3)
                row["Width (µm)"] = round(w * um_per_px, 3)
                row["Height (µm)"] = round(h * um_per_px, 3)
                row["Area (µm²)"] = round(area_px * um_per_px**2, 3)
            rows.append(row)
            cv2.drawContours(annotated, [contour], -1, (0, 180, 90), 2)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (255, 120, 0), 1)
            cv2.putText(annotated, str(particle_id), (x, max(15, y-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

        with col2:
            st.subheader("Detected candidate particles")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.caption("Green outlines and numbered labels show objects selected by the current image-processing settings.")

        st.divider()
        st.subheader("📊 Screening summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Candidate objects", len(rows))
        m2.metric("Image resolution", f"{rgb.shape[1]} × {rgb.shape[0]} px")
        m3.metric("Calibration", f"{um_per_px:.5g} µm/px" if um_per_px is not None else "Not set")

        if rows:
            df = pd.DataFrame(rows)
            st.subheader("Particle measurements")
            st.dataframe(df, use_container_width=True, hide_index=True)
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download measurements (CSV)", csv, "aquanix_particle_results.csv", "text/csv")
            st.caption("Shape labels are heuristic descriptions based on 2D appearance. They are not confirmed microplastic types or polymer identities.")
        else:
            st.warning("No candidate objects found with the current settings. Try changing the particle appearance or minimum/maximum area.")

        with st.expander("How this prototype works"):
            st.markdown("""
            1. Converts the uploaded image to grayscale.
            2. Uses automatic Otsu thresholding to separate objects from the background.
            3. Applies a small morphological filter to reduce isolated noise.
            4. Finds connected contours and filters them by pixel area.
            5. Calculates geometric measurements and assigns a simple shape category.

            **Known limitations:** overlapping particles may merge; uneven lighting, blur, staining, air bubbles, dust and other debris can cause false detections. This version does not use a trained machine-learning model and cannot confirm that an object is plastic.
            """)
    except Exception as e:
        st.error(f"Could not process this image: {e}")
else:
    st.markdown("### Getting started")
    st.markdown("""
    1. Upload a clear microscope image.
    2. Choose whether particles look darker or lighter than the background.
    3. Set a calibration if you want measurements in micrometres.
    4. Adjust the minimum and maximum object area if needed.
    5. Review the marked image and export the CSV.
    """)
    st.warning("For the first test, use a well-focused image with separated particles and a fairly even background.")
