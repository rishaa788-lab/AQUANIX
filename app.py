import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

st.set_page_config(page_title="Aquanix | Microplastic Screening", page_icon="🔬", layout="wide")

# ---------- Theme ----------
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

top_a, top_b = st.columns([5, 1])
with top_a:
    st.markdown("""
    <div class="brand">
      <div class="brand-mark">A</div>
      <div><div class="brand-name">AQUANIX</div>
      <div class="brand-sub">MICROPLASTIC SCREENING LAB · PROTOTYPE 1.1</div></div>
    </div>
    """, unsafe_allow_html=True)
with top_b:
    st.session_state.theme = st.selectbox(
        "Appearance", ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1,
        label_visibility="collapsed"
    )

dark = st.session_state.theme == "Dark"
if dark:
    bg, panel, text, muted, border = "#071827", "#10283a", "#edf6fb", "#a8bfcc", "#24475b"
    field, accent_soft = "#0b2030", "#123c57"
else:
    bg, panel, text, muted, border = "#f3f8fc", "#ffffff", "#102d4b", "#60778b", "#d9e6f0"
    field, accent_soft = "#f8fbff", "#e8f2fb"

st.markdown(f"""
<style>
:root {{ color-scheme: {'dark' if dark else 'light'}; }}
.stApp {{ background: {bg}; color: {text}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1320px; padding-top: 1.4rem; padding-bottom: 3rem; }}
h1,h2,h3,h4,p,label,span,div {{ }}
.brand {{ display:flex; align-items:center; gap:14px; margin: 0 0 1.1rem 0; }}
.brand-mark {{ width:52px; height:52px; border-radius:15px; display:flex; align-items:center; justify-content:center;
 background:linear-gradient(135deg,#0c4a78,#168fc0); color:white; font-size:27px; font-weight:800; box-shadow:0 8px 22px #0b477733; }}
.brand-name {{ color:{text}; font-size:28px; font-weight:850; letter-spacing:2px; line-height:1.05; }}
.brand-sub {{ color:{muted}; font-size:10px; letter-spacing:1.5px; margin-top:5px; }}
.hero {{ background:linear-gradient(115deg,#092f50,#126b9c 65%,#178fba); border-radius:18px; padding:22px 26px; color:white; margin-bottom:20px; }}
.hero h2 {{ color:white; margin:0 0 5px 0; font-size:25px; }}
.hero p {{ color:#d9eff9; margin:0; font-size:14px; }}
.panel {{ background:{panel}; border:1px solid {border}; border-radius:16px; padding:18px 20px; }}
.kpi {{ background:{panel}; border:1px solid {border}; border-radius:14px; padding:16px 18px; min-height:100px; }}
.kpi-label {{ color:{muted}; font-size:12px; font-weight:650; letter-spacing:.5px; text-transform:uppercase; }}
.kpi-value {{ color:{text}; font-size:27px; font-weight:800; margin-top:7px; }}
.kpi-note {{ color:{muted}; font-size:11px; margin-top:2px; }}
.section-title {{ color:{text}; font-size:18px; font-weight:750; margin:3px 0 12px 0; }}
div[data-testid="stTextInput"] input, div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
 background:{field}; color:{text}; border-color:{border}; border-radius:9px; }}
.stTextInput label, .stSelectbox label, .stRadio label, .stFileUploader label {{ color:{text} !important; }}
[data-testid="stFileUploader"] section {{ background:{field}; border:1px dashed {border}; border-radius:12px; }}
.stButton button, .stDownloadButton button {{ background:#126da3; color:white; border:0; border-radius:10px; font-weight:700; padding:.55rem 1rem; }}
.stButton button:hover, .stDownloadButton button:hover {{ background:#0d5684; color:white; }}
[data-testid="stDataFrame"] {{ border:1px solid {border}; border-radius:10px; overflow:hidden; }}
hr {{ border-color:{border}; }}
footer {{ visibility:hidden; }}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h2>Microplastic Image Screening</h2>
  <p>Upload a microscope image, configure image calibration, and review suspected particle-like objects.</p>
</div>
""", unsafe_allow_html=True)

st.info("Research prototype: detections are candidate objects for review, not confirmed microplastics. Visual appearance cannot identify polymer chemistry.")

# ---------- Controls ----------
with st.container():
    st.markdown('<div class="section-title">01 · Image and detection settings</div>', unsafe_allow_html=True)
    c_upload, c_settings = st.columns([1.25, 1])
    with c_upload:
        uploaded = st.file_uploader("Upload microscope image", type=["png", "jpg", "jpeg", "tif", "tiff"])
        if uploaded:
            st.caption(f"Selected file: {uploaded.name}")
    with c_settings:
        p1, p2 = st.columns(2)
        with p1:
            polarity = st.selectbox("Particle appearance", ["Dark particles on light background", "Light particles on dark background"])
        with p2:
            calibration_mode = st.selectbox("Size calibration", ["Not calibrated", "Known scale bar", "Known micrometres per pixel"])
        st.caption("Enter values directly. No sliders are used for numeric settings.")
        n1, n2 = st.columns(2)
        with n1:
            min_area_text = st.text_input("Minimum object area (px²)", value="25")
        with n2:
            max_area_text = st.text_input("Maximum object area (px²)", value="20000")

        um_per_px = None
        if calibration_mode == "Known scale bar":
            s1, s2 = st.columns(2)
            with s1:
                scale_px_text = st.text_input("Scale bar length (pixels)", value="100")
            with s2:
                scale_um_text = st.text_input("Scale bar represents (µm)", value="200")
            try:
                px = float(scale_px_text)
                real = float(scale_um_text)
                if px > 0 and real > 0:
                    um_per_px = real / px
                    st.caption(f"Calculated calibration: {um_per_px:.6g} µm/pixel")
                else:
                    st.error("Scale bar values must be greater than zero.")
            except ValueError:
                st.error("Enter valid numbers for the scale bar.")
        elif calibration_mode == "Known micrometres per pixel":
            scale_text = st.text_input("Micrometres per pixel (µm/px)", value="1.0")
            try:
                val = float(scale_text)
                if val > 0:
                    um_per_px = val
                else:
                    st.error("Calibration must be greater than zero.")
            except ValueError:
                st.error("Enter a valid numeric calibration.")

try:
    min_area = int(min_area_text)
    max_area = int(max_area_text)
    if min_area < 0 or max_area <= min_area:
        raise ValueError
    valid_thresholds = True
except ValueError:
    valid_thresholds = False
    st.error("Detection area values must be whole numbers, with maximum greater than minimum.")

# ---------- Analysis ----------
if uploaded and valid_thresholds:
    try:
        pil = Image.open(uploaded).convert("RGB")
        rgb = np.array(pil)
        gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)

        if polarity == "Dark particles on light background":
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        rows = []

        def describe_shape(contour, area, perimeter, w, h):
            aspect = max(w, h) / max(1, min(w, h))
            circularity = (4 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            solidity = area / hull_area if hull_area > 0 else 0
            if aspect >= 3.0:
                shape = "Fiber-like"
            elif circularity >= 0.72 and aspect < 1.5:
                shape = "Rounded / bead-like"
            elif solidity < 0.75:
                shape = "Irregular fragment-like"
            else:
                shape = "Fragment / film-like"
            return shape, aspect, circularity, solidity

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            x, y, w, h = cv2.boundingRect(contour)
            if w < 2 or h < 2:
                continue
            shape, aspect, circularity, solidity = describe_shape(contour, area, perimeter, w, h)
            diameter = np.sqrt(4 * area / np.pi)
            row = {
                "Particle": len(rows) + 1,
                "Appearance category": shape,
                "Area (px²)": round(area, 2),
                "Width (px)": w,
                "Height (px)": h,
                "Equivalent diameter (px)": round(diameter, 2),
                "Aspect ratio": round(aspect, 2),
                "Circularity": round(circularity, 2),
                "Solidity": round(solidity, 2),
                "Centroid X (px)": int(x + w/2),
                "Centroid Y (px)": int(y + h/2)
            }
            if um_per_px is not None:
                row["Equivalent diameter (µm)"] = round(diameter * um_per_px, 3)
                row["Width (µm)"] = round(w * um_per_px, 3)
                row["Height (µm)"] = round(h * um_per_px, 3)
                row["Area (µm²)"] = round(area * um_per_px**2, 3)
            rows.append(row)
            cv2.drawContours(annotated, [contour], -1, (25, 170, 105), 2)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (220, 130, 30), 1)
            cv2.putText(annotated, str(len(rows)), (x, max(15, y-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (210, 45, 45), 1, cv2.LINE_AA)

        st.markdown('<div class="section-title">02 · Screening results</div>', unsafe_allow_html=True)
        k1, k2, k3 = st.columns(3)
        values = [
            ("Candidate objects", str(len(rows)), "Objects passing current filters"),
            ("Image resolution", f"{rgb.shape[1]} × {rgb.shape[0]}", "Width × height in pixels"),
            ("Calibration", f"{um_per_px:.5g} µm/px" if um_per_px is not None else "Not set", "Physical size conversion")
        ]
        for col, (label, value, note) in zip([k1, k2, k3], values):
            with col:
                st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            st.markdown("**Original image**")
            st.image(rgb, use_container_width=True)
        with right:
            st.markdown("**Candidate detection overlay**")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.markdown('<div class="section-title">03 · Particle measurements</div>', unsafe_allow_html=True)
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Download measurements · CSV", df.to_csv(index=False).encode("utf-8"),
                               "aquanix_particle_results.csv", "text/csv")
        else:
            st.warning("No candidate objects found with the current settings. Try adjusting the appearance setting or area limits.")

        with st.expander("Method and limitations"):
            st.markdown("""
            - Grayscale conversion and Otsu thresholding separate candidate objects from the background.
            - Morphological opening reduces some isolated noise.
            - Contours are filtered by pixel area and described using basic geometric features.
            - Shape labels are heuristic visual descriptions, not confirmed microplastic categories.
            - Overlapping particles, uneven illumination, blur, dust, bubbles and organic debris can cause false positives or missed detections.
            - This version uses classical image processing, not a trained machine-learning model.
            """)
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
elif not uploaded:
    st.markdown("""
    <div class="panel">
      <div class="section-title">Ready for image screening</div>
      <p style="color:inherit">Upload a microscope image to begin. Configure the detection thresholds and optional size calibration on the right.</p>
      <p style="color:inherit;font-size:13px">Tip: use a focused image with reasonably even lighting and separated objects for the first test.</p>
    </div>
    """, unsafe_allow_html=True)
