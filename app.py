import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

st.set_page_config(page_title="Aquanix | Microplastic Screening", page_icon="🔬", layout="wide")

# Theme is a real Streamlit control, not a CSS-only decoration.
if "aquanix_theme" not in st.session_state:
    st.session_state.aquanix_theme = "Light"

dark = st.session_state.aquanix_theme == "Dark"
bg, panel, fg, muted, border, field = (
    ("#071827", "#10283a", "#edf6fb", "#a8bfcc", "#24475b", "#0b2030")
    if dark else ("#f3f8fc", "#ffffff", "#102d4b", "#60778b", "#d9e6f0", "#f8fbff")
)
st.markdown(f"""
<style>
.stApp{{background:{bg};color:{fg}}}
.block-container{{max-width:1320px;padding-top:4.8rem;padding-bottom:3rem}}
.brand{{display:flex;align-items:center;gap:13px;margin-bottom:18px}}
.mark{{width:48px;height:48px;border-radius:14px;background:linear-gradient(135deg,#0c4a78,#168fc0);color:white;display:grid;place-items:center;font-size:25px;font-weight:900}}
.brand-name{{font-size:27px;font-weight:850;letter-spacing:2px;color:{fg}}}
.brand-sub{{font-size:10px;letter-spacing:1.4px;color:{muted}}}
.hero{{background:linear-gradient(115deg,#092f50,#126b9c 65%,#178fba);border-radius:17px;padding:20px 24px;color:white;margin-bottom:18px}}
.hero h2{{color:white;margin:0 0 5px 0}} .hero p{{color:#d9eff9;margin:0}}
.panel,.kpi{{background:{panel};border:1px solid {border};border-radius:14px;padding:15px}}
.kpi-label{{font-size:11px;color:{muted};text-transform:uppercase}} .kpi-value{{font-size:25px;font-weight:800;color:{fg};margin-top:5px}}
div[data-testid="stTextInput"] input,div[data-testid="stNumberInput"] input,div[data-testid="stSelectbox"] div[data-baseweb="select"]>div{{background:{field};color:{fg};border-color:{border}}}
div[role="radiogroup"]{{background:{panel};border:1px solid {border};border-radius:11px;padding:8px 10px;gap:10px}}
div[role="radiogroup"] label{{color:{fg}!important;font-weight:650}}

.stButton button,.stDownloadButton button{{background:#126da3;color:white;border:0;border-radius:9px;font-weight:700}}
[data-testid="stFileUploader"] section{{background:{field};border:1px dashed {border};border-radius:12px}}
</style>
""", unsafe_allow_html=True)

brand_col, theme_col = st.columns([4, 1])
with brand_col:
    st.markdown("""
    <div class="brand"><div class="mark">A</div><div>
    <div class="brand-name">AQUANIX</div>
    <div class="brand-sub">MICROPLASTIC SCREENING LAB · PROTOTYPE 1.3</div>
    </div></div>
    """, unsafe_allow_html=True)
with theme_col:
    st.radio("Display theme", ["Light", "Dark"], key="aquanix_theme",
             horizontal=True, label_visibility="visible")

st.markdown('<div class="hero"><h2>Microplastic Image Screening</h2><p>Upload microscope images, screen candidate particles and review their measurements.</p></div>', unsafe_allow_html=True)
st.warning("Research prototype: the system detects candidate objects, not confirmed microplastics. Shape labels are visual estimates, not polymer identification.")

with st.container():
    c1, c2 = st.columns([1.1, 1])
    with c1:
        uploaded = st.file_uploader("Upload microscope image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    with c2:
        polarity = st.selectbox("Particle appearance", ["Dark particles on light background", "Light particles on dark background"])
        cal_mode = st.selectbox("Size calibration", ["Not calibrated", "Known scale bar", "Known micrometres per pixel"])

    d1, d2, d3 = st.columns(3)
    with d1:
        min_area_text = st.text_input("Minimum object area (px²)", "25")
    with d2:
        max_area_text = st.text_input("Maximum object area (px²)", "20000")
    with d3:
        bridge_text = st.text_input("Fiber gap-bridging (pixels)", "9")
        st.caption("Set to 0 to disable. Larger values may merge nearby objects.")

    um_per_px = None
    if cal_mode == "Known scale bar":
        q1, q2 = st.columns(2)
        with q1: scale_px = st.text_input("Scale bar length (pixels)", "100")
        with q2: scale_um = st.text_input("Scale bar represents (µm)", "100")
        try:
            if float(scale_px) > 0 and float(scale_um) > 0:
                um_per_px = float(scale_um) / float(scale_px)
        except ValueError:
            st.error("Enter valid positive scale-bar numbers.")
    elif cal_mode == "Known micrometres per pixel":
        scale = st.text_input("Micrometres per pixel (µm/px)", "1.0")
        try:
            if float(scale) > 0: um_per_px = float(scale)
            else: st.error("Calibration must be greater than zero.")
        except ValueError:
            st.error("Enter a valid calibration number.")

try:
    min_area, max_area, bridge = int(min_area_text), int(max_area_text), int(bridge_text)
    if min_area < 0 or max_area <= min_area or bridge < 0:
        raise ValueError
    valid = True
except ValueError:
    valid = False
    st.error("Use whole numbers. Maximum area must exceed minimum area; gap-bridging cannot be negative.")

def shape_features(contour, area, perimeter, w, h):
    aspect = max(w, h) / max(1, min(w, h))
    circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0
    if aspect >= 3.0: label = "Fiber-like"
    elif circularity >= 0.72 and aspect < 1.5: label = "Rounded / bead-like"
    elif solidity < 0.75: label = "Irregular fragment-like"
    else: label = "Fragment / film-like"
    return label, aspect, circularity, solidity

if uploaded and valid:
    try:
        rgb = np.array(Image.open(uploaded).convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        thresh_type = cv2.THRESH_BINARY_INV if polarity.startswith("Dark") else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)

        # First remove isolated pixel noise, then close small gaps so a broken-looking
        # fiber is more likely to become one connected candidate.
        small_kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small_kernel)
        if bridge > 0:
            k = 2 * bridge + 1
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        records = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area: continue
            perimeter = cv2.arcLength(cnt, True)
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 2 or h < 2: continue
            label, aspect, circ, solidity = shape_features(cnt, area, perimeter, w, h)
            diameter = np.sqrt(4 * area / np.pi)
            pid = len(records) + 1
            row = {"Particle ID": pid, "Appearance category": label, "Area (px²)": round(area, 2),
                   "Maximum dimension (px)": max(w, h), "Width (px)": min(w, h),
                   "Equivalent diameter (px)": round(diameter, 2), "Aspect ratio": round(aspect, 2),
                   "Circularity": round(circ, 2), "Solidity": round(solidity, 2),
                   "Centroid X (px)": int(x+w/2), "Centroid Y (px)": int(y+h/2)}
            if um_per_px is not None:
                row["Equivalent diameter (µm)"] = round(diameter * um_per_px, 3)
                row["Maximum dimension (µm)"] = round(max(w, h) * um_per_px, 3)
            records.append(row)
            cv2.drawContours(annotated, [cnt], -1, (25, 170, 105), 2)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (220, 130, 30), 1)
            cv2.putText(annotated, str(pid), (x, max(15, y-4)), cv2.FONT_HERSHEY_SIMPLEX, .5, (210,45,45), 1)

        st.subheader("Screening summary")
        m1, m2, m3 = st.columns(3)
        for col, label, value in [
            (m1, "Candidate objects", str(len(records))),
            (m2, "Image resolution", f"{rgb.shape[1]} × {rgb.shape[0]} px"),
            (m3, "Calibration", f"{um_per_px:.5g} µm/px" if um_per_px else "Not set")]:
            with col:
                st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)

        l, r = st.columns(2)
        with l:
            st.markdown("**Original image**")
            st.image(rgb, use_container_width=True)
        with r:
            st.markdown("**Candidate detection overlay**")
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        st.subheader("Particle measurements")
        if records:
            df = pd.DataFrame(records)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"),
                               "aquanix_particle_results.csv", "text/csv")
        else:
            st.info("No candidate objects passed the current filters. Try adjusting the threshold settings.")
        st.caption("Gap-bridging joins nearby foreground regions before contour detection. It can reduce split fibers, but may also merge separate nearby particles. Always inspect the overlay.")
    except Exception as e:
        st.error(f"Could not process this image: {e}")
else:
    st.markdown('<div class="panel"><b>Ready for screening</b><p>Upload a microscope image to begin. Use focused images with even lighting for best results.</p></div>', unsafe_allow_html=True)
