# Aquanix — Microplastic Image Screening MVP

A beginner-friendly Streamlit + OpenCV prototype for screening microscope images for particle-like objects.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   `pip install -r requirements.txt`

5. Start the app:

   `streamlit run app.py`

## What V1 does

- Uploads JPG, JPEG, PNG, and TIFF microscope images.
- Segments dark-on-light or light-on-dark objects using Otsu thresholding.
- Filters detected objects by pixel area.
- Draws outlines and IDs over candidate objects.
- Calculates pixel geometry and simple appearance-based shape categories.
- Converts measurements to micrometres when a valid image calibration is supplied.
- Exports a CSV measurement table.

## Calibration

Magnification by itself is not a reliable size calibration. Use a scale bar visible in the same image (enter its length in pixels and its real-world length in µm), or enter a known µm-per-pixel calibration for the exact microscope/camera setup and image settings.

Do not reuse a calibration after changing camera resolution, optical zoom, digital zoom, or image resizing unless the calibration is still valid.

## Important scientific limitation

This is an image-processing baseline, not a trained ML model. It detects candidate objects, not confirmed microplastics. Shape categories (fiber-like, rounded/bead-like, fragment-like, film-like) describe 2D appearance only. Optical images alone generally cannot establish polymer chemistry such as PE, PP, or PET. Confirmation requires suitable validated analytical methods and reference data.

## Good first test images

Use focused images with even illumination, a clear background, separated objects, and a scale bar. Save a few representative images with known examples so the team can evaluate false positives and missed detections.

## Planned future upgrades

- Collect and label a dataset of microscope images.
- Compare detections with expert-reviewed annotations.
- Train and validate a particle classifier/detector.
- Add confidence scores only after validation.
- Improve handling of uneven lighting, overlapping particles, and debris.
- Add sample metadata and a PDF report.
